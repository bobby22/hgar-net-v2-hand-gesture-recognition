"""
消融实验训练脚本
基于 train_v2.py，支持运行三个消融实验：
1. Baseline: 移除条件注意力模块
2. w/o Geometric Features: 移除Meta Tensor输入
3. w/o Multi-Head: 单头注意力机制
"""

import os
import sys
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from pathlib import Path
from tqdm import tqdm
import warnings
import time
import csv
from torch.utils.tensorboard import SummaryWriter

# 引入项目模块
try:
    from dataset import MilitarySketchDataset
    from ablation_models import create_ablation_model
except ImportError as e:
    print(f"错误: 找不到必要的模块 - {e}")
    sys.exit(1)

warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors is in prototype stage")

# ====================================================================
# 1. 早停机制工具类 (Early Stopping)
# ====================================================================
class EarlyStopper:
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0

# ====================================================================
# 2. 配置参数
# ====================================================================
def get_args():
    parser = argparse.ArgumentParser(description="HGAR-Net Ablation Study Training")
    
    # 实验配置
    parser.add_argument('--model_type', type=str, required=True, 
                        choices=['baseline', 'no_geo', 'single_head'],
                        help='消融实验类型: baseline, no_geo, single_head')
    parser.add_argument('--exp_name', type=str, default='hgar_ablation', help='实验名称')
    parser.add_argument('--data_dir', type=str, default='processed_data_4092')
    parser.add_argument('--log_root', type=str, default='experiments')
    
    # 训练超参数
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--patience', type=int, default=10, help='早停耐心轮数')
    parser.add_argument('--label_smoothing', type=float, default=0.1, help='标签平滑系数')
    parser.add_argument('--val_freq', type=int, default=1, help='验证频率（每N个epoch验证一次）')
    
    # 模型参数
    parser.add_argument('--base_dim', type=int, default=4)
    parser.add_argument('--meta_dim', type=int, default=6)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--layers', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.3)
    
    parser.add_argument('--lambda_coarse', type=float, default=2.0)
    parser.add_argument('--lambda_fine', type=float, default=1.0)
    
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--pin_memory', action='store_true', default=True)

    return parser.parse_args()

# ====================================================================
# 3. 训练与验证循环
# ====================================================================
def train_one_epoch(model, loader, criterion, optimizer, scaler, args, device):
    model.train()
    running_loss = 0.0
    correct_coarse = 0
    correct_fine = 0
    total = 0
    
    loop = tqdm(loader, desc="Train", leave=False)
    
    for batch in loop:
        base = batch['base'].to(device)
        meta = batch['meta'].to(device)
        mask = batch['mask'].to(device)
        gt_coarse = batch['coarse_id'].to(device)
        gt_fine = batch['fine_id'].to(device)
        
        with autocast('cuda'):
            output = model(base, meta, mask, gt_coarse_id=gt_coarse)
            loss_c = criterion(output['coarse_logits'], gt_coarse)
            loss_f = criterion(output['fine_logits'], gt_fine)
            loss = (args.lambda_coarse * loss_c) + (args.lambda_fine * loss_f)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        bs = base.size(0)
        running_loss += loss.item() * bs
        pred_c = torch.argmax(output['coarse_logits'], dim=1)
        pred_f = torch.argmax(output['fine_logits'], dim=1)
        correct_coarse += (pred_c == gt_coarse).sum().item()
        correct_fine += (pred_f == gt_fine).sum().item()
        total += bs
        
        loop.set_postfix(loss=loss.item())

    return running_loss / total, correct_coarse / total, correct_fine / total

def validate(model, loader, criterion, args, device):
    model.eval()
    running_loss = 0.0
    correct_coarse = 0
    correct_fine = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Val  ", leave=False):
            base = batch['base'].to(device)
            meta = batch['meta'].to(device)
            mask = batch['mask'].to(device)
            gt_coarse = batch['coarse_id'].to(device)
            gt_fine = batch['fine_id'].to(device)
            
            output = model(base, meta, mask, gt_coarse_id=None)
            loss_c = criterion(output['coarse_logits'], gt_coarse)
            loss_f = criterion(output['fine_logits'], gt_fine)
            loss = (args.lambda_coarse * loss_c) + (args.lambda_fine * loss_f)
            
            running_loss += loss.item() * base.size(0)
            pred_c = torch.argmax(output['coarse_logits'], dim=1)
            pred_f = torch.argmax(output['fine_logits'], dim=1)
            correct_coarse += (pred_c == gt_coarse).sum().item()
            correct_fine += (pred_f == gt_fine).sum().item()
            total += base.size(0)

    return running_loss / total, correct_coarse / total, correct_fine / total

# ====================================================================
# 4. 主程序
# ====================================================================
def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 日志目录
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    exp_name = f"{args.exp_name}_{args.model_type}_{timestamp}"
    exp_dir = Path(args.log_root) / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"消融实验: {args.model_type}")
    print(f"实验目录: {exp_dir}")
    print(f"使用设备: {device}")
    if device.type == 'cuda':
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        print(f"GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"{'='*60}\n")
    
    # 准备数据
    label_map_path = Path(args.data_dir) / "label_map.pt"
    if not label_map_path.exists():
        print(f"错误: 找不到 {label_map_path}")
        return
    label_map = torch.load(label_map_path)
    
    max_c = -1
    for k, v in label_map.items():
        if isinstance(v, dict): 
            max_c = max(max_c, v.get("coarse_id", -1))
    num_coarse = max_c + 1
    num_fine = label_map["N_GLOBAL_FINE_CLASSES"]

    print(f"数据集信息:")
    print(f"  粗分类类别数: {num_coarse}")
    print(f"  细分类类别数: {num_fine}")
    
    train_ds = MilitarySketchDataset(Path(args.data_dir) / "train.pt")
    val_ds = MilitarySketchDataset(Path(args.data_dir) / "val.pt")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, 
                             num_workers=args.num_workers, pin_memory=args.pin_memory,persistent_workers=True,prefetch_factor=4  )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, 
                           num_workers=args.num_workers, pin_memory=args.pin_memory,persistent_workers=True,prefetch_factor=4)

    print(f"  训练集样本数: {len(train_ds)}")
    print(f"  验证集样本数: {len(val_ds)}")
    
    # 创建消融实验模型
    model_kwargs = {
        'base_dim': args.base_dim,
        'meta_dim': args.meta_dim,
        'hidden_dim': args.hidden_dim,
        'num_encoder_layers': args.layers,
        'nhead': args.heads if args.model_type != 'single_head' else 1,
        'dropout': args.dropout
    }
    
    model = create_ablation_model(
        args.model_type,
        num_coarse_classes=num_coarse,
        num_fine_classes=num_fine,
        **model_kwargs
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型信息:")
    print(f"  总参数量: {total_params / 1e6:.2f} M")
    print(f"  可训练参数: {trainable_params / 1e6:.2f} M")
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler('cuda')
    
    # 使用 Label Smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # 早停机制
    early_stopper = EarlyStopper(patience=args.patience, min_delta=0.001)
    
    # TensorBoard
    writer = SummaryWriter(exp_dir)
    
    # 保存配置
    config = {
        'model_type': args.model_type,
        'num_coarse_classes': num_coarse,
        'num_fine_classes': num_fine,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'patience': args.patience,
        'label_smoothing': args.label_smoothing,
        'hidden_dim': args.hidden_dim,
        'nhead': model_kwargs['nhead'],
        'num_encoder_layers': args.layers,
        'dropout': args.dropout,
        'lambda_coarse': args.lambda_coarse,
        'lambda_fine': args.lambda_fine,
        'train_samples': len(train_ds),
        'val_samples': len(val_ds)
    }
    
    with open(exp_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    # 训练循环
    best_val_fine_acc = 0.0
    metrics_history = []
    
    print(f"\n开始训练 (共 {args.epochs} 轮)...")
    print(f"{'='*60}\n")
    
    for epoch in range(args.epochs):
        start_time = time.time()
        
        # 训练
        train_loss, train_coarse_acc, train_fine_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, args, device
        )
        
        # 验证（根据频率）
        if (epoch + 1) % args.val_freq == 0:
            val_loss, val_coarse_acc, val_fine_acc = validate(
                model, val_loader, criterion, args, device
            )
        else:
            # 使用上一次的验证结果
            if epoch == 0:
                # 第一个epoch强制验证
                val_loss, val_coarse_acc, val_fine_acc = validate(
                    model, val_loader, criterion, args, device
                )
            # 否则保持上一次的验证指标
        
        # 学习率调度
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # 记录指标
        epoch_time = time.time() - start_time
        metrics = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_coarse_acc': train_coarse_acc,
            'train_fine_acc': train_fine_acc,
            'val_loss': val_loss,
            'val_coarse_acc': val_coarse_acc,
            'val_fine_acc': val_fine_acc,
            'learning_rate': current_lr,
            'epoch_time': epoch_time
        }
        metrics_history.append(metrics)
        
        # TensorBoard记录
        writer.add_scalar('Loss/train', train_loss, epoch)
        if (epoch + 1) % args.val_freq == 0:
            writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/Coarse/train', train_coarse_acc, epoch)
        if (epoch + 1) % args.val_freq == 0:
            writer.add_scalar('Accuracy/Coarse/val', val_coarse_acc, epoch)
        writer.add_scalar('Accuracy/Fine/train', train_fine_acc, epoch)
        if (epoch + 1) % args.val_freq == 0:
            writer.add_scalar('Accuracy/Fine/val', val_fine_acc, epoch)
        writer.add_scalar('Learning_Rate', current_lr, epoch)
        
        # 保存最佳模型（仅在验证时更新）
        if (epoch + 1) % args.val_freq == 0:
            if val_fine_acc > best_val_fine_acc:
                best_val_fine_acc = val_fine_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_fine_acc': val_fine_acc,
                    'val_coarse_acc': val_coarse_acc,
                    'config': config
                }, exp_dir / 'best_model.pth')
        
        # 打印进度
        if (epoch + 1) % args.val_freq == 0:
            print(f"Epoch [{epoch+1}/{args.epochs}] "
                  f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                  f"Coarse Acc: {train_coarse_acc*100:.2f}%/{val_coarse_acc*100:.2f}% | "
                  f"Fine Acc: {train_fine_acc*100:.2f}%/{val_fine_acc*100:.2f}% | "
                  f"LR: {current_lr:.6f} | "
                  f"Time: {epoch_time:.1f}s")
        else:
            print(f"Epoch [{epoch+1}/{args.epochs}] "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Coarse Acc: {train_coarse_acc*100:.2f}% | "
                  f"Fine Acc: {train_fine_acc*100:.2f}% | "
                  f"LR: {current_lr:.6f} | "
                  f"Time: {epoch_time:.1f}s (No validation)")
        
        # 早停检查（仅在验证时）
        if (epoch + 1) % args.val_freq == 0:
            early_stopper(val_fine_acc)
            if early_stopper.early_stop:
                print(f"\n早停触发，在第 {epoch+1} 轮停止训练")
                break
    
    # 保存训练历史
    with open(exp_dir / 'metrics.csv', 'w', newline='') as f:
        writer_csv = csv.DictWriter(f, fieldnames=metrics_history[0].keys())
        writer_csv.writeheader()
        writer_csv.writerows(metrics_history)
    
    writer.close()
    
    print(f"\n{'='*60}")
    print(f"训练完成!")
    print(f"最佳验证集细分类准确率: {best_val_fine_acc*100:.2f}%")
    print(f"实验结果保存在: {exp_dir}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
