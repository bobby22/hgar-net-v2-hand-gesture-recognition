##添加了训练过程数据的记录和可视化
##添加了部分参数设置，如dropout、
##优化了早停机制、学习率调度器、平滑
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
    from model_v2 import HGARNet
except ImportError:
    print("错误: 找不到 dataset.py 或 model.py。")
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
    parser = argparse.ArgumentParser(description="HGAR-Net Enhanced Training")
    
    parser.add_argument('--exp_name', type=str, default='hgar_enhanced', help='实验名称')
    parser.add_argument('--data_dir', type=str, default='processed_data')
    parser.add_argument('--log_root', type=str, default='experiments')
    
    # 训练超参数
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--val_freq', type=int, default=2, help='验证频率（每N个epoch验证一次）')
    # [修改点 1] 权重衰减增加到 5e-4
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    # [修改点 2] 增加早停耐心值
    parser.add_argument('--patience', type=int, default=10, help='早停耐心轮数')
    # [修改点 3] 标签平滑系数
    parser.add_argument('--label_smoothing', type=float, default=0.1, help='标签平滑系数 (0.0-1.0)')
    
    # 模型参数
    parser.add_argument('--base_dim', type=int, default=4)
    parser.add_argument('--meta_dim', type=int, default=6)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--layers', type=int, default=4)
    # [修改点 4] 增加 Dropout 设置接口
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout 比率 (建议 0.2-0.5)')
    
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
    exp_dir = Path(args.log_root) / f"{args.exp_name}_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # 准备数据
    label_map_path = Path(args.data_dir) / "label_map.pt"
    if not label_map_path.exists(): return
    label_map = torch.load(label_map_path)
    
    max_c = -1
    for k, v in label_map.items():
        if isinstance(v, dict): max_c = max(max_c, v.get("coarse_id", -1))
    num_coarse = max_c + 1
    num_fine = label_map["N_GLOBAL_FINE_CLASSES"]

    train_ds = MilitarySketchDataset(Path(args.data_dir) / "train.pt")
    val_ds = MilitarySketchDataset(Path(args.data_dir) / "val.pt")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=args.pin_memory,persistent_workers=True,prefetch_factor=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=args.pin_memory,persistent_workers=True,prefetch_factor=4)

    # 初始化模型 (传入 Dropout)
    model = HGARNet(
        num_coarse_classes=num_coarse, num_fine_classes=num_fine,
        base_dim=args.base_dim, meta_dim=args.meta_dim, hidden_dim=args.hidden_dim,
        num_encoder_layers=args.layers, nhead=args.heads, 
        dropout=args.dropout  # [修改点]
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler('cuda')
    
    # [修改点] 使用 Label Smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
    # 学习率调度 & 早停
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    early_stopper = EarlyStopper(patience=args.patience)

    # 日志记录器
    tb_writer = SummaryWriter(log_dir=str(exp_dir))
    csv_file = open(exp_dir / "metrics.csv", 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["epoch", "lr", "train_loss", "train_acc_c", "train_acc_f", "val_loss", "val_acc_c", "val_acc_f"])

    best_val_acc = 0.0
    print(f"\n开始训练 (Dropout={args.dropout}, Smoothing={args.label_smoothing}, Val_Freq={args.val_freq})...")
    print(f"{'Epoch':^5} | {'Tr Loss':^8} {'Val Loss':^8} | {'C-Acc':^7} {'F-Acc':^7} | {'LR':^8}")
    print("-" * 65)

    for epoch in range(args.epochs):
        t_loss, t_c_acc, t_f_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, args, device)
        
        # 根据验证频率决定是否进行验证
        if (epoch + 1) % args.val_freq == 0 or epoch == 0:
            v_loss, v_c_acc, v_f_acc = validate(model, val_loader, criterion, args, device)
            
            current_lr = optimizer.param_groups[0]['lr']
            print(f"{epoch+1:^5} | {t_loss:^8.4f} {v_loss:^8.4f} | {v_c_acc:^7.2%} {v_f_acc:^7.2%} | {current_lr:.1e}")
            
            # 记录
            tb_writer.add_scalars('Accuracy', {'Train': t_f_acc, 'Val': v_f_acc}, epoch)
            csv_writer.writerow([epoch+1, current_lr, t_loss, t_c_acc, t_f_acc, v_loss, v_c_acc, v_f_acc])
            csv_file.flush()

            # 调度器监控 细分类准确率 (mode='max')
            scheduler.step(v_f_acc)

            # 保存最佳模型
            if v_f_acc > best_val_acc:
                best_val_acc = v_f_acc
                torch.save(model.state_dict(), exp_dir / "best_model.pth")
            
            # 早停检查
            early_stopper(v_f_acc)
            if early_stopper.early_stop:
                print(f"\n[Early Stop] 验证集准确率在 {args.patience} 轮内未提升，停止训练。")
                break
        else:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"{epoch+1:^5} | {t_loss:^8.4f} {'---':^8} | {'---':^7} {'---':^7} | {current_lr:.1e}")
            
            # 记录训练数据（无验证数据）
            tb_writer.add_scalar('Train_Accuracy', t_f_acc, epoch)
            csv_writer.writerow([epoch+1, current_lr, t_loss, t_c_acc, t_f_acc, '', '', ''])
            csv_file.flush()

    csv_file.close()
    tb_writer.close()
    print(f"训练结束。最佳细分类准确率: {best_val_acc:.2%}")

if __name__ == "__main__":
    main()