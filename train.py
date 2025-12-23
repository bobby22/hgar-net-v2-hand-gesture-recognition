import os
import sys
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
# 更新：使用 torch.amp (PyTorch 2.x 新标准)
from torch.amp import autocast, GradScaler
from pathlib import Path
from tqdm import tqdm
import warnings
import time
import csv

# 引入 TensorBoard
from torch.utils.tensorboard import SummaryWriter

# 尝试引入项目模块
try:
    from dataset import MilitarySketchDataset
    from model import HGARNet
except ImportError:
    print("错误: 找不到 dataset.py 或 model.py。")
    sys.exit(1)

warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors is in prototype stage")

# ====================================================================
# 1. 配置与参数
# ====================================================================
def get_args():
    parser = argparse.ArgumentParser(description="HGAR-Net Training with Logging")
    
    # 基础配置
    parser.add_argument('--exp_name', type=str, default='hgar_baseline', help='实验名称 (用于日志文件夹命名)')
    parser.add_argument('--data_dir', type=str, default='processed_data')
    parser.add_argument('--log_root', type=str, default='experiments', help='日志保存根目录')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader的worker数量')
    
    # 模型参数 (512 Dim High-Performance)
    parser.add_argument('--base_dim', type=int, default=4)
    parser.add_argument('--meta_dim', type=int, default=6)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--layers', type=int, default=4)
    
    # 损失权重
    parser.add_argument('--lambda_coarse', type=float, default=2.0)
    parser.add_argument('--lambda_fine', type=float, default=1.0)

    return parser.parse_args()

# ====================================================================
# 2. 训练与验证函数
# ====================================================================
def train_one_epoch(model, loader, criterion, optimizer, scaler, args, device):
    model.train()
    running_loss = 0.0
    correct_coarse = 0
    correct_fine = 0
    total = 0
    
    loop = tqdm(loader, desc="Train", leave=False)
    
    for batch in loop:
        # Move to GPU
        base = batch['base'].to(device)
        meta = batch['meta'].to(device)
        mask = batch['mask'].to(device)
        gt_coarse = batch['coarse_id'].to(device)
        gt_fine = batch['fine_id'].to(device)
        
        device_type = 'cuda' if device.type == 'cuda' else 'cpu'
        with autocast(device_type=device_type):
            # Forward
            output = model(base, meta, mask, gt_coarse_id=gt_coarse)
            loss_c = criterion(output['coarse_logits'], gt_coarse)
            loss_f = criterion(output['fine_logits'], gt_fine)
            loss = (args.lambda_coarse * loss_c) + (args.lambda_fine * loss_f)

        # Backward
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Stats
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
            
            # Inference Mode (No Teacher Forcing)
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
# 3. 日志工具类
# ====================================================================
class CSVLogger:
    def __init__(self, filepath, header):
        self.file = open(filepath, 'w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(header)
        self.file.flush()

    def log(self, row):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()

# ====================================================================
# 4. 主程序
# ====================================================================
def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- A. 实验目录设置 ---
    # 格式: experiments/hgar_baseline_20231027_123000
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    exp_dir = Path(args.log_root) / f"{args.exp_name}_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存当前配置参数，方便后续复现
    with open(exp_dir / "config.json", 'w') as f:
        json.dump(vars(args), f, indent=2)
        
    print(f"--- 实验启动: {args.exp_name} ---")
    print(f"日志目录: {exp_dir}")
    
    # --- B. 初始化记录器 ---
    # 1. TensorBoard
    tb_writer = SummaryWriter(log_dir=str(exp_dir))
    
    # 2. CSV Logger
    csv_header = ["epoch", "lr", "train_loss", "train_acc_c", "train_acc_f", 
                  "val_loss", "val_acc_c", "val_acc_f"]
    csv_logger = CSVLogger(exp_dir / "metrics.csv", csv_header)

    # --- C. 数据与模型准备 ---
    label_map_path = Path(args.data_dir) / "label_map.pt"
    if not label_map_path.exists():
        print("错误: 找不到数据，请先运行预处理脚本。")
        return
    
    label_map = torch.load(label_map_path)
    # 计算类别数
    max_c = -1
    for k, v in label_map.items():
        if isinstance(v, dict): max_c = max(max_c, v.get("coarse_id", -1))
    num_coarse = max_c + 1
    num_fine = label_map["N_GLOBAL_FINE_CLASSES"]

    # DataLoader
    train_ds = MilitarySketchDataset(Path(args.data_dir) / "train.pt")
    val_ds = MilitarySketchDataset(Path(args.data_dir) / "val.pt")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # Model & Optimizer
    model = HGARNet(
        num_coarse_classes=num_coarse,
        num_fine_classes=num_fine,
        base_dim=args.base_dim, meta_dim=args.meta_dim, hidden_dim=args.hidden_dim,
        num_encoder_layers=args.layers, nhead=args.heads
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler()
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # --- D. 训练循环 ---
    best_val_acc = 0.0
    
    print(f"\n{'Epoch':^5} | {'Train Loss':^10} {'Val Loss':^10} | {'C-Acc':^8} {'F-Acc':^8} | {'LR':^8}")
    print("-" * 70)

    for epoch in range(args.epochs):
        # 1. Train & Validate
        t_loss, t_c_acc, t_f_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, args, device)
        v_loss, v_c_acc, v_f_acc = validate(model, val_loader, criterion, args, device)
        
        # 2. Scheduler
        scheduler.step(v_loss)
        current_lr = optimizer.param_groups[0]['lr']

        # 3. Console Log
        print(f"{epoch+1:^5} | {t_loss:^10.4f} {v_loss:^10.4f} | {v_c_acc:^8.2%} {v_f_acc:^8.2%} | {current_lr:.1e}")

        # 4. TensorBoard Log (实时可视化)
        tb_writer.add_scalar('Loss/Train', t_loss, epoch)
        tb_writer.add_scalar('Loss/Val', v_loss, epoch)
        tb_writer.add_scalar('Accuracy/Coarse_Train', t_c_acc, epoch)
        tb_writer.add_scalar('Accuracy/Coarse_Val', v_c_acc, epoch)
        tb_writer.add_scalar('Accuracy/Fine_Train', t_f_acc, epoch)
        tb_writer.add_scalar('Accuracy/Fine_Val', v_f_acc, epoch)
        tb_writer.add_scalar('Learning Rate', current_lr, epoch)

        # 5. CSV Log (离线记录)
        csv_logger.log([epoch+1, current_lr, t_loss, t_c_acc, t_f_acc, v_loss, v_c_acc, v_f_acc])

        # 6. Checkpoint
        if v_f_acc > best_val_acc:
            best_val_acc = v_f_acc
            torch.save(model.state_dict(), exp_dir / "best_model.pth")

    # 结束清理
    csv_logger.close()
    tb_writer.close()
    print(f"\n训练完成！日志已保存至: {exp_dir}")
    print(f"  - 使用 'tensorboard --logdir experiments' 查看实时图表")
    print(f"  - 使用 'metrics.csv' 进行后续数据分析")

if __name__ == "__main__":
    main()