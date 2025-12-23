##添加了注意力可视化与原图的对比
##好多原始数据错误，没有经过筛选

import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

# 引入模型定义
try:
    from dataset import MilitarySketchDataset
    from model_v2 import HGARNet
except ImportError:
    pass

# ====================================================================
# 配置 (请修改 MODEL_PATH)
# ====================================================================
MODEL_PATH = "experiments/hgar_baseline_20251122_155036/best_model.pth" # 使用实际存在的模型路径
DATA_DIR = "processed_data_4092"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_metadata(data_dir):
    label_map_path = Path(data_dir) / "label_map.pt"
    if not label_map_path.exists():
        print(f"错误: 找不到 {label_map_path}")
        return None
        
    label_map = torch.load(label_map_path)
    id_to_name_fine = {}
    
    max_c = -1
    for k, v in label_map.items():
        if isinstance(v, dict): 
            c_id = v['coarse_id']
            max_c = max(max_c, c_id)
            for fname, fdata in v['subclasses'].items():
                # 兼容旧版和新版 label_map 结构
                gid = fdata if isinstance(fdata, int) else fdata['global_id']
                id_to_name_fine[gid] = f"{k}/{fname}"
                
    # 获取细分类总数
    num_fine = label_map.get("N_GLOBAL_FINE_CLASSES", len(id_to_name_fine))
    return max_c + 1, num_fine, id_to_name_fine

def plot_comparison(base_tensor, mask_tensor, attn_weights, title, save_path):
    """ 
    绘制双图对比：左边是原图(黑白)，右边是注意力图(热力)
    """
    # 准备数据
    valid_strokes = mask_tensor.sum().item()
    w_min, w_max = attn_weights.min(), attn_weights.max()
    norm_weights = (attn_weights - w_min) / (w_max - w_min + 1e-6)
    cmap = plt.get_cmap('Reds')
    
    # 创建画布: 1行2列
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    
    # --- 图1: 纯净原图 (Original Sketch) ---
    for i in range(valid_strokes):
        points = base_tensor[i, :, 2:4].cpu().numpy() 
        # 黑色线条，不带透明度
        ax1.plot(points[:, 0], -points[:, 1], color='black', linewidth=2)
        # 起点标记 (绿色小点)
        ax1.scatter(points[0, 0], -points[0, 1], color='green', s=15, zorder=5)
        
    ax1.set_title("Original Sketch (Model Input)", fontsize=10)
    ax1.axis('equal')
    ax1.axis('off') # 隐藏坐标轴

    # --- 图2: 注意力热力图 (Attention Map) ---
    for i in range(valid_strokes):
        points = base_tensor[i, :, 2:4].cpu().numpy() 
        weight = norm_weights[i].item()
        color = cmap(weight)
        
        # 颜色线条
        ax2.plot(points[:, 0], -points[:, 1], color=color, linewidth=3)
        # 起点
        ax2.scatter(points[0, 0], -points[0, 1], color=color, s=20)
        
    ax2.set_title("Attention Map (Focus)", fontsize=10)
    ax2.axis('equal')
    ax2.axis('off')

    # 标题和保存
    plt.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150) # 提高一点清晰度
    plt.close()

def analyze():
    # 1. 加载
    meta = load_metadata(DATA_DIR)
    if meta is None: return
    num_coarse, num_fine, name_f = meta
    
    val_ds = MilitarySketchDataset(Path(DATA_DIR) / "val.pt")
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False) 
    
    # 实例化模型 (参数需与训练时一致)
    # 如果你修改了 hidden_dim 或 layers，这里也要改
    model = HGARNet(num_coarse, num_fine, hidden_dim=512, nhead=8, num_encoder_layers=4).to(DEVICE)
    
    if not os.path.exists(MODEL_PATH):
        print(f"错误: 模型文件不存在: {MODEL_PATH}")
        return

    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()
    
    print(f"--- 开始分析 (共 {len(val_ds)} 个样本) ---")
    
    # 输出目录
    out_dir = Path("analysis_results")
    out_dir.mkdir(exist_ok=True)
    print(f"结果将保存至: {out_dir.absolute()}")
    
    error_count = 0
    max_errors_to_plot = 20 # 最多画20张错误图，避免刷屏
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader)):
            base = batch['base'].to(DEVICE)
            meta = batch['meta'].to(DEVICE)
            mask = batch['mask'].to(DEVICE)
            gt_c = batch['coarse_id'].item()
            gt_f = batch['fine_id'].item()
            
            # 尝试获取文件名 (兼容旧数据)
            filename = "unknown"
            if 'filename' in batch:
                filename = batch['filename'][0]
            
            output = model(base, meta, mask, gt_coarse_id=None)
            
            pred_c = torch.argmax(output['coarse_logits'], dim=1).item()
            pred_f = torch.argmax(output['fine_logits'], dim=1).item()
            attn = output['attn_weights'].squeeze()
            
            # 发现错误！
            if pred_f != gt_f:
                error_count += 1
                if error_count <= max_errors_to_plot:
                    gt_name = name_f.get(gt_f, f"ID_{gt_f}")
                    pred_name = name_f.get(pred_f, f"ID_{pred_f}")
                    
                    title = (f"File: {filename}\n"
                             f"GT: {gt_name}  |  Pred: {pred_name}\n"
                             f"Coarse Pred: {'Correct' if gt_c==pred_c else 'Wrong'}")
                    
                    save_name = f"err_{i}_{filename}.png"
                    plot_comparison(base.squeeze(), mask.squeeze(), attn, title, out_dir / save_name)

    print(f"\n分析结束！")
    print(f"总错误数: {error_count}")
    print(f"已生成 {min(error_count, max_errors_to_plot)} 张错误分析图，请去文件夹查看。")
    print("提示：看左边的黑白图，你就能认出这是哪个标号了。")

if __name__ == "__main__":
    analyze()