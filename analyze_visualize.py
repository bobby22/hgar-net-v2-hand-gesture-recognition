import os
import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm
import seaborn as sns
from sklearn.metrics import confusion_matrix
import json

# 引入模型定义
from dataset import MilitarySketchDataset
from model import HGARNet

# ====================================================================
# 配置
# ====================================================================
MODEL_PATH = "experiments/hgar_baseline_20251122_155036/best_model.pth" # 使用实际存在的模型路径
DATA_DIR = "processed_data_4092"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_metadata(data_dir):
    label_map = torch.load(Path(data_dir) / "label_map.pt")
    id_to_name_fine = {}
    id_to_name_coarse = {}
    
    max_c = -1
    for k, v in label_map.items():
        if isinstance(v, dict): 
            c_id = v['coarse_id']
            id_to_name_coarse[c_id] = k
            max_c = max(max_c, c_id)
            for fname, fdata in v['subclasses'].items():
                id_to_name_fine[fdata['global_id']] = f"{k}/{fname}"
                
    return max_c + 1, label_map["N_GLOBAL_FINE_CLASSES"], id_to_name_coarse, id_to_name_fine

def plot_strokes_with_attention(base_tensor, mask_tensor, attn_weights, title, save_path):
    """
    绘制笔画，并根据注意力权重着色。
    base_tensor: [S, P, 4] (dx, dy, x, y) -> 我们只用 x, y (idx 2, 3)
    attn_weights: [S] (0-1 之间的权重)
    """
    plt.figure(figsize=(6, 6))
    
    # 归一化权重用于颜色映射 (Min-Max)
    w_min, w_max = attn_weights.min(), attn_weights.max()
    norm_weights = (attn_weights - w_min) / (w_max - w_min + 1e-6)
    
    cmap = plt.get_cmap('Reds') # 红色越深，关注度越高
    
    valid_strokes = mask_tensor.sum().item()
    
    for i in range(valid_strokes):
        points = base_tensor[i, :, 2:4].cpu().numpy() # 取 x, y
        weight = norm_weights[i].item()
        color = cmap(weight)
        
        # 绘制笔画
        plt.plot(points[:, 0], -points[:, 1], color=color, linewidth=3) # y轴取反以符合图像坐标系
        # 标出起点
        plt.scatter(points[0, 0], -points[0, 1], color=color, s=20)
        
    plt.title(title, fontsize=10)
    plt.axis('equal')
    plt.axis('off')
    plt.savefig(save_path)
    plt.close()

def analyze():
    # 1. 加载数据与模型
    num_coarse, num_fine, name_c, name_f = load_metadata(DATA_DIR)
    val_ds = MilitarySketchDataset(Path(DATA_DIR) / "val.pt")
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False) # 逐个分析
    
    model = HGARNet(num_coarse, num_fine, hidden_dim=512, nhead=8, num_encoder_layers=4).to(DEVICE)
    
    # 检查模型文件是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"错误: 模型文件 {MODEL_PATH} 不存在，请修改脚本中的 MODEL_PATH。")
        return

    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()
    
    print("--- 开始分析 ---")
    
    results = []
    
    # 2. 推理收集数据
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader)):
            base = batch['base'].to(DEVICE)
            meta = batch['meta'].to(DEVICE)
            mask = batch['mask'].to(DEVICE)
            gt_c = batch['coarse_id'].item()
            gt_f = batch['fine_id'].item()
            
            output = model(base, meta, mask, gt_coarse_id=None)
            
            pred_c = torch.argmax(output['coarse_logits'], dim=1).item()
            pred_f = torch.argmax(output['fine_logits'], dim=1).item()
            attn = output['attn_weights'].squeeze() # [S]
            
            results.append({
                "id": i,
                "gt_c": gt_c, "pred_c": pred_c,
                "gt_f": gt_f, "pred_f": pred_f,
                "attn": attn, "base": base.squeeze(), "mask": mask.squeeze()
            })

    # 3. 统计分析
    total = len(results)
    coarse_acc = sum(1 for r in results if r['pred_c'] == r['gt_c']) / total
    fine_acc = sum(1 for r in results if r['pred_f'] == r['gt_f']) / total
    
    # 关键统计：粗分类错误是否导致细分类错误？
    coarse_wrong = [r for r in results if r['pred_c'] != r['gt_c']]
    fine_wrong_when_coarse_wrong = sum(1 for r in coarse_wrong if r['pred_f'] != r['gt_f'])
    
    print(f"\n--- 统计报告 ---")
    print(f"样本总数: {total}")
    print(f"粗分类准确率: {coarse_acc:.2%}")
    print(f"细分类准确率: {fine_acc:.2%}")
    print(f"粗分类错误的样本数: {len(coarse_wrong)}")
    if len(coarse_wrong) > 0:
        ratio = fine_wrong_when_coarse_wrong / len(coarse_wrong)
        print(f"  -> 其中细分类也错的比例: {ratio:.2%} ({fine_wrong_when_coarse_wrong}/{len(coarse_wrong)})")
        if ratio < 1.0:
            print("  (结论: 即使粗分类错了，细分类也有可能蒙对，但这种情况很少见)")
    
    # 4. 可视化（保存到 analysis_results 文件夹）
    out_dir = Path("analysis_results")
    out_dir.mkdir(exist_ok=True)
    
    print(f"\n--- 生成可视化图表 (保存至 {out_dir}) ---")
    
    # A. 选取几个典型的错误样本进行可视化
    error_samples = [r for r in results if r['pred_f'] != r['gt_f']][:5] # 只画前5个错误
    
    for idx, sample in enumerate(error_samples):
        title = (f"Err #{idx}\nGT: {name_f.get(sample['gt_f'], 'Unk')}\n"
                 f"Pred: {name_f.get(sample['pred_f'], 'Unk')} (Coarse Correct: {sample['gt_c']==sample['pred_c']})")
        
        plot_strokes_with_attention(
            sample['base'], sample['mask'], sample['attn'], 
            title, out_dir / f"error_sample_{idx}.png"
        )
        
    # B. 选取几个正确样本对比
    correct_samples = [r for r in results if r['pred_f'] == r['gt_f']][:3]
    for idx, sample in enumerate(correct_samples):
        title = f"Correct #{idx}\nClass: {name_f.get(sample['gt_f'], 'Unk')}"
        plot_strokes_with_attention(
            sample['base'], sample['mask'], sample['attn'], 
            title, out_dir / f"correct_sample_{idx}.png"
        )

    print("可视化完成！请查看 analysis_results 文件夹下的图片。")
    print("  - 红色越深，代表模型在进行细分类决策时越关注该笔画。")

if __name__ == "__main__":
    analyze()