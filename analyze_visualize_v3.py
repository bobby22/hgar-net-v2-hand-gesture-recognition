##显示所有粗分类错误图片
##细分类错误对比全部显示
##修复坐标系旋转问题
##增加正确预测的分析（第0类-100个）
##继续修正坐标
##加入结果分析--模型粗分类准确率，细分类准确率，粗分类错误细分类也错误的个数，粗分类错误细分类对了的个数、粗分类和细分类不在同粗分类的个数


###  from model_v2 import HGARNet
##这个是完整的模型#  MODEL_PATH = "experiments/hgar_enhanced_20251122_171237/best_model.pth" # 使用实际存在的模型路径
###  DATA_DIR = "processed_data_4092"
###
import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import shutil

# 引入模型定义
try:
    from dataset import MilitarySketchDataset
    from model_v2 import HGARNet
except ImportError:
    print("错误: 找不到 dataset.py 或 model.py，请确保它们在同一目录下。")
    pass

# ====================================================================
# 配置
# ====================================================================
MODEL_PATH = "experiments/hgar_v2_processed_data4_20251223_222853/best_model.pth"
DATA_DIR = "processed_data4"
OUTPUT_ROOT = Path("analysis_results")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 可视化配置
VIS_INVERT_Y = False   
VIS_INVERT_X = True   
VIS_SWAP_XY  = False  

# 可视化采样配置
MAX_C0_CORRECT_SAMPLES = 100  # [回归功能] 粗类0正确样本采样数

# ====================================================================
# 工具函数
# ====================================================================
def load_metadata(data_dir):
    label_map_path = Path(data_dir) / "label_map.pt"
    if not label_map_path.exists(): return None
        
    label_map = torch.load(label_map_path)
    id_to_name_fine = {}
    id_to_name_coarse = {}
    fine_to_coarse_map = {} 
    
    max_c = -1
    for k, v in label_map.items():
        if isinstance(v, dict): 
            c_id = v['coarse_id']
            id_to_name_coarse[c_id] = k 
            max_c = max(max_c, c_id)
            for fname, fdata in v['subclasses'].items():
                gid = fdata if isinstance(fdata, int) else fdata['global_id']
                id_to_name_fine[gid] = f"{k}/{fname}"
                fine_to_coarse_map[gid] = c_id 
                
    num_fine = label_map.get("N_GLOBAL_FINE_CLASSES", len(id_to_name_fine))
    return max_c + 1, num_fine, id_to_name_coarse, id_to_name_fine, fine_to_coarse_map

def plot_comparison(base_tensor, mask_tensor, attn_weights, title, save_path):
    """ 绘制双图对比 """
    valid_strokes = mask_tensor.sum().item()
    w_min, w_max = attn_weights.min(), attn_weights.max()
    norm_weights = (attn_weights - w_min) / (w_max - w_min + 1e-6)
    cmap = plt.get_cmap('Reds')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    
    def process_points(pts):
        x, y = pts[:, 0], pts[:, 1]
        if VIS_SWAP_XY: x, y = y, x
        return x, y

    for i in range(valid_strokes):
        points = base_tensor[i, :, 2:4].cpu().numpy() 
        px, py = process_points(points)
        weight = norm_weights[i].item()
        color = cmap(weight)
        
        # 原图 (黑色)
        ax1.plot(px, py, color='black', linewidth=2)
        ax1.scatter(px[0], py[0], color='green', s=25, zorder=5)
        
        # 热力图 (红色)
        ax2.plot(px, py, color=color, linewidth=3)
        ax2.scatter(px[0], py[0], color=color, s=25, zorder=5)

    for ax in [ax1, ax2]:
        ax.axis('equal')
        if VIS_INVERT_Y: ax.invert_yaxis()
        if VIS_INVERT_X: ax.invert_xaxis()
        ax.axis('off')

    ax1.set_title("Original Sketch", fontsize=12)
    ax2.set_title("Attention Heatmap", fontsize=12)
    plt.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

# ====================================================================
# 主分析逻辑
# ====================================================================
def analyze():
    # 0. 准备目录
    if OUTPUT_ROOT.exists():
        try: shutil.rmtree(OUTPUT_ROOT) 
        except: pass
    OUTPUT_ROOT.mkdir(exist_ok=True)
    (OUTPUT_ROOT / "coarse_errors").mkdir()
    (OUTPUT_ROOT / "fine_errors").mkdir()
    (OUTPUT_ROOT / "coarse_0_correct").mkdir() # [新增]

    # 1. 加载元数据
    meta = load_metadata(DATA_DIR)
    if meta is None: return
    num_coarse, num_fine, name_c, name_f, f2c_map = meta
    
    # 2. 加载模型 (确保参数与训练一致)
    model = HGARNet(num_coarse, num_fine, hidden_dim=512, nhead=8, num_encoder_layers=4).to(DEVICE)
    
    if not os.path.exists(MODEL_PATH):
        print(f"错误: 模型文件不存在: {MODEL_PATH}")
        return

    # [关键] 处理 state_dict 加载错误
    # 如果你遇到了 'Unexpected key(s)... W_v' 错误，说明你训练用的代码(MultiHead)和当前model.py(SingleHead)不一致。
    # 请确保 model.py 是包含 'self.W_v = ...' 的多头版本。
    state_dict = torch.load(MODEL_PATH)
    if 'model_state_dict' in state_dict: state_dict = state_dict['model_state_dict']
    model.load_state_dict(state_dict)
    model.eval()
    
    val_ds = MilitarySketchDataset(Path(DATA_DIR) / "test.pt")
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    
    print(f"--- 开始全面分析 (样本数: {len(val_ds)}) ---")
    
    # 统计计数器
    stats = {
        "total": 0, "coarse_acc": 0, "fine_acc": 0,
        "c_wrong_f_wrong": 0, "c_wrong_f_right": 0, "logic_error": 0
    }
    cnt_c0_correct = 0
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, desc="Analysing")):
            stats["total"] += 1
            
            base = batch['base'].to(DEVICE)
            meta = batch['meta'].to(DEVICE)
            mask = batch['mask'].to(DEVICE)
            gt_c = batch['coarse_id'].item()
            gt_f = batch['fine_id'].item()
            filename = batch['filename'][0] if 'filename' in batch else f"sample_{i}"
            
            output = model(base, meta, mask, gt_coarse_id=None)
            pred_c = torch.argmax(output['coarse_logits'], dim=1).item()
            pred_f = torch.argmax(output['fine_logits'], dim=1).item()
            
            attn = output['attn_weights']
            if attn.dim() > 2: attn = attn.mean(dim=1)
            attn = attn.squeeze()
            
            # --- 统计 ---
            if pred_c == gt_c: stats["coarse_acc"] += 1
            if pred_f == gt_f: stats["fine_acc"] += 1
            
            if pred_c != gt_c:
                if pred_f != gt_f: stats["c_wrong_f_wrong"] += 1
                else: stats["c_wrong_f_right"] += 1
            
            if f2c_map.get(pred_f, -1) != pred_c:
                stats["logic_error"] += 1
            
            # --- 可视化 1: 粗类0 的正确样本 ---
            if gt_c == 0 and pred_c == gt_c and pred_f == gt_f:
                if cnt_c0_correct < MAX_C0_CORRECT_SAMPLES:
                    cnt_c0_correct += 1
                    title = f"[Correct C0] File: {filename}\nGT/Pred: {name_f.get(gt_f)}"
                    plot_comparison(base.squeeze(), mask.squeeze(), attn, title, 
                                  OUTPUT_ROOT / "coarse_0_correct" / f"Correct_{i}_{filename}.png")

            # --- 可视化 2: 错误样本 ---
            if pred_c != gt_c:
                title = (f"[Coarse Err] File:{filename}\nGT:{name_c.get(gt_c)}|Pred:{name_c.get(pred_c)}")
                plot_comparison(base.squeeze(), mask.squeeze(), attn, title, 
                              OUTPUT_ROOT / "coarse_errors" / f"C_Err_{i}_{filename}.png")
            
            if pred_f != gt_f:
                c_stat = "C_OK" if pred_c == gt_c else "C_ERR"
                title = (f"[Fine Err] File:{filename}\nGT:{name_f.get(gt_f)}\nPred:{name_f.get(pred_f)} ({c_stat})")
                plot_comparison(base.squeeze(), mask.squeeze(), attn, title, 
                              OUTPUT_ROOT / "fine_errors" / f"F_Err_{i}_{filename}.png")

    # --- 报告 ---
    total = stats["total"]
    print("\n" + "="*50)
    print(f"【HGAR-Net 深度分析报告】")
    print("-" * 50)
    print(f"1. 准确率:")
    print(f"   - 粗分类: {stats['coarse_acc']/total:.2%} ({stats['coarse_acc']}/{total})")
    print(f"   - 细分类: {stats['fine_acc']/total:.2%} ({stats['fine_acc']}/{total})")
    print(f"\n2. 级联分析:")
    if total - stats['coarse_acc'] > 0:
        print(f"   - 粗错->细也错: {stats['c_wrong_f_wrong']}")
        print(f"   - 粗错->细却对: {stats['c_wrong_f_right']} (鲁棒性体现)")
    print(f"\n3. 逻辑一致性:")
    print(f"   - 逻辑错误数: {stats['logic_error']} (细类不属于预测的粗类)")
    print(f"\n4. 输出统计:")
    print(f"   - 粗类0正确样本: {cnt_c0_correct} 张 (in /coarse_0_correct)")
    print("="*50)

if __name__ == "__main__":
    analyze()