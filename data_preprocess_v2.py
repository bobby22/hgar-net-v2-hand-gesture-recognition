##加入了数据集的划分，同时笔画数设置40，每个笔画92个点

import json
import os
import shutil
import sys
import numpy as np
import torch
import random
from pathlib import Path
from tqdm import tqdm
from scipy.interpolate import interp1d
from collections import defaultdict
from typing import Dict, Any, List

# ====================================================================
# 1. 配置参数
# ====================================================================
INPUT_ROOT = "mydataset_raw4"
OUTPUT_DIR = "processed_data4"

MAX_STROKES = 40
POINTS_PER_STROKE = 92
BASE_DIM = 4
META_DIM = 6

# 每个类别最多选取的样本数
MAX_SAMPLES_PER_CLASS = 70

# 划分比例配置 (5:1:1)
SPLIT_RATIOS = [5, 1, 1]  # [Train, Val, Test]
SEED = 42                 # 随机种子，保证每次划分结果一致

GLOBAL_LABEL_MAP: Dict[str, Any] = {}

# ====================================================================
# 2. 核心预处理函数 (保持不变)
# ====================================================================

def generate_label_map(input_root: str) -> Dict[str, Any]:
    label_map = {}
    coarse_id_counter = 0
    global_fine_id_counter = 0
    input_path = Path(input_root)
    
    coarse_dirs = sorted([d for d in input_path.iterdir() if d.is_dir()])
    
    for coarse_dir in coarse_dirs:
        coarse_name = coarse_dir.name
        fine_id_local_counter = 0
        fine_subclasses = {}
        
        fine_dirs = sorted([d for d in coarse_dir.iterdir() if d.is_dir()])
        
        for fine_dir in fine_dirs:
            fine_name = fine_dir.name
            if any(fine_dir.glob('*.json')):
                fine_subclasses[fine_name] = {
                    "local_id": fine_id_local_counter,
                    "global_id": global_fine_id_counter,
                }
                fine_id_local_counter += 1
                global_fine_id_counter += 1
        
        if fine_subclasses:
            label_map[coarse_name] = {
                "coarse_id": coarse_id_counter,
                "subclasses": fine_subclasses
            }
            coarse_id_counter += 1
            
    label_map["N_GLOBAL_FINE_CLASSES"] = global_fine_id_counter
    return label_map

def calculate_d_nn_placeholder(stroke_stats: List[List[float]]) -> List[float]:
    return [0.0] * len(stroke_stats)

def resample_stroke(raw_points: np.ndarray, target_points: int) -> np.ndarray:
    """ 
    按等距离重采样点序列，包含去重和鲁棒性处理。
    """
    
    # --- 1. 数据清洗：去除连续重复的点 (关键修复) ---
    if len(raw_points) > 1:
        # 计算相邻点之间的距离
        distances = np.linalg.norm(np.diff(raw_points, axis=0), axis=1)
        # 生成掩码：总是保留第1个点，后续只保留距离大于微小阈值的点
        mask = np.concatenate(([True], distances > 1e-6))
        raw_points = raw_points[mask]

    # --- 2. 单点/少点情况处理 ---
    # 去重后，如果只剩1个点或0个点
    if raw_points.shape[0] < 2:
        if raw_points.shape[0] == 1:
            # 单点：复制填充
            return np.tile(raw_points[0], (target_points, 1))
        else:
            # 空笔画：返回零
            return np.zeros((target_points, 2))

    # --- 3. 正常插值逻辑 ---
    # 重新计算距离 (此时保证了没有 0 距离)
    dists = np.cumsum(np.linalg.norm(np.diff(raw_points, axis=0), axis=1))
    total_dist = dists[-1]
    
    # 再次防御：如果总长度极小，视为单点
    if total_dist < 1e-6:
        return np.tile(raw_points[0], (target_points, 1))

    # 插入起点距离 0
    dists = np.insert(dists, 0, 0)
    
    # 线性插值
    interp_func = interp1d(dists, raw_points, kind='linear', axis=0)
    new_dists = np.linspace(0, total_dist, target_points)
    
    return interp_func(new_dists)

def get_gt_from_filename(file_path: Path):
    fine_name = file_path.parent.name
    coarse_name = file_path.parent.parent.name 
    
    if coarse_name in GLOBAL_LABEL_MAP:
        coarse_data = GLOBAL_LABEL_MAP[coarse_name]
        if fine_name in coarse_data['subclasses']:
            global_fine_id = coarse_data['subclasses'][fine_name]['global_id']
            coarse_id = coarse_data['coarse_id']
            return coarse_id, global_fine_id
    return None

def preprocess_symbol(json_content: dict):
    traces = json_content.get('traceData', [])
    all_points = np.concatenate([np.array(s['points'])[:, :2] for s in traces if s.get('points')], axis=0)
    if all_points.size == 0: return None, None, None
    
    min_xy = np.min(all_points, axis=0)
    max_xy = np.max(all_points, axis=0)
    scale = np.max(max_xy - min_xy) + 1e-6
    
    stroke_stats = [] 
    for stroke in traces:
        raw_points = np.array(stroke['points'])[:, :2]
        if raw_points.size == 0: continue
        norm_points = (raw_points - min_xy) / scale
        x_min, y_min = np.min(norm_points, axis=0)
        x_max, y_max = np.max(norm_points, axis=0)
        W, H = x_max - x_min, y_max - y_min
        cx, cy = (x_max + x_min) / 2, (y_max + y_min) / 2
        L = np.sum(np.sqrt(np.sum(np.diff(raw_points, axis=0)**2, axis=1))) if raw_points.shape[0] > 1 else 0.0
        stroke_stats.append([cx, cy, W, H, L, raw_points])

    D_NN_values = calculate_d_nn_placeholder(stroke_stats) 
    
    BASE_TENSOR = np.zeros((MAX_STROKES, POINTS_PER_STROKE, BASE_DIM), dtype=np.float32)
    META_TENSOR = np.zeros((MAX_STROKES, META_DIM), dtype=np.float32)
    MASK_TENSOR = np.zeros(MAX_STROKES, dtype=np.bool_)
    
    for idx, (cx, cy, W, H, L, raw_points) in enumerate(stroke_stats):
        if idx >= MAX_STROKES: break
        norm_points = (raw_points - min_xy) / scale
        resampled_points = resample_stroke(norm_points, POINTS_PER_STROKE) 
        deltas = np.zeros_like(resampled_points)
        deltas[1:] = resampled_points[1:] - resampled_points[:-1]
        feature_sequence = np.concatenate([deltas, resampled_points], axis=1)
        
        BASE_TENSOR[idx] = feature_sequence
        META_TENSOR[idx] = [cx, cy, W, H, L, D_NN_values[idx]]
        MASK_TENSOR[idx] = True

    return BASE_TENSOR, META_TENSOR, MASK_TENSOR

# ====================================================================
# 3. 新增：分层数据集划分函数 (Stratified Split)
# ====================================================================

def perform_stratified_split(all_data: List[Dict], ratios: List[int]):
    """
    按类别进行分层划分，确保每个类在 Train/Val/Test 中都有分布。
    ratios: [5, 1, 1]
    """
    random.seed(SEED)
    
    # 1. 按类别归组 (Bucket data by fine_id)
    class_buckets = defaultdict(list)
    for sample in all_data:
        # 此时 fine_id 已经是 tensor，需要转回 int
        fid = sample['fine_id'].item()
        class_buckets[fid].append(sample)
    
    train_set, val_set, test_set = [], [], []
    
    total_weight = sum(ratios)
    train_p = ratios[0] / total_weight
    val_p = ratios[1] / total_weight
    # test_p = remainder
    
    print(f"\n开始执行分层划分 (Ratios: {ratios})...")
    
    # 2. 对每个类别单独进行划分
    for cls_id, samples in class_buckets.items():
        random.shuffle(samples)
        n = len(samples)
        
        # 计算切分点
        n_train = int(n * train_p)
        n_val = int(n * val_p)
        
        # 边界情况处理：如果样本极少，优先保证 Train 有数据
        if n > 0 and n_train == 0: n_train = 1
        
        # 切片
        train_subset = samples[:n_train]
        val_subset = samples[n_train : n_train + n_val]
        test_subset = samples[n_train + n_val:]
        
        # 添加到主集合
        train_set.extend(train_subset)
        val_set.extend(val_subset)
        test_set.extend(test_subset)
        
    # 3. 再次打乱主集合 (避免按类别排序)
    random.shuffle(train_set)
    random.shuffle(val_set)
    random.shuffle(test_set)
    
    return train_set, val_set, test_set

# ====================================================================
# 主程序
# ====================================================================

def main():
    global GLOBAL_LABEL_MAP
    #create_mock_data()
    
    input_path = Path(INPUT_ROOT)
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(exist_ok=True)

    print("--- 1. 生成标签映射 ---")
    GLOBAL_LABEL_MAP = generate_label_map(INPUT_ROOT)
    if not GLOBAL_LABEL_MAP: return
    
    # 保存 label_map 供训练时查询
    torch.save(GLOBAL_LABEL_MAP, output_path / "label_map.pt")
    with open(output_path / "label_map.json", 'w') as f:
        json.dump(GLOBAL_LABEL_MAP, f, indent=2, default=str)

    print("--- 2. 处理数据 ---")
    all_files = list(input_path.glob('**/*.json'))
    processed_data_list = []
    
    # 按类别归组文件
    class_file_groups = defaultdict(list)
    for file_path in all_files:
        labels = get_gt_from_filename(file_path)
        if labels is None: continue
        coarse_id, fine_id = labels
        class_file_groups[fine_id].append(file_path)
    
    # 对每个类别进行采样，最多选取MAX_SAMPLES_PER_CLASS个样本
    print(f"开始处理数据，每个类别最多选取 {MAX_SAMPLES_PER_CLASS} 个样本...")
    for fine_id, file_list in tqdm(class_file_groups.items(), desc="Processing classes"):
        # 如果该类别样本数超过限制，随机采样
        if len(file_list) > MAX_SAMPLES_PER_CLASS:
            random.seed(SEED)
            file_list = random.sample(file_list, MAX_SAMPLES_PER_CLASS)
        
        # 处理选中的文件
        for file_path in file_list:
            labels = get_gt_from_filename(file_path)
            if labels is None: continue
            coarse_id, fine_id = labels
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    json_content = json.load(f)
                
                base, meta, mask = preprocess_symbol(json_content)
                if base is None: continue

                processed_data_list.append({
                    "base": torch.from_numpy(base), 
                    "meta": torch.from_numpy(meta),
                    "mask": torch.from_numpy(mask),
                    "coarse_id": torch.tensor(coarse_id, dtype=torch.long),
                    "fine_id": torch.tensor(fine_id, dtype=torch.long),
                })
            except Exception:
                continue

    print(f"共处理有效样本: {len(processed_data_list)}")

    print("--- 3. 划分数据集 (5:1:1) ---")
    train_data, val_data, test_data = perform_stratified_split(processed_data_list, SPLIT_RATIOS)
    
    print(f"Train集数量: {len(train_data)}")
    print(f"Val集数量:   {len(val_data)}")
    print(f"Test集数量:  {len(test_data)}")

    # 保存三个独立的文件
    torch.save(train_data, output_path / "train.pt")
    torch.save(val_data, output_path / "val.pt")
    torch.save(test_data, output_path / "test.pt")
    
    print(f"\n全部完成！数据已保存在 '{OUTPUT_DIR}' 目录下。")

if __name__ == "__main__":
    main()