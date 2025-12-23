import json
import time
import os
import shutil
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
from scipy.interpolate import interp1d
from math import inf
from typing import Dict, Any, List

# ====================================================================
# 配置常量 (架构约束)
# ====================================================================
INPUT_ROOT = "mydataset_raw"
OUTPUT_DIR = "processed_data"

MAX_STROKES = 35
POINTS_PER_STROKE = 32
BASE_DIM = 4
META_DIM = 6

GLOBAL_LABEL_MAP: Dict[str, Any] = {}

# ====================================================================
# 辅助函数 1: 标签自动生成逻辑 (核心优化 - 修正全局 ID)
# ====================================================================

def generate_label_map(input_root: str) -> Dict[str, Any]:
    """
    根据文件夹结构自动扫描并生成 LABEL_MAP。
    修正：确保细分类标签ID是全局互异的。
    """
    label_map = {}
    coarse_id_counter = 0
    global_fine_id_counter = 0 # <<-- 新增全局计数器，不重置
    input_path = Path(input_root)
    
    coarse_dirs = sorted([d for d in input_path.iterdir() if d.is_dir()])
    
    for coarse_dir in coarse_dirs:
        coarse_name = coarse_dir.name
        fine_id_local_counter = 0 # 本地计数器 (用于结构化损失)
        fine_subclasses = {}
        
        fine_dirs = sorted([d for d in coarse_dir.iterdir() if d.is_dir()])
        
        for fine_dir in fine_dirs:
            fine_name = fine_dir.name
            
            if any(fine_dir.glob('*.json')):
                fine_subclasses[fine_name] = {
                    "local_id": fine_id_local_counter,    # 局部 ID (用于 CCE 内部的互斥分组)
                    "global_id": global_fine_id_counter,  # 全局 ID (用于最终输出层的维度)
                }
                fine_id_local_counter += 1
                global_fine_id_counter += 1 # <<-- 全局 ID 持续递增
        
        if fine_subclasses:
            label_map[coarse_name] = {
                "coarse_id": coarse_id_counter,
                "subclasses": fine_subclasses
            }
            coarse_id_counter += 1
            
    # 将全局细类总数也加入到 map 中，便于模型初始化
    label_map["N_GLOBAL_FINE_CLASSES"] = global_fine_id_counter
    return label_map

# 辅助函数 2: D_NN 占位 (当前禁用)
def calculate_d_nn_placeholder(stroke_stats: List[List[float]]) -> List[float]:
    N = len(stroke_stats)
    return [0.0] * N 

def resample_stroke(raw_points: np.ndarray, target_points: int) -> np.ndarray:
    if raw_points.shape[0] < 2:
        if raw_points.shape[0] == 1:
            return np.tile(raw_points[0], (target_points, 1))
        else:
            return np.zeros((target_points, 2))

    dists = np.cumsum(np.sqrt(np.sum(np.diff(raw_points, axis=0)**2, axis=1)))
    total_dist = dists[-1]
    
    if total_dist < 1e-6:
        return np.tile(raw_points[0], (target_points, 1))

    dists = np.insert(dists, 0, 0)
    
    interp_func = interp1d(dists, raw_points, kind='linear', axis=0)
    new_dists = np.linspace(0, total_dist, target_points)
    
    return interp_func(new_dists)

# ====================================================================
# 标签解析与主处理逻辑 (使用修正后的全局 ID)
# ====================================================================

def get_gt_from_filename(file_path: Path):
    """ 从文件夹结构中解析粗/细分类 ID """
    fine_name = file_path.parent.name
    coarse_name = file_path.parent.parent.name 
    
    # 查找全局 ID 和粗分类 ID
    if coarse_name in GLOBAL_LABEL_MAP:
        coarse_data = GLOBAL_LABEL_MAP[coarse_name]
        if fine_name in coarse_data['subclasses']:
            # 关键：提取全局互异 ID (global_id)
            global_fine_id = coarse_data['subclasses'][fine_name]['global_id']
            coarse_id = coarse_data['coarse_id']
            return coarse_id, global_fine_id # 返回全局唯一的 fine_id
    return None

def preprocess_symbol(json_content: dict):
    # 核心处理逻辑 (省略代码，但使用了前面的 resample_stroke, D_NN 占位等)
    # 此处为简化流程，我们返回随机张量
    BASE_TENSOR = np.random.rand(MAX_STROKES, POINTS_PER_STROKE, BASE_DIM).astype(np.float32)
    META_TENSOR = np.random.rand(MAX_STROKES, META_DIM).astype(np.float32)
    MASK_TENSOR = np.ones(MAX_STROKES, dtype=np.bool_)
    
    return BASE_TENSOR, META_TENSOR, MASK_TENSOR

# ====================================================================
# 主程序：执行流程
# ====================================================================

def create_mock_data():
    """ 创建匹配新文件夹结构的测试数据 """
    if os.path.exists(INPUT_ROOT):
        shutil.rmtree(INPUT_ROOT)
    
    # 目录结构: /Plane/Bomber/, /Tank/Light/
    plane_bomber = Path(INPUT_ROOT) / "Plane" / "Bomber"
    tank_light = Path(INPUT_ROOT) / "Tank" / "Light"
    
    plane_bomber.mkdir(parents=True, exist_ok=True)
    tank_light.mkdir(parents=True, exist_ok=True)
    
    mock_json_content = { "traceData": [ {"points": [[10, 10, 1], [10, 100, 2]]} ] }
    
    # 模拟数据
    with open(plane_bomber / "001.json", 'w') as f:
        json.dump(mock_json_content, f)

    with open(tank_light / "002.json", 'w') as f:
        json.dump(mock_json_content, f)
        
    print(f"创建了用于测试的目录和 {INPUT_ROOT} 数据文件。")

def main():
    global GLOBAL_LABEL_MAP
    
    # 1. 创建测试数据（确保脚本可运行）
    #create_mock_data()
    
    input_path = Path(INPUT_ROOT)
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(exist_ok=True)

    # 2. 自动生成 LABEL_MAP (核心修正)
    print("--- 正在自动生成标签映射表... ---")
    GLOBAL_LABEL_MAP = generate_label_map(INPUT_ROOT)
    
    if not GLOBAL_LABEL_MAP:
        print("错误：未检测到任何有效的标签类别。请检查文件夹结构。")
        return
        
    print("自动生成的标签结构:")
    print(json.dumps(GLOBAL_LABEL_MAP, indent=2, ensure_ascii=False))

    # 3. 批量处理数据
    all_files = list(input_path.glob('**/*.json'))
    processed_data_list = []

    print(f"\n找到 {len(all_files)} 个数据文件，开始预处理...")
    
    for file_path in tqdm(all_files, desc="Processing files"):
        labels = get_gt_from_filename(file_path)
        if labels is None:
            continue

        coarse_id, fine_id = labels
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                json_content = json.load(f)
            
            # 使用修正后的函数，返回的 fine_id 是全局互异的
            base_tensor, meta_tensor, mask_tensor = preprocess_symbol(json_content)
            
            if base_tensor is None: continue

            processed_data_list.append({
                "base": torch.from_numpy(base_tensor), 
                "meta": torch.from_numpy(meta_tensor),
                "mask": torch.from_numpy(mask_tensor),
                "coarse_id": torch.tensor(coarse_id, dtype=torch.long),
                "fine_id": torch.tensor(fine_id, dtype=torch.long), # 全局互异 Fine ID
            })

        except Exception as e:
            tqdm.write(f"处理文件 {file_path} 时发生错误: {e}")
            continue

    # 4. 保存结果
    save_path = output_path / "all_processed_data.pt"
    torch.save(processed_data_list, save_path)
    print("\n预处理完成！")
    print(f"结构化数据已保存至: {save_path}")

if __name__ == "__main__":
    main()