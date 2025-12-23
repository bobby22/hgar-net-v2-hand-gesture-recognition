import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import sys

# ====================================================================
# 1. 数据集定义 (Dataset Class)
# ====================================================================
class MilitarySketchDataset(Dataset):
    """
    军事标号草图数据集加载器。
    用于加载 preprocess_and_split.py 生成的 .pt 文件。
    """
    def __init__(self, file_path):
        """
        Args:
            file_path (str or Path): .pt 数据文件的路径 (例如 'processed_data/train.pt')
        """
        self.file_path = Path(file_path)
        
        if not self.file_path.exists():
            raise FileNotFoundError(f"数据文件未找到: {self.file_path}")
        
        print(f"正在加载数据集: {self.file_path} ...")
        # 加载由预处理脚本保存的 List[Dict]
        self.samples = torch.load(self.file_path)
        print(f"成功加载 {len(self.samples)} 个样本。")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        返回单个样本的字典。
        注意：PyTorch DataLoader 会自动将这些字典堆叠成 Batch。
        """
        item = self.samples[idx]
        
        # 确保数据类型符合模型要求
        # base: [35, 32, 4] (float32)
        # meta: [35, 6]     (float32)
        # mask: [35]        (bool -> float/int 视模型需求，通常 Transformer mask 用 bool 或 0/1)
        
        return {
            "base": item['base'].float(),
            "meta": item['meta'].float(),
            "mask": item['mask'].bool(), # Transformer key_padding_mask 需要 bool (True=Padding or True=NotPadding 需注意模型定义)
            "coarse_id": item['coarse_id'].long(), # CrossEntropyLoss 需要 Long
            "fine_id": item['fine_id'].long()      # CrossEntropyLoss 需要 Long
        }

# ====================================================================
# 2. 测试与验证模块 (Main Block)
# ====================================================================
if __name__ == "__main__":
    # 配置路径
    DATA_DIR = Path("processed_data")
    TRAIN_FILE = DATA_DIR / "train.pt"
    LABEL_MAP_FILE = DATA_DIR / "label_map.pt"

    # 检查数据是否存在
    if not TRAIN_FILE.exists():
        print(f"错误: 找不到 {TRAIN_FILE}。")
        print("请先运行 'preprocess_and_split.py' 生成数据。")
        sys.exit(1)

    # 1. 加载标签映射表 (获取类别数)
    if LABEL_MAP_FILE.exists():
        label_map = torch.load(LABEL_MAP_FILE)
        num_classes = label_map.get("N_GLOBAL_FINE_CLASSES", "Unknown")
        print(f"\n[元数据] 全局细分类总数: {num_classes}")
    else:
        print("\n[警告] label_map.pt 未找到，无法确认类别总数。")

    # 2. 实例化数据集
    print("\n--- 正在初始化 Dataset ---")
    train_dataset = MilitarySketchDataset(TRAIN_FILE)

    # 3. 实例化 DataLoader (测试 Batch 堆叠)
    batch_size = 4
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 4. 获取一个 Batch 并检查维度
    print("\n--- 正在检查 Batch 维度 ---")
    try:
        batch = next(iter(train_loader))
        
        base = batch['base']
        meta = batch['meta']
        mask = batch['mask']
        coarse_label = batch['coarse_id']
        fine_label = batch['fine_id']

        print(f"Batch Size: {batch_size}")
        print("-" * 40)
        print(f"1. Base Tensor (CNN输入):   {base.shape}") 
        print(f"   预期: [B, S_max, P_max, 4] -> [{batch_size}, 35, 32, 4]")
        print("-" * 40)
        print(f"2. Meta Tensor (位置融合):  {meta.shape}")
        print(f"   预期: [B, S_max, 6]        -> [{batch_size}, 35, 6]")
        print("-" * 40)
        print(f"3. Mask Tensor (Transformer): {mask.shape}")
        print(f"   预期: [B, S_max]           -> [{batch_size}, 35]")
        print("-" * 40)
        print(f"4. Labels:")
        print(f"   Coarse IDs: {coarse_label} (Shape: {coarse_label.shape})")
        print(f"   Fine IDs:   {fine_label}   (Shape: {fine_label.shape})")
        print("-" * 40)
        
        print("\n✅ 数据集测试通过！可以直接用于 model.py 进行训练。")

    except Exception as e:
        print(f"\n❌ 数据加载失败: {e}")
        import traceback
        traceback.print_exc()