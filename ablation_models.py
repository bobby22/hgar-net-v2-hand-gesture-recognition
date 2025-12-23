"""
消融实验模型变体
基于 model_v2.py 创建三个消融实验版本：
1. Baseline: 移除条件注意力，细分类直接使用全局特征
2. w/o Geometric Features: 移除Meta Tensor输入
3. w/o Multi-Head: 条件注意力头数从8降为1
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys

# 导入基础组件
try:
    from model import (
        ResidualBlock1D, 
        StrokeEncoder, 
        PositionFusion,
        ConditionalAttention
    )
except ImportError:
    print("错误: 找不到 model.py")
    sys.exit(1)

# ====================================================================
# 1. Baseline 模型: 移除条件注意力模块
# ====================================================================
class HGARNet_Baseline(nn.Module):
    """
    Baseline消融实验：
    - 保留共享主干和粗分类头
    - 移除条件注意力模块
    - 细分类头直接使用全局特征 h_global 进行预测
    """
    def __init__(self, 
                 num_coarse_classes, 
                 num_fine_classes,
                 base_dim=4, 
                 meta_dim=6, 
                 hidden_dim=512,
                 num_encoder_layers=4,
                 nhead=8,
                 dropout=0.1):
        super().__init__()
        
        # Backbone
        self.stroke_encoder = StrokeEncoder(base_dim, hidden_dim, layers=[2, 2])
        self.pos_fusion = PositionFusion(meta_dim, hidden_dim)
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=nhead, 
            dim_feedforward=hidden_dim*4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.symbol_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        # Heads (移除了 conditional_attention)
        self.coarse_classifier = nn.Linear(hidden_dim, num_coarse_classes)
        self.fine_classifier = nn.Linear(hidden_dim, num_fine_classes)

    def forward(self, base, meta, mask, gt_coarse_id=None):
        # 1. Feature Extraction
        stroke_emb = self.stroke_encoder(base) 
        token_emb = self.pos_fusion(stroke_emb, meta)
        padding_mask = ~mask 
        
        context_feat = self.symbol_encoder(token_emb, src_key_padding_mask=padding_mask) 
        
        # 2. Global Mean Pooling
        mask_float = mask.unsqueeze(-1).float()
        h_global = (context_feat * mask_float).sum(dim=1) / (mask_float.sum(dim=1) + 1e-6)
        
        # 3. Coarse Classification
        coarse_logits = self.coarse_classifier(h_global)
        
        # 4. Fine Classification (直接使用全局特征，不经过条件注意力)
        fine_logits = self.fine_classifier(h_global)
        
        return {
            "coarse_logits": coarse_logits,
            "fine_logits": fine_logits,
            "attn_weights": None,  # Baseline没有注意力权重
            "pred_coarse_id": torch.argmax(coarse_logits, dim=1)
        }

# ====================================================================
# 2. w/o Geometric Features 模型: 移除Meta Tensor
# ====================================================================
class HGARNet_NoGeo(nn.Module):
    """
    w/o Geometric Features消融实验：
    - 移除输入端的Meta Tensor
    - 仅使用归一化后的点序列坐标
    - 验证几何先验（如绝对长度L、包围盒W, H）的重要性
    """
    def __init__(self, 
                 num_coarse_classes, 
                 num_fine_classes,
                 base_dim=4, 
                 meta_dim=6, 
                 hidden_dim=512,
                 num_encoder_layers=4,
                 nhead=8,
                 dropout=0.1):
        super().__init__()
        
        # Backbone (移除 PositionFusion)
        self.stroke_encoder = StrokeEncoder(base_dim, hidden_dim, layers=[2, 2])
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=nhead, 
            dim_feedforward=hidden_dim*4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.symbol_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        # Heads
        self.coarse_classifier = nn.Linear(hidden_dim, num_coarse_classes)
        self.conditional_attention = ConditionalAttention(hidden_dim, num_coarse_classes)
        self.fine_classifier = nn.Linear(hidden_dim, num_fine_classes)

    def forward(self, base, meta, mask, gt_coarse_id=None):
        # 1. Feature Extraction (不使用meta，直接使用stroke_emb)
        stroke_emb = self.stroke_encoder(base) 
        # 跳过位置融合，直接使用stroke features
        token_emb = stroke_emb
        padding_mask = ~mask 
        
        context_feat = self.symbol_encoder(token_emb, src_key_padding_mask=padding_mask) 
        
        # 2. Coarse Classification
        mask_float = mask.unsqueeze(-1).float()
        h_global = (context_feat * mask_float).sum(dim=1) / (mask_float.sum(dim=1) + 1e-6)
        coarse_logits = self.coarse_classifier(h_global)
        
        # 3. Fine Classification
        if gt_coarse_id is not None:
            guide_id = gt_coarse_id
        else:
            guide_id = torch.argmax(coarse_logits, dim=1)
            
        h_focused, attn_weights = self.conditional_attention(
            context_feat, 
            guide_id, 
            key_padding_mask=padding_mask
        )
        
        h_final = h_focused + h_global 
        fine_logits = self.fine_classifier(h_final)
        
        return {
            "coarse_logits": coarse_logits,
            "fine_logits": fine_logits,
            "attn_weights": attn_weights,
            "pred_coarse_id": guide_id
        }

# ====================================================================
# 3. w/o Multi-Head 模型: 单头条件注意力
# ====================================================================
class HGARNet_SingleHead(nn.Module):
    """
    w/o Multi-Head消融实验：
    - 将Transformer编码器的头数从8降为1
    - 验证多头机制在捕捉多视点特征上的作用
    """
    def __init__(self, 
                 num_coarse_classes, 
                 num_fine_classes,
                 base_dim=4, 
                 meta_dim=6, 
                 hidden_dim=512,
                 num_encoder_layers=4,
                 nhead=1,  # 单头Transformer
                 dropout=0.1):
        super().__init__()
        
        # Backbone
        self.stroke_encoder = StrokeEncoder(base_dim, hidden_dim, layers=[2, 2])
        self.pos_fusion = PositionFusion(meta_dim, hidden_dim)
        
        # Transformer - 使用单头
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=nhead,  # 单头
            dim_feedforward=hidden_dim*4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.symbol_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        # Heads
        self.coarse_classifier = nn.Linear(hidden_dim, num_coarse_classes)
        self.conditional_attention = ConditionalAttention(hidden_dim, num_coarse_classes)
        self.fine_classifier = nn.Linear(hidden_dim, num_fine_classes)

    def forward(self, base, meta, mask, gt_coarse_id=None):
        # 1. Feature Extraction
        stroke_emb = self.stroke_encoder(base) 
        token_emb = self.pos_fusion(stroke_emb, meta)
        padding_mask = ~mask 
        
        context_feat = self.symbol_encoder(token_emb, src_key_padding_mask=padding_mask) 
        
        # 2. Coarse Classification
        mask_float = mask.unsqueeze(-1).float()
        h_global = (context_feat * mask_float).sum(dim=1) / (mask_float.sum(dim=1) + 1e-6)
        coarse_logits = self.coarse_classifier(h_global)
        
        # 3. Fine Classification (使用单头Transformer的特征)
        if gt_coarse_id is not None:
            guide_id = gt_coarse_id
        else:
            guide_id = torch.argmax(coarse_logits, dim=1)
            
        h_focused, attn_weights = self.conditional_attention(
            context_feat, 
            guide_id, 
            key_padding_mask=padding_mask
        )
        
        h_final = h_focused + h_global 
        fine_logits = self.fine_classifier(h_final)
        
        return {
            "coarse_logits": coarse_logits,
            "fine_logits": fine_logits,
            "attn_weights": attn_weights,
            "pred_coarse_id": guide_id
        }

# ====================================================================
# 4. 模型工厂函数
# ====================================================================
def create_ablation_model(model_type, num_coarse_classes, num_fine_classes, **kwargs):
    """
    创建消融实验模型的工厂函数
    
    Args:
        model_type: 模型类型
            - 'baseline': Baseline模型
            - 'no_geo': w/o Geometric Features模型
            - 'single_head': w/o Multi-Head模型
            - 'full': 完整模型（用于对比）
        num_coarse_classes: 粗分类类别数
        num_fine_classes: 细分类类别数
        **kwargs: 其他模型参数
        
    Returns:
        对应的模型实例
    """
    if model_type == 'baseline':
        return HGARNet_Baseline(num_coarse_classes, num_fine_classes, **kwargs)
    elif model_type == 'no_geo':
        return HGARNet_NoGeo(num_coarse_classes, num_fine_classes, **kwargs)
    elif model_type == 'single_head':
        return HGARNet_SingleHead(num_coarse_classes, num_fine_classes, **kwargs)
    elif model_type == 'full':
        # 导入完整模型
        from model import HGARNet
        return HGARNet(num_coarse_classes, num_fine_classes, **kwargs)
    else:
        raise ValueError(f"未知的模型类型: {model_type}")

# ====================================================================
# 5. 集成测试
# ====================================================================
if __name__ == "__main__":
    from pathlib import Path
    print("--- 消融实验模型集成测试 ---")
    
    DATA_DIR = Path("processed_data")
    LABEL_MAP_FILE = DATA_DIR / "label_map.pt"
    
    if LABEL_MAP_FILE.exists():
        label_map = torch.load(LABEL_MAP_FILE)
        
        max_c = -1
        for k, v in label_map.items():
            if isinstance(v, dict): max_c = max(max_c, v.get("coarse_id", -1))
        num_coarse = max_c + 1
        num_fine = label_map.get("N_GLOBAL_FINE_CLASSES", 100)
        
        print(f"类别数: 粗={num_coarse}, 细={num_fine}")
        
        # 测试所有消融模型
        model_types = ['baseline', 'no_geo', 'single_head', 'full']
        
        for model_type in model_types:
            print(f"\n测试模型: {model_type}")
            try:
                model = create_ablation_model(
                    model_type, num_coarse, num_fine,
                    hidden_dim=512, nhead=8
                )
                params = sum(p.numel() for p in model.parameters()) / 1e6
                print(f"  参数量: {params:.2f} M")
                print(f"  ✅ 模型创建成功")
            except Exception as e:
                print(f"  ❌ 错误: {e}")
    else:
        print("警告: 未找到 label_map.pt")
