
##升级多头注意力
##可进一步优化成多层多头注意力，目前只有1层

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys

# 尝试导入 dataset (用于集成测试)
try:
    from dataset import MilitarySketchDataset
    from torch.utils.data import DataLoader
except ImportError:
    print("提示: 找不到 dataset.py，将只运行架构测试。")

# ====================================================================
# 1. 残差块 (Residual Block 1D)
# ====================================================================
class ResidualBlock1D(nn.Module):
    """
    标准的 ResNet 1D 残差块。
    结构: [Conv -> BN -> ReLU -> Conv -> BN] + Residual
    """
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.downsample = downsample

    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity
        out = self.relu(out)
        
        return out

# ====================================================================
# 2. ResNet 风格笔画编码器 (Stroke Encoder)
# ====================================================================
class StrokeEncoder(nn.Module):
    """
    使用堆叠的残差块提取笔画特征。
    输入: [B, S, P, 4] -> [B, S, 512]
    """
    def __init__(self, input_dim=4, hidden_dim=512, layers=[2, 2]):
        super().__init__()
        self.in_channels = 64
        
        # Stem (初始卷积)
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # ResNet Layers (逐步增加通道数)
        # Stage 1: 64 -> 128
        self.layer1 = self._make_layer(128, layers[0], stride=2)
        # Stage 2: 128 -> hidden_dim (512)
        # 这里步子迈得比较大，但对于 5070Ti 没问题
        self.layer2 = self._make_layer(hidden_dim, layers[1], stride=2)
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def _make_layer(self, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

        layers = []
        layers.append(ResidualBlock1D(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels
        
        for _ in range(1, blocks):
            layers.append(ResidualBlock1D(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        # x: [Batch, Strokes, Points, Feats]
        b, s, p, d = x.size()
        
        # Flatten for CNN: [B*S, D, P]
        x = x.view(b * s, p, d).permute(0, 2, 1)
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x) # -> [B*S, 512, P_small]
        
        x = self.global_pool(x)       # [B*S, 512, 1]
        x = x.view(b, s, -1)          # [B, S, 512]
        
        return x

# ====================================================================
# 3. 位置融合模块 (Position Fusion)
# ====================================================================
class PositionFusion(nn.Module):
    def __init__(self, meta_dim=6, hidden_dim=512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(meta_dim, 128), # 先升维
            nn.ReLU(),
            nn.Linear(128, hidden_dim) # 映射到 512
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, stroke_feat, meta_feat):
        pos_emb = self.mlp(meta_feat) 
        fused_feat = stroke_feat + pos_emb
        fused_feat = self.norm(fused_feat)
        return fused_feat

# ====================================================================
# 4. 条件注意力模块 (Conditional Attention)
# ====================================================================
class ConditionalAttention(nn.Module):
    """
    升级版：多头条件注意力 (Multi-Head Conditional Attention)
    允许模型同时关注多个不同的笔画区域。
    """
    def __init__(self, hidden_dim, num_coarse_classes, num_heads=8): # 推荐 4 或 8 头
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert self.head_dim * num_heads == hidden_dim, "Hidden dim must be divisible by num_heads"

        self.coarse_embedding = nn.Embedding(num_coarse_classes, hidden_dim)
        
        # 定义 Q, K, V 投影 (一次性生成所有头)
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim) # 现在我们需要独立的 V 投影来保持多头维度一致
        
        self.scale = math.sqrt(self.head_dim)
        
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, sequence_feat, coarse_indices, key_padding_mask=None):
        """
        sequence_feat: [B, S, H]
        coarse_indices: [B]
        """
        B, S, H = sequence_feat.size()
        
        # 1. Prepare Query, Key, Value
        # Query 来自粗分类 ID
        e_coarse = self.coarse_embedding(coarse_indices).unsqueeze(1) # [B, 1, H]
        
        # 投影并拆分为多头: [B, Len, H] -> [B, Len, Num_Heads, Head_Dim] -> [B, Num_Heads, Len, Head_Dim]
        q = self.W_q(e_coarse).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(sequence_feat).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(sequence_feat).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 2. Scaled Dot-Product Attention
        # [B, N_H, 1, H_D] @ [B, N_H, H_D, S] -> [B, N_H, 1, S]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        
        # 3. Masking
        if key_padding_mask is not None:
            # mask: [B, S] -> [B, 1, 1, S]
            mask_expanded = key_padding_mask.unsqueeze(1).unsqueeze(1)
            attn_scores = attn_scores.masked_fill(mask_expanded, float('-inf'))
        
        # 4. Softmax -> Weights
        attn_weights = F.softmax(attn_scores, dim=-1) # [B, N_H, 1, S]
        
        # 5. Weighted Sum
        # [B, N_H, 1, S] @ [B, N_H, S, H_D] -> [B, N_H, 1, H_D]
        h_focused = torch.matmul(attn_weights, v)
        
        # 6. Concat Heads & Project
        # [B, N_H, 1, H_D] -> [B, 1, N_H * H_D] -> [B, H]
        h_focused = h_focused.transpose(1, 2).contiguous().view(B, -1) # Flatten heads
        h_focused = self.out_proj(h_focused)
        
        # 7. Residual & Norm
        h_focused = self.norm(h_focused + h_focused) # 注意：这里通常是残差连接，但Q和V来源不同，直接加可能不合适，或者加回 embedding 后的 e_coarse。这里简化为直接输出 norm。
        # 更标准的做法是加回 Query 的原始 embedding，但这在这个特定架构中可能导致形状信息丢失。
        # 我们保留 LayerNorm 即可，或者尝试 h_focused + e_coarse.squeeze(1)
        
        # 平均注意力权重用于可视化 (将多头权重平均)
        # [B, N_H, 1, S] -> [B, 1, S]
        avg_attn_weights = attn_weights.mean(dim=1)
        
        return h_focused, avg_attn_weights

# ====================================================================
# 5. HGAR-Net 主架构 (高性能版)
# ====================================================================
class HGARNet(nn.Module):
    def __init__(self, 
                 num_coarse_classes, 
                 num_fine_classes,
                 base_dim=4, 
                 meta_dim=6, 
                 hidden_dim=512,       # <<< 核心升级: 512
                 num_encoder_layers=4, # 4层足以处理复杂的组合逻辑
                 nhead=8,              # 512 / 8 = 64 (标准 Head Dim)
                 dropout=0.1):
        super().__init__()
        
        # Backbone
        self.stroke_encoder = StrokeEncoder(base_dim, hidden_dim, layers=[2, 2])
        self.pos_fusion = PositionFusion(meta_dim, hidden_dim)
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=nhead, 
            dim_feedforward=hidden_dim*4, # 512 * 4 = 2048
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
        
        # 2. Coarse Classification (Global Mean Pooling)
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
# 6. 集成测试 (Main Block)
# ====================================================================
if __name__ == "__main__":
    from pathlib import Path
    print("--- 启动 HGAR-Net (High-Performance 512-Dim) 集成测试 ---")
    
    DATA_DIR = Path("processed_data")
    LABEL_MAP_FILE = DATA_DIR / "label_map.pt"
    TRAIN_FILE = DATA_DIR / "train.pt"
    
    # 自动检测数据
    if LABEL_MAP_FILE.exists() and TRAIN_FILE.exists():
        # Real Data Test
        label_map = torch.load(LABEL_MAP_FILE)
        
        # 计算粗分类数量
        max_c = -1
        for k, v in label_map.items():
            if isinstance(v, dict): max_c = max(max_c, v.get("coarse_id", -1))
        num_coarse = max_c + 1
        num_fine = label_map.get("N_GLOBAL_FINE_CLASSES", 100) # Fallback if missing
        
        print(f"检测到类别: 粗={num_coarse}, 细={num_fine}")
        
        # 实例化模型 (512 Dim)
        model = HGARNet(num_coarse, num_fine, hidden_dim=512, nhead=8)
        print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
        
        # 加载数据
        train_ds = MilitarySketchDataset(TRAIN_FILE)
        loader = DataLoader(train_ds, batch_size=4, shuffle=True)
        
        try:
            batch = next(iter(loader))
            output = model(batch['base'], batch['meta'], batch['mask'], batch['coarse_id'])
            print(f"前向传播成功。Fine Logits: {output['fine_logits'].shape}")
            print("✅ 集成测试通过 (Real Data Mode)")
        except Exception as e:
            print(f"❌ 测试失败: {e}")
            import traceback
            traceback.print_exc()
            
    else:
        print("警告: 未找到真实数据。")