"""Mix Transformer Encoder (MiT-B2) — SegFormer 骨干网络

实现层级化 Transformer 编码器, 包含 4 个 stage:
  Stage 1:  stride 4,  embed_dim=64,  depth=3, heads=1
  Stage 2:  stride 2,  embed_dim=128, depth=4, heads=2
  Stage 3:  stride 2,  embed_dim=320, depth=6, heads=5
  Stage 4:  stride 2,  embed_dim=512, depth=3, heads=8

输出 4 个不同尺度的特征图 [F1, F2, F3, F4]。
"""

import math
import torch
from torch import nn
import torch.nn.functional as F


# ============================================================
#  MiT-B2 配置
# ============================================================
MIT_B2_CONFIG = {
    "embed_dims": [64, 128, 320, 512],
    "depths":     [3, 4, 6, 3],
    "num_heads":  [1, 2, 5, 8],
    "sr_ratios":  [8, 4, 2, 1],
    "mlp_ratios": [4, 4, 4, 4],
    "drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.1,
}


# ============================================================
#  重叠 Patch Embedding
# ============================================================
class OverlapPatchEmbed(nn.Module):
    """重叠补丁嵌入

    使用卷积 + LayerNorm 将输入映射为 patch 序列。
    stride < kernel_size 时相邻 patch 有重叠区域。

    Args:
        in_channels: 输入通道数
        embed_dim: 输出维度
        patch_size: 卷积核大小
        stride: 步长 (下采样倍数)
    """
    def __init__(self, in_channels, embed_dim, patch_size=7, stride=4):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, patch_size, stride,
                              padding=patch_size // 2)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)                       # (B, embed_dim, H_s, W_s)
        _, _, H_s, W_s = x.shape
        x = x.flatten(2).transpose(1, 2)       # (B, N, embed_dim)
        x = self.norm(x)
        return x, H_s, W_s                     # 返回 HW 用于 reshape


# ============================================================
#  空间缩减自注意力 (Spatial Reduction Attention)
# ============================================================
class SpatialReductionAttention(nn.Module):
    """高效自注意力层

    对 K 和 V 执行空间缩减 (通过卷积下采样) 以减少计算量。
    缩减比例由 sr_ratio 控制。

    Args:
        dim: 输入特征维度
        num_heads: 注意力头数
        sr_ratio: 空间缩减比例
        attn_drop_rate: 注意力 Dropout 比例
    """
    def __init__(self, dim, num_heads, sr_ratio=1, attn_drop_rate=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.sr_ratio = sr_ratio

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)

        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
        else:
            self.sr = nn.Identity()
            self.norm = nn.Identity()

        self.attn_drop = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_2d = x.transpose(1, 2).reshape(B, C, H, W)
            x_2d = self.sr(x_2d)
            _, _, Hs, Ws = x_2d.shape
            x_sr = x_2d.flatten(2).transpose(1, 2)
            x_sr = self.norm(x_sr)
        else:
            x_sr = x
            Hs, Ws = H, W

        kv = self.kv(x_sr).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x, H, W  # 返回原始分辨率, 非缩减后


# ============================================================
#  Mix FFN — 带 3×3 深度可分离卷积的前馈网络
# ============================================================
class MixFFN(nn.Module):
    """混合前馈网络

    相比标准 FFN, 中间层增加 3×3 深度可分离卷积以引入局部位置信息。

    Args:
        dim: 输入维度
        hidden_dim: 隐藏层维度 (通常 = dim * mlp_ratio)
        drop_rate: Dropout 比例
    """
    def __init__(self, dim, hidden_dim, drop_rate=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop_rate)
        self.act = nn.GELU()

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = self.fc1(x)
        x = x.transpose(1, 2).reshape(B, -1, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# ============================================================
#  Mix Transformer Block
# ============================================================
class MixTransformerBlock(nn.Module):
    """单个 Mix Transformer Block

    架构: LayerNorm → SRA → residual → LayerNorm → MixFFN → residual
    """
    def __init__(self, dim, num_heads, sr_ratio, mlp_ratio=4, drop_rate=0.0,
                 attn_drop_rate=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SpatialReductionAttention(
            dim, num_heads, sr_ratio, attn_drop_rate)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = MixFFN(dim, dim * mlp_ratio, drop_rate)
        self.drop_path = nn.Identity()  # 简化: 不使用随机深度 (Stochastic Depth)

    def forward(self, x, H, W):
        shortcut = x
        x = self.norm1(x)
        x, Hs, Ws = self.attn(x, H, W)
        x = shortcut + self.drop_path(x)

        shortcut = x
        x = self.norm2(x)
        x = self.ffn(x, H, W)  # 使用原始分辨率恢复特征图
        x = shortcut + self.drop_path(x)
        return x, H, W  # 保持分辨率不变


# ============================================================
#  MiT Stage (单个编码阶段)
# ============================================================
class MiTStage(nn.Module):
    """单个编码阶段 = OverlapPatchEmbed + N × MixTransformerBlock"""
    def __init__(self, in_channels, embed_dim, depth, num_heads, sr_ratio,
                 mlp_ratio=4, patch_size=7, stride=4,
                 drop_rate=0.0, attn_drop_rate=0.0):
        super().__init__()
        self.patch_embed = OverlapPatchEmbed(in_channels, embed_dim, patch_size, stride)
        self.blocks = nn.ModuleList([
            MixTransformerBlock(embed_dim, num_heads, sr_ratio, mlp_ratio,
                                drop_rate, attn_drop_rate)
            for _ in range(depth)
        ])

    def forward(self, x):
        B, C, H, W = x.shape
        x, H_p, W_p = self.patch_embed(x)

        for block in self.blocks:
            x, H_p, W_p = block(x, H_p, W_p)

        # 恢复为 2D 特征图
        x = x.transpose(1, 2).reshape(B, -1, H_p, W_p)
        return x


# ============================================================
#  MiT Encoder (完整编码器)
# ============================================================
class MiTEncoder(nn.Module):
    """MiT-B2 编码器

    4 个 Stage, 输出 4 个尺度的特征图 [F1, F2, F3, F4]:
      F1:  stride 4,  dim=64
      F2:  stride 8,  dim=128
      F3:  stride 16, dim=320
      F4:  stride 32, dim=512

    Args:
        in_channels: 输入通道数 (默认 6: 前视 3 + BEV 3)
        config: 配置字典, 默认 MIT_B2_CONFIG
    """
    def __init__(self, in_channels=6, config=None):
        super().__init__()
        if config is None:
            config = MIT_B2_CONFIG

        dims = config["embed_dims"]      # [64, 128, 320, 512]
        depths = config["depths"]        # [3, 4, 6, 3]
        heads = config["num_heads"]      # [1, 2, 5, 8]
        ratios = config["sr_ratios"]     # [8, 4, 2, 1]
        mlp_ratios = config["mlp_ratios"]

        strides = [4, 2, 2, 2]           # Stage 1 下采样 4, 其余 2
        patch_sizes = [7, 3, 3, 3]       # Stage 1 大核, 其余小核

        self.stages = nn.ModuleList()
        for i in range(4):
            in_c = in_channels if i == 0 else dims[i - 1]
            stage = MiTStage(
                in_channels=in_c,
                embed_dim=dims[i],
                depth=depths[i],
                num_heads=heads[i],
                sr_ratio=ratios[i],
                mlp_ratio=mlp_ratios[i],
                patch_size=patch_sizes[i],
                stride=strides[i],
                drop_rate=config["drop_rate"],
                attn_drop_rate=config["attn_drop_rate"],
            )
            self.stages.append(stage)

    def forward(self, x):
        """前向推理

        Args:
            x: (B, C, H, W) 输入图像, 值域 [0, 1]
               C=6 时: 前 3 通道为前视 RGB, 后 3 通道为 BEV RGB
        Returns:
            features: list of 4 特征图
                F1: (B, 64,  H/4,  W/4)
                F2: (B, 128, H/8,  W/8)
                F3: (B, 320, H/16, W/16)
                F4: (B, 512, H/32, W/32)
        """
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features
