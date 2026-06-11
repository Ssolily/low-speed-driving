"""SegFormer MLP Decoder — 可行驶区域分割解码器

接收 MiT 编码器的 4 个多尺度特征, 经过 MLP 投影和上采样后融合,
最终输出 3 通道分割图 (可行驶 / 不可行驶 / 不确定)。
"""

import torch
from torch import nn
import torch.nn.functional as F


class MLPDecoder(nn.Module):
    """MLP 解码器

    对 MiT 编码器 4 个尺度的特征进行:
      1. 每个尺度通过独立的 1×1 Conv 投影到统一维度 (hidden_dim)
      2. 除 F1 外, 上采样到 F1 的分辨率
      3. 通道拼接 → 1×1 Conv 融合
      4. Dropout → 1×1 Conv 预测 num_classes

    Args:
        encoder_dims: 编码器 4 个阶段的输出通道数 [64, 128, 320, 512]
        hidden_dim: MLP 隐藏层维度 (默认 256)
        num_classes: 分割类别数 (默认 3: 可行驶/不可行驶/不确定)
    """
    def __init__(self, encoder_dims=None, hidden_dim=256, num_classes=3):
        super().__init__()
        if encoder_dims is None:
            encoder_dims = [64, 128, 320, 512]

        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        # 每个尺度的独立 MLP 投影: 1x1 Conv + LayerNorm
        self.linear_c = nn.ModuleList()
        for d in encoder_dims:
            seq = nn.Sequential(
                nn.Conv2d(d, hidden_dim, kernel_size=1),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
            )
            self.linear_c.append(seq)

        # 融合层: 4 个 hidden_dim 拼接 → hidden_dim
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(hidden_dim * 4, hidden_dim, kernel_size=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.dropout = nn.Dropout2d(0.1)
        self.linear_pred = nn.Conv2d(hidden_dim, num_classes, kernel_size=1)

    def forward(self, feats):
        """前向推理

        Args:
            feats: list of 4 特征图
                [F1, F2, F3, F4] 对应 stride [4, 8, 16, 32]
                F1: (B, 64, H/4,  W/4)
                F2: (B, 128, H/8, W/8)
                F3: (B, 320, H/16, W/16)
                F4: (B, 512, H/32, W/32)

        Returns:
            logits: (B, num_classes, H/4, W/4) 分割 logits
        """
        # 投影到统一维度
        ys = []
        for i, feat in enumerate(feats):
            y = self.linear_c[i](feat)           # → (B, hidden_dim, H_i, W_i)
            # 上采样到 F1 的尺寸 (stride 4)
            if i > 0:
                y = F.interpolate(
                    y, size=feats[0].shape[2:], mode='bilinear', align_corners=False
                )
            ys.append(y)

        # 通道拼接 (4 × hidden_dim)
        y = torch.cat(ys, dim=1)                 # (B, hidden_dim*4, H/4, W/4)

        # 融合 + 预测
        y = self.linear_fuse(y)                  # (B, hidden_dim, H/4, W/4)
        y = self.dropout(y)
        logits = self.linear_pred(y)             # (B, num_classes, H/4, W/4)

        return logits
