"""EMA注意力机制 — Efficient Multi-scale Attention (CVPR 2023)

简化实现: 分组卷积 + 跨尺度融合 + 门控
"""

import torch
import torch.nn as nn


class EMAAttention(nn.Module):
    """Efficient Multi-Scale Attention (EMA)

    Args:
        channels: 输入通道数
        groups: 分组数
    """

    def __init__(self, channels, groups=4):
        super().__init__()
        assert channels % groups == 0
        self.groups = groups
        self.group_channels = channels // groups

        # 各组处理: 1x1 跨通道 + 3x3 空间
        self.conv1x1 = nn.ModuleList([
            nn.Conv2d(self.group_channels, self.group_channels, 1, bias=False)
            for _ in range(groups)
        ])
        self.conv3x3 = nn.ModuleList([
            nn.Conv2d(self.group_channels, self.group_channels, 3, 1, 1, bias=False)
            for _ in range(groups)
        ])

        # 跨组融合
        self.fusion = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)

        # 门控
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(channels // 16, 4), 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(channels // 16, 4), channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        gc = self.group_channels

        # 分组处理
        groups = x.view(B, self.groups, gc, H, W)
        outs = []
        for i in range(self.groups):
            g = groups[:, i]
            out = self.conv1x1[i](g) + self.conv3x3[i](g)
            outs.append(out)

        out = torch.cat(outs, dim=1)  # (B, C, H, W)
        out = self.bn(self.fusion(out))
        gate = self.gate(out)
        return out * gate + x * (1 - gate)
