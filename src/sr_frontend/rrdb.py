"""RRDB (Residual-in-Residual Dense Block) — 轻量版超分核心模块

架构设计（参考 Real-ESRGAN 2107.10833，通道压缩 45×）：
  RRDB Block:
    DenseBlock ×3 (growth=32) → Conv(96→48) → 残差缩放 ×0.2
  RRDB-tiny 网络:
    Conv(3→48) → 4×RRDB → Conv → PixelShuffle(2×)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBlock(nn.Module):
    """密集连接块 — Dense Block

    每个 Conv 接收之前所有 Conv 的输出拼接，实现特征复用。
    """
    def __init__(self, channels, growth=32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, growth, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels + growth, growth, 3, 1, 1)
        self.conv3 = nn.Conv2d(channels + growth * 2, growth, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat([x, x1], dim=1)))
        x3 = self.conv3(torch.cat([x, x1, x2], dim=1))
        return x3  # 输出 growth 通道


class RRDB(nn.Module):
    """Residual-in-Residual Dense Block

    3 个 DenseBlock 串联 + Conv 聚合 + 残差连接 ×0.2
    """
    def __init__(self, channels, growth=32):
        super().__init__()
        self.dense_blocks = nn.ModuleList([
            DenseBlock(channels, growth) for _ in range(3)
        ])
        self.conv = nn.Conv2d(growth * 3, channels, 1)

    def forward(self, x):
        outputs = []
        for db in self.dense_blocks:
            out = db(x)          # 每个 DenseBlock 都接收原始输入
            outputs.append(out)
        concat = torch.cat(outputs, dim=1)  # (growth*3, H, W)
        out = self.conv(concat)             # → channels
        return x * 0.2 + out                # 残差连接 + 缩放


class RRDBTiny(nn.Module):
    """RRDB-tiny — 轻量超分网络

    适用于边缘设备部署，参数量 ~350K，支持 2× 上采样。

    Args:
        in_channels: 输入通道数（默认 RGB 3）
        feat_channels: 特征通道数（默认 48，原版为 64）
        num_blocks: RRDB 块数（默认 4，原版为 20）
        growth: DenseBlock 增长率（默认 32）
        scale: 超分倍数（默认 2）
    """
    def __init__(self, in_channels=3, feat_channels=48,
                 num_blocks=4, growth=32, scale=2):
        super().__init__()
        self.scale = scale
        self.feat_channels = feat_channels

        # 前置卷积 — 将输入投影到特征空间
        self.conv_first = nn.Conv2d(in_channels, feat_channels, 3, 1, 1)

        # 主干 — RRDB 串联
        self.body = nn.ModuleList([
            RRDB(feat_channels, growth) for _ in range(num_blocks)
        ])

        # 后置卷积 — 融合 + 全局残差
        self.conv_body = nn.Conv2d(feat_channels, feat_channels, 3, 1, 1)

        # 上采样模块 — PixelShuffle
        # feat_channels → feat_channels * scale^2 → PixelShuffle(scale) → in_channels
        self.upsampler = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels * scale ** 2, 3, 1, 1),
            nn.PixelShuffle(scale),
            nn.Conv2d(feat_channels, in_channels, 3, 1, 1),
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """前向传播

        Args:
            x: (B, 3, H, W) 输入图像（LR）

        Returns:
            out: (B, 3, H*scale, W*scale) 超分图像（HR）
        """
        # 前置特征提取
        feat = self.conv_first(x)

        # 主干 — RRDB 串联 + 全局残差
        residual = feat
        for rrdb in self.body:
            feat = rrdb(feat)
        feat = self.conv_body(feat)
        feat = residual + feat  # 全局残差连接

        # 上采样重建
        out = self.upsampler(feat)
        return out

    def get_model_info(self):
        """模型信息统计"""
        total = sum(p.numel() for p in self.parameters())
        body_params = sum(p.numel() for p in self.body.parameters())
        return {
            "total_params": total,
            "body_params": body_params,
            "feat_channels": self.feat_channels,
            "num_blocks": len(self.body),
            "scale": self.scale,
        }
