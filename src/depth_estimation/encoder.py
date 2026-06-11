"""多尺度深度特征编码器 — Metric3D v2 风格 ResNet-101 + FPN

输出 stride 4/8/16/32 的多尺度特征图，并通过 1x1 Conv 投影到64通道。
"""

import torch
from torch import nn
import torch.nn.functional as F


# ============================================================
#  基础卷积模块
# ============================================================
class ConvNormReLU(nn.Module):
    """Conv2d + BatchNorm + ReLU"""
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


# ============================================================
#  Bottleneck (ResNet)
# ============================================================
class Bottleneck(nn.Module):
    """ResNet Bottleneck: 1x1 -> 3x3 -> 1x1 + shortcut"""
    expansion = 4

    def __init__(self, in_c, out_c, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.conv3 = nn.Conv2d(out_c, out_c * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_c * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


# ============================================================
#  ResNet-101 Backbone
# ============================================================
class ResNet101Backbone(nn.Module):
    """ResNet-101 多尺度特征提取器

    输出 stride 4/8/16/32 的特征图:
        C1: (B, 256, H/4,  W/4)   — stride 4
        C2: (B, 512, H/8,  W/8)   — stride 8
        C3: (B, 1024, H/16, W/16) — stride 16
        C4: (B, 2048, H/32, W/32) — stride 32

    Args:
        in_channels: 输入图像通道数 (默认 3)
    """
    def __init__(self, in_channels=3):
        super().__init__()

        # Stem: stride 4
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        # Layer 1: stride 4 -> 4, 3 blocks, out=256
        self.layer1 = self._make_layer(64, 64, 3, stride=1)

        # Layer 2: stride 4 -> 8, 4 blocks, out=512
        self.layer2 = self._make_layer(256, 128, 4, stride=2)

        # Layer 3: stride 8 -> 16, 23 blocks, out=1024
        self.layer3 = self._make_layer(512, 256, 23, stride=2)

        # Layer 4: stride 16 -> 32, 3 blocks, out=2048
        self.layer4 = self._make_layer(1024, 512, 3, stride=2)

        self._init_weights()

    def _make_layer(self, in_c, out_c, blocks, stride=1):
        downsample = None
        if stride != 1 or in_c != out_c * Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(in_c, out_c * Bottleneck.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(out_c * Bottleneck.expansion),
            )
        layers = [Bottleneck(in_c, out_c, stride, downsample)]
        for _ in range(1, blocks):
            layers.append(Bottleneck(out_c * Bottleneck.expansion, out_c))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """前向推理

        Args:
            x: (B, 3, H, W) 输入 RGB 图像
        Returns:
            features: list of 4 特征图 [C1, C2, C3, C4]
        """
        # Stem
        x = self.stem(x)                           # (B, 64, H/4, W/4)

        # Layer 1
        c1 = self.layer1(x)                        # (B, 256, H/4, W/4)

        # Layer 2
        c2 = self.layer2(c1)                       # (B, 512, H/8, W/8)

        # Layer 3
        c3 = self.layer3(c2)                       # (B, 1024, H/16, W/16)

        # Layer 4
        c4 = self.layer4(c3)                       # (B, 2048, H/32, W/32)

        return [c1, c2, c3, c4]


# ============================================================
#  FPN (Feature Pyramid Network) — 多尺度特征融合
# ============================================================
class DepthFPN(nn.Module):
    """FPN 用于深度估计的多尺度特征融合

    对 ResNet-101 的 C1-C4 进行:
      1. 侧向连接: 1x1 Conv 降维到统一通道数 (256)
      2. 上采样相加: 从顶层到底层逐步融合
      3. 3x3 Conv 消除锯齿效应

    Args:
        in_channels_list: [256, 512, 1024, 2048] 对应 C1-C4
        out_channels: 统一输出通道数 (默认 256)
    """
    def __init__(self, in_channels_list=None, out_channels=256):
        super().__init__()
        if in_channels_list is None:
            in_channels_list = [256, 512, 1024, 2048]

        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1)
            for c in in_channels_list
        ])
        self.fpn_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
            for _ in range(len(in_channels_list))
        ])

    def forward(self, features):
        """前向推理

        Args:
            features: [C1, C2, C3, C4] 来自 ResNet-101
        Returns:
            pyramid: [P1, P2, P3, P4] 对应 stride 4/8/16/32
        """
        # 侧向连接: 1x1 Conv 降维
        laterals = [
            conv(feat) for conv, feat in zip(self.lateral_convs, features)
        ]

        # 自顶向下融合
        laterals = laterals[::-1]  # 从顶层开始 (C4 -> C1)
        pyramid = [laterals[0]]
        for i in range(1, len(laterals)):
            up = F.interpolate(
                pyramid[-1], size=laterals[i].shape[2:],
                mode="bilinear", align_corners=False
            )
            pyramid.append(laterals[i] + up)

        pyramid = pyramid[::-1]  # 恢复为 (P1, P2, P3, P4)

        # 3x3 Conv 消除锯齿
        pyramid = [
            conv(p) for conv, p in zip(self.fpn_convs, pyramid)
        ]

        return pyramid


# ============================================================
#  深度特定特征投影
# ============================================================
class DepthFeatureProjector(nn.Module):
    """深度特定特征投影

    将 FPN 的 256 通道特征映射到深度专用 64 通道。

    Args:
        in_channels: FPN 输出通道数 (默认 256)
        out_channels: 深度特征通道数 (默认 64)
    """
    def __init__(self, in_channels=256, out_channels=64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        """投影单个尺度的特征

        Args:
            x: (B, 256, H, W) FPN 层输出
        Returns:
            proj: (B, 64, H, W) 深度专用特征
        """
        return self.proj(x)


# ============================================================
#  多尺度深度特征编码器 (完整)
# ============================================================
class MultiScaleDepthEncoder(nn.Module):
    """多尺度深度特征编码器

    框架: ResNet-101 Backbone -> FPN -> 深度投影
    输出: stride 4/8/16/32 的 64 通道深度特征

    Args:
        in_channels: 输入图像通道数 (默认 3)
        backbone_out_channels: ResNet 输出通道列表 [256, 512, 1024, 2048]
        fpn_channels: FPN 统一通道数 (默认 256)
        depth_channels: 深度特征通道数 (默认 64)
    """
    def __init__(self, in_channels=3, backbone_out_channels=None,
                 fpn_channels=256, depth_channels=64):
        super().__init__()
        if backbone_out_channels is None:
            backbone_out_channels = [256, 512, 1024, 2048]

        self.backbone = ResNet101Backbone(in_channels=in_channels)
        self.fpn = DepthFPN(
            in_channels_list=backbone_out_channels,
            out_channels=fpn_channels,
        )
        self.projectors = nn.ModuleList([
            DepthFeatureProjector(fpn_channels, depth_channels)
            for _ in range(4)
        ])

    def forward(self, x):
        """前向推理

        Args:
            x: (B, 3, H, W) 输入 RGB 图像, 值域 [0, 1]
        Returns:
            depth_feats: list of 4 深度特征图
                F1: (B, 64, H/4,  W/4)   — stride 4
                F2: (B, 64, H/8,  W/8)   — stride 8
                F3: (B, 64, H/16, W/16)  — stride 16
                F4: (B, 64, H/32, W/32)  — stride 32
            pyramid: list of 4 FPN 特征图 (用于深度头解码)
                P1: (B, 256, H/4,  W/4)
                P2: (B, 256, H/8,  W/8)
                P3: (B, 256, H/16, W/16)
                P4: (B, 256, H/32, W/32)
        """
        # Backbone: 多尺度特征
        backbone_feats = self.backbone(x)  # [C1, C2, C3, C4]

        # FPN: 多尺度融合
        pyramid = self.fpn(backbone_feats)  # [P1, P2, P3, P4]

        # 深度投影: 256 -> 64 通道
        depth_feats = [
            proj(p) for proj, p in zip(self.projectors, pyramid)
        ]

        return depth_feats, pyramid
