"""PIDNet — 三分支并行架构 (细节/上下文/边界)

PIDNet (PID: Pixel Interactive Dual-branch) 是一种实时语义分割网络。
本实现包括:
  - Detail Branch: 高分辨率细节保留 (stride 1)
  - Context Branch: 深层上下文捕获 (stride 32)
  - Boundary Branch: 中等分辨率边界感知 (stride 8)
  - PAG / PAPPM / FFM: 特征融合模块

参考: PIDNet: A Real-time Semantic Segmentation Network Inspired from PID Controller
"""

import torch
from torch import nn
import torch.nn.functional as F


# ============================================================
#  基础卷积模块
# ============================================================
class ConvBNReLU(nn.Module):
    """Conv2d + BatchNorm + ReLU (in-place)"""
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class BasicBlock(nn.Module):
    """ResNet BasicBlock (3×3 → BNReLU → 3×3 → BN + residual + ReLU)"""
    expansion = 1

    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_c, out_c, 3, stride, 1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c * self.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(out_c * self.expansion),
            )

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = x + residual
        return self.relu(x)


class Bottleneck(nn.Module):
    """ResNet Bottleneck (1×1 → 3×3 → 1×1 + residual + ReLU)"""
    expansion = 4

    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_c, out_c, 1, 1, 0)
        self.conv2 = ConvBNReLU(out_c, out_c, 3, stride, 1)
        self.conv3 = nn.Sequential(
            nn.Conv2d(out_c, out_c * self.expansion, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_c * self.expansion),
        )
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c * self.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(out_c * self.expansion),
            )

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x + residual
        return self.relu(x)


# ============================================================
#  PagFM — Pixel Attention Guide Module
# ============================================================
class PagFM(nn.Module):
    """像素注意力引导模块

    从 context 分支学习注意力权重来引导 detail 分支。
    """
    def __init__(self, detail_c, context_c):
        super().__init__()
        # 将 context 投影到 detail 维度
        self.context_proj = nn.Conv2d(context_c, detail_c, kernel_size=1)
        self.fuse = nn.Sequential(
            nn.Conv2d(detail_c * 2, detail_c, kernel_size=1),
            nn.BatchNorm2d(detail_c),
            nn.ReLU(inplace=True),
        )
        self.attn = nn.Conv2d(detail_c, 1, kernel_size=1)

    def forward(self, detail_feat, context_feat):
        """融合 detail 和 context 特征

        Args:
            detail_feat: 细节分支特征 (高分辨率)
            context_feat: 上下文分支特征 (当前已上采样到相同尺寸)
        Returns:
            注意力加权的融合特征
        """
        # 将 context 投影到 detail 维度
        context_proj = self.context_proj(context_feat)
        fuse = self.fuse(torch.cat([detail_feat, context_proj], dim=1))
        attn = torch.sigmoid(self.attn(fuse))
        return detail_feat * attn + context_proj * (1 - attn)


# ============================================================
#  Bag (Fusion Module)
# ============================================================
class Bag(nn.Module):
    """特征融合模块 — 将 detail 和 context 融合后传递给 boundary"""
    def __init__(self, detail_c, context_c):
        super().__init__()
        self.context_proj = nn.Conv2d(context_c, detail_c, kernel_size=1)
        self.conv = ConvBNReLU(detail_c, detail_c, 3, 1, 1)

    def forward(self, detail_feat, context_feat):
        context_proj = self.context_proj(context_feat)
        return self.conv(detail_feat + context_proj)


# ============================================================
#  Lightweight ASPP (用于 Context Branch)
# ============================================================
class LightBag(nn.Module):
    """轻量级特征融合模块

    类似 Bag, 但使用深度可分离卷积减少计算量。
    """
    def __init__(self, in_c):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, 3, 1, 1, groups=in_c, bias=False)
        self.bn = nn.BatchNorm2d(in_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, detail_feat, context_feat):
        return self.relu(self.bn(self.dw(detail_feat + context_feat)))


# ============================================================
#  Detail Branch — 高分辨率细节保留
# ============================================================
class DetailBranch(nn.Module):
    """细节分支

    3 个 BasicBlock stage, 逐步下采样但保持较高分辨率。
    输出 stride = 8, 通道数 = 64。
    """
    def __init__(self, in_channels=6):
        super().__init__()
        # Stage 1: stride 2
        self.stage1 = nn.Sequential(
            ConvBNReLU(in_channels, 64, 3, 2, 1),
            BasicBlock(64, 64, 1),
        )
        # Stage 2: stride 2
        self.stage2 = nn.Sequential(
            ConvBNReLU(64, 128, 3, 2, 1),
            BasicBlock(128, 128, 1),
        )
        # Stage 3: stride 2
        self.stage3 = nn.Sequential(
            ConvBNReLU(128, 256, 3, 2, 1),
            BasicBlock(256, 256, 1),
            BasicBlock(256, 256, 1),
        )

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x  # (B, 256, H/8, W/8)


# ============================================================
#  Context Branch — 深层上下文捕获
# ============================================================
class ContextBranch(nn.Module):
    """上下文分支

    使用 Bottleneck 堆叠, 逐步下采样到 stride 32。
    输出通道数: 128。
    """
    def __init__(self, in_channels=6):
        super().__init__()
        # Stem: stride 4
        self.stem = nn.Sequential(
            ConvBNReLU(in_channels, 32, 3, 2, 1),
            ConvBNReLU(32, 64, 3, 2, 1),
            ConvBNReLU(64, 128, 3, 1, 1),
        )

        # 每个 Bottleneck 使用 expansion=4, 需要跟踪实际输出通道
        # Layer 1: stride 1 (stem 输出 128), expansion=4 → 实际输出 512
        self.layer1 = self._make_layer(128, 128, 3, stride=1)
        # Layer 2: 输入 512, stride 2, expansion=4 → 实际输出 1024
        self.layer2 = self._make_layer(512, 256, 4, stride=2)
        # Layer 3: 输入 1024, stride 2, expansion=4 → 实际输出 2048
        self.layer3 = self._make_layer(1024, 512, 6, stride=2)
        # Layer 4: 输入 2048, stride 2, expansion=4 → 实际输出 4096
        self.layer4 = self._make_layer(2048, 1024, 3, stride=2)

        # PAPPM 替代 ASPP (接收 layer4 输出 4096 通道)
        self.ppm = PAPPM(4096, 128)

    def _make_layer(self, in_c, out_c, blocks, stride=1):
        layers = []
        layers.append(Bottleneck(in_c, out_c, stride))
        for _ in range(1, blocks):
            layers.append(Bottleneck(out_c * Bottleneck.expansion, out_c, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)       # (B, 128, H/4, W/4)
        x = self.layer1(x)     # (B, 512, H/4, W/4)
        x = self.layer2(x)     # (B, 1024, H/8, W/8)
        x = self.layer3(x)     # (B, 2048, H/16, W/16)
        x = self.layer4(x)     # (B, 4096, H/32, W/32)
        x = self.ppm(x)        # (B, 128, H/32, W/32)
        return x


# ============================================================
#  PAPPM — Pyramid Aggregate Pyramid Pooling Module
# ============================================================
class PAPPM(nn.Module):
    """金字塔聚合池化模块

    多尺度池化 → 1×1 Conv 降维 → 拼接 → 融合

    Args:
        in_c: 输入通道数
        out_c: 输出通道数
        bin_sizes: 金字塔池化尺寸
    """
    def __init__(self, in_c, out_c, bin_sizes=None):
        super().__init__()
        if bin_sizes is None:
            bin_sizes = [1, 2, 3, 6]
        self.branches = nn.ModuleList()
        # 原始特征也降维到 out_c
        self.base_conv = ConvBNReLU(in_c, out_c, 1, 1, 0)
        for size in bin_sizes:
            self.branches.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(size),
                ConvBNReLU(in_c, out_c, 1, 1, 0),
            ))
        self.fuse = ConvBNReLU(out_c * (len(bin_sizes) + 1), out_c, 3, 1, 1)

    def forward(self, x):
        size = x.shape[2:]
        feats = [self.base_conv(x)]
        for branch in self.branches:
            feat = branch(x)
            feat = F.interpolate(feat, size=size, mode='bilinear', align_corners=False)
            feats.append(feat)
        return self.fuse(torch.cat(feats, dim=1))


# ============================================================
#  Boundary Branch — 中等分辨率边界感知
# ============================================================
class BoundaryBranch(nn.Module):
    """边界分支

    3 个 stage 输出 stride=8 的特征, 用于边界监督。
    参数量小, 计算开销低。
    """
    def __init__(self, in_channels=6):
        super().__init__()
        self.stage1 = nn.Sequential(
            ConvBNReLU(in_channels, 32, 3, 2, 1),
            BasicBlock(32, 32, 1),
        )
        self.stage2 = nn.Sequential(
            ConvBNReLU(32, 64, 3, 2, 1),
            BasicBlock(64, 64, 1),
        )
        self.stage3 = nn.Sequential(
            ConvBNReLU(64, 128, 3, 2, 1),
            BasicBlock(128, 128, 1),
        )

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x  # (B, 128, H/8, W/8)


# ============================================================
#  PIDNet Head — 分割头
# ============================================================
class PIDNetHead(nn.Module):
    """PIDNet 分割头

    整合三个分支:
      - Detail: 高分辨率细节
      - Context: 全局上下文
      - Boundary: 边界信息

    Args:
        detail_c: 细节分支输出通道 (256)
        context_c: 上下文分支输出通道 (128)
        boundary_c: 边界分支输出通道 (128)
        num_classes: 输出类别数 (3)
    """
    def __init__(self, detail_c=256, context_c=128, boundary_c=128, num_classes=3):
        super().__init__()

        # PAG: detail ← context (像素注意力引导)
        self.pag = PagFM(detail_c, context_c)

        # Bag: detail + context 融合
        self.bag = Bag(detail_c, context_c)

        # 分割输出头
        self.seg_conv = nn.Sequential(
            ConvBNReLU(detail_c, detail_c, 3, 1, 1),
            nn.Conv2d(detail_c, num_classes, kernel_size=1),
        )

        # 边界头 (可选, 辅助训练用)
        self.boundary_conv = nn.Sequential(
            nn.Conv2d(boundary_c, 1, kernel_size=1),
        )

    def forward(self, detail_feat, context_feat, boundary_feat):
        """三分支融合推理

        Args:
            detail_feat: 细节分支输出 (B, 256, H/8, W/8)
            context_feat: 上下文分支输出 (B, 128, H/32, W/32)
            boundary_feat: 边界分支输出 (B, 128, H/8, W/8)
        Returns:
            seg_logits: (B, num_classes, H/8, W/8)
            boundary_logits: (B, 1, H/8, W/8)
        """
        # Context 上采样到 detail 尺寸
        context_up = F.interpolate(
            context_feat, size=detail_feat.shape[2:], mode='bilinear', align_corners=False
        )

        # PAG: 像素注意力引导 detail ← context
        detail_attn = self.pag(detail_feat, context_up)

        # Bag: detail + context 融合
        fused = self.bag(detail_attn, context_up)

        # 分割输出
        seg_logits = self.seg_conv(fused)

        # 边界输出
        boundary_logits = self.boundary_conv(boundary_feat)

        return seg_logits, boundary_logits


# ============================================================
#  PIDNet 完整模型
# ============================================================
class PIDNet(nn.Module):
    """PIDNet — 三分支并行架构

    三个分支并行处理输入图像:
      1. Detail Branch:   高分辨率保留细节 (stride 8)
      2. Context Branch:  深层次捕获全局上下文 (stride 32)
      3. Boundary Branch: 中等分辨率感知边界 (stride 8)

    最终融合输出 3 类分割结果。

    Args:
        in_channels: 输入通道数 (默认 6: 前视 3 + BEV 3)
        num_classes: 分割类别数 (默认 3)
    """
    def __init__(self, in_channels=6, num_classes=3):
        super().__init__()
        self.detail_branch = DetailBranch(in_channels)
        self.context_branch = ContextBranch(in_channels)
        self.boundary_branch = BoundaryBranch(in_channels)
        self.head = PIDNetHead(
            detail_c=256,
            context_c=128,
            boundary_c=128,
            num_classes=num_classes,
        )

    def forward(self, x):
        """前向推理

        Args:
            x: (B, C, H, W) 输入图像
        Returns:
            seg_logits: (B, num_classes, H/8, W/8) 分割 logits
            boundary_logits: (B, 1, H/8, W/8) 边界图
        """
        detail = self.detail_branch(x)
        context = self.context_branch(x)
        boundary = self.boundary_branch(x)
        seg_logits, boundary_logits = self.head(detail, context, boundary)
        return seg_logits, boundary_logits
