"""深度分布编码模块 — LSS 风格 BEV 映射用

将逐像素深度估计转换为软深度分类分布 (D=64 bins):
  1. 对数均匀深度 bins: [0.5m, 40m] -> 64 bins
  2. Softmax 归一化的深度概率分布
  3. 输出: (B, 64, H/4, W/4)
  4. 可选: Gaussian soft assignment (通过温度控制锐度)

用法:
  encoder = DepthDistributionEncoder()
  dist, bins, expected_depth = encoder(depth_feat, depth)
  # dist: (B, 64, H, W) 深度分布
  # bins: (64,) bin 中心值
  # expected_depth: (B, 1, H, W) 期望深度 (验证用)
"""

import torch
from torch import nn
import torch.nn.functional as F
import math


# ============================================================
#  深度 Bin 生成器
# ============================================================
class DepthBins(nn.Module):
    """深度离散化 bins 生成

    对数均匀分布在 [depth_min, depth_max] 区间上生成 D 个 bins。

    对数空间均匀采样使得近距离 bins 更密集 (高精度),
    远距离 bins 更稀疏 (与深度估计的精度分布一致)。

    Args:
        num_bins: 深度区间数量 (默认 64)
        depth_min: 最小深度 (默认 0.5m)
        depth_max: 最大深度 (默认 40m)
    """
    def __init__(self, num_bins=64, depth_min=0.5, depth_max=40.0):
        super().__init__()
        self.num_bins = num_bins
        self.depth_min = depth_min
        self.depth_max = depth_max

        # 对数均匀分布的 bin 边界和中心
        log_min = math.log(depth_min)
        log_max = math.log(depth_max)
        edges = torch.linspace(log_min, log_max, num_bins + 1)

        self.register_buffer("bin_edges", edges.exp())        # (D+1,)
        self.register_buffer("bin_centers", (edges[:-1].exp() + edges[1:].exp()) * 0.5)  # (D,)
        self.register_buffer("bin_widths", self.bin_edges[1:] - self.bin_edges[:-1])     # (D,)

    def forward(self):
        """返回注册的 bins"""
        return self.bin_centers, self.bin_edges, self.bin_widths


# ============================================================
#  深度分布编码器
# ============================================================
class DepthDistributionEncoder(nn.Module):
    """深度分布编码器

    将逐像素深度 (scalar) 转换为 D 类深度概率分布。

    两种编码模式:
      1. 'learned': 从深度特征学习分布 (灵活性高, 需训练)
      2. 'gaussian': 围绕深度值做 Gaussian 软分配 (零参数, 即插即用)

    输出可用于:
      - LSS-style BEV 投影 (lift-splat-shoot)
      - 深度不确定性可视化
      - 期望深度计算

    Args:
        num_bins: 深度区间数量 (默认 64)
        depth_min: 最小深度 (默认 0.5m)
        depth_max: 最大深度 (默认 40m)
        feat_channels: 输入特征通道数 (默认 64)
        mode: 编码模式 ('learned' 或 'gaussian', 默认 'learned')
        tau_init: 初始温度参数 (默认 1.0, 越小分布越锐利)
    """
    def __init__(self, num_bins=64, depth_min=0.5, depth_max=40.0,
                 feat_channels=64, mode='learned', tau_init=1.0):
        super().__init__()
        self.num_bins = num_bins
        self.mode = mode

        # Bins
        self.bins = DepthBins(num_bins, depth_min, depth_max)

        # 温度参数 (可学习)
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))

        if mode == 'learned':
            # 从深度特征学习分布
            self.dist_head = nn.Sequential(
                nn.Conv2d(feat_channels + 1, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, num_bins, 1),
            )

            # 不确定性感知调制
            self.uncert_gate = nn.Sequential(
                nn.Conv2d(feat_channels + 1, 16, 3, padding=1),
                nn.Sigmoid(),
            )

    def forward(self, depth_feat, depth=None):
        """前向推理

        Args:
            depth_feat: (B, C, H, W) 深度特征
            depth: (B, 1, H, W) 预测深度图, 或 None (仅 Gaussian 模式)
        Returns:
            depth_dist: (B, D, H, W) 深度分布, D=num_bins
            bin_centers: (D,) bin 中心值
            expected_depth: (B, 1, H, W) 期望深度, 用于验证
        """
        bin_centers, _, bin_widths = self.bins()
        B, _, H, W = depth_feat.shape
        tau = self.log_tau.exp().clamp(min=0.1, max=10.0)

        if self.mode == 'gaussian' and depth is not None:
            # === Gaussian 软分配 ===
            # 将深度值扩展为 (B, 1, 1, 1, D) 形状
            depth_exp = depth.unsqueeze(-1)                           # (B, 1, H, W, 1)
            centers = bin_centers.view(1, 1, 1, 1, -1)                # (1, 1, 1, 1, D)

            # 计算每个像素到每个 bin 中心的高斯距离
            diff = (depth_exp - centers).abs()                        # (B, 1, H, W, D)
            logits = -diff / (bin_widths.view(1, 1, 1, 1, -1) / tau + 1e-6)

            # 重新排列为 (B, D, H, W)
            logits = logits.squeeze(1).permute(0, 3, 1, 2)            # (B, D, H, W)
            depth_dist = F.softmax(logits, dim=1)

        elif self.mode == 'learned':
            # === 学习分布 ===
            if depth is None:
                depth = torch.zeros(B, 1, H, W, device=depth_feat.device)

            # 不确定性门控: 在不确定区域让分布更平滑
            gate = self.uncert_gate(torch.cat([depth_feat, depth], dim=1))  # (B, 1, H, W)

            # 特征 -> logits
            x = torch.cat([depth_feat, depth], dim=1)
            logits = self.dist_head(x)  # (B, D, H, W)

            # 温度缩放
            logits = logits / tau

            # 门控: 平滑不确定区域的分布
            depth_dist = F.softmax(logits, dim=1)
            if gate.shape[1] == 1:
                # 在不确定区域 mix 均匀分布
                uniform_dist = torch.ones_like(depth_dist) / self.num_bins
                depth_dist = (1 - gate) * depth_dist + gate * uniform_dist

        else:
            # 均匀分布 (fallback)
            depth_dist = torch.ones(B, self.num_bins, H, W, device=depth_feat.device) / self.num_bins

        # 计算期望深度: E[d] = sum(p_i * d_i)
        centers_4d = bin_centers.view(1, -1, 1, 1).expand_as(depth_dist)  # (B, D, H, W)
        expected_depth = (depth_dist * centers_4d).sum(dim=1, keepdim=True)  # (B, 1, H, W)

        return depth_dist, bin_centers, expected_depth

    def compute_entropy(self, depth_dist):
        """计算深度分布的熵 (不确定性指标)

        Args:
            depth_dist: (B, D, H, W) 深度分布
        Returns:
            entropy: (B, 1, H, W) 逐像素熵
        """
        eps = 1e-10
        entropy = -(depth_dist * torch.log(depth_dist + eps)).sum(dim=1, keepdim=True)
        max_entropy = math.log(self.num_bins)
        return entropy / max_entropy  # 归一化到 [0, 1]

    def get_bins(self):
        """获取深度 bins 信息"""
        return self.bins()
