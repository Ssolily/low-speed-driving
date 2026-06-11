"""Lightweight Heatmap — 小目标区域检测预热模块

架构:
  Conv2d(128→64, 3×3) + BN + SiLU
  Conv2d(64→32, 3×3) + BN + SiLU
  Conv2d(32→1, 1×1) + Sigmoid

参考:
  - CenterNet (1904.07850): Objects as Points
  - OCDet (2411.15653): Object Center Detection on Edge
  - GGHL (2109.12848): General Gaussian Heatmap Label
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .label import HeatmapLabelEncoder
from .roi_extractor import extract_rois_from_heatmap, extract_rois_grid


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积 — 用于压缩参数量"""
    def __init__(self, in_c, out_c, k=3):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, k, 1, k // 2, groups=in_c, bias=False)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class LightweightHeatmap(nn.Module):
    """Lightweight Heatmap — 小目标区域检测预热

    输入: 浅层特征 (B, C, H, W)  通常 C=128
    输出: 热力图 (B, 1, H, W)    值域 [0, 1]
    """

    def __init__(self, in_channels=128, use_dw=True):
        super().__init__()
        if use_dw:
            # 深度可分离版 — 2.6K 参数
            self.head = nn.Sequential(
                DepthwiseSeparableConv(in_channels, 64, 3),
                DepthwiseSeparableConv(64, 32, 3),
                nn.Conv2d(32, 1, 1),
                nn.Sigmoid(),
            )
        else:
            # 标准卷积版 — 92.2K 参数
            self.head = nn.Sequential(
                nn.Conv2d(in_channels, 64, 3, 1, 1),
                nn.BatchNorm2d(64),
                nn.SiLU(inplace=True),
                nn.Conv2d(64, 32, 3, 1, 1),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                nn.Conv2d(32, 1, 1),
                nn.Sigmoid(),
            )

        self.label_encoder = HeatmapLabelEncoder()
        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, features):
        """生成热力图

        Args:
            features: (B, C, H, W) 浅层特征

        Returns:
            heatmap: (B, 1, H, W) 热力图，值域 [0, 1]
        """
        return self.head(features)

    @torch.no_grad()
    def extract_rois(self, heatmap, threshold=0.3, max_rois=5,
                     padding=16, stride=16):
        """从热力图提取 ROI（支持 batch）

        Args:
            heatmap: (B, 1, H', W') 或 (1, H', W') 热力图
            threshold: 热力图阈值
            max_rois: 最多 ROI 数量
            padding: ROI 扩展像素
            stride: 热力图到原图步长

        Returns:
            batch_rois: list of list of (x1, y1, x2, y2)
        """
        if heatmap.ndim == 3:
            heatmap = heatmap.unsqueeze(0)

        batch_rois = []
        for b in range(heatmap.shape[0]):
            hm = heatmap[b]
            rois = extract_rois_from_heatmap(
                hm, threshold, max_rois, padding, stride
            )
            batch_rois.append(rois)
        return batch_rois

    def generate_label(self, boxes, image_size):
        """生成训练标签

        Args:
            boxes: (N, 4) GT 边界框
            image_size: (H, W) 原图尺寸

        Returns:
            label: (1, H', W') 热力图标签
        """
        return self.label_encoder.encode(boxes, image_size)

    def get_model_info(self):
        """模型信息"""
        total = sum(p.numel() for p in self.parameters())
        return {
            "total_params": total,
            "architecture": "depthwise_sep" if isinstance(self.head[0], DepthwiseSeparableConv) else "standard",
        }


# ========== 损失函数 ==========

class BalancedFocalLoss(nn.Module):
    """Balanced Continuous Focal Loss — 参考 OCDet (2411.15653)

    缓解正负样本不平衡，关注难样本
    """
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        """计算损失

        Args:
            pred: (B, 1, H, W) 预测热力图 [0,1]
            target: (B, 1, H, W) 标签热力图 [0,1]

        Returns:
            loss: scalar
        """
        pos_mask = target > 0
        neg_mask = target == 0

        # 正样本损失
        pos_loss = -torch.pow(1 - pred[pos_mask], self.gamma) * \
                   torch.log(pred[pos_mask] + 1e-7)
        pos_loss = pos_loss.mean() if pos_loss.numel() > 0 else 0

        # 负样本损失（只取 top-K 硬负样本）
        neg_weight = torch.pow(1 - target[neg_mask], self.gamma)
        neg_loss = -neg_weight * torch.log(1 - pred[neg_mask] + 1e-7)

        # 硬负样本挖掘：只取 topK 的负样本
        k = min(neg_loss.numel(), pos_mask.sum().item() * 10)
        k = max(int(k), 1)
        neg_loss_topk, _ = torch.topk(neg_loss, k)
        neg_loss = neg_loss_topk.mean() if neg_loss_topk.numel() > 0 else 0

        # 加权组合
        loss = self.alpha * pos_loss + (1 - self.alpha) * neg_loss
        return loss
