"""SR-Frontend — 超分前置模块

功能：
  1. 接收 Lightweight Heatmap 的 ROI 列表
  2. 只对 ROI 区域执行 RRDB-tiny 超分增强
  3. 将超分后的 ROI 贴回原图
  4. 节省约 87%~97% 的 SR 计算量
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .rrdb import RRDBTiny


class SRFrontend(nn.Module):
    """超分前置模块 — 区域自适应超分

    与 Lightweight Heatmap 联动，只对预热出的 ROI 执行超分。

    Args:
        scale: 超分倍数（默认 2）
        feat_channels: 特征通道数（默认 48）
        num_blocks: RRDB 块数（默认 4）
        growth: DenseBlock 增长率（默认 32）
        interpolate_mode: 超分 ROI 贴回原图时的插值方式
    """
    def __init__(self, scale=2, feat_channels=48, num_blocks=4,
                 growth=32, interpolate_mode="bilinear"):
        super().__init__()
        self.scale = scale
        self.interpolate_mode = interpolate_mode

        # RRDB-tiny 超分网络
        self.sr_net = RRDBTiny(
            in_channels=3,
            feat_channels=feat_channels,
            num_blocks=num_blocks,
            growth=growth,
            scale=scale,
        )

    def forward(self, image, rois=None):
        """区域自适应超分

        Args:
            image: (B, 3, H, W) 输入图像
            rois: list of list of (x1, y1, x2, y2)
                  每个 batch 的 ROI 列表（原图坐标）
                  为 None 或空时跳过超分

        Returns:
            enhanced: (B, 3, H, W) 增强后的图像
            applied_rois: list of list of (x1, y1, x2, y2)
                          实际执行了超分的 ROI
        """
        B, C, H, W = image.shape
        enhanced = image.clone()

        if rois is None or all(len(r) == 0 for r in rois):
            return enhanced, [[] for _ in range(B)]

        applied_rois = [[] for _ in range(B)]

        for b in range(B):
            batch_rois = rois[b] if b < len(rois) else []
            for roi in batch_rois:
                if len(roi) != 4:
                    continue
                x1, y1, x2, y2 = self._clamp_roi(roi, H, W)
                if (y2 - y1) < 4 or (x2 - x1) < 4:
                    continue

                # 1. 裁剪 ROI
                roi_patch = image[b:b+1, :, y1:y2, x1:x2]

                # 2. 超分
                with torch.no_grad():
                    sr_patch = self.sr_net(roi_patch)

                # 3. 缩放回原图尺寸并贴回
                sr_resized = F.interpolate(
                    sr_patch, size=(y2 - y1, x2 - x1),
                    mode=self.interpolate_mode, align_corners=False
                )
                enhanced[b:b+1, :, y1:y2, x1:x2] = sr_resized
                applied_rois[b].append((x1, y1, x2, y2))

        return enhanced, applied_rois

    def _clamp_roi(self, roi, H, W):
        """将 ROI 坐标限制在图像范围内，并对齐到偶数"""
        x1, y1, x2, y2 = roi
        x1 = max(0, min(x1, W - 2))
        y1 = max(0, min(y1, H - 2))
        x2 = max(x1 + 2, min(x2, W))
        y2 = max(y1 + 2, min(y2, H))
        # 对齐到偶数（避免插值时尺寸不匹配）
        if (x2 - x1) % 2 != 0:
            x2 = min(x2 + 1, W)
        if (y2 - y1) % 2 != 0:
            y2 = min(y2 + 1, H)
        return int(x1), int(y1), int(x2), int(y2)

    def get_model_info(self):
        return self.sr_net.get_model_info()
