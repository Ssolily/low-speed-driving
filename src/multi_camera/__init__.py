"""Surround View — 环视多摄像头模块

相机布局 (5路):
  [FL]  [F]  [FR]
        [RL] [RR]

  编号:
    0: F  前视 (主摄像头, 640x640, 用于YOLOv12检测)
    1: FL 左前鱼眼 (用于BEV扩展)
    2: FR 右前鱼眼
    3: RL 左后鱼眼
    4: RR 右后鱼眼

当前版本:
  - 单目模式: 仅使用 F, 与之前行为完全一致 (pass-through)
  - 多目模式: 多路图像分别过 Backbone + BEVTransform → BEV特征融合

使用方式:
  # 单目 (默认)
  pipe = PerceptionPipeline()

  # 多目 (5路)
  pipe = PerceptionPipeline(multi_camera=True)
  pipe.run(front_img, multi_view={
      "FL": fl_img, "FR": fr_img,
      "RL": rl_img, "RR": rr_img,
  })
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# 相机布局配置
CAMERA_IDS = {"F": 0, "FL": 1, "FR": 2, "RL": 3, "RR": 4}
CAMERA_NAMES = ["F", "FL", "FR", "RL", "RR"]
NUM_CAMERAS = 5


class FishEyeCorrection(nn.Module):
    """鱼眼畸变校正 (轻量版)

    基于 OpenCV  fisheye 模型的预计算校正网格。
    当前为占位实现: 直接返回输入 (假设图像已校正或畸变对检测影响可忽略)。
    """

    def __init__(self, img_size=(640, 640), balance=0.0):
        super().__init__()
        self.img_size = img_size
        self.balance = balance
        self._map = None

    def forward(self, x):
        return x  # 占位: 实际部署时接入 OpenCV fisheye::undistortImage


class MultiViewBEVFusion(nn.Module):
    """多视角 BEV 特征融合

    对 5 路鱼眼图像分别做 BEV 变换后, 在 BEV 空间进行融合:
      简单融合: 取各视角 BEV 置信度的加权平均 (max-confidence)
      注意力融合: 可学习的通道注意力加权各视角贡献

    当前实现: max 融合 (每个 BEV 网格取置信度最高的视角特征)
    """

    def __init__(self, feat_channels=64, bev_h=100, bev_w=150, fusion_mode="max"):
        super().__init__()
        self.feat_channels = feat_channels
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.fusion_mode = fusion_mode

        if fusion_mode == "attn":
            self.conf_net = nn.Sequential(
                nn.Conv2d(feat_channels, 16, 1),
                nn.ReLU(True),
                nn.Conv2d(16, 1, 1),
                nn.Sigmoid(),
            )
        self._cached_conf = None

    def forward(self, bev_feats, confidences=None):
        """融合多视角 BEV 特征

        Args:
            bev_feats: list of (B, C, H, W) 各视角的 BEV 特征
            confidences: list of (B, 1, H, W) 各视角的 BEV 置信度 (None 时均匀权重)

        Returns:
            fused: (B, C, H, W) 融合后的 BEV 特征
        """
        if len(bev_feats) == 1:
            return bev_feats[0]

        stacked = torch.stack(bev_feats, dim=0)  # (V, B, C, H, W)

        if self.fusion_mode == "max":
            if confidences is not None:
                conf_stacked = torch.stack(confidences, dim=0)  # (V, B, 1, H, W)
                weights = conf_stacked / (conf_stacked.sum(dim=0, keepdim=True) + 1e-6)
                fused = (stacked * weights).sum(dim=0)
            else:
                fused = stacked.max(dim=0)[0]
        elif self.fusion_mode == "mean":
            fused = stacked.mean(dim=0)
        elif self.fusion_mode == "attn":
            # 每视角独立预测置信度
            weights = []
            for i, f in enumerate(bev_feats):
                w = self.conf_net(f)  # (B, 1, H, W)
                weights.append(w)
            weight_stack = torch.stack(weights, dim=0)  # (V, B, 1, H, W)
            weight_norm = F.softmax(weight_stack, dim=0)
            fused = (stacked * weight_norm).sum(dim=0)
        else:
            fused = stacked.mean(dim=0)

        self._cached_conf = confidences
        return fused

    def get_view_weights(self):
        return self._cached_conf


class SurroundViewPreprocessor(nn.Module):
    """环视预处理管线

    对 5 路输入图像执行:
      1. 鱼眼畸变校正 (FishEyeCorrection)
      2. 统一尺寸到 640x640
      3. 归一化到 [0, 1]

    输出:
      images: dict, camera_name -> (B, 3, H, W) 张量
      meta: dict, 各相机参数
    """

    def __init__(self, target_size=(640, 640), apply_correction=False):
        super().__init__()
        self.target_size = target_size
        self.correction = FishEyeCorrection(img_size=target_size) if apply_correction else nn.Identity()

    def forward(self, images):
        """预处理多摄像头输入

        Args:
            images: dict of {name: (B, 3, H, W) or (3, H, W)}

        Returns:
            out: dict {name: (B, 3, H_target, W_target)}
        """
        out = {}
        for name, img in images.items():
            if img.ndim == 3:
                img = img.unsqueeze(0)
            if img.shape[-2:] != self.target_size:
                img = F.interpolate(img, size=self.target_size, mode="bilinear", align_corners=False)
            img = self.correction(img)
            out[name] = img
        return out


def available_cameras(multi_camera):
    """返回当前可用的相机列表"""
    if not multi_camera:
        return ["F"]
    return CAMERA_NAMES
