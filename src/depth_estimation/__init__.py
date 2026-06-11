"""深度估计与3D感知模块

框架: Metric3D v2 风格
  ① 多尺度特征编码器 (ResNet-101 + FPN)
  ② 绝对尺度恢复 (Canonical Sphere Normalization)
  ③ 深度不确定性估计
  ④ 深度分布编码 (BEV映射用)

输入: RGB 图像 (B, 3, H, W)
输出: 深度图 + 不确定性 + 深度分布
"""

import torch
from torch import nn
import torch.nn.functional as F
import math

from .encoder import MultiScaleDepthEncoder
from .csn import CanonicalSphereNorm, CameraParamEncoder, FiLM
from .uncertainty import DepthUncertaintyEstimator
from .distribution import DepthDistributionEncoder, DepthBins
from .temporal import DepthTemporalFusion
from .temporal import DepthKalmanFilter, DepthWarp
from .postprocess import DepthPostProcessor



# ============================================================
#  深度不确定性估计
# ============================================================
class DepthUncertaintyHead(nn.Module):
    """深度不确定性估计

    双分支:
      - Aleatoric: 从特征直接预测 log(variance)
      - Epistemic: 通过 Dropout 模拟 (推理时 MC Dropout)

    Args:
        in_channels: 输入特征通道数 (默认 64)
    """
    def __init__(self, in_channels=64):
        super().__init__()
        self.aleatoric = nn.Sequential(
            nn.Conv2d(in_channels + 1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
        )

    def forward(self, feat, depth):
        """前向推理

        Args:
            feat: (B, C, H, W) 深度特征
            depth: (B, 1, H, W) 深度图
        Returns:
            log_var: (B, 1, H, W) log(方差)
            confidence: (B, 1, H, W) 置信度 [0, 1]
        """
        x = torch.cat([feat, depth], dim=1)
        log_var = self.aleatoric(x)
        # 限制方差范围, 避免数值不稳定
        log_var = torch.clamp(log_var, -5.0, 5.0)
        confidence = torch.sigmoid(-log_var)  # [0, 1], 越高越可靠
        return log_var, confidence





# ============================================================
#  Metric3D 深度估计器 (完整模型)
# ============================================================
class Metric3DDepth(nn.Module):
    """Metric3D v2 风格深度估计器

    完整流程:
      ① 多尺度特征编码 (ResNet-101 + FPN)
      ② CSN 尺度恢复
      ③ 深度不确定性估计
      ④ 深度分布编码 (BEV映射用)
      ⑤ 多尺度上采样融合

    Args:
        in_channels: 输入图像通道数 (默认 3)
        encoder_channels: 编码器基础通道数 (默认 64)
    """
    def __init__(self, in_channels=3, encoder_channels=64):
        super().__init__()

        # ① 多尺度特征编码器
        self.encoder = MultiScaleDepthEncoder(
            in_channels=in_channels,
            fpn_channels=256,
            depth_channels=encoder_channels,
        )

        # ② CSN 尺度恢复 (在 stride 4 特征图上)
        self.csn = CanonicalSphereNorm(in_channels=encoder_channels, feat_channels=32, embed_dim=128)

        # ③ 深度不确定性估计
        self.uncertainty = DepthUncertaintyEstimator(in_channels=encoder_channels, hidden_channels=32, mc_dropout_p=0.1, mc_samples=10)

        # ④ 深度分布编码
        self.depth_dist = DepthDistributionEncoder(
            num_bins=64,
            depth_min=0.5,
            depth_max=40.0,
            feat_channels=encoder_channels,
            mode='learned',
            tau_init=1.0,
        )

        # ⑤ 上采样: stride 4 -> 输入分辨率
        self.upsample = nn.Sequential(
            nn.Conv2d(encoder_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.PixelShuffle(2),  # stride 4 -> 2
            nn.Conv2d(8, 1, 3, padding=1),
        )

    def forward(self, x, K=None):
        """前向推理

        Args:
            x: (B, 3, H, W) 输入 RGB 图像, 值域 [0, 1]
            K: (B, 3, 3) 相机内参或 None
        Returns:
            output: dict
                depth: (B, 1, H, W) 绝对深度图
                confidence: (B, 1, H, W) 置信度
                depth_dist: (B, 64, H/4, W/4) 深度分布
                depth_bins: (64,) bin 中心值
                canonical_depth: (B, 1, H/4, W/4) 标准空间深度
                features: list of 4 多尺度特征
        """
        B, _, H, W = x.shape

        # ① 多尺度特征
        depth_feats, pyramid = self.encoder(x)
        feat_s4 = depth_feats[0]  # (B, 64, H/4, W/4)

        # ② CSN 尺度恢复
        depth_s4, canonical_depth, inv_depth = self.csn(feat_s4, K)

        # ③ 深度不确定性估计
        uncert_out = self.uncertainty(feat_s4, depth_s4, enable_mc=True)
        log_var = uncert_out["log_var_aleatoric"]
        confidence = uncert_out["confidence"]
        var_epistemic = uncert_out["var_epistemic"]

        # ④ 深度分布编码
        depth_dist, depth_bins, expected_depth = self.depth_dist(feat_s4, depth_s4)

        # ⑤ 上采样到原始分辨率
        depth = F.interpolate(depth_s4, size=(H, W), mode="bilinear", align_corners=False)
        conf = F.interpolate(confidence, size=(H, W), mode="bilinear", align_corners=False)

        output = {
            "depth": depth,
            "confidence": conf,
            "depth_dist": depth_dist, "expected_depth": expected_depth,
            "depth_bins": depth_bins,
            "canonical_depth": canonical_depth, "inv_depth": inv_depth, "var_epistemic": var_epistemic, "uncert_out": uncert_out,
            "log_var": log_var,
            "features": depth_feats,
            "pyramid": pyramid,
        }
        return output

    def get_model_info(self):
        """返回模型参数量信息"""
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        total_params = sum(p.numel() for p in self.parameters())
        return {
            "encoder_params": encoder_params,
            "total_params": total_params,
            "architecture": "Metric3D v2 (ResNet-101 + FPN + CSN)",
        }

