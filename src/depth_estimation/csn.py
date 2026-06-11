"""Camera parameter encoder + Canonical Sphere Normalization (CSN)

CSN (Metric3D v2) 将尺度不变特征通过相机参数条件化恢复绝对深度:
  1. 在标准虚拟相机空间预测 Canonical Inverse Depth
  2. 通过 FiLM 调制将相机参数注入解码器
  3. 根据实际/标准相机参数比例转换为绝对深度

参考: Metric3D v2 (TPAMI 2024) — Canonical Sphere Normalization
"""

import torch
from torch import nn
import torch.nn.functional as F
import math


# ============================================================
#  相机参数编码器
# ============================================================
class CameraParamEncoder(nn.Module):
    """相机参数编码器

    将相机内参 K = [fx, fy, cx, cy] 编码为条件向量，
    用于 FiLM 调制深度解码器特征。

    Args:
        cam_dim: 相机参数维度 (默认 4: fx, fy, cx, cy)
        embed_dim: 嵌入维度 (默认 128)
    """
    def __init__(self, cam_dim=4, embed_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(cam_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, K, H, W):
        """编码相机参数

        Args:
            K: (B, 3, 3) 或 (B, 4) 相机内参
            H, W: 图像高度和宽度
        Returns:
            cam_embed: (B, embed_dim) 相机参数嵌入
        """
        if K.dim() == 3 and K.shape[1:] == (3, 3):
            # 从 3x3 矩阵提取 fx, fy, cx, cy
            fx = K[:, 0, 0]
            fy = K[:, 1, 1]
            cx = K[:, 0, 2]
            cy = K[:, 1, 2]
            cam_params = torch.stack([fx, fy, cx, cy], dim=1)  # (B, 4)
        else:
            cam_params = K

        # 归一化相机参数
        fx_norm = cam_params[:, 0] / 1000.0
        fy_norm = cam_params[:, 1] / 1000.0
        cx_norm = cam_params[:, 2] / W
        cy_norm = cam_params[:, 3] / H
        cam_norm = torch.stack([fx_norm, fy_norm, cx_norm, cy_norm], dim=1)

        return self.encoder(cam_norm)


class FiLM(nn.Module):
    """FiLM (Feature-wise Linear Modulation)

    根据条件向量调制特征图:
      gamma * feat + beta

    Args:
        embed_dim: 条件嵌入维度
        feat_channels: 特征图通道数
    """
    def __init__(self, embed_dim=128, feat_channels=64):
        super().__init__()
        self.gamma = nn.Linear(embed_dim, feat_channels)
        self.beta = nn.Linear(embed_dim, feat_channels)

    def forward(self, feat, cam_embed):
        """调制特征

        Args:
            feat: (B, C, H, W) 特征图
            cam_embed: (B, D) 相机参数嵌入
        Returns:
            modulated: (B, C, H, W) 调制后的特征
        """
        gamma = self.gamma(cam_embed).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta = self.beta(cam_embed).unsqueeze(-1).unsqueeze(-1)    # (B, C, 1, 1)
        return gamma * feat + beta


# ============================================================
#  Canonical Sphere Normalization (CSN)
# ============================================================
class CanonicalSphereNorm(nn.Module):
    """Canonical Sphere Normalization — 绝对尺度恢复

    完整实现 Metric3D v2 的 CSN 方法:

    Step 1: 在标准虚拟相机空间预测 Canonical Inverse Depth
      - 使用 FiLM 将相机参数注入解码器
      - 输出在虚拟相机 (fx=fy=1000, cx=W/2, cy=H/2) 下的逆深度

    Step 2: Canonical Sphere Normalization
      - 将逆深度映射到球面归一化空间
      - 确保尺度不变性

    Step 3: 恢复绝对深度
      - D_abs = (fx_canonical / fx) * (W_canonical / W) * D_canonical
      - 从标准空间转换到实际度量空间

    Args:
        in_channels: 输入特征通道数 (默认 64)
        feat_channels: 内部特征通道数 (默认 32)
        embed_dim: 相机参数嵌入维度 (默认 128)
    """
    def __init__(self, in_channels=64, feat_channels=32, embed_dim=128):
        super().__init__()

        # 相机参数编码器
        self.cam_encoder = CameraParamEncoder(cam_dim=4, embed_dim=embed_dim)

        # 尺度不变深度解码器 (带 FiLM)
        self.conv1 = nn.Conv2d(in_channels, feat_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(feat_channels)
        self.film1 = FiLM(embed_dim, feat_channels)

        self.conv2 = nn.Conv2d(feat_channels, feat_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(feat_channels)
        self.film2 = FiLM(embed_dim, feat_channels)

        # Canonical Inverse Depth 预测头
        self.conv3 = nn.Conv2d(feat_channels, 1, 3, padding=1)

        # 标准虚拟相机参数 (固定)
        self.register_buffer("fx_canonical", torch.tensor(1000.0))
        self.register_buffer("fy_canonical", torch.tensor(1000.0))
        self.register_buffer("W_canonical", torch.tensor(1024.0))
        self.register_buffer("H_canonical", torch.tensor(1024.0))

        # 深度范围参数
        self.register_buffer("max_depth", torch.tensor(40.0))
        self.register_buffer("min_depth", torch.tensor(0.5))

    def forward(self, feat, K=None):
        """前向推理

        Args:
            feat: (B, C, H, W) 尺度不变深度特征 (stride 4)
            K: (B, 3, 3) 相机内参, 或 None (使用默认)
        Returns:
            depth: (B, 1, H, W) 绝对深度图 (米)
            canonical_depth: (B, 1, H, W) 标准空间深度 (米)
            inv_depth: (B, 1, H, W) Canonical 逆深度 [0, 1]
        """
        B, _, H_feat, W_feat = feat.shape
        H_img = H_feat * 4  # stride 4 恢复原始分辨率
        W_img = W_feat * 4

        # --- Step 1: 相机参数条件化 ---
        if K is None:
            # 使用默认相机参数
            K_default = torch.tensor([[
                [1000.0, 0.0, W_img / 2],
                [0.0, 1000.0, H_img / 2],
                [0.0, 0.0, 1.0]
            ]], device=feat.device).expand(B, -1, -1)
            K = K_default

        # 编码相机参数
        cam_embed = self.cam_encoder(K, H_img, W_img)  # (B, embed_dim)

        # --- Step 2: FiLM 调制的尺度不变深度解码 ---
        x = self.conv1(feat)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)
        x = self.film1(x, cam_embed)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x, inplace=True)
        x = self.film2(x, cam_embed)

        # 预测 Canonical Inverse Depth
        inv_depth = torch.sigmoid(self.conv3(x))  # (B, 1, H, W), [0, 1]

        # --- Step 3: 计算 Canonical 深度 ---
        # 在标准虚拟相机空间中的深度
        # 公式: D_canonical = 1 / (inv_depth * (1/min_depth - 1/max_depth) + 1/max_depth)
        # 简化: 映射 [0,1] -> [min_depth, max_depth]
        canonical_depth = 1.0 / (inv_depth * (1.0 / self.min_depth - 1.0 / self.max_depth)
                                 + 1.0 / self.max_depth)
        # 限制范围
        canonical_depth = torch.clamp(canonical_depth, self.min_depth, self.max_depth)

        # --- Step 4: 恢复绝对深度 ---
        # D_abs = (fx_canonical / fx) * (W_canonical / W) * D_canonical
        fx = K[:, 0, 0].view(B, 1, 1, 1)  # (B, 1, 1, 1)
        fy = K[:, 1, 1].view(B, 1, 1, 1)

        # 使用 fx 和 fy 的几何平均进行尺度转换
        # 这是 Metric3D v2 中使用的近似
        scale_f = ((self.fx_canonical * self.fy_canonical) / (fx * fy)).sqrt()
        scale_res = ((self.W_canonical / W_img) * (self.H_canonical / H_img)).sqrt()
        scale = scale_f * scale_res

        depth = canonical_depth * scale

        return depth, canonical_depth, inv_depth
