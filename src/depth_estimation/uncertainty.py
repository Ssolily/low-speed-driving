"""深度不确定性估计模块

双分支不确定性:
  - Aleatoric Uncertainty: 数据依赖的噪声方差, 从特征图直接学习 log(σ²)
  - Epistemic Uncertainty: 模型不确定性, 通过 MC Dropout 多次前向计算方差
  - 融合: U_total = σ²_aleatoric + σ²_epistemic

输入:
  - depth_feat: (B, C, H, W) 深度特征
  - depth: (B, 1, H, W) 预测深度图
输出:
  - log_var_aleatoric: (B, 1, H, W) Aleatoric log variance
  - var_epistemic: (B, 1, H, W) Epistemic variance (MC Dropout)
  - confidence: (B, 1, H, W) 融合置信度 [0, 1]
  - total_uncertainty: (B, 1, H, W) 总不确定性
"""

import torch
from torch import nn
import torch.nn.functional as F


# ============================================================
#  Aleatoric Uncertainty Head
# ============================================================
class AleatoricHead(nn.Module):
    """Aleatoric不确定性头

    学习输入依赖的观测噪声方差。
    深度误差较大的区域 (边缘、纹理稀疏) 预测高方差。

    Args:
        in_channels: 输入特征通道数 (默认 64)
        hidden_channels: 隐藏层通道数 (默认 32)
    """
    def __init__(self, in_channels=64, hidden_channels=32):
        super().__init__()
        self.net = nn.Sequential(
            # 融合深度特征 + 深度值
            nn.Conv2d(in_channels + 1, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),

            # 边界感知分支: 大核捕获空间上下文
            nn.Conv2d(hidden_channels, hidden_channels, 5, padding=2),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),

            # 细节分支: 小核保留边缘信息
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),

            # 输出 log variance
            nn.Conv2d(hidden_channels, 1, 3, padding=1),
        )

    def forward(self, feat, depth):
        """前向推理

        Args:
            feat: (B, C, H, W) 深度特征
            depth: (B, 1, H, W) 预测深度图
        Returns:
            log_var: (B, 1, H, W) log variance
            sigma: (B, 1, H, W) 标准差 = exp(log_var / 2)
        """
        x = torch.cat([feat, depth], dim=1)
        log_var = self.net(x)

        # 限制方差范围避免数值不稳定
        log_var = torch.clamp(log_var, -6.0, 6.0)
        sigma = torch.exp(log_var * 0.5)

        return log_var, sigma


# ============================================================
#  MC Dropout 包装器 (Epistemic Uncertainty)
# ============================================================
class MCDropoutDepth(nn.Module):
    """MC Dropout 包装器

    对深度解码器应用 Monte Carlo Dropout:
      - 训练时: 标准 Dropout 行为
      - 推理时: 保持 Dropout 激活, 运行 T 次前向
      - 输出 T 次预测的均值和方差

    Args:
        decoder: 深度解码器模块 (必须为 nn.Module)
        dropout_p: Dropout 概率 (默认 0.1)
    """
    def __init__(self, decoder=None, dropout_p=0.1):
        super().__init__()
        self.dropout = nn.Dropout2d(p=dropout_p)
        self.decoder = decoder

    def forward_train(self, feat):
        """训练模式: 单次前向 + Dropout

        Args:
            feat: (B, C, H, W) 特征
        Returns:
            depth: (B, 1, H, W) 深度图
        """
        x = self.dropout(feat)
        if self.decoder is not None:
            return self.decoder(x)
        return x

    def forward_mc(self, feat, T=10):
        """推理模式: T 次 MC Dropout 前向

        Args:
            feat: (B, C, H, W) 特征
            T: MC 采样次数 (默认 10)
        Returns:
            depth_mean: (B, 1, H, W) T 次预测的均值
            var_epistemic: (B, 1, H, W) T 次预测的方差
            samples: (T, B, 1, H, W) T 次预测样本
        """
        samples = []
        for _ in range(T):
            x = self.dropout(feat)
            if self.decoder is not None:
                d = self.decoder(x)
            else:
                d = x
            samples.append(d)

        samples = torch.stack(samples, dim=0)  # (T, B, 1, H, W)
        depth_mean = samples.mean(dim=0)       # (B, 1, H, W)
        var_epistemic = samples.var(dim=0)     # (B, 1, H, W)

        return depth_mean, var_epistemic, samples


# ============================================================
#  深度不确定性估计器 (完整)
# ============================================================
class DepthUncertaintyEstimator(nn.Module):
    """深度不确定性估计器

    双分支不确定性建模:

    1. Aleatoric Uncertainty:
       从特征和深度值学习逐像素观测噪声:
         L = ||d_gt - d_pred||² / (2 * σ²) + log(σ²) / 2
       低置信区域 (边缘、遮挡、纹理稀疏) 预测高 σ²

    2. Epistemic Uncertainty:
       MC Dropout 模拟模型不确定性:
         使用 T=10 次带 Dropout 的前向
         预测方差 = Var({d_t}), t=1..T
       模型未见过的场景类型产生高方差

    3. 融合:
       U_total = σ²_aleatoric + σ²_epistemic
       Confidence = exp(-U_total) → [0, 1]

    Args:
        in_channels: 输入特征通道数 (默认 64)
        hidden_channels: Aleatoric 隐藏层通道数 (默认 32)
        mc_dropout_p: MC Dropout 概率 (默认 0.1)
        mc_samples: MC 采样次数 (默认 10)
    """
    def __init__(self, in_channels=64, hidden_channels=32,
                 mc_dropout_p=0.1, mc_samples=10):
        super().__init__()
        self.mc_samples = mc_samples

        # Aleatoric 分支
        self.aleatoric = AleatoricHead(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
        )

        # Epistemic 分支: MC Dropout
        # 在深度特征上应用 Dropout
        self.mc_dropout = nn.Dropout2d(p=mc_dropout_p)

        # 深度重建头 (用于 MC Dropout)
        self.mc_decoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 3, padding=1),
        )

    def forward(self, feat, depth, enable_mc=True):
        """前向推理

        Args:
            feat: (B, C, H, W) 深度特征 (stride 4)
            depth: (B, 1, H, W) CSN 预测的深度图 (stride 4)
            enable_mc: 是否启用 MC Dropout (默认 True)
        Returns:
            log_var_aleatoric: (B, 1, H, W) Aleatoric log variance
            var_epistemic: (B, 1, H, W) Epistemic variance
            confidence: (B, 1, H, W) 融合置信度 [0, 1]
            total_uncertainty: (B, 1, H, W) 总不确定性
            depth_mc_mean: (B, 1, H, W) MC Dropout 平均深度 (可选)
        """
        # === Aleatoric Uncertainty ===
        log_var_aleatoric, sigma_aleatoric = self.aleatoric(feat, depth)
        var_aleatoric = sigma_aleatoric ** 2  # σ²

        # === Epistemic Uncertainty (MC Dropout) ===
        if enable_mc and self.training is False:
            # 推理时: MC Dropout (强制 Dropout 进入 train 模式)
            T = self.mc_samples
            samples = []
            mc_train_mode = self.mc_dropout.training
            self.mc_dropout.train()  # 激活 Dropout
            for _ in range(T):
                x = self.mc_dropout(feat)
                d = F.relu(self.mc_decoder(x))
                samples.append(d)
            self.mc_dropout.train(mc_train_mode)  # 恢复原始模式

            samples = torch.stack(samples, dim=0)  # (T, B, 1, H, W)
            depth_mc_mean = samples.mean(dim=0)
            var_epistemic = samples.var(dim=0, unbiased=False)
        else:
            # 训练时: 单次 Dropout, Epistemic ≈ 0
            x = self.mc_dropout(feat)
            depth_mc_mean = F.relu(self.mc_decoder(x))
            var_epistemic = torch.zeros_like(depth_mc_mean)

        # === 融合 ===
        total_uncertainty = var_aleatoric + var_epistemic + 1e-6

        # === 置信度转换 ===
        # Confidence = exp(-sqrt(U_total)) → [0, 1]
        confidence = torch.exp(-torch.sqrt(total_uncertainty))
        # 使用深度值归一化不确定性
        depth_normalized = depth / (depth.mean(dim=(2,3), keepdim=True) + 1e-6)
        confidence = confidence * torch.exp(-torch.abs(depth_normalized - 1.0) * 0.5)

        return {
            "log_var_aleatoric": log_var_aleatoric,
            "var_aleatoric": var_aleatoric,
            "var_epistemic": var_epistemic,
            "total_uncertainty": total_uncertainty,
            "confidence": confidence,
            "depth_mc_mean": depth_mc_mean,
        }
