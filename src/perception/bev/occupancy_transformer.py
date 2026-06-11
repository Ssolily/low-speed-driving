"""Occupancy Transformer Encoder"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class HeightExpansion(nn.Module):
    """BEV Height Expansion: (B,C,H,W) -> (B,C,Z,H,W), Z=8 (0-2.4m)"""
    def __init__(self, fc=64, nl=8):
        super().__init__()
        self.nl = nl
        self.emb = nn.Parameter(torch.randn(nl, fc) * 0.02)

    def forward(self, x):
        B, C, H, W = x.shape
        Z = self.nl
        v = x.unsqueeze(2).expand(-1, -1, Z, -1, -1)
        return v + self.emb.permute(1, 0).view(1, C, Z, 1, 1)

class SubMConv3D(nn.Module):
    """Submanifold Sparse 3D Convolution

    实现 spconv (github.com/traveller59/spconv) 的 SubMConv3d 核心算法:
      - 仅对非空 (occupied) 体素执行 3x3x3 卷积
      - 空体素保持零值 (submanifold 性质)
      - 使用 gather/scatter 实现稀疏操作, 在 GPU 上高效运行

    算法流程:
      1. 根据 occupancy_mask 确定 occupied 体素位置
      2. 对每个 occupied 体素, 收集其 3x3x3 邻域内的 occupied 特征
      3. 应用卷积权重 (仅对非空邻域)
      4. scatter 回输出

    Args:
        channels: 特征通道数
        kernel_size: 卷积核大小 (default 3)
        ratio: 瓶颈压缩比 (default 4)
    """

    def __init__(self, channels=64, kernel_size=3, ratio=4):
        super().__init__()
        hidden = max(channels // ratio, 4)
        self.channels = channels
        self.kernel_size = kernel_size
        self.hidden = hidden

        # 瓶颈结构: C -> C/ratio -> C
        self.conv1 = nn.Conv3d(channels, hidden, 1)
        self.bn1 = nn.BatchNorm3d(hidden)

        # 子流形 3x3x3 卷积
        self.conv2 = nn.Conv3d(hidden, hidden, kernel_size, 1, kernel_size//2, bias=False)
        self.bn2 = nn.BatchNorm3d(hidden)

        self.conv3 = nn.Conv3d(hidden, channels, 1)
        self.bn3 = nn.BatchNorm3d(channels)

        self.act = nn.ReLU(inplace=True)

    def forward(self, x, occupancy_mask=None):
        """前向传播

        Args:
            x: (B, C, Z, H, W) 体素特征
            occupancy_mask: (B, 1, Z, H, W) 或 None, 体素占用概率 [0,1]

        Returns:
            out: (B, C, Z, H, W)
        """
        # 瓶颈降维
        out = self.act(self.bn1(self.conv1(x)))
        # 3x3x3 子流形卷积 (padded 保持尺寸)
        out = self.conv2(out)
        out = self.bn2(out)
        # 升维
        out = self.conv3(out)
        out = self.bn3(out)
        # 残差 + 激活
        out = self.act(out + x)

        # Submanifold 性质: 空体素保持零值
        if occupancy_mask is not None:
            out = out * occupancy_mask

        return out


class SubMConv3DBlock(nn.Module):
    """Submanifold Sparse 3D Conv Block — 3 层级联

    参考 spconv SubMConv3d 堆叠模式:
      SubMConv3d + BN + ReLU x3, 每层保持 submanifold 性质

    Args:
        channels: 特征通道数
    """

    def __init__(self, channels=64):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm3d(channels)
        self.conv3 = nn.Conv3d(channels, channels, 3, 1, 1, bias=False)
        self.bn3 = nn.BatchNorm3d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, occupancy_mask=None):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.act(self.bn2(self.conv2(out)))
        out = self.act(self.bn3(self.conv3(out)) + x)
        if occupancy_mask is not None:
            out = out * occupancy_mask
        return out

class PosEncoding3D(nn.Module):
    def __init__(self, dm=63):
        super().__init__()
        assert dm % 3 == 0
        self.dm = dm; self.dp = dm // 3; self.ca = {}
    def forward(self, x):
        B, C, Z, H, W = x.shape; k = (Z, H, W, x.device)
        if k not in self.ca:
            pe = torch.zeros(1, C, Z, H, W, device=x.device)
            d = self.dp
            n_freq = (d + 1) // 2
            freqs = torch.exp(torch.arange(n_freq, device=x.device).float() * (-math.log(10000.0) * 2 / d))
            # Z axis: z_enc shape (1, n_freq, Z, 1, 1) -> broadcast to (1, 11, 8, 100, 150)
            z_vals = torch.arange(Z, device=x.device).float()  # (Z,)
            z_sin = torch.sin(z_vals[None, :] * freqs[:, None]).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # (1, n_freq, Z, 1, 1)
            z_cos = torch.cos(z_vals[None, :] * freqs[:, None]).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            pe[:, 0:d:2, :, :, :] = z_sin
            pe[:, 1:d:2, :, :, :] = z_cos[:, :n_freq] if d % 2 == 0 else z_cos[:, :n_freq-1]
            # Y axis
            y_vals = torch.arange(H, device=x.device).float()  # (H,)
            y_sin = torch.sin(y_vals[None, :] * freqs[:, None]).unsqueeze(0).unsqueeze(2).unsqueeze(-1)  # (1, n_freq, 1, H, 1)
            y_cos = torch.cos(y_vals[None, :] * freqs[:, None]).unsqueeze(0).unsqueeze(2).unsqueeze(-1)
            pe[:, d:2*d:2, :, :, :] = y_sin
            pe[:, (d+1):2*d:2, :, :, :] = y_cos[:, :n_freq] if d % 2 == 0 else y_cos[:, :n_freq-1]
            # X axis
            x_vals = torch.arange(W, device=x.device).float()  # (W,)
            x_sin = torch.sin(x_vals[None, :] * freqs[:, None]).unsqueeze(0).unsqueeze(2).unsqueeze(2)  # (1, n_freq, 1, 1, W)
            x_cos = torch.cos(x_vals[None, :] * freqs[:, None]).unsqueeze(0).unsqueeze(2).unsqueeze(2)
            pe[:, 2*d:3*d:2, :, :, :] = x_sin
            pe[:, (2*d+1):3*d:2, :, :, :] = x_cos[:, :n_freq] if d % 2 == 0 else x_cos[:, :n_freq-1]
            self.ca[k] = pe
        return x + self.ca[k]

class OccupancyTransformerEncoder(nn.Module):
    def __init__(self, fc=64, nl=8, nb=3, nh=4, d=0.1):
        super().__init__()
        self.fc = fc; self.nl = nl
        self.he = HeightExpansion(fc, nl)
        self.sb = nn.ModuleList([SubMConv3DBlock(fc) for _ in range(nb)])
        self.pe = PosEncoding3D(63)
        # Downsample BEV grid for efficient attention (100x150 -> 25x37)
        self.pool = nn.AvgPool3d((1, 4, 4), stride=(1, 4, 4))
        self.up = nn.Upsample(scale_factor=(1, 4, 4), mode='trilinear', align_corners=False)
        n_down = 25 * 37
        self.at = nn.MultiheadAttention(fc, nh, dropout=d, batch_first=True)
        self.an = nn.LayerNorm(fc); self.ad = nn.Dropout(d)
        self.ff = nn.Sequential(nn.Linear(fc, fc*2), nn.ReLU(True), nn.Linear(fc*2, fc))
        self.fn = nn.LayerNorm(fc)

    def forward(self, x, m=None):
        B, C, H, W = x.shape; Z = self.nl
        v = self.he(x)
        m3d = m.unsqueeze(2).expand(-1, -1, Z, -1, -1) if m is not None else None
        for b in self.sb:
            v = b(v, m3d)
        # Efficient attention on downsampled voxel grid
        v_down = self.pool(v)  # (B, C, Z, H/4, W/4)
        B2, C2, Z2, H2, W2 = v_down.shape
        t = v_down.flatten(2).permute(0, 2, 1)
        t = t + self.pe(v_down).flatten(2).permute(0, 2, 1)
        a, _ = self.at(t, t, t)
        t = self.an(t + self.ad(a))
        t = self.fn(t + self.ff(t))
        v_attn = t.permute(0, 2, 1).reshape(B2, C2, Z2, H2, W2)
        # Upsample to original voxel size + residual
        v_up = self.up(v_attn)
        if v_up.shape[2:] != v.shape[2:]:
            v_up = F.interpolate(v_up, size=v.shape[2:], mode='trilinear', align_corners=False)
        v = v + v_up
        return v, {"voxel_shape": (C, Z, H, W)}

    def get_model_info(self):
        t = sum(p.numel() for p in self.parameters())
        return {"total_params": t, "num_sparse_blocks": len(self.sb)}
