"""颈部网络 (Neck) — SPPF-LSKA + RepBiFPAN

架构设计:
  输入: P3 (1/8), P4 (1/16), P5 (1/32) ← 来自 Backbone

  P5 ─→ [SPPF-LSKA] ─→ P5' (增强)
  
  顶层到底层 (Top-Down):
    P5' ─→ Upsample ─→ cat(P4, up_P5') ─→ RepBlock ─→ P4_td
    P4_td ─→ Upsample ─→ cat(P3, up_P4_td) ─→ RepBlock ─→ P3_out

  底层到顶层 (Bottom-Up):
    P3_out ─→ Downsample ─→ cat(P4_td, down_P3_out) ─→ RepBlock ─→ P4_out
    P4_out ─→ Downsample ─→ cat(P5', down_P4_out) ─→ RepBlock ─→ P5_out

  加权融合: 每个 concat 使用 BiFPNWeight (可学习归一化权重)
  重参数化: RepBlock 训练时多分支, 推理时融合为单 3x3 卷积

输出: P3_out, P4_out, P5_out → 检测头
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..backbone.csp_block import Conv, autopad


# ============================================================
#  SPPF-LSKA: 空间金字塔池化 + 大核分离注意力
# ============================================================

class LSKA(nn.Module):
    """Large Separable Kernel Attention (大核分离注意力)

    将大核 depthwise 卷积分解为级联的 1×K + K×1 分离卷积,
    大幅减少参数量和计算量。
    """

    def __init__(self, dim, k=7):
        super().__init__()
        self.conv_h = nn.Conv2d(dim, dim, kernel_size=(1, k), padding=(0, k // 2), groups=dim, bias=False)
        self.conv_v = nn.Conv2d(dim, dim, kernel_size=(k, 1), padding=(k // 2, 0), groups=dim, bias=False)
        self.conv_h2 = nn.Conv2d(dim, dim, kernel_size=(1, k), padding=(0, k // 2), groups=dim, bias=False)
        self.conv_v2 = nn.Conv2d(dim, dim, kernel_size=(k, 1), padding=(k // 2, 0), groups=dim, bias=False)
        self.gate = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        y = self.conv_v(self.conv_h(x))
        y = self.conv_v2(self.conv_h2(y))
        return x * self.gate(y)


class SPPFLSKA(nn.Module):
    """SPPF (Fast Spatial Pyramid Pooling) + LSKA 增强"""

    def __init__(self, c1, c2, k=5, lska_k=7, use_lska=True):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1)
        self.cv2 = Conv(c_ * 4, c2, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.attn = LSKA(c2, k=lska_k) if use_lska else nn.Identity()

    def forward(self, x):
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        out = self.cv2(torch.cat(y, dim=1))
        return self.attn(out)


# ============================================================
#  BiFPN 加权融合
# ============================================================

class BiFPNWeight(nn.Module):
    """BiFPN 可学习加权融合 w_i * x_i, w_i = ReLU(w_i) / sum(ReLU(w_j))"""

    def __init__(self, num_inputs, eps=1e-4):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_inputs))
        self.eps = eps

    def forward(self, xs):
        w = F.relu(self.weight)
        w = w / (w.sum() + self.eps)
        return sum(wi * xi for wi, xi in zip(w, xs))


# ============================================================
#  Conv-BN 融合工具
# ============================================================

def fuse_conv_bn(conv, bn):
    """将 nn.Conv2d (bias=False) + nn.BatchNorm2d 融合为有 bias 的 Conv2d"""
    w = conv.weight
    mu = bn.running_mean
    var = bn.running_var
    gamma = bn.weight
    beta = bn.bias
    eps = bn.eps
    std = (var + eps).sqrt()
    w_fused = w * (gamma / std).reshape(-1, 1, 1, 1)
    b_fused = (0 - mu) * gamma / std + beta
    return w_fused, b_fused


# ============================================================
#  重参数化模块 (RepBlock)
# ============================================================

class RepBlock(nn.Module):
    """重参数化卷积块 (RepVGG 风格)

    训练时: 3×3 + 1×1 + Identity 多分支 (BN融合后线性叠加, 再统一激活)
    推理时: switch_to_deploy() 融合为单 3×3 卷积
    """

    def __init__(self, c1, c2, shortcut=False):
        super().__init__()
        self.shortcut = shortcut and c1 == c2
        self.c1 = c1
        self.c2 = c2

        # 3×3 主分支 (Conv+BN, 不带激活)
        self.conv1 = nn.Conv2d(c1, c2, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c2)
        # 1×1 辅助分支
        self.conv2 = nn.Conv2d(c1, c2, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        # Identity 分支 (仅 BN)
        self.bn3 = nn.BatchNorm2d(c2) if (shortcut and c1 == c2) else None
        # 统一激活函数
        self.act = nn.SiLU(inplace=True)
        self.deploy = False

    def switch_to_deploy(self):
        """融合所有分支为单 3×3 Conv + Bias"""
        if self.deploy:
            return

        # 融合 conv1 + bn1 → 3×3 with bias
        w1, b1 = fuse_conv_bn(self.conv1, self.bn1)

        # 融合 conv2 + bn2 → pad 1×1 到 3×3
        w2, b2 = fuse_conv_bn(self.conv2, self.bn2)
        w2_pad = torch.zeros_like(w1)
        p = 1  # padding for 3×3 from 1×1
        w2_pad[:, :, p:p+1, p:p+1] = w2

        w_fused = w1 + w2_pad
        b_fused = b1 + b2

        # Identity 分支: BN(x) 等价于 Conv(weight=1, bias=0) + BN
        if self.bn3 is not None:
            w_id = torch.zeros_like(w1)
            for i in range(self.c2):
                w_id[i, i % self.c1, p, p] = 1.0
            mu = self.bn3.running_mean
            var = self.bn3.running_var
            gamma = self.bn3.weight
            beta = self.bn3.bias
            eps = self.bn3.eps
            std = (var + eps).sqrt()
            w_id = w_id * (gamma / std).reshape(-1, 1, 1, 1)
            b_id = (0 - mu) * gamma / std + beta
            w_fused = w_fused + w_id
            b_fused = b_fused + b_id

        # 创建融合卷积
        fused = nn.Conv2d(self.c1, self.c2, 3, 1, 1, bias=True)
        fused.weight.data = w_fused
        fused.bias.data = b_fused
        self.fused_conv = fused

        # 清理旧分支
        for attr in ['conv1', 'bn1', 'conv2', 'bn2', 'bn3']:
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True

    def forward(self, x):
        if self.deploy:
            return self.act(self.fused_conv(x))

        # 线性叠加各分支 (BN 后仍是线性), 再统一激活
        y = self.bn1(self.conv1(x)) + self.bn2(self.conv2(x))
        if self.bn3 is not None:
            y = y + self.bn3(x)
        return self.act(y)


# ============================================================
#  ConvDownSample
# ============================================================

class ConvDownSample(nn.Module):
    """下采样: Conv3x3 s=2"""

    def __init__(self, c1, c2):
        super().__init__()
        self.conv = Conv(c1, c2, 3, 2)

    def forward(self, x):
        return self.conv(x)


# ============================================================
#  RepBiFPAN: 重参数化双向特征金字塔网络
# ============================================================

class RepBiFPAN(nn.Module):
    """重参数化双向特征金字塔网络

    流程:
      1. 1×1 Conv 对齐通道到 hidden_dim
      2. P5 → SPPF-LSKA → P5'
      3. Top-Down: P5'→up→cat(P4, up_P5)→RepBlock→P4_td → up→cat(P3, up_P4)→RepBlock→P3_out
      4. Bottom-Up: P3_out→down→cat(P4_td, down_P3)→RepBlock→P4_out → down→cat(P5', down_P4)→RepBlock→P5_out
      5. 投影回原始输出通道
    """

    def __init__(self, p3_channels=128, p4_channels=128, p5_channels=256,
                 hidden_dim=None, use_lska=True, deploy=False):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int((p3_channels + p4_channels + p5_channels) / 3)
            hidden_dim = max(32, (hidden_dim + 31) // 32 * 32)

        self.hidden_dim = hidden_dim
        self.deploy = deploy

        self.p3_align = Conv(p3_channels, hidden_dim, 1)
        self.p4_align = Conv(p4_channels, hidden_dim, 1)
        self.p5_align = Conv(p5_channels, hidden_dim, 1)

        self.sppf_lska = SPPFLSKA(hidden_dim, hidden_dim, k=5, lska_k=7, use_lska=use_lska)

        self.td_up = nn.Upsample(scale_factor=2, mode="nearest")
        self.td_w4 = BiFPNWeight(2)
        self.td_block4 = RepBlock(hidden_dim, hidden_dim)
        self.td_w3 = BiFPNWeight(2)
        self.td_block3 = RepBlock(hidden_dim, hidden_dim)

        self.bu_down4 = ConvDownSample(hidden_dim, hidden_dim)
        self.bu_w4 = BiFPNWeight(2)
        self.bu_block4 = RepBlock(hidden_dim, hidden_dim)
        self.bu_down5 = ConvDownSample(hidden_dim, hidden_dim)
        self.bu_w5 = BiFPNWeight(2)
        self.bu_block5 = RepBlock(hidden_dim, hidden_dim)

        self.p3_proj = Conv(hidden_dim, p3_channels, 1) if hidden_dim != p3_channels else nn.Identity()
        self.p4_proj = Conv(hidden_dim, p4_channels, 1) if hidden_dim != p4_channels else nn.Identity()
        self.p5_proj = Conv(hidden_dim, p5_channels, 1) if hidden_dim != p5_channels else nn.Identity()

    def switch_to_deploy(self):
        if self.deploy:
            return
        for module in self.modules():
            if isinstance(module, RepBlock):
                module.switch_to_deploy()
        self.deploy = True

    def forward(self, feats):
        p3_raw, p4_raw, p5_raw = feats["P3"], feats["P4"], feats["P5"]

        p3 = self.p3_align(p3_raw)
        p4 = self.p4_align(p4_raw)
        p5 = self.p5_align(p5_raw)

        p5_enh = self.sppf_lska(p5)

        # Top-Down
        p5_up = self.td_up(p5_enh)
        p4_td = self.td_block4(self.td_w4([p4, p5_up]))
        p4_up = self.td_up(p4_td)
        p3_out = self.td_block3(self.td_w3([p3, p4_up]))

        # Bottom-Up
        p3_down = self.bu_down4(p3_out)
        p4_out = self.bu_block4(self.bu_w4([p4_td, p3_down]))
        p4_down = self.bu_down5(p4_out)
        p5_out = self.bu_block5(self.bu_w5([p5_enh, p4_down]))

        return {
            "P3": self.p3_proj(p3_out),
            "P4": self.p4_proj(p4_out),
            "P5": self.p5_proj(p5_out),
        }

    def get_model_info(self):
        total = sum(p.numel() for p in self.parameters())
        return {"total_params": total, "hidden_dim": self.hidden_dim, "deploy": self.deploy, "architecture": "RepBiFPAN"}
