"""CSP 结构模块 — YOLOv12 风格

包含:
  - Conv: 标准卷积 (Conv+BN+SiLU)
  - Bottleneck: 残差瓶颈块
  - C3k: 3 卷积的 CSP 瓶颈
  - C3k2: 优化的 CSP 模块
  - A2C2f: YOLOv12 的 R-ELAN 模块 (含 AAttn)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import EMAAttention


def autopad(k, p=None, d=1):
    """自动计算 padding 值"""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """标准卷积: Conv2d + BN + SiLU"""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))


class Bottleneck(nn.Module):
    """标准瓶颈块: Conv1x1 -> Conv3x3 + 残差"""

    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_, c2, 3, 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C3k(nn.Module):
    """C3k 瓶颈块: 3 个卷积的 CSP 结构"""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3k2(nn.Module):
    """C3k2: CSP module (YOLOv12 C2f pattern)"""

    def __init__(self, c1, c2, n=1, use_c3k=False, e=0.5, g=1, shortcut=True, use_ema=False):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, 2 * c_, 1, 1)
        self.cv2 = Conv((2 + n) * c_, c2, 1)
        self.m = nn.ModuleList(
            C3k(c_, c_, 2, shortcut, g) if use_c3k else Bottleneck(c_, c_, shortcut, g)
            for _ in range(n)
        )
        self.ema = EMAAttention(c2) if use_ema else nn.Identity()

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.ema(self.cv2(torch.cat(y, 1)))


class AAttn(nn.Module):
    """Area-Attention 模块 (YOLOv12)

    将特征图划分为若干区域，在各区域内做注意力
    """

    def __init__(self, dim, num_heads, area=1):
        super().__init__()
        self.area = area
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        all_head_dim = head_dim * num_heads

        self.qk = Conv(dim, all_head_dim * 2, 1, act=False)
        self.v = Conv(dim, all_head_dim, 1, act=False)
        self.proj = Conv(all_head_dim, dim, 1, act=False)
        self.pe = Conv(all_head_dim, dim, 5, 1, g=dim, act=False)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W

        qk = self.qk(x).flatten(2).transpose(1, 2)
        v = self.v(x)
        pp = self.pe(v)
        v = v.flatten(2).transpose(1, 2)

        if self.area > 1:
            qk = qk.reshape(B * self.area, N // self.area, C * 2)
            v = v.reshape(B * self.area, N // self.area, C)
            B_eff, N_eff, _ = qk.shape
        else:
            B_eff, N_eff = B, N

        q, k = qk.split([C, C], dim=2)
        q = q.transpose(1, 2).view(B_eff, self.num_heads, self.head_dim, N_eff)
        k = k.transpose(1, 2).view(B_eff, self.num_heads, self.head_dim, N_eff)
        v = v.transpose(1, 2).view(B_eff, self.num_heads, self.head_dim, N_eff)

        attn = (q.transpose(-2, -1) @ k) * (self.head_dim ** -0.5)
        max_attn = attn.max(dim=-1, keepdim=True).values
        attn = torch.exp(attn - max_attn)
        attn = attn / attn.sum(dim=-1, keepdim=True)
        x_out = (v @ attn.transpose(-2, -1))

        if self.area > 1:
            x_out = x_out.reshape(B, N, C)
        x_out = x_out.reshape(B, H, W, C).permute(0, 3, 1, 2)

        return self.proj(x_out + pp)


class ABlock(nn.Module):
    """Area-Attention Block (YOLOv12)"""

    def __init__(self, dim, num_heads, mlp_ratio=1.2, area=1):
        super().__init__()
        self.attn = AAttn(dim, num_heads=num_heads, area=area)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            Conv(dim, mlp_hidden_dim, 1),
            Conv(mlp_hidden_dim, dim, 1, act=False),
        )

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


class A2C2f(nn.Module):
    """A2C2f — YOLOv12 R-ELAN 模块 (含 Area-Attention)

    架构: Conv1x1 -> [2xABlock]*n -> Conv1x1
          + 全局残差 (带 layer scale gamma)
    """

    def __init__(self, c1, c2, n=1, use_attn=True, area=1, residual=False, e=0.5, shortcut=True):
        super().__init__()
        c_ = int(c2 * e)
        assert c_ % 32 == 0, "ABlock 通道数需为 32 的倍数"

        num_heads = c_ // 32
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        self.gamma = nn.Parameter(
            0.01 * torch.ones(c2), requires_grad=True
        ) if use_attn and residual else None

        self.m = nn.ModuleList(
            nn.Sequential(*[ABlock(c_, num_heads, 1.2, area) for _ in range(2)])
            if use_attn else C3k(c_, c_, 2, shortcut, 1)
            for _ in range(n)
        )

    def forward(self, x):
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        out = self.cv2(torch.cat(y, 1))
        if self.gamma is not None:
            out = x + self.gamma.view(1, -1, 1, 1) * out
        return out
