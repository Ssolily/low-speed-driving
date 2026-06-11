"""YOLOv12 Enhanced Backbone — 主干网络模块

架构设计 (CSP结构):
  P1: Conv(3→64, 3, 2)          # 1/2
  P2: Conv(64→128, 3, 2)        # 1/4
      C3k2(128→256, n=2)
  P3: Conv(256→256, 3, 2)       # 1/8
      C3k2(256→512, n=2, ema)
  P4: Conv(512→512, 3, 2)       # 1/16
      A2C2f(512→512, n=4, attn)
  P5: Conv(512→1024, 3, 2)      # 1/32
      A2C2f(1024→1024, n=4, attn)

组件:
  - Conv: 标准卷积 (Conv+BN+SiLU)
  - C3k2: CSP 模块，可选 EMA 注意力
  - A2C2f: R-ELAN 模块，含 Area-Attention
  - DBBConv: 重参数化卷积 (DBB)
  - EMAAttention: 高效多尺度注意力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .csp_block import Conv, C3k2, A2C2f, Bottleneck
from .attention import EMAAttention
from .dbb_conv import DBBConv


# ============================================================
#  YOLOv12 Enhanced Backbone
# ============================================================

YOLOV12_BACKBONE_CONFIGS = {
    "n": {"depth": 0.50, "width": 0.25, "max_channels": 1024},
    "s": {"depth": 0.50, "width": 0.50, "max_channels": 1024},
    "m": {"depth": 0.50, "width": 1.00, "max_channels": 512},
    "l": {"depth": 1.00, "width": 1.00, "max_channels": 512},
    "x": {"depth": 1.00, "width": 1.50, "max_channels": 512},
}


def _width(x, width_factor, max_channels=None):
    """按宽度因子缩放通道数, 可选上限截断"""
    v = max(round(x * width_factor), 1)
    if max_channels is not None:
        v = min(v, max_channels)
    return v


def _depth(n, depth_factor):
    """按深度因子缩放层数"""
    return max(round(n * depth_factor), 1)


class YOLOv12Backbone(nn.Module):
    """YOLOv12 Enhanced Backbone — CSP 结构主干网络

    Args:
        config_name: 模型大小 (n/s/m/l/x)
        use_dbb: 是否使用 DBB 重参数化卷积
        use_ema: 是否使用 EMA 注意力
        deploy: 是否为推理模式
    """

    def __init__(self, config_name="n", use_dbb=True, use_ema=True, deploy=False):
        super().__init__()
        cfg = YOLOV12_BACKBONE_CONFIGS[config_name]
        dw = cfg["width"]   # 宽度因子
        dd = cfg["depth"]   # 深度因子
        mc = cfg["max_channels"]  # 最大通道数

        self.use_dbb = use_dbb
        self.deploy = deploy

        # ---- Stem: P1 (1/2) ----
        if use_dbb:
            self.stem = DBBConv(3, _width(64, dw), kernel_size=3, stride=2)
        else:
            self.stem = Conv(3, _width(64, dw), k=3, s=2)

        # ---- Stage1: P2 (1/4) ----
        self.stage1_conv = Conv(
            _width(64, dw),
            _width(128, dw, mc),
            k=3, s=2, p=1,
        )
        self.stage1_csp = C3k2(
            _width(128, dw, mc),
            _width(256, dw, mc),
            n=_depth(2, dd),
            use_c3k=False,
        )

        # ---- Stage2: P3 (1/8) ----
        self.stage2_conv = Conv(
            _width(256, dw, mc),
            _width(256, dw, mc),
            k=3, s=2, p=1,
        )
        self.stage2_csp = C3k2(
            _width(256, dw, mc),
            _width(512, dw, mc),
            n=_depth(2, dd),
            use_c3k=False,
            use_ema=use_ema,
        )

        # ---- Stage3: P4 (1/16) ----
        self.stage3_conv = Conv(
            _width(512, dw, mc),
            _width(512, dw, mc),
            k=3, s=2,
        )
        self.stage3_csp = A2C2f(
            _width(512, dw, mc),
            _width(512, dw, mc),
            n=_depth(4, dd),
            use_attn=True,
            area=4,
            residual=True,
        )

        # ---- Stage4: P5 (1/32) ----
        self.stage4_conv = Conv(
            _width(512, dw, mc),
            _width(1024, dw, mc),
            k=3, s=2,
        )
        self.stage4_csp = A2C2f(
            _width(1024, dw, mc),
            _width(1024, dw, mc),
            n=_depth(4, dd),
            use_attn=True,
            area=1,
            residual=True,
        )

        # 初始化
        self._init_weights()

    def _init_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def switch_to_deploy(self):
        """切换到推理模式 (融合 DBB 分支)"""
        if not self.use_dbb or self.deploy:
            return
        for module in self.modules():
            if isinstance(module, DBBConv):
                module.switch_to_deploy()
        self.deploy = True

    def forward(self, x):
        """前向传播

        Args:
            x: (B, 3, H, W) 输入图像

        Returns:
            features: dict, 各尺度的特征图
                P3: (B, C3, H/8, W/8)
                P4: (B, C4, H/16, W/16)
                P5: (B, C5, H/32, W/32)
        """
        # Stem
        x = self.stem(x)                    # P1: 1/2

        # Stage 1
        x = self.stage1_conv(x)             # 1/4
        x = self.stage1_csp(x)

        # Stage 2 -> P3
        x = self.stage2_conv(x)             # 1/8
        p3 = self.stage2_csp(x)

        # Stage 3 -> P4
        x = self.stage3_conv(p3)            # 1/16
        p4 = self.stage3_csp(x)

        # Stage 4 -> P5
        x = self.stage4_conv(p4)            # 1/32
        p5 = self.stage4_csp(x)

        return {"P3": p3, "P4": p4, "P5": p5}

    def get_model_info(self):
        """模型信息统计"""
        total = sum(p.numel() for p in self.parameters())
        return {
            "total_params": total,
            "use_dbb": self.use_dbb,
            "deploy": self.deploy,
            "architecture": "YOLOv12_CSP_Backbone",
        }
