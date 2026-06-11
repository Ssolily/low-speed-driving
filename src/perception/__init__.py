"""感知模块
  - YOLOv12 Enhanced Backbone (CSP + EMA + DBB)  ← Step③
  - RepBiFPAN Neck (重参数化双向特征金字塔)         ← Step④
  - DecoupledHead (解耦检测头 + DFL + Shape-IoU)   ← Step⑤
  - BEVTransformer (IPM + 深度分布投影)             ← LOT
"""

import torch.nn as nn
from .backbone import YOLOv12Backbone
from .neck import RepBiFPAN
from .head import DecoupledHead, DetectionLoss, DFL, shape_iou
from .bev import BEVTransformer

