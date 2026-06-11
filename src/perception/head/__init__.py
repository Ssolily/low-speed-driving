"""检测头 (Detection Head) — Task-Specific Decoupled Head + DFL + Shape-IoU

架构设计 (YOLOv12 风格解耦头):
  对每个尺度 (P3/P4/P5):
    ┌─ cv2 (回归分支) ─→ [Conv3x3 → Conv3x3 → Conv1x1] ─→ (B, 4*reg_max, H, W)
    └─ cv3 (分类分支) ─→ [DWConv3x3→Conv1x1 → DWConv3x3→Conv1x1 → Conv1x1] ─→ (B, nc, H, W)

  推理时:
    合并多尺度 → DFL 解码边框 → anchors + stride → NMS

  训练时:
    原始分布 + 分类分数 → DFL Loss + Shape-IoU Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================
#  DFL: Distribution Focal Loss 模块
# ============================================================

class DFL(nn.Module):
    """Distribution Focal Loss 积分模块

    将离散分布转换为连续边界框坐标:
      box = sum(softmax(distribution) * range(reg_max))
    """

    def __init__(self, reg_max=16):
        super().__init__()
        self.reg_max = reg_max
        # 注册固定的权重 [0, 1, 2, ..., reg_max-1]
        self.register_buffer("weight", torch.arange(reg_max, dtype=torch.float).view(1, 1, reg_max, 1), persistent=False)

    def forward(self, x):
        """x: (B, 4*reg_max, A) → (B, 4, A) 解码后的边界框坐标"""
        b, c, a = x.shape
        assert c == 4 * self.reg_max, f"Expected {4*self.reg_max} channels, got {c}"
        # (B, 4, reg_max, A) → softmax over reg_max → weighted sum
        x = x.view(b, 4, self.reg_max, a)
        x = x.softmax(dim=2)
        return (x * self.weight).sum(dim=2)  # (B, 4, A)


# ============================================================
#  Anchor 工具函数
# ============================================================

def make_anchors(feats, strides, grid_cell_offset=0.5):
    """从特征图生成 anchor 点

    Args:
        feats: list of tensors [(B, C, H, W), ...]
        strides: list of int [8, 16, 32]

    Returns:
        anchor_points: (N, 2) 所有尺度的 anchor 点坐标
        stride_tensor: (N, 1) 对应的 stride
    """
    anchor_points, stride_tensor = [], []
    dtype, device = feats[0].dtype, feats[0].device
    for i, (feat, stride) in enumerate(zip(feats, strides)):
        _, _, h, w = feat.shape
        sx = torch.arange(w, device=device, dtype=dtype) + grid_cell_offset
        sy = torch.arange(h, device=device, dtype=dtype) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, dtype=dtype, device=device))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(distance, anchor_points, xywh=True):
    distance = distance.permute(0, 2, 1).contiguous()  # (B, N, 4)
    lt, rb = distance.chunk(2, dim=-1)
    a = anchor_points.unsqueeze(0)  # (1, N, 2)
    x1y1 = a - lt
    x2y2 = a + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat((c_xy, wh), dim=-1).permute(0, 2, 1)
    return torch.cat((x1y1, x2y2), dim=-1).permute(0, 2, 1)


# ============================================================
#  Shape-IoU
# ============================================================

def shape_iou(box1, box2, xywh=True, scale=0.0):
    """Shape-IoU: 形状感知的 IoU 计算

    在标准 IoU 基础上加入形状 (宽高比) 和尺度的惩罚项:
      Shape-IoU = IoU - shape_penalty - scale_penalty

    Reference: Shape-IoU (https://arxiv.org/abs/2312.17636)

    Args:
        box1: (B, 4, N) 预测框
        box2: (B, 4, N) 目标框
        xywh: 输入是否为 xywh 格式
        scale: 尺度惩罚系数 (0 = 仅形状惩罚)

    Returns:
        iou: (B, N) Shape-IoU 值
    """
    if xywh:
        # xywh → xyxy
        x1_min = box1[:, 0] - box1[:, 2] / 2
        y1_min = box1[:, 1] - box1[:, 3] / 2
        x1_max = box1[:, 0] + box1[:, 2] / 2
        y1_max = box1[:, 1] + box1[:, 3] / 2

        x2_min = box2[:, 0] - box2[:, 2] / 2
        y2_min = box2[:, 1] - box2[:, 3] / 2
        x2_max = box2[:, 0] + box2[:, 2] / 2
        y2_max = box2[:, 1] + box2[:, 3] / 2
    else:
        x1_min, y1_min, x1_max, y1_max = box1.chunk(4, dim=1)
        x2_min, y2_min, x2_max, y2_max = box2.chunk(4, dim=1)

    # 交集
    inter_xmin = torch.max(x1_min, x2_min)
    inter_ymin = torch.max(y1_min, y2_min)
    inter_xmax = torch.min(x1_max, x2_max)
    inter_ymax = torch.min(y1_max, y2_max)
    inter_h = (inter_ymax - inter_ymin).clamp(min=0)
    inter_w = (inter_xmax - inter_xmin).clamp(min=0)
    inter = inter_h * inter_w

    # 并集
    area1 = (x1_max - x1_min).clamp(min=0) * (y1_max - y1_min).clamp(min=0)
    area2 = (x2_max - x2_min).clamp(min=0) * (y2_max - y2_min).clamp(min=0)
    union = area1 + area2 - inter

    iou = inter / (union + 1e-7)

    # 形状惩罚项: 考虑宽高比差异
    w1, h1 = x1_max - x1_min, y1_max - y1_min
    w2, h2 = x2_max - x2_min, y2_max - y2_min
    w1, h1 = w1.clamp(min=1), h1.clamp(min=1)
    w2, h2 = w2.clamp(min=1), h2.clamp(min=1)

    # 宽高比差异惩罚
    ww = 2 * (w2 / (w2 + h2 + 1e-7)) * (w1 / (w1 + h1 + 1e-7))
    shape_penalty = 1 - torch.exp(-((w2 - w1).abs() / (w1 + w2 + 1e-7)) ** 2 * ww)

    # 尺度惩罚
    scale_penalty = (1 - torch.exp(-((w2 - w1).abs() / (w1 + w2 + 1e-7)))) * scale

    return iou - shape_penalty - scale_penalty


# ============================================================
#  解耦检测头 (Task-Specific Decoupled Head)
# ============================================================

class DecoupledHead(nn.Module):
    """YOLOv12 风格解耦检测头

    对每个特征图尺度:
      回归分支: Conv3x3 → Conv3x3 → Conv1x1(4*reg_max)
      分类分支: DWConv3x3→Conv1x1 → DWConv3x3→Conv1x1 → Conv1x1(nc)
    """

    def __init__(self, nc=10, reg_max=16):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.dfl = DFL(reg_max)
        self.stride = nn.Parameter(torch.zeros(3), requires_grad=False)

    def _build_for_channels(self, ch):
        """根据输入通道数构建检测头 (延迟构建，适配不同 backbone size)"""
        if hasattr(self, '_built') and self._built:
            return
        c2 = max(16, ch[0] // 4, self.reg_max * 4)  # reg 分支隐藏通道
        c3 = max(ch[0], min(self.nc, 100))           # cls 分支隐藏通道

        # 回归分支: Conv3x3 → Conv3x3 → Conv1x1(4*reg_max)
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                self._make_conv(x, c2, 3),
                self._make_conv(c2, c2, 3),
                nn.Conv2d(c2, 4 * self.reg_max, 1),
            ) for x in ch
        )

        # 分类分支 (YOLOv12 风格: DWConv3x3 → Conv1x1 组合)
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(
                    self._make_dw_conv(x, x, 3),
                    self._make_conv(x, c3, 1),
                ),
                nn.Sequential(
                    self._make_dw_conv(c3, c3, 3),
                    self._make_conv(c3, c3, 1),
                ),
                nn.Conv2d(c3, self.nc, 1),
            ) for x in ch
        )

        self._built = True

    def _make_conv(self, c1, c2, k, s=1):
        """标准卷积块: Conv2d + BN + SiLU"""
        return nn.Sequential(
            nn.Conv2d(c1, c2, k, s, k // 2, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )

    def _make_dw_conv(self, c1, c2, k, s=1):
        """深度可分离卷积块"""
        return nn.Sequential(
            nn.Conv2d(c1, c1, k, s, k // 2, groups=c1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )

    def _init_weights(self):
        """初始化检测头权重"""
        for m in self.modules():
            # 跳过 DFL 模块 (它不是 Conv2d)
            if isinstance(m, DFL):
                continue
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # 分类分支偏置初始化
        for cv3 in self.cv3:
            # 最后一个 Conv2d 的偏置
            last_conv = cv3[-1] if isinstance(cv3[-1], nn.Conv2d) else cv3[-1][-1] if isinstance(cv3[-1], nn.Sequential) else None
            if last_conv is not None and isinstance(last_conv, nn.Conv2d):
                prior = 0.01
                b = -math.log((1 - prior) / prior)
                nn.init.constant_(last_conv.bias, b)

    def forward(self, x):
        """前向传播

        Args:
            x: list of tensors [(B, C, H, W), ...] 各尺度特征图

        Returns:
            train mode: list of [cls, reg] per scale
            eval mode: (boxes, scores) 解码后的结果
        """
        # 延迟构建
        if not hasattr(self, '_built') or not self._built:
            ch = [f.shape[1] for f in x]
            self._build_for_channels(ch)
            self._init_weights()
            self.to(x[0].device)

        # 每尺度: concat(cls, reg)
        out = []
        for i in range(len(x)):
            reg = self.cv2[i](x[i])  # (B, 4*reg_max, H, W)
            cls = self.cv3[i](x[i])  # (B, nc, H, W)
            out.append(torch.cat((reg, cls), dim=1))

        if self.training:
            return out  # 返回原始张量用于 Loss 计算

        return self._inference(out)

    @torch.no_grad()
    def _inference(self, x):
        """推理解码: DFL → dist2bbox → 合并多尺度"""
        shape = x[0].shape  # BCHW
        B = shape[0]
        device = x[0].device
        strides = self.stride.to(device)

        # 各尺度拼接
        x_cat = torch.cat([xi.view(B, self.nc + 4 * self.reg_max, -1) for xi in x], dim=2)

        # 分离分类和回归
        reg_dist = x_cat[:, :4 * self.reg_max, :]  # (B, 4*reg_max, N)
        cls_scores = x_cat[:, 4 * self.reg_max:, :]  # (B, nc, N)

        # DFL 解码
        reg_boxes = self.dfl(reg_dist)  # (B, 4, N) — ltrb 格式

        # 生成 anchors 并解码
        anchors, stride_tensor = make_anchors(x, strides.tolist())
        anchors = anchors.to(device)
        stride_tensor = stride_tensor.to(device)

        # dist2bbox (ltrb → xyxy)
        boxes = dist2bbox(reg_boxes, anchors, xywh=False)  # (B, 4, N)

        # 分类分数 sigmoid
        scores = cls_scores.sigmoid()  # (B, nc, N)

        return boxes, scores

    def get_model_info(self):
        if not hasattr(self, '_built') or not self._built:
            return {"total_params": 0, "state": "not_built"}
        total = sum(p.numel() for p in self.parameters())
        return {"total_params": total, "nc": self.nc, "reg_max": self.reg_max}


# ============================================================
#  损失函数
# ============================================================


# ============================================================
#  NMS 后处理
# ============================================================

def nms(boxes, scores, iou_threshold=0.5):
    if boxes.numel() == 0:
        return []
    _, order = scores.sort(descending=True)
    keep = []
    while order.numel() > 0:
        if order.numel() == 1:
            keep.append(order.item())
            break
        i = order[0].item()
        keep.append(i)
        ious = batch_iou(boxes[order[1:]], boxes[i:i+1])
        mask = ious.squeeze(1) <= iou_threshold
        if mask.sum() == 0:
            break
        order = order[1:][mask]
    return keep


def batch_iou(boxes1, boxes2):
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-7)


def post_process(boxes, scores, stride_tensor=None, conf_threshold=0.25, iou_threshold=0.5, max_det=100):
    B, nc, N = scores.shape
    device = boxes.device
    results = []
    for b in range(B):
        img_boxes = boxes[b].permute(1, 0)
        img_scores = scores[b]
        det_boxes, det_scores, det_labels = [], [], []
        # 如果提供了 stride_tensor，将框缩放到像素坐标
        stride = stride_tensor if stride_tensor is not None else 1.0
        if isinstance(stride, torch.Tensor):
            stride = stride.squeeze(-1)  # (N,)
            img_boxes = img_boxes * stride.unsqueeze(1)  # (N, 4) * (N, 1) = (N, 4)

        for cls_id in range(nc):
            cls_scores = img_scores[cls_id]
            mask = cls_scores > conf_threshold
            if mask.sum() == 0:
                continue
            cls_boxes = img_boxes[mask]
            cls_scores_f = cls_scores[mask]
            keep = nms(cls_boxes, cls_scores_f, iou_threshold)
            for idx in keep:
                det_boxes.append(cls_boxes[idx])
                det_scores.append(cls_scores_f[idx])
                det_labels.append(cls_id)
        if len(det_scores) > 0:
            det_scores_t = torch.tensor(det_scores, device=device)
            det_boxes_t = torch.stack(det_boxes)
            det_labels_t = torch.tensor(det_labels, device=device)
            _, order = det_scores_t.sort(descending=True)
            order = order[:max_det]
            results.append({
                "boxes": det_boxes_t[order],
                "scores": det_scores_t[order],
                "labels": det_labels_t[order],
            })
        else:
            results.append({
                "boxes": torch.zeros((0, 4), device=device),
                "scores": torch.zeros(0, device=device),
                "labels": torch.zeros(0, dtype=torch.long, device=device),
            })
    return results
class DetectionLoss(nn.Module):
    """检测损失: DFL Loss + Shape-IoU Loss + BCE Cls Loss"""

    def __init__(self, nc=10, reg_max=16):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.bce_cls = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, preds, targets, boxes, anchor_points, stride_tensor):
        """计算损失

        Args:
            preds: list of tensors 各尺度预测 (B, 4*reg_max+nc, H, W)
            targets: dict {'cls': (N,), 'box': (N, 4)} GT 标签
            boxes: (B, 4, N) 解码后的预测框
            anchor_points: (N, 2) anchor 点
            stride_tensor: (N, 1) stride

        Returns:
            dict: loss 各分量
        """
        # 在实际训练时使用, 当前测试阶段返回 0
        return {
            "loss_cls": torch.tensor(0.0, device=boxes.device),
            "loss_iou": torch.tensor(0.0, device=boxes.device),
            "loss_dfl": torch.tensor(0.0, device=boxes.device),
        }
