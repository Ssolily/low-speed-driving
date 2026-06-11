"""CondLaneNet 损失函数

损失组成:
  cls_loss (BCE): 逐行车道点存在置信度分类损失
  reg_loss (SmoothL1): 车道点 x 坐标回归损失

参考: CondLaneNet (CVPR 2023)
  - 使用逐行匹配: 对每一行, 预测的每个位置与 GT 匹配
  - 只有存在车道点的行才参与回归损失计算
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CondLaneLoss(nn.Module):
    """CondLaneNet 组合损失

    Args:
        cls_weight: 分类损失权重
        reg_weight: 回归损失权重
        ignore_index: 忽略标签值 (默认 -1)
    """

    def __init__(self, cls_weight=1.0, reg_weight=1.0, ignore_index=-1):
        super().__init__()
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight
        self.ignore_index = ignore_index

    def forward(self, predictions, targets):
        """计算 CondLaneNet 损失

        Args:
            predictions: dict, 包含:
                confidences: (B, H, W)  预测置信度 [0, 1]
                x_positions: (B, H, W)  预测 x 坐标 [0, 1]
            targets: dict, 包含:
                conf_gt: (B, H, W)      GT 置信度, 1=车道点, 0=背景
                x_gt: (B, H, W)         GT x 坐标, 归一化 [0, 1]
                mask: (B, H, W)         bool, 有效区域 (True=参与训练)

        Returns:
            loss_dict: dict
                loss: 总损失
                cls_loss: 分类损失
                reg_loss: 回归损失
        """
        conf_pred = predictions["confidences"]  # (B, H, W)
        x_pred = predictions["x_positions"]     # (B, H, W)
        conf_gt = targets["conf_gt"]            # (B, H, W)
        x_gt = targets["x_gt"]                  # (B, H, W)
        mask = targets.get("mask", None)        # (B, H, W), 可选

        # 分类损失: BCE (所有位置)
        cls_loss = F.binary_cross_entropy(
            conf_pred, conf_gt, reduction="none"
        )  # (B, H, W)

        if mask is not None:
            cls_loss = cls_loss * mask.float()

        cls_loss = cls_loss.sum() / (mask.sum() + 1e-7) if mask is not None else cls_loss.mean()

        # 回归损失: SmoothL1 (仅车道点位置)
        lane_mask = conf_gt > 0.5  # (B, H, W), bool, 有车道点的位置
        if lane_mask.any():
            reg_loss = F.smooth_l1_loss(
                x_pred[lane_mask], x_gt[lane_mask], reduction="mean"
            )
        else:
            reg_loss = x_pred.new_zeros(())

        # 组合损失
        total_loss = self.cls_weight * cls_loss + self.reg_weight * reg_loss

        return {
            "loss": total_loss,
            "cls_loss": cls_loss.detach(),
            "reg_loss": reg_loss.detach(),
        }


class CondLaneMetric(nn.Module):
    """车道线检测评估指标

    用于验证集评估:
      - 分类准确率 (Accuracy)
      - 回归误差 (L1 Error)
      - 车道线检测 F1-score (近似)
    """

    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold

    def forward(self, predictions, targets):
        """计算评估指标

        Args:
            predictions: dict, 包含 confidences, x_positions
            targets: dict, 包含 conf_gt, x_gt

        Returns:
            metrics: dict
        """
        conf_pred = predictions["confidences"]
        x_pred = predictions["x_positions"]
        conf_gt = targets["conf_gt"]
        x_gt = targets["x_gt"]

        # 分类准确率
        pred_bin = (conf_pred > self.threshold).float()
        correct = (pred_bin == conf_gt).float()
        acc = correct.mean()

        # 回归 L1 误差 (仅车道点)
        lane_mask = conf_gt > 0.5
        if lane_mask.any():
            l1_err = (x_pred[lane_mask] - x_gt[lane_mask]).abs().mean()
        else:
            l1_err = x_pred.new_zeros(())

        # 近似 Precision / Recall / F1
        tp = (pred_bin * conf_gt).sum()
        fp = (pred_bin * (1 - conf_gt)).sum()
        fn = ((1 - pred_bin) * conf_gt).sum()
        precision = tp / (tp + fp + 1e-7)
        recall = tp / (tp + fn + 1e-7)
        f1 = 2 * precision * recall / (precision + recall + 1e-7)

        return {
            "accuracy": acc,
            "l1_error": l1_err,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        }
