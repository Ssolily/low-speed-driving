"""占用网格网络损失函数

损失组成:
  occ_loss (BCE): 2D 占用网格二分类损失
  occ_3d_loss (BCE): 3D 占用体素辅助损失
  drv_loss (CE): 可行驶区域三分类损失

参考: LOT (Look Out There, ICRA 2023)
  - 占用: 逐像素 BCE
  - 可行驶: 3 类交叉熵
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OccupancyLoss(nn.Module):
    """LOT 占用网格网络组合损失

    Args:
        occ_weight: 2D 占用损失权重
        occ_3d_weight: 3D 占用辅助损失权重
        drv_weight: 可行驶区域损失权重
        occ_threshold: 占用概率阈值 (用于二值化评估)
    """

    def __init__(self, occ_weight=1.0, occ_3d_weight=0.5, drv_weight=1.0,
                 occ_threshold=0.5):
        super().__init__()
        self.occ_weight = occ_weight
        self.occ_3d_weight = occ_3d_weight
        self.drv_weight = drv_weight
        self.occ_threshold = occ_threshold

    def forward(self, predictions, targets):
        """计算损失

        Args:
            predictions: dict, 包含:
                occ_2d: (B, 1, H, W)  2D 占用概率 (sigmoid 后) [0, 1]
                occ_3d: (B, 1, Z, H, W)  3D 占用概率 (sigmoid 后) [0, 1], 可选
                drivable: (B, 3, H, W)  3-class 可行驶概率 [0, 1]
            targets: dict, 包含:
                occ_2d: (B, 1, H, W)  2D 占用 GT (0/1)
                occ_3d: (B, 1, Z, H, W)  3D 占用 GT (0/1), 可选
                drivable: (B, 3, H, W)  3-class 可行驶 GT (one-hot)

        Returns:
            loss_dict: dict
                loss: 总损失
                occ_loss: 2D 占用 BCE
                occ_3d_loss: 3D 占用 BCE (如果可用)
                drv_loss: 可行驶 CE
        """
        device = predictions.get("occ_2d", predictions.get("drivable")).device
        loss_dict = {}

        # 1. 2D 占用损失 (BCE)
        if "occ_2d" in predictions and "occ_2d" in targets:
            occ_pred = predictions["occ_2d"]  # (B, 1, H, W)
            occ_gt = targets["occ_2d"]        # (B, 1, H, W)
            occ_loss = F.binary_cross_entropy(
                occ_pred, occ_gt, reduction="mean"
            )
        else:
            occ_loss = torch.tensor(0.0, device=device)

        # 2. 3D 占用辅助损失 (BCE)
        if "occ_3d" in predictions and "occ_3d" in targets:
            occ3_pred = predictions["occ_3d"]  # (B, 1, Z, H, W)
            occ3_gt = targets["occ_3d"]         # (B, 1, Z, H, W)
            occ_3d_loss = F.binary_cross_entropy(
                occ3_pred, occ3_gt, reduction="mean"
            )
        else:
            occ_3d_loss = torch.tensor(0.0, device=device)

        # 3. 可行驶区域损失 (CE)
        if "drivable" in predictions and "drivable" in targets:
            drv_pred = predictions["drivable"]  # (B, 3, H, W)
            drv_gt = targets["drivable"]         # (B, 3, H, W)
            # one-hot → class index
            drv_gt_idx = drv_gt.argmax(dim=1)    # (B, H, W)
            drv_loss = F.cross_entropy(
                drv_pred, drv_gt_idx, reduction="mean"
            )
        else:
            drv_loss = torch.tensor(0.0, device=device)

        # 组合损失
        total_loss = (
            self.occ_weight * occ_loss
            + self.occ_3d_weight * occ_3d_loss
            + self.drv_weight * drv_loss
        )

        loss_dict = {
            "loss": total_loss,
            "occ_loss": occ_loss.detach(),
            "occ_3d_loss": occ_3d_loss.detach(),
            "drv_loss": drv_loss.detach(),
        }

        return loss_dict


class OccupancyMetric(nn.Module):
    """占用网格网络评估指标

    用于验证集评估:
      - Occupancy IoU (Intersection over Union)
      - Occupancy Accuracy
      - Drivable mIoU
    """

    def __init__(self, occ_threshold=0.5):
        super().__init__()
        self.occ_threshold = occ_threshold

    def forward(self, predictions, targets):
        """计算评估指标

        Args:
            predictions: dict, 包含 occ_2d, drivable
            targets: dict, 包含 occ_2d, drivable

        Returns:
            metrics: dict
        """
        metrics = {}

        # 1. 占用指标
        if "occ_2d" in predictions and "occ_2d" in targets:
            occ_pred = (predictions["occ_2d"] > self.occ_threshold).float()
            occ_gt = targets["occ_2d"]

            tp = (occ_pred * occ_gt).sum().float()
            fp = (occ_pred * (1 - occ_gt)).sum().float()
            fn = ((1 - occ_pred) * occ_gt).sum().float()
            tn = ((1 - occ_pred) * (1 - occ_gt)).sum().float()

            iou = tp / (tp + fp + fn + 1e-7)
            acc = (tp + tn) / (tp + fp + fn + tn + 1e-7)
            precision = tp / (tp + fp + 1e-7)
            recall = tp / (tp + fn + 1e-7)
            f1 = 2 * precision * recall / (precision + recall + 1e-7)

            metrics["occ_iou"] = iou
            metrics["occ_acc"] = acc
            metrics["occ_f1"] = f1

        # 2. 可行驶区域指标
        if "drivable" in predictions and "drivable" in targets:
            drv_pred = predictions["drivable"].argmax(dim=1)  # (B, H, W)
            drv_gt = targets["drivable"].argmax(dim=1)         # (B, H, W)
            num_classes = 3
            hist = torch.zeros(num_classes, num_classes, device=predictions.get("drivable").device)

            for b in range(drv_pred.shape[0]):
                p = drv_pred[b].flatten()
                g = drv_gt[b].flatten()
                hist += torch.bincount(
                    num_classes * g.long() + p.long(),
                    minlength=num_classes ** 2
                ).reshape(num_classes, num_classes).float()

            ious = torch.diag(hist) / (hist.sum(1) + hist.sum(0) - torch.diag(hist) + 1e-7)
            miou = ious[~ious.isnan()].mean()

            metrics["drv_miou"] = miou
            metrics["drv_iou_drivable"] = ious[0]
            metrics["drv_iou_nondrivable"] = ious[1]

        return metrics
