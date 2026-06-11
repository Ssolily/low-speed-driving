"""Collate 函数 — 用于 DataLoader 的自定义 batch 组装"""

import torch


def collate_fn(batch):
    """组装batch

    Args:
        batch: list of (img, boxes, labels) 元组

    Returns:
        imgs: (B, 3, H, W)
        targets: dict
            cls: (N,) 类别
            box: (N, 4) 归一化x1y1x2y2
            img_idx: (N,) 图像索引
            batch_size: int
    """
    imgs, all_boxes, all_labels, img_idx = [], [], [], []
    for i, (img, boxes, labels) in enumerate(batch):
        imgs.append(img)
        if len(boxes) > 0:
            all_boxes.append(boxes)
            all_labels.append(labels)
            img_idx.extend([i] * len(boxes))

    imgs = torch.stack(imgs, dim=0)

    if len(all_boxes) > 0:
        targets = {
            'cls': torch.cat(all_labels, dim=0),
            'box': torch.cat(all_boxes, dim=0),
            'img_idx': torch.tensor(img_idx, dtype=torch.long),
            'batch_size': imgs.shape[0],
        }
    else:
        targets = {
            'cls': torch.zeros((0,), dtype=torch.long),
            'box': torch.zeros((0, 4), dtype=torch.float32),
            'img_idx': torch.zeros((0,), dtype=torch.long),
            'batch_size': imgs.shape[0],
        }

    return imgs, targets
