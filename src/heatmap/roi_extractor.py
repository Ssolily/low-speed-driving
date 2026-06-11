"""从热力图提取 ROI（感兴趣区域）"""

import numpy as np
import torch
import torch.nn.functional as F


def extract_rois_from_heatmap(heatmap, threshold=0.3, max_rois=5, padding=16, stride=16):
    """从热力图提取 ROI 边界框

    流程：阈值化 → 连通域分析 → 排序 → 映射 → 扩展

    Args:
        heatmap: (1, H', W') 或 (H', W') 热力图
        threshold: 热力图阈值
        max_rois: 最多返回 ROI 数量
        padding: ROI 在原图上的扩展像素
        stride: 热力图到原图的缩放倍数

    Returns:
        rois: list of (x1, y1, x2, y2) 原图坐标
    """
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.squeeze(0).cpu().numpy()
    heatmap = np.asarray(heatmap, dtype=np.float32)
    H, W = heatmap.shape

    # 阈值化
    mask = (heatmap >= threshold).astype(np.uint8)
    if mask.sum() < 4:
        return []

    # 连通域分析
    import cv2
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    if num_labels <= 1:
        return []

    # 计算每个连通域的峰值响应
    rois = []
    for i in range(1, num_labels):  # 跳过背景 (label 0)
        comp_mask = (labels == i)
        peak = heatmap[comp_mask].max()
        yi, xi = np.where(comp_mask)
        y1, y2 = yi.min(), yi.max()
        x1, x2 = xi.min(), xi.max()

        # 过滤过小区域
        if (y2 - y1) < 1 or (x2 - x1) < 1:
            continue

        # 映射到原图坐标 + padding
        roi_x1 = max(0, int(x1) * stride - padding)
        roi_y1 = max(0, int(y1) * stride - padding)
        roi_x2 = int(x2 + 1) * stride + padding
        roi_y2 = int(y2 + 1) * stride + padding

        rois.append((float(peak), roi_x1, roi_y1, roi_x2, roi_y2))

    # 按峰值排序，取 Top-K
    rois.sort(key=lambda r: r[0], reverse=True)
    rois = rois[:max_rois]

    # 去掉 score，只返回坐标
    return [(int(r[1]), int(r[2]), int(r[3]), int(r[4])) for r in rois]


def extract_rois_grid(feat_map, grid=(8, 8), threshold=0.3, max_rois=5, stride=16, padding=16):
    """纯工程方案：网格划分 + 响应统计（零参数降级备选）

    Args:
        feat_map: (C, H, W) 特征图
        grid: (rows, cols) 网格数量
        threshold: 响应阈值
        max_rois: 最多 ROI 数量
        stride: 特征图到原图的步长
        padding: ROI 扩展像素

    Returns:
        rois: list of (x1, y1, x2, y2)
    """
    if isinstance(feat_map, torch.Tensor):
        feat_map = feat_map.detach().cpu().numpy()

    if feat_map.ndim == 3:
        C, H, W = feat_map.shape
    else:
        H, W = feat_map.shape
        feat_map = feat_map[np.newaxis, ...]

    cell_h, cell_w = H // grid[0], W // grid[1]
    rois = []

    for gi in range(grid[0]):
        for gj in range(grid[1]):
            y1, y2 = gi * cell_h, (gi + 1) * cell_h
            x1, x2 = gj * cell_w, (gj + 1) * cell_w
            cell = feat_map[:, y1:y2, x1:x2]
            score = float(cell.mean()) + 0.5 * float(cell.max())
            if score > threshold:
                rx1 = max(0, x1 * stride - padding)
                ry1 = max(0, y1 * stride - padding)
                rx2 = x2 * stride + padding
                ry2 = y2 * stride + padding
                rois.append((rx1, ry1, rx2, ry2))

    # 按面积排序取 Top-K
    rois.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)
    return rois[:max_rois]


def crop_roi(image, roi):
    """从图像中裁剪 ROI 区域

    Args:
        image: (3, H, W) 或 (B, 3, H, W) 图像
        roi: (x1, y1, x2, y2) 原图坐标

    Returns:
        cropped: (3, h, w) 裁剪区域
    """
    x1, y1, x2, y2 = roi
    if image.ndim == 4:
        return image[:, :, y1:y2, x1:x2]
    return image[:, y1:y2, x1:x2]


def paste_roi(image, roi, patch):
    """将增强后的 ROI 贴回原图

    Args:
        image: (3, H, W) 原图
        roi: (x1, y1, x2, y2) 原图坐标
        patch: (3, h, w) 增强后的区域

    Returns:
        image: 粘贴后的图像
    """
    x1, y1, x2, y2 = roi
    patch_resized = F.interpolate(
        patch.unsqueeze(0), size=(y2 - y1, x2 - x1),
        mode="bilinear", align_corners=False
    ).squeeze(0)
    image[:, y1:y2, x1:x2] = patch_resized
    return image
