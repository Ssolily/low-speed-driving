"""热力图标签编码 — 2D 高斯核标签生成"""

import numpy as np
import torch


def gaussian_2d(shape, sigma=1.0):
    """生成 2D 高斯核

    Args:
        shape: (h, w) 核尺寸
        sigma: 高斯核标准差

    Returns:
        kernel: (h, w) 高斯核
    """
    h, w = shape
    y, x = np.ogrid[-h // 2 + 1: h // 2 + 1, -w // 2 + 1: w // 2 + 1]
    kernel = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    kernel[kernel < np.finfo(kernel.dtype).eps] = 0
    return kernel


def generate_heatmap_label(boxes, heatmap_size, stride, sigma_factor=0.3):
    """从 GT 边界框生成热力图标签

    借鉴 GGHL (2109.12848) 的 2D 高斯核 + OCDet (2411.15653) 的 Generalized Centerness

    Args:
        boxes: (N, 4) GT 边界框 (x1, y1, x2, y2)，原图坐标
        heatmap_size: (H, W) 热力图尺寸
        stride: 下采样倍数（原图 → 热力图）
        sigma_factor: 高斯核 σ = max(w, h) * sigma_factor

    Returns:
        heatmap: (H, W) numpy 热力图，值域 [0, 1]
    """
    H, W = heatmap_size
    heatmap = np.zeros((H, W), dtype=np.float32)

    for box in boxes:
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2.0 / stride
        cy = (y1 + y2) / 2.0 / stride
        w = (x2 - x1) / stride
        h = (y2 - y1) / stride
        sigma = max(w, h) * sigma_factor
        sigma = max(sigma, 0.5)  # 防止 σ 太小

        radius = int(sigma * 3)
        ksize = radius * 2 + 1
        kernel = gaussian_2d((ksize, ksize), sigma)

        x0 = max(0, int(cx) - radius)
        y0 = max(0, int(cy) - radius)
        x1_h = min(W, int(cx) + radius + 1)
        y1_h = min(H, int(cy) + radius + 1)

        gx0 = max(0, radius - int(cx))
        gy0 = max(0, radius - int(cy))
        gx1 = gx0 + (x1_h - x0)
        gy1 = gy0 + (y1_h - y0)

        region = heatmap[y0:y1_h, x0:x1_h]
        gauss_region = kernel[gy0:gy1, gx0:gx1]

        # 多个目标重叠时取最大值
        np.maximum(region, gauss_region, out=region)

    return heatmap


class HeatmapLabelEncoder:
    """热力图标签编码器

    将 GT 边界框编码为热力图，或从预测热力图解码为中心点
    """

    def __init__(self, stride=16, sigma_factor=0.3, conf_threshold=0.3):
        self.stride = stride
        self.sigma_factor = sigma_factor
        self.conf_threshold = conf_threshold

    def encode(self, boxes, image_size):
        """将 GT 框编码为热力图

        Args:
            boxes: (N, 4) 边界框 (x1, y1, x2, y2)
            image_size: (H, W) 原图尺寸

        Returns:
            heatmap: (1, H', W') torch 热力图
        """
        H, W = image_size
        hm_h, hm_w = H // self.stride, W // self.stride
        hm_np = generate_heatmap_label(
            boxes, (hm_h, hm_w), self.stride, self.sigma_factor
        )
        return torch.from_numpy(hm_np).unsqueeze(0)

    def decode(self, heatmap):
        """从热力图解码中心点

        Args:
            heatmap: (1, H', W') 预测热力图

        Returns:
            centers: (K, 2) 中心点 (x, y) 原图坐标
            scores: (K,) 置信度
        """
        heatmap = heatmap.squeeze(0).cpu().numpy()
        H, W = heatmap.shape

        # 阈值过滤
        mask = heatmap >= self.conf_threshold
        if mask.sum() == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        # 非极大抑制 (3×3 局部极大值)
        from scipy.ndimage import maximum_filter
        max_filtered = maximum_filter(heatmap, size=3)
        peaks = (heatmap == max_filtered) & mask

        rows, cols = np.where(peaks)
        scores = heatmap[rows, cols]

        # 按置信度排序
        idx = np.argsort(scores)[::-1]
        rows, cols, scores = rows[idx], cols[idx], scores[idx]

        # 映射回原图坐标
        cx = (cols + 0.5) * self.stride
        cy = (rows + 0.5) * self.stride
        centers = np.stack([cx, cy], axis=1)

        return centers, scores
