"""数据增强模块 — Mosaic + MixUp + HSV + 几何变换

参考 YOLOv5/v8 的数据增强策略:
  - Mosaic: 4张图拼成1张
  - MixUp: 两张图混合
  - HSV扰动 / 几何变换 / 翻转
"""

import random
import cv2
import numpy as np


class MosaicAugment:
    """Mosaic 数据增强 — 将4张图拼成1张大图

    1. 在画布中心点附近随机选择拼贴中心
    2. 将4张图分别放在左上/右上/左下/右下
    3. 拼接后随机crop到目标尺寸

    Args:
        input_size: (H, W) 输出尺寸
        scale_range: (min, max) 缩放范围
        center_ratio: 中心偏移范围比例
    """

    def __init__(self, input_size=(640, 640), scale_range=(0.5, 1.5), center_ratio=0.5):
        self.input_size = input_size
        self.scale_range = scale_range
        self.center_ratio = center_ratio

    def __call__(self, dataset, idx):
        import math
        hs, ws = self.input_size
        # 随机取4张图
        indices = [idx] + [random.randint(0, len(dataset) - 1) for _ in range(3)]
        imgs, boxes_list, labels_list = [], [], []

        for i in indices:
            img, boxes, labels = dataset[i]
            img = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            imgs.append(img)
            boxes_list.append(boxes.numpy())
            labels_list.append(labels.numpy())

        # 中心点随机偏移
        yc, xc = int(random.uniform(ws * self.center_ratio, ws * (1 - self.center_ratio))), \
                 int(random.uniform(hs * self.center_ratio, hs * (1 - self.center_ratio)))

        # 缩放4张图
        scales = [random.uniform(*self.scale_range) for _ in range(4)]
        result_img = np.full((ws * 2, hs * 2, 3), 114, dtype=np.uint8)
        result_boxes, result_labels = [], []

        for i, (img, scale) in enumerate(zip(imgs, scales)):
            h, w = img.shape[:2]
            new_h, new_w = int(h * scale), int(w * scale)
            img_resized = cv2.resize(img, (new_w, new_h))

            placements = [
                (0, 0, xc, yc),
                (xc, 0, ws * 2, yc),
                (0, yc, xc, hs * 2),
                (xc, yc, ws * 2, hs * 2),
            ]
            # 截断放不下的大图
            x1_p, y1_p, x2_p, y2_p = placements[i]
            if new_w > x2_p - x1_p: new_w = x2_p - x1_p
            if new_h > y2_p - y1_p: new_h = y2_p - y1_p
            img_resized = cv2.resize(img, (new_w, new_h))
            result_img[y1_p:y1_p+new_h, x1_p:x1_p+new_w] = img_resized

            # 转换box坐标
            boxes = boxes_list[i].copy()
            if len(boxes) > 0:
                boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + x1_p
                boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + y1_p
                result_boxes.append(boxes)
                result_labels.append(labels_list[i])

        # 随机crop到目标尺寸
        if len(result_boxes) > 0:
            result_boxes = np.vstack(result_boxes)
            result_labels = np.concatenate(result_labels)
        else:
            result_boxes = np.zeros((0, 4), dtype=np.float32)
            result_labels = np.zeros((0,), dtype=np.int64)

        # crop
        x1 = random.randint(0, ws)
        y1 = random.randint(0, hs)
        result_img = result_img[y1:y1+hs, x1:x1+ws]

        if len(result_boxes) > 0:
            result_boxes[:, [0, 2]] -= x1
            result_boxes[:, [1, 3]] -= y1
            result_boxes = np.clip(result_boxes, 0, ws)

        return result_img, result_boxes, result_labels


class MixUpAugment:
    """MixUp 数据增强 — 两张图按比例混合

    Args:
        alpha: Beta分布参数 (默认 0.5)
    """

    def __init__(self, alpha=0.5):
        self.alpha = alpha

    def __call__(self, img1, boxes1, labels1, img2, boxes2, labels2):
        lam = np.random.beta(self.alpha, self.alpha)
        img = (lam * img1 + (1 - lam) * img2).astype(np.uint8)
        boxes = np.vstack([boxes1, boxes2])
        labels = np.concatenate([labels1, labels2])
        return img, boxes, labels


class TrainTransform:
    """训练数据增强管线

    Args:
        input_size: (H, W) 输入尺寸
        hsv_h: HSV-H 扰动幅度 (默认 0.015)
        hsv_s: HSV-S 扰动幅度 (默认 0.7)
        hsv_v: HSV-V 扰动幅度 (默认 0.4)
        degrees: 旋转角度 (默认 10.0)
        translate: 平移比例 (默认 0.2)
        scale: 缩放比例 (默认 0.5)
        shear: 剪切角度 (默认 2.0)
        flip_prob: 翻转概率 (默认 0.5)
    """

    def __init__(self, input_size=(640, 640),
                 hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
                 degrees=10.0, translate=0.2, scale=0.5,
                 shear=2.0, flip_prob=0.5):
        self.input_size = input_size
        self.hsv_h = hsv_h
        self.hsv_s = hsv_s
        self.hsv_v = hsv_v
        self.degrees = degrees
        self.translate = translate
        self.scale = scale
        self.shear = shear
        self.flip_prob = flip_prob

    def _hsv_augment(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] += random.uniform(-self.hsv_h, self.hsv_h) * 360
        hsv[..., 1] *= random.uniform(1 - self.hsv_s, 1 + self.hsv_s)
        hsv[..., 2] *= random.uniform(1 - self.hsv_v, 1 + self.hsv_v)
        hsv = hsv.clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    def _affine(self, img, boxes, labels):
        h, w = img.shape[:2]
        target_h, target_w = self.input_size

        # 构建仿射变换矩阵
        center = (w / 2, h / 2)
        angle = random.uniform(-self.degrees, self.degrees)
        scale = random.uniform(1 - self.scale, 1 + self.scale)
        shear_x = random.uniform(-self.shear, self.shear)
        shear_y = random.uniform(-self.shear, self.shear)

        tx = random.uniform(-self.translate, self.translate) * target_w
        ty = random.uniform(-self.translate, self.translate) * target_h

        mat = cv2.getRotationMatrix2D(center, angle, scale)
        mat[:, 2] += [tx, ty]
        img = cv2.warpAffine(img, mat, (target_w, target_h), borderValue=(114, 114, 114))

        if len(boxes) > 0:
            # 变换box
            ones = np.ones((len(boxes), 1))
            points = np.hstack([
                boxes[:, [0, 1]], boxes[:, [2, 1]],
                boxes[:, [2, 3]], boxes[:, [0, 3]], ones
            ]).reshape(-1, 3)  # (N*4, 3)
            transformed = points @ mat.T
            transformed = transformed.reshape(-1, 4, 2)
            xmin = transformed[:, :, 0].min(1)
            xmax = transformed[:, :, 0].max(1)
            ymin = transformed[:, :, 1].min(1)
            ymax = transformed[:, :, 1].max(1)
            boxes = np.stack([xmin, ymin, xmax, ymax], axis=1)
            boxes = np.clip(boxes, 0, target_w)

        return img, boxes, labels

    def __call__(self, img, boxes, labels, input_size=None):
        h, w = img.shape[:2]
        # 先将图像缩放到接近目标尺寸
        scale = min(self.input_size[0] / h, self.input_size[1] / w)
        if scale != 1:
            nh, nw = int(h * scale), int(w * scale)
            img = cv2.resize(img, (nw, nh))
            if len(boxes) > 0:
                boxes[:, [0, 2]] *= scale
                boxes[:, [1, 3]] *= scale

        # HSV 增强
        img = self._hsv_augment(img)

        # 仿射变换 (含letterbox)
        img, boxes, labels = self._affine(img, boxes, labels)

        # 翻转
        if random.random() < self.flip_prob:
            img = img[:, ::-1]
            if len(boxes) > 0:
                boxes[:, [0, 2]] = self.input_size[1] - boxes[:, [2, 0]]

        # 归一化
        img = img.astype(np.float32) / 255.0
        return img, boxes, labels


class ValTransform:
    """验证数据预处理 — 简单的letterbox + 归一化

    Args:
        input_size: (H, W) 输入尺寸
    """

    def __init__(self, input_size=(640, 640)):
        self.input_size = input_size

    def __call__(self, img, boxes=None, labels=None, input_size=None):
        h, w = img.shape[:2]
        target_h, target_w = self.input_size
        scale = min(target_h / h, target_w / w)
        nh, nw = int(h * scale), int(w * scale)
        img = cv2.resize(img, (nw, nh))
        dw, dh = (target_w - nw) // 2, (target_h - nh) // 2
        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        canvas[dh:dh+nh, dw:dw+nw] = img
        img = canvas.astype(np.float32) / 255.0

        if boxes is not None and len(boxes) > 0:
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + dw
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + dh
            boxes = np.clip(boxes, 0, target_w)
        return img, boxes, labels
