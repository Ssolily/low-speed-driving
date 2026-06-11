"""CULane 车道线检测数据集加载器

CULane 格式:
  图像: driver_xxx_xxx/xxxxxx.jpg (原始 590×1640)
  标注: driver_xxx_xxx/xxxxxx.lines.txt
    每行一条车道线: x1 y1 x2 y2 x3 y3 ...
    (交替排列的坐标点, 图像坐标系)

编码为逐行标签:
  输入 320×800 → backbone stride=8 → 特征图 40×100
  对每个行索引 i (0~39):
    - 找出该行上所有车道点的 x 坐标
    - 编码为 GT 置信度 + GT x 坐标
"""

import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class CULaneDataset(Dataset):
    """CULane 车道线检测数据集

    Args:
        img_dir: 图像目录
        ann_dir: 标注 (.lines.txt) 目录
        input_size: (H, W) 输入尺寸 (默认 320×800)
        feat_size: (H_feat, W_feat) 特征图尺寸 (默认 40×100)
        is_train: 训练模式 (启用增强)
        transforms: 可选自定义增强
    """

    def __init__(self, img_dir, ann_dir, input_size=(320, 800),
                 feat_size=(40, 100), is_train=True, transforms=None):
        super().__init__()
        self.img_dir = Path(img_dir)
        self.ann_dir = Path(ann_dir)
        self.input_size = input_size
        self.feat_size = feat_size
        self.is_train = is_train
        self.transforms = transforms

        # 收集所有标注文件 (.lines.txt)
        self.ann_files = []
        if self.ann_dir.exists():
            for f in sorted(self.ann_dir.rglob("*.lines.txt")):
                self.ann_files.append(str(f))

        # 也尝试从 img_dir 同级找标注
        if len(self.ann_files) == 0:
            # 尝试: img_dir/../annotations/... 结构
            alt_ann = self.img_dir.parent / "annotations"
            if alt_ann.exists():
                for f in sorted(alt_ann.rglob("*.lines.txt")):
                    self.ann_files.append(str(f))

        # 如果仍未找到, 从图像目录推断
        if len(self.ann_files) == 0:
            for f in sorted(self.img_dir.rglob("*.jpg")):
                ann_path = self.ann_dir / str(f.relative_to(self.img_dir)).replace(".jpg", ".lines.txt")
                if ann_path.exists():
                    self.ann_files.append(str(ann_path))

        print(f"  CULane: {len(self.ann_files)} annotations found ({'train' if is_train else 'val'})")

    def __len__(self):
        return len(self.ann_files)

    def _load_image(self, ann_path):
        """根据标注路径找到对应图像"""
        ann_path = Path(ann_path)
        # 尝试多种可能的图像路径
        candidates = [
            ann_path.with_suffix(".jpg"),
            self.img_dir / str(ann_path.relative_to(self.ann_dir)).replace(".lines.txt", ".jpg"),
        ]
        # 尝试移除 .lines 后缀
        stem = ann_path.stem.replace(".lines", "")
        candidates.append(ann_path.with_name(stem + ".jpg"))

        for p in candidates:
            if p.exists():
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is not None:
                    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        raise FileNotFoundError(f"Cannot find image for annotation: {ann_path}")

    def _parse_annotation(self, ann_path):
        """解析 CULane .lines.txt 标注

        Returns:
            lanes: list of list of (x, y) tuples
        """
        lanes = []
        with open(ann_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                tokens = list(map(float, line.split()))
                points = [(tokens[i], tokens[i + 1]) for i in range(0, len(tokens), 2)]
                # 过滤无效点
                points = [(x, y) for x, y in points if x > 0 and y > 0]
                if len(points) >= 2:
                    lanes.append(points)
        return lanes

    def _encode_row_labels(self, lanes, img_h, img_w):
        """将车道线编码为逐行标签

        对每行:
          - conf_gt[r]: 1 如果该行有车道点, 否则 0
          - x_gt[r]: 车道点 x 坐标, 归一化 [0, 1]

        Args:
            lanes: list of list of (x, y) 车道线点
            img_h, img_w: 原始图像尺寸

        Returns:
            conf_gt: (H_feat, W_feat) 二进制标签
            x_gt: (H_feat, W_feat) x 坐标回归目标, 不在车道线上时填充 0
        """
        H_feat, W_feat = self.feat_size
        conf_gt = np.zeros((H_feat, W_feat), dtype=np.float32)
        x_gt = np.zeros((H_feat, W_feat), dtype=np.float32)

        # 对每条车道线, 计算每行对应的 x 坐标
        for lane in lanes:
            lane = np.array(lane)  # (N, 2)
            if len(lane) < 2:
                continue

            for r in range(H_feat):
                # 该行对应的图像 y 坐标
                y_img = (r + 0.5) / H_feat * img_h

                # 找到在该行附近的点
                y_diffs = np.abs(lane[:, 1] - y_img)
                min_idx = np.argmin(y_diffs)
                min_diff = y_diffs[min_idx]

                # 如果距离小于阈值, 认为该行有车道点
                if min_diff < img_h / H_feat:
                    x_lane = lane[min_idx, 0]
                    # 归一化 x 到 [0, 1]
                    x_norm = x_lane / img_w
                    # 计算在特征图上的列位置
                    col = int(x_norm * W_feat)
                    col = np.clip(col, 0, W_feat - 1)

                    conf_gt[r, col] = 1.0
                    x_gt[r, col] = x_norm

        return conf_gt, x_gt

    def _train_augment(self, img, lanes):
        """训练数据增强 (应用于图像和车道线)"""
        h, w = img.shape[:2]
        target_h, target_w = self.input_size

        # 1. 随机旋转
        angle = random.uniform(-5, 5)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=(114, 114, 114))
        # 变换车道线点
        new_lanes = []
        for lane in lanes:
            pts = np.array(lane)
            ones = np.ones((len(pts), 1))
            pts_h = np.hstack([pts, ones])
            transformed = pts_h @ M.T
            new_lanes.append(transformed.tolist())
        lanes = [l for l in new_lanes if len(l) >= 2]

        # 2. 缩放 + letterbox
        scale = random.uniform(0.6, 1.4)
        new_h, new_w = int(h * scale), int(w * scale)
        img = cv2.resize(img, (new_w, new_h))

        # scale lanes
        for i, lane in enumerate(lanes):
            lanes[i] = [(x * scale, y * scale) for x, y in lane]

        # letterbox 填充
        scale2 = min(target_h / new_h, target_w / new_w)
        nh, nw = int(new_h * scale2), int(new_w * scale2)
        img = cv2.resize(img, (nw, nh))
        # scale lanes again
        for i, lane in enumerate(lanes):
            lanes[i] = [(x * scale2, y * scale2) for x, y in lane]

        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        dw, dh = (target_w - nw) // 2, (target_h - nh) // 2
        canvas[dh:dh + nh, dw:dw + nw] = img
        img = canvas
        for i, lane in enumerate(lanes):
            lanes[i] = [(x + dw, y + dh) for x, y in lane]

        # 3. 随机水平翻转
        if random.random() < 0.5:
            img = img[:, ::-1]
            for i, lane in enumerate(lanes):
                lanes[i] = [(target_w - x, y) for x, y in lane]

        # 4. 颜色抖动
        if random.random() < 0.3:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 0] += random.uniform(-10, 10)
            hsv[..., 1] *= random.uniform(0.8, 1.2)
            hsv[..., 2] *= random.uniform(0.8, 1.2)
            hsv = hsv.clip(0, 255).astype(np.uint8)
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

        return img, lanes

    def __getitem__(self, idx):
        ann_path = self.ann_files[idx]
        img = self._load_image(ann_path)
        h, w = img.shape[:2]
        lanes = self._parse_annotation(ann_path)

        if self.is_train:
            img, lanes = self._train_augment(img, lanes)
        else:
            # 验证: 简单 resize + letterbox
            target_h, target_w = self.input_size
            scale = min(target_h / h, target_w / w)
            nh, nw = int(h * scale), int(w * scale)
            img = cv2.resize(img, (nw, nh))
            for i, lane in enumerate(lanes):
                lanes[i] = [(x * scale, y * scale) for x, y in lane]
            canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
            dw, dh = (target_w - nw) // 2, (target_h - nh) // 2
            canvas[dh:dh + nh, dw:dw + nw] = img
            img = canvas
            for i, lane in enumerate(lanes):
                lanes[i] = [(x + dw, y + dh) for x, y in lane]

        # 编码为逐行标签
        target_h, target_w = self.input_size
        conf_gt, x_gt = self._encode_row_labels(lanes, target_h, target_w)

        # 归一化图像
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).float()

        return {
            "image": img,
            "conf_gt": torch.from_numpy(conf_gt),
            "x_gt": torch.from_numpy(x_gt),
        }


def culane_collate_fn(batch):
    """CULane 数据集的 collate 函数"""
    images = torch.stack([b["image"] for b in batch])
    conf_gt = torch.stack([b["conf_gt"] for b in batch])
    x_gt = torch.stack([b["x_gt"] for b in batch])

    return {
        "image": images,
        "conf_gt": conf_gt,
        "x_gt": x_gt,
    }
