"""目标检测数据集加载器

支持:
  - COCO 格式: 标准 JSON 标注
  - BDD100K 格式: 自动驾驶场景数据集
"""

import os
import json
import random
import torch
from torch.utils.data import Dataset
import cv2
import numpy as np


class COCODataset(Dataset):
    """COCO 格式目标检测数据集

    Args:
        img_dir: 图像目录
        ann_file: JSON 标注文件路径
        input_size: (H, W) 输入尺寸
        transforms: 数据增强函数
        cache_images: 是否缓存图像到内存
    """

    def __init__(self, img_dir, ann_file, input_size=(640, 640),
                 transforms=None, cache_images=False):
        super().__init__()
        self.img_dir = img_dir
        self.input_size = input_size
        self.transforms = transforms
        self.cache_images = cache_images
        self._cache = {}

        with open(ann_file, 'r') as f:
            self.data = json.load(f)

        # 构建图像ID->标注映射
        self.img_ids = [img['id'] for img in self.data['images']]
        self.img_info = {img['id']: img for img in self.data['images']}
        self.cat_ids = {cat['id']: i for i, cat in enumerate(self.data['categories'])}

        # 构建标注索引
        self.anns = {}
        for ann in self.data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.anns:
                self.anns[img_id] = []
            self.anns[img_id].append(ann)

    def __len__(self):
        return len(self.img_ids)

    def _load_image(self, idx):
        img_id = self.img_ids[idx]
        if img_id in self._cache:
            return self._cache[img_id].copy()
        info = self.img_info[img_id]
        path = os.path.join(self.img_dir, info['file_name'])
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.cache_images:
            self._cache[img_id] = img.copy()
        return img

    def _load_annotations(self, idx):
        img_id = self.img_ids[idx]
        info = self.img_info[img_id]
        oh, ow = info['height'], info['width']
        boxes, labels = [], []
        for ann in self.anns.get(img_id, []):
            x, y, w, h = ann['bbox']
            x1, y1 = x, y
            x2, y2 = x + w, y + h
            boxes.append([x1, y1, x2, y2])
            labels.append(self.cat_ids[ann['category_id']])
        if len(boxes) == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        boxes = np.array(boxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)
        return boxes, labels

    def __getitem__(self, idx):
        img = self._load_image(idx)
        boxes, labels = self._load_annotations(idx)

        if self.transforms is not None:
            img, boxes, labels = self.transforms(img, boxes, labels, self.input_size)
        else:
            # 默认: resize + normalize
            h, w = img.shape[:2]
            scale = min(self.input_size[0] / h, self.input_size[1] / w)
            nh, nw = int(h * scale), int(w * scale)
            img = cv2.resize(img, (nw, nh))
            dw, dh = (self.input_size[1] - nw) // 2, (self.input_size[0] - nh) // 2
            canvas = np.full((self.input_size[0], self.input_size[1], 3), 114, dtype=np.uint8)
            canvas[dh:dh+nh, dw:dw+nw] = img
            img = canvas.astype(np.float32) / 255.0
            if len(boxes) > 0:
                boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + dw
                boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + dh
                boxes = np.clip(boxes, 0, self.input_size[1])

        img = torch.from_numpy(img).permute(2, 0, 1).float()
        boxes = torch.from_numpy(boxes).float()
        labels = torch.from_numpy(labels).long()
        return img, boxes, labels


class BDD100KDataset(COCODataset):
    """BDD100K 自动驾驶数据集

    与 COCODataset 共享相同接口, 支持加载 BDD100K 的 10 类目标。
    """
    BDD100K_CATEGORIES = [
        'pedestrian', 'rider', 'car', 'truck', 'bus', 'train',
        'motorcycle', 'bicycle', 'traffic_light', 'traffic_sign',
    ]

    def __init__(self, img_dir, ann_file, input_size=(640, 640),
                 transforms=None, cache_images=False):
        super().__init__(img_dir, ann_file, input_size, transforms, cache_images)


class DetectionDataset(Dataset):
    """通用检测数据集包装器 — 支持COCO/BDD100K/YOLO格式

    Args:
        data_root: 数据集根目录
        ann_file: 标注文件路径
        img_dir: 图像目录
        format: 数据格式 ('coco', 'bdd100k', 'yolo')
        input_size: 输入尺寸
        transforms: 数据增强
    """

    FORMAT_MAP = {
        'coco': COCODataset,
        'bdd100k': BDD100KDataset,
    }

    def __init__(self, data_root, ann_file, img_dir, format='coco',
                 input_size=(640, 640), transforms=None, cache_images=False):
        super().__init__()
        cls = self.FORMAT_MAP.get(format, COCODataset)
        self.dataset = cls(
            img_dir=os.path.join(data_root, img_dir),
            ann_file=os.path.join(data_root, ann_file),
            input_size=input_size,
            transforms=transforms,
            cache_images=cache_images,
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]
