"""占用网格网络数据集加载器

数据格式:
  图像: *.jpg / *.png (前视 RGB, 640×640)
  伪标签: *_pseudo.pt (torch save, dict)
    occ_3d: (1, 1, Z=8, H=100, W=150)
    occ_2d: (1, 1, H=100, W=150)
    drivable: (1, 3, H=100, W=150)

数据目录结构:
  data/pseudo_labels/
    train/
      image1.jpg
      image1_pseudo.pt
      image2.jpg
      image2_pseudo.pt
      ...
    val/
      ...
"""

import os
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class OccupancyPseudoDataset(Dataset):
    """占用网格伪标签数据集

    从伪标签目录加载图像 + 对应伪标签

    Args:
        data_dir: 伪标签数据目录
        input_size: (H, W) 输入图像尺寸 (默认 640×640)
        is_train: 训练模式 (启用增强)
    """

    def __init__(self, data_dir, input_size=(640, 640), is_train=True):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.input_size = input_size
        self.is_train = is_train

        # 收集所有图像-标签对
        self.samples = []
        pseudo_files = sorted(self.data_dir.glob("*_pseudo.pt"))

        for pf in pseudo_files:
            # 查找对应图像
            stem = pf.stem.replace("_pseudo", "")
            img_candidates = [
                self.data_dir / f"{stem}.jpg",
                self.data_dir / f"{stem}.jpeg",
                self.data_dir / f"{stem}.png",
                self.data_dir / f"{stem}.bmp",
            ]
            for img_path in img_candidates:
                if img_path.exists():
                    self.samples.append((str(img_path), str(pf)))
                    break

        print(f"  OccupancyDataset: {len(self.samples)} samples ({'train' if is_train else 'val'})")

    def __len__(self):
        return len(self.samples)

    def _load_image(self, img_path):
        """加载并预处理图像"""
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Cannot load: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        # 缩放 + letterbox 到目标尺寸
        target_h, target_w = self.input_size
        scale = min(target_h / h, target_w / w)
        nh, nw = int(h * scale), int(w * scale)
        img = cv2.resize(img, (nw, nh))

        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        dw, dh = (target_w - nw) // 2, (target_h - nh) // 2
        canvas[dh:dh + nh, dw:dw + nw] = img
        img = canvas

        # 训练增强: 颜色抖动
        if self.is_train:
            if np.random.random() < 0.3:
                hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
                hsv[..., 0] += np.random.uniform(-10, 10)
                hsv[..., 1] *= np.random.uniform(0.8, 1.2)
                hsv[..., 2] *= np.random.uniform(0.8, 1.2)
                hsv = hsv.clip(0, 255).astype(np.uint8)
                img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

        # 归一化
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        return img

    def _load_pseudo_label(self, label_path):
        """加载伪标签

        Returns:
            label: dict
                occ_3d: (1, 1, Z, H, W) 3D 占用 GT
                occ_2d: (1, 1, H, W) 2D 占用 GT
                drivable: (1, 3, H, W) 可行驶 GT
        """
        label = torch.load(label_path, map_location="cpu")

        # 确保 batch 维度一致
        for key in ["occ_3d", "occ_2d", "drivable"]:
            if key in label and label[key].dim() == 4:
                label[key] = label[key].unsqueeze(0)

        return label

    def __getitem__(self, idx):
        img_path, label_path = self.samples[idx]

        # 加载图像
        image = self._load_image(img_path)

        # 加载伪标签
        label = self._load_pseudo_label(label_path)

        return {
            "image": image,
            "occ_3d": label["occ_3d"].squeeze(0),      # (1, Z, H, W)
            "occ_2d": label["occ_2d"].squeeze(0),      # (1, H, W)
            "drivable": label["drivable"].squeeze(0),   # (3, H, W)
        }


def occ_collate_fn(batch):
    """占用网格数据集 collate 函数"""
    images = torch.stack([b["image"] for b in batch])
    occ_3d = torch.stack([b["occ_3d"] for b in batch])
    occ_2d = torch.stack([b["occ_2d"] for b in batch])
    drivable = torch.stack([b["drivable"] for b in batch])

    return {
        "image": images,
        "occ_3d": occ_3d,
        "occ_2d": occ_2d,
        "drivable": drivable,
    }
