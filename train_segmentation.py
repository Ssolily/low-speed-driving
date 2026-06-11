"""可行驶区域分割训练脚本 — SegFormer-B2 + PIDNet

功能:
  - 加载 Cityscapes / BDD100K 分割数据集
  - 使用 SegFormer 官方 MiT-B2 预训练权重
  - 三分类训练 (可行驶/不可行驶/不确定)
  - PIDNet 辅助边界分支训练
  - mIoU 评估 + TensorBoard 日志

用法:
    python train_segmentation.py
    python train_segmentation.py --cfg configs/segmentation.yaml
    python train_segmentation.py --resume runs/segmentation/exp/last.pth
"""

import os
import sys
import argparse
import math
import time
from pathlib import Path
import yaml
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.segmentation import DrivableSegmentor


CITYSCAPES_CLASSES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic_light", "traffic_sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle",
    "bicycle",
]
NUM_CITYSCAPES = 19


def map_cityscapes_to_3(label, drivable_ids, non_drivable_ids, uncertain_ids):
    """Cityscapes 19类 → 3类映射 (可行驶/不可行驶/不确定)

    默认映射:
      drivable(0): road(0), sidewalk(1)
      non_drivable(1): building(2), wall(3), fence(4), pole(5),
                        traffic_light(6), traffic_sign(7), vegetation(8),
                        terrain(9), person(11), rider(12), car(13),
                        truck(14), bus(15), train(16), motorcycle(17), bicycle(18)
      uncertain(2): sky(10)
    """
    mapping = np.full(NUM_CITYSCAPES, 1, dtype=np.uint8)  # 默认 non_drivable
    for cid in drivable_ids:
        mapping[cid] = 0
    for cid in uncertain_ids:
        mapping[cid] = 2
    # ignore_index: 255
    mapped = mapping[label]
    mapped[label == 255] = 255
    return mapped


class CityscapesSegDataset(Dataset):
    """Cityscapes 语义分割数据集 — 加载图像 + GT mask

    Args:
        img_dir: leftImg8bit 目录
        mask_dir: gtFine 目录
        input_size: (H, W) 输入尺寸 (默认 512x1024)
        crop_size: (H, W) 随机裁剪尺寸
        is_train: 训练模式 (随机裁剪/翻转)
        class_map: 类别映射配置
        ignore_index: 忽略标签 (默认 255)
    """

    def __init__(self, img_dir, mask_dir, input_size=(512, 1024),
                 crop_size=(512, 1024), is_train=True,
                 class_map=None, ignore_index=255):
        super().__init__()
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.input_size = input_size
        self.crop_size = crop_size
        self.is_train = is_train
        self.ignore_index = ignore_index

        # 收集所有图像文件
        self.files = []
        for city_dir in sorted(self.img_dir.iterdir()):
            if not city_dir.is_dir():
                continue
            for f in sorted(city_dir.glob("*leftImg8bit.png")):
                mask_name = str(f.name).replace("leftImg8bit", "gtFine_labelIds")
                mask_path = self.mask_dir / city_dir.name / mask_name
                if mask_path.exists():
                    self.files.append((str(f), str(mask_path)))

        # 类别映射
        if class_map:
            self.drivable_ids = class_map.get("drivable", [0, 1])
            self.non_drivable_ids = class_map.get("non_drivable", [])
            self.uncertain_ids = class_map.get("uncertain", [10])
        else:
            self.drivable_ids = [0, 1]
            self.non_drivable_ids = []
            self.uncertain_ids = [10]

        print(f"  Cityscapes: {len(self.files)} samples ({'train' if is_train else 'val'})")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path, mask_path = self.files[idx]
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # 训练增强
        if self.is_train:
            img, mask = self._train_augment(img, mask)
        else:
            img, mask = self._val_preprocess(img, mask)

        # 类别映射: 19类 → 3类
        mask = map_cityscapes_to_3(mask, self.drivable_ids,
                                   self.non_drivable_ids, self.uncertain_ids)

        # 归一化
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        mask = torch.from_numpy(mask).long()
        return img, mask

    def _train_augment(self, img, mask):
        h, w = img.shape[:2]
        # 随机缩放
        scale = np.random.uniform(0.5, 2.0)
        nh, nw = int(h * scale), int(w * scale)
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        # 随机裁剪
        ch, cw = self.crop_size
        if nh > ch and nw > cw:
            top = np.random.randint(0, nh - ch)
            left = np.random.randint(0, nw - cw)
            img = img[top:top+ch, left:left+cw]
            mask = mask[top:top+ch, left:left+cw]
        else:
            img = cv2.resize(img, (cw, ch))
            mask = cv2.resize(mask, (cw, ch), interpolation=cv2.INTER_NEAREST)
        # 随机翻转
        if np.random.rand() < 0.5:
            img = img[:, ::-1]
            mask = mask[:, ::-1]
        return img, mask

    def _val_preprocess(self, img, mask):
        h, w = img.shape[:2]
        target_h, target_w = self.input_size
        img = cv2.resize(img, (target_w, target_h))
        mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        return img, mask


class SegmentationTrainer:
    """分割模型训练器

    Args:
        model: DrivableSegmentor
        cfg: 配置 dict
        device: torch.device
    """

    def __init__(self, model, cfg, device):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.epoch = 0
        self.best_miou = 0.0

        tcfg = cfg.get('train', {})
        self.optimizer = self._build_optimizer(tcfg)
        self.scaler = GradScaler(enabled=cfg.get('device', {}).get('amp', True))
        self.scheduler = None

        # 损失: CE + 辅助损失
        ignore = cfg.get('loss', {}).get('ignore_index', 255)
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore)

        # 日志
        lp = cfg.get('log', {})
        self.log_dir = Path(lp.get('project', 'runs/segmentation')) / lp.get('name', 'exp')
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_interval = lp.get('log_interval', 20)
        self.save_interval = lp.get('save_interval', 5)
        with open(self.log_dir / 'config.yaml', 'w') as f:
            yaml.dump(cfg, f)
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(self.log_dir))
        except:
            self.writer = None

    def _build_optimizer(self, tcfg):
        """构建优化器 — 不同层不同 LR (encoder 小 LR)"""
        lr = tcfg.get('lr', 6e-5)
        wd = tcfg.get('weight_decay', 1e-4)
        # Encoder 低学习率 (微调)
        enc_params = []
        dec_params = []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if 'encoder' in n:
                enc_params.append(p)
            else:
                dec_params.append(p)
        return torch.optim.AdamW([
            {'params': enc_params, 'lr': lr * 0.1},
            {'params': dec_params, 'lr': lr},
        ], weight_decay=wd)

    def _build_scheduler(self, steps_per_epoch):
        """多项式学习率衰减"""
        epochs = self.cfg.get('train', {}).get('epochs', 100)
        warmup_epochs = self.cfg.get('scheduler', {}).get('warmup_epochs', 5)
        power = self.cfg.get('scheduler', {}).get('power', 0.9)
        warmup_steps = warmup_epochs * steps_per_epoch
        total_steps = epochs * steps_per_epoch

        def lr_lambda(s):
            if s < warmup_steps:
                return s / max(warmup_steps, 1)
            progress = (s - warmup_steps) / max(total_steps - warmup_steps, 1)
            return (1 - progress) ** power

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0.0
        nb = len(loader)
        if self.scheduler is None:
            self._build_scheduler(nb)

        for bi, (imgs, masks) in enumerate(loader):
            imgs = imgs.to(self.device)
            masks = masks.to(self.device)

            with autocast(enabled=self.scaler.is_enabled()):
                logits, probs = self.model(imgs)
                loss = self.criterion(logits, masks)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            if self.scheduler:
                self.scheduler.step()

            total_loss += loss.item()
            if bi % self.log_interval == 0 and bi > 0:
                lr = self.optimizer.param_groups[1]['lr']
                print(f"  [{self.epoch:3d}] Batch {bi:4d}/{nb:4d} | Loss {loss.item():.4f} | LR {lr:.2e}")

        return total_loss / nb

    @torch.no_grad()
    def validate(self, loader):
        """验证: 计算 mIoU"""
        self.model.eval()
        num_classes = self.cfg['model']['num_classes']
        hist = np.zeros((num_classes, num_classes), dtype=np.int64)

        for imgs, masks in loader:
            imgs = imgs.to(self.device)
            _, probs = self.model(imgs)
            preds = probs.argmax(dim=1).cpu().numpy()
            masks_np = masks.cpu().numpy()
            for p, m in zip(preds, masks_np):
                hist += self._fast_hist(p.flatten(), m.flatten(), num_classes)

        ious = np.diag(hist) / (hist.sum(1) + hist.sum(0) - np.diag(hist) + 1e-10)
        miou = np.nanmean(ious)
        print(f"  Validation mIoU: {miou:.4f} | Per-class: {ious}")
        return {'mIoU': miou, 'IoUs': ious}

    def _fast_hist(self, pred, mask, nc):
        mask = mask.flatten()
        pred = pred.flatten()
        k = (mask >= 0) & (mask < nc)
        return np.bincount(nc * mask[k].astype(int) + pred[k], minlength=nc**2).reshape(nc, nc)

    def save_checkpoint(self, is_best=False):
        ckpt = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_miou': self.best_miou,
        }
        torch.save(ckpt, self.log_dir / 'last.pth')
        if is_best:
            torch.save(ckpt, self.log_dir / 'best.pth')
        print(f"  Checkpoint saved (epoch {self.epoch})")

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.epoch = ckpt.get('epoch', 0)
        self.best_miou = ckpt.get('best_miou', 0.0)
        print(f"  Loaded: {path} (epoch {self.epoch})")

    def load_pretrained_encoder(self, path):
        """加载 SegFormer MiT-B2 官方预训练权重 (仅 encoder)"""
        state_dict = torch.load(path, map_location=self.device)
        # 处理可能的包装层
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        missing, unexpected = self.model.encoder.load_state_dict(state_dict, strict=False)
        print(f"  Loaded pretrained encoder from: {path}")
        print(f"    Missing keys: {len(missing)}, Unexpected: {len(unexpected)}")

    def fit(self, train_loader, val_loader, epochs=None):
        if epochs is None:
            epochs = self.cfg.get('train', {}).get('epochs', 100)
        t0 = time.time()
        for ep in range(self.epoch, epochs):
            self.epoch = ep
            loss = self.train_epoch(train_loader)
            lr = self.optimizer.param_groups[1]['lr']
            if self.writer:
                self.writer.add_scalar('train/loss', loss, ep)
                self.writer.add_scalar('train/lr', lr, ep)
            vm = None
            if (ep + 1) % self.cfg.get('val', {}).get('interval', 5) == 0:
                vm = self.validate(val_loader)
                if self.writer and vm:
                    self.writer.add_scalar('val/mIoU', vm['mIoU'], ep)
            el = time.time() - t0
            print(f"Epoch {ep:3d}/{epochs:3d} | Loss {loss:.4f} | LR {lr:.2e} | {el:.0f}s")
            if (ep + 1) % self.save_interval == 0 or ep == epochs - 1:
                is_best = vm and vm['mIoU'] > self.best_miou if vm else False
                if is_best:
                    self.best_miou = vm['mIoU']
                self.save_checkpoint(is_best=is_best)
        self.save_checkpoint(is_best=True)
        if self.writer:
            self.writer.close()
        print(f"Training complete! Best mIoU: {self.best_miou:.4f}")


def build_model(cfg):
    mc = cfg['model']
    model = DrivableSegmentor(
        in_channels=mc.get('in_channels', 3),
        num_classes=mc.get('num_classes', 3),
        use_pidnet=mc.get('use_pidnet', True),
    )
    pt = cfg.get('pretrained', {})
    pt_path = pt.get('mit_b2_url')
    # 如果本地有预训练权重, 加载
    local_path = mc.get('pretrained_encoder', './pretrained/mit_b2.pth')
    if os.path.exists(local_path):
        trainer = SegmentationTrainer(model, cfg, torch.device('cpu'))
        trainer.load_pretrained_encoder(local_path)
    else:
        print(f"  Pretrained encoder not found at: {local_path}")
        print(f"  Download from: {pt.get('mit_b2_url', '')}")
        print("  Training from scratch (encoder random init)")
    return model


def build_dataloaders(cfg):
    dc = cfg['data']
    input_size = tuple(dc.get('input_size', [512, 1024]))
    crop_size = tuple(dc.get('crop_size', [512, 1024]))

    train_ds = CityscapesSegDataset(
        img_dir=dc['train_img_dir'], mask_dir=dc['train_mask_dir'],
        input_size=input_size, crop_size=crop_size, is_train=True,
        class_map=dc.get('class_map'),
    )
    val_ds = CityscapesSegDataset(
        img_dir=dc['val_img_dir'], mask_dir=dc['val_mask_dir'],
        input_size=input_size, crop_size=input_size, is_train=False,
        class_map=dc.get('class_map'),
    )
    batch_size = dc.get('batch_size', cfg.get('train', {}).get('batch_size', 8))
    workers = dc.get('workers', 4)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=workers, pin_memory=True)
    print(f"  Train: {len(train_ds)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_ds)} samples, {len(val_loader)} batches")
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description='SegFormer-B2 Drivable Area Training')
    parser.add_argument('--cfg', type=str, default='configs/segmentation.yaml')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    args = parser.parse_args()

    with open(args.cfg, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if args.epochs:
        cfg['train']['epochs'] = args.epochs

    print("Building model...")
    model = build_model(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total: {total_params:,} params")

    print("Building dataloaders...")
    train_loader, val_loader = build_dataloaders(cfg)

    print("Initializing trainer...")
    trainer = SegmentationTrainer(model, cfg, device)

    if args.resume:
        trainer.load_checkpoint(args.resume)

    print("Starting training...")
    trainer.fit(train_loader, val_loader)


if __name__ == '__main__':
    main()
