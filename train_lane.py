#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CondLaneNet 车道线检测训练脚本 — CULane 数据集

功能:
  - 加载 CULane 车道线数据集
  - CondLaneNet 条件卷积 + 逐行提议训练
  - 分类损失 (BCE) + 回归损失 (SmoothL1)
  - 验证集 F1-score 评估
  - TensorBoard 日志 + 断点续训

用法:
    python train_lane.py
    python train_lane.py --cfg configs/lane.yaml
    python train_lane.py --resume runs/lane/exp/last.pth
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
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.lane_detection import CondLaneNet
from src.lane_detection.loss import CondLaneLoss, CondLaneMetric
from src.lane_detection.dataset import CULaneDataset, culane_collate_fn


class LaneTrainer:
    """CondLaneNet 训练器

    Args:
        model: CondLaneNet 模型
        cfg: 配置 dict
        device: torch.device
    """

    def __init__(self, model, cfg, device):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.epoch = 0
        self.best_f1 = 0.0

        # 损失函数
        lc = cfg.get('loss', {})
        self.criterion = CondLaneLoss(
            cls_weight=lc.get('cls_weight', 1.0),
            reg_weight=lc.get('reg_weight', 1.0),
        )
        self.metric = CondLaneMetric(threshold=0.5)

        # AMP
        use_amp = cfg.get('device', {}).get('amp', True)
        self.scaler = GradScaler(enabled=use_amp and device.type == 'cuda')

        # 优化器
        self.optimizer = self._build_optimizer()

        # 学习率调度器
        self.scheduler = None

        # 日志
        lcfg = cfg.get('log', {})
        self.log_dir = Path(lcfg.get('project', 'runs/lane')) / lcfg.get('name', 'condlanet')
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_interval = lcfg.get('log_interval', 20)
        self.save_interval = lcfg.get('save_interval', 5)
        self.best_f1 = 0.0

        # 保存配置
        with open(self.log_dir / 'config.yaml', 'w', encoding='utf-8') as f:
            yaml.dump(cfg, f)

        # TensorBoard
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(self.log_dir))
        except ImportError:
            self.writer = None

    def _build_optimizer(self):
        """构建优化器"""
        tcfg = self.cfg.get('train', {})
        opt_name = self.cfg.get('optimizer', {}).get('name', 'AdamW')
        lr = tcfg.get('lr', 3e-4)
        wd = tcfg.get('weight_decay', 1e-4)

        if opt_name.lower() == 'sgd':
            momentum = self.cfg.get('train', {}).get('momentum', 0.937)
            return torch.optim.SGD(
                self.model.parameters(), lr=lr, momentum=momentum, weight_decay=wd
            )
        else:
            return torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=wd
            )

    def _build_scheduler(self, steps_per_epoch):
        """余弦学习率衰减 + warmup"""
        epochs = self.cfg.get('train', {}).get('epochs', 50)
        warmup_epochs = self.cfg.get('scheduler', {}).get('warmup_epochs', 5)
        warmup_steps = warmup_epochs * steps_per_epoch
        total_steps = epochs * steps_per_epoch

        def lr_lambda(s):
            if s < warmup_steps:
                return s / max(warmup_steps, 1)
            progress = (s - warmup_steps) / max(total_steps - warmup_steps, 1)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def train_epoch(self, loader):
        """训练一个 epoch

        Args:
            loader: DataLoader, 每批返回 dict 包含 image, conf_gt, x_gt
        """
        self.model.train()
        total_loss = 0.0
        total_cls = 0.0
        total_reg = 0.0
        nb = len(loader)

        if self.scheduler is None:
            self._build_scheduler(nb)

        for bi, batch in enumerate(loader):
            images = batch["image"].to(self.device)
            conf_gt = batch["conf_gt"].to(self.device)
            x_gt = batch["x_gt"].to(self.device)

            with autocast(enabled=self.scaler.is_enabled()):
                pred = self.model(images)
                loss_dict = self.criterion(
                    {"confidences": pred["confidences"], "x_positions": pred["x_positions"]},
                    {"conf_gt": conf_gt, "x_gt": x_gt},
                )
                loss = loss_dict["loss"]

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            if self.scheduler:
                self.scheduler.step()

            total_loss += loss_dict["loss"].item()
            total_cls += loss_dict["cls_loss"].item()
            total_reg += loss_dict["reg_loss"].item()

            if bi % self.log_interval == 0 and bi > 0:
                lr = self.optimizer.param_groups[0]['lr']
                print(
                    f"  [{self.epoch:3d}] Batch {bi:4d}/{nb:4d} | "
                    f"Loss {loss_dict['loss'].item():.4f} "
                    f"(cls={loss_dict['cls_loss'].item():.4f} "
                    f"reg={loss_dict['reg_loss'].item():.4f}) | "
                    f"LR {lr:.2e}"
                )

        avg = total_loss / max(nb, 1)
        return {
            "loss": avg,
            "cls_loss": total_cls / max(nb, 1),
            "reg_loss": total_reg / max(nb, 1),
        }

    @torch.no_grad()
    def validate(self, loader):
        """验证: 计算 F1-score / 精度 / L1 误差

        Args:
            loader: DataLoader
        Returns:
            metrics: dict
        """
        self.model.eval()
        all_metrics = []

        for batch in loader:
            images = batch["image"].to(self.device)
            conf_gt = batch["conf_gt"].to(self.device)
            x_gt = batch["x_gt"].to(self.device)

            pred = self.model(images)

            metrics = self.metric(
                {"confidences": pred["confidences"], "x_positions": pred["x_positions"]},
                {"conf_gt": conf_gt, "x_gt": x_gt},
            )
            all_metrics.append(metrics)

        # 聚合
        avg = {}
        for key in all_metrics[0]:
            avg[key] = torch.stack([m[key] for m in all_metrics]).mean().item()

        print(
            f"  Validation | Acc {avg['accuracy']:.4f} | "
            f"L1 {avg['l1_error']:.4f} | "
            f"F1 {avg['f1_score']:.4f}"
        )
        return avg

    def save_checkpoint(self, is_best=False):
        """保存 checkpoint"""
        ckpt = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_f1': self.best_f1,
        }
        torch.save(ckpt, self.log_dir / 'last.pth')
        if is_best:
            torch.save(ckpt, self.log_dir / 'best.pth')
        print(f"  Checkpoint saved (epoch {self.epoch})")

    def load_checkpoint(self, path):
        """加载 checkpoint"""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.epoch = ckpt.get('epoch', 0)
        self.best_f1 = ckpt.get('best_f1', 0.0)
        print(f"  Loaded: {path} (epoch {self.epoch}, best F1: {self.best_f1:.4f})")

    def fit(self, train_loader, val_loader, epochs=None):
        """完整训练流程

        Args:
            train_loader: 训练 DataLoader
            val_loader: 验证 DataLoader
            epochs: 总 epoch 数, 默认从配置读取
        """
        if epochs is None:
            epochs = self.cfg.get('train', {}).get('epochs', 50)
        t0 = time.time()

        for ep in range(self.epoch, epochs):
            self.epoch = ep

            # 训练
            loss_info = self.train_epoch(train_loader)

            # 日志
            lr = self.optimizer.param_groups[0]['lr']
            if self.writer:
                self.writer.add_scalar('train/loss', loss_info['loss'], ep)
                self.writer.add_scalar('train/cls_loss', loss_info['cls_loss'], ep)
                self.writer.add_scalar('train/reg_loss', loss_info['reg_loss'], ep)
                self.writer.add_scalar('train/lr', lr, ep)

            # 验证
            vm = None
            val_interval = self.cfg.get('val', {}).get('interval', 2)
            if (ep + 1) % val_interval == 0:
                vm = self.validate(val_loader)
                if self.writer and vm:
                    self.writer.add_scalar('val/accuracy', vm['accuracy'], ep)
                    self.writer.add_scalar('val/f1_score', vm['f1_score'], ep)
                    self.writer.add_scalar('val/l1_error', vm['l1_error'], ep)

            elapsed = time.time() - t0
            f1_str = f"F1 {vm['f1_score']:.4f}" if vm else "no val"
            print(
                f"Epoch {ep:3d}/{epochs:3d} | "
                f"Loss {loss_info['loss']:.4f} | "
                f"{f1_str} | "
                f"LR {lr:.2e} | {elapsed:.0f}s"
            )

            # 保存
            if (ep + 1) % self.save_interval == 0 or ep == epochs - 1:
                is_best = vm and vm['f1_score'] > self.best_f1 if vm else False
                if is_best:
                    self.best_f1 = vm['f1_score']
                self.save_checkpoint(is_best=is_best)

        # 最终保存
        self.save_checkpoint(is_best=True)
        if self.writer:
            self.writer.close()
        print(f"Training complete! Best F1: {self.best_f1:.4f}")


def build_model(cfg):
    """构建 CondLaneNet 模型

    Args:
        cfg: 配置 dict

    Returns:
        model: CondLaneNet
    """
    mc = cfg['model']
    model = CondLaneNet(
        in_channels=mc.get('in_channels', 3),
        base_channels=mc.get('base_channels', 32),
        embed_dim=mc.get('embed_dim', 64),
        use_cond_conv=mc.get('use_cond_conv', True),
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  CondLaneNet params: {total_params:,}")

    # 加载预训练权重 (可选)
    pt = cfg.get('pretrained', {})
    pt_path = pt.get('backbone') or pt.get('full')
    if pt_path and os.path.exists(pt_path):
        print(f"  Loading pretrained weights: {pt_path}")
        state = torch.load(pt_path, map_location='cpu')
        if 'model_state_dict' in state:
            state = state['model_state_dict']
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"    Missing: {len(missing)}, Unexpected: {len(unexpected)}")

    return model


def build_dataloaders(cfg):
    """构建训练/验证 DataLoader

    Args:
        cfg: 配置 dict

    Returns:
        train_loader, val_loader
    """
    dc = cfg['data']
    input_size = tuple(dc.get('input_size', [320, 800]))
    batch_size = dc.get('batch_size', cfg.get('train', {}).get('batch_size', 16))
    workers = dc.get('workers', 4)

    train_ds = CULaneDataset(
        img_dir=dc['train_img_dir'],
        ann_dir=dc['train_ann_dir'],
        input_size=input_size,
        feat_size=(input_size[0] // 8, input_size[1] // 8),
        is_train=True,
    )
    val_ds = CULaneDataset(
        img_dir=dc['val_img_dir'],
        ann_dir=dc['val_ann_dir'],
        input_size=input_size,
        feat_size=(input_size[0] // 8, input_size[1] // 8),
        is_train=False,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=workers, pin_memory=True, collate_fn=culane_collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True, collate_fn=culane_collate_fn,
    )

    print(f"  Train: {len(train_ds)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_ds)} samples, {len(val_loader)} batches")
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description='CondLaneNet CULane Lane Detection Training')
    parser.add_argument('--cfg', type=str, default='configs/lane.yaml',
                        help='配置文件路径')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的 checkpoint 路径')
    parser.add_argument('--epochs', type=int, default=None,
                        help='覆盖配置中的训练 epoch 数')
    args = parser.parse_args()

    # 加载配置
    with open(args.cfg, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    if args.epochs:
        cfg['train']['epochs'] = args.epochs

    # 构建模型
    print("Building model...")
    model = build_model(cfg)

    # 构建数据加载器
    print("Building dataloaders...")
    train_loader, val_loader = build_dataloaders(cfg)

    # 初始化训练器
    print("Initializing trainer...")
    trainer = LaneTrainer(model, cfg, device)

    if args.resume:
        trainer.load_checkpoint(args.resume)

    # 开始训练
    print("Starting training...")
    trainer.fit(train_loader, val_loader)


if __name__ == '__main__':
    main()
