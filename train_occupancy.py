#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""LOT 占用网格网络训练脚本 — 伪标签训练

功能:
  - 从伪标签目录加载图像 + 占用/可行驶 GT
  - 共享 Backbone (可选冻结) + BEVTransformer + OccupancyTransformerEncoder
  - 占用 BCE + 可行驶 CE 组合损失
  - Occupancy IoU / Drivable mIoU 验证评估
  - TensorBoard 日志 + 断点续训

用法:
    python train_occupancy.py
    python train_occupancy.py --cfg configs/occupancy.yaml
    python train_occupancy.py --resume runs/occupancy/lot_occupancy/last.pth

依赖:
  1. 先运行 scripts/generate_occupancy_pseudo_labels.py 生成伪标签
  2. 确保 data/pseudo_labels/ 目录存在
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

from src.perception import YOLOv12Backbone
from src.perception.bev import BEVTransformer, TemporalFusion, OccupancyTransformerEncoder, MultiTaskHead
from src.perception.bev.loss import OccupancyLoss, OccupancyMetric
from src.perception.bev.dataset import OccupancyPseudoDataset, occ_collate_fn


# ============================================================
#  LOT 完整模型 (Backbone + BEV + Temporal + OccEncoder + Head)
# ============================================================

class LOTOccupancyModel(nn.Module):
    """LOT 占用网格网络完整模型

    流程:
      Backbone (YOLOv12) → P3/P4
      BEVTransformer → BEV 特征 (150×100)
      TemporalFusion → 时序融合
      OccupancyTransformerEncoder → 3D 体素特征
      MultiTaskHead → occ_2d / occ_3d / drivable
    """

    def __init__(self, backbone_size="n", freeze_backbone=True,
                 feat_channels=64, num_depth_bins=64,
                 bev_h=100, bev_w=150, bev_res=0.2,
                 temporal_history=4, num_z=8, num_sparse_blocks=3,
                 num_attn_heads=4, num_classes=3):
        super().__init__()

        # 1. Backbone (共享 YOLOv12 主干)
        self.backbone = YOLOv12Backbone(
            config_name=backbone_size,
            use_dbb=True,
            use_ema=True,
        )

        # 获取 backbone 实际输出通道
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 640, 640)
            feats = self.backbone(dummy)
        p3_c = feats["P3"].shape[1]
        p4_c = feats["P4"].shape[1]
        print(f"  Backbone channels: P3={p3_c}, P4={p4_c}")

        # 冻结 backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            print(f"  Backbone frozen (requires_grad=False)")

        # 2. BEV 变换
        self.bev = BEVTransformer(
            p3_channels=p3_c, p4_channels=p4_c,
            feat_channels=feat_channels,
            num_depth_bins=num_depth_bins,
            bev_h=bev_h, bev_w=bev_w, bev_res=bev_res,
        )

        # 3. 时序融合
        self.temporal = TemporalFusion(
            channels=feat_channels,
            num_history=temporal_history,
            bev_h=bev_h, bev_w=bev_w,
        )

        # 4. 占用 Transformer
        self.occ_encoder = OccupancyTransformerEncoder(
            fc=feat_channels, nl=num_z,
            nb=num_sparse_blocks, nh=num_attn_heads,
        )

        # 5. 多任务头
        self.head = MultiTaskHead(fc=feat_channels)

    def forward(self, image, ego_motion=None):
        """前向传播

        Args:
            image: (B, 3, H, W) 输入图像
            ego_motion: 可选, 用于时序对齐

        Returns:
            head_out: dict
                occ_2d: (B, 1, H_bev, W_bev) 2D 占用概率
                occ_3d: (B, 1, Z, H_bev, W_bev) 3D 占用概率
                drivable: (B, 3, H_bev, W_bev) 可行驶概率
            aux: dict, 辅助输出
        """
        # 1. Backbone 特征
        backbone_feats = self.backbone(image)

        # 2. BEV 变换
        bev_feat, bev_aux = self.bev(backbone_feats)

        # 3. 时序融合
        bev_fused, temporal_aux = self.temporal(bev_feat, ego_motion)

        # 4. 占用 Transformer
        voxel_feat, occ_aux = self.occ_encoder(bev_fused, head_out.get("occ_2d", None) if 'head_out' in dir() else None)

        # 5. 多任务头
        head_out = self.head(voxel_feat)

        aux = {
            "bev_feat": bev_feat,
            "bev_depth_map": bev_aux.get("depth_map"),
            "temporal_history": temporal_aux.get("num_history", 0),
            "voxel_shape": occ_aux.get("voxel_shape"),
        }

        return head_out, aux

    def forward_no_temporal(self, image):
        """无时序的前向传播 (用于单帧验证/推理)"""
        backbone_feats = self.backbone(image)
        bev_feat, bev_aux = self.bev(backbone_feats)

        # 支持时序 (单帧输入)
        B, C, H_bev, W_bev = bev_feat.shape
        device = bev_feat.device
        occ_2d = torch.zeros(B, 1, H_bev, W_bev, device=device)
        voxel_feat, _ = self.occ_encoder(bev_feat, occ_2d)
        head_out = self.head(voxel_feat)
        return head_out, bev_aux


# ============================================================
#  训练器
# ============================================================

class OccupancyTrainer:
    """LOT 占用网格网络训练器

    Args:
        model: LOTOccupancyModel
        cfg: 配置 dict
        device: torch.device
    """

    def __init__(self, model, cfg, device):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.epoch = 0
        self.best_occ_iou = 0.0

        # 损失函数
        lc = cfg.get('loss', {})
        self.criterion = OccupancyLoss(
            occ_weight=lc.get('occ_weight', 1.0),
            occ_3d_weight=lc.get('occ_3d_weight', 0.5),
            drv_weight=lc.get('drv_weight', 1.0),
        )
        self.metric = OccupancyMetric(occ_threshold=0.5)

        # AMP
        use_amp = cfg.get('device', {}).get('amp', True)
        self.scaler = GradScaler(enabled=use_amp and device.type == 'cuda')

        # 优化器 (只训练需要梯度的参数)
        self.optimizer = self._build_optimizer()

        # 学习率调度器
        self.scheduler = None

        # 日志
        lcfg = cfg.get('log', {})
        self.log_dir = Path(lcfg.get('project', 'runs/occupancy')) / lcfg.get('name', 'lot')
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_interval = lcfg.get('log_interval', 10)
        self.save_interval = lcfg.get('save_interval', 10)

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
        """构建优化器 — 不同参数不同 LR"""
        tcfg = self.cfg.get('train', {})
        opt_name = self.cfg.get('optimizer', {}).get('name', 'AdamW')
        lr = tcfg.get('lr', 1e-4)
        wd = tcfg.get('weight_decay', 1e-4)

        # 只训练 requires_grad=True 的参数
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        n_params = sum(p.numel() for p in trainable)
        print(f"  Trainable params: {n_params:,}")

        if opt_name.lower() == 'sgd':
            momentum = self.cfg.get('train', {}).get('momentum', 0.937)
            return torch.optim.SGD(trainable, lr=lr, momentum=momentum, weight_decay=wd)
        else:
            return torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)

    def _build_scheduler(self, steps_per_epoch):
        """余弦学习率衰减 + warmup"""
        epochs = self.cfg.get('train', {}).get('epochs', 100)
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
            loader: DataLoader
        """
        self.model.train()
        total_loss = 0.0
        total_occ = 0.0
        total_occ3 = 0.0
        total_drv = 0.0
        nb = len(loader)

        if self.scheduler is None:
            self._build_scheduler(nb)

        for bi, batch in enumerate(loader):
            images = batch["image"].to(self.device)
            occ_3d_gt = batch["occ_3d"].to(self.device)
            occ_2d_gt = batch["occ_2d"].to(self.device)
            drv_gt = batch["drivable"].to(self.device)

            with autocast(enabled=self.scaler.is_enabled()):
                head_out, aux = self.model.forward_no_temporal(images)
                loss_dict = self.criterion(
                    {
                        "occ_2d": head_out["occ_2d"],
                        "occ_3d": head_out.get("occ_3d", None),
                        "drivable": head_out["drivable"],
                    },
                    {
                        "occ_2d": occ_2d_gt,
                        "occ_3d": occ_3d_gt,
                        "drivable": drv_gt,
                    },
                )
                loss = loss_dict["loss"]

            self.scaler.scale(loss).backward()
            # 梯度裁剪
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            if self.scheduler:
                self.scheduler.step()

            total_loss += loss_dict["loss"].item()
            total_occ += loss_dict["occ_loss"].item()
            total_occ3 += loss_dict["occ_3d_loss"].item()
            total_drv += loss_dict["drv_loss"].item()

            if bi % self.log_interval == 0 and bi > 0:
                lr = self.optimizer.param_groups[0]['lr']
                print(
                    f"  [{self.epoch:3d}] Batch {bi:4d}/{nb:4d} | "
                    f"Loss {loss_dict['loss'].item():.4f} "
                    f"(occ={loss_dict['occ_loss'].item():.4f} "
                    f"occ3d={loss_dict['occ_3d_loss'].item():.4f} "
                    f"drv={loss_dict['drv_loss'].item():.4f}) | "
                    f"LR {lr:.2e}"
                )

        nb = max(nb, 1)
        return {
            "loss": total_loss / nb,
            "occ_loss": total_occ / nb,
            "occ_3d_loss": total_occ3 / nb,
            "drv_loss": total_drv / nb,
        }

    @torch.no_grad()
    def validate(self, loader):
        """验证: 计算 Occupancy IoU + Drivable mIoU"""
        self.model.eval()
        all_metrics = []

        for bi, batch in enumerate(loader):
            images = batch["image"].to(self.device)
            occ_2d_gt = batch["occ_2d"].to(self.device)
            occ_3d_gt = batch["occ_3d"].to(self.device)
            drv_gt = batch["drivable"].to(self.device)

            head_out, aux = self.model.forward_no_temporal(images)

            metrics = self.metric(
                {
                    "occ_2d": head_out["occ_2d"],
                    "drivable": head_out["drivable"],
                },
                {
                    "occ_2d": occ_2d_gt,
                    "drivable": drv_gt,
                },
            )
            all_metrics.append(metrics)

        # 聚合
        avg = {}
        for key in all_metrics[0]:
            vals = torch.stack([m[key] for m in all_metrics])
            avg[key] = vals.mean().item()

        print(
            f"  Validation | Occ IoU {avg.get('occ_iou', 0):.4f} | "
            f"Occ F1 {avg.get('occ_f1', 0):.4f} | "
            f"Drv mIoU {avg.get('drv_miou', 0):.4f}"
        )
        return avg

    def save_checkpoint(self, is_best=False):
        """保存 checkpoint"""
        # 只保存需要梯度的参数 (不保存 frozen backbone)
        trainable_states = {
            k: v for k, v in self.model.state_dict().items()
            if k in [n for n, p in self.model.named_parameters() if p.requires_grad]
        }
        ckpt = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'trainable_state_dict': trainable_states,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_occ_iou': self.best_occ_iou,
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
        self.best_occ_iou = ckpt.get('best_occ_iou', 0.0)
        print(f"  Loaded: {path} (epoch {self.epoch}, best Occ IoU: {self.best_occ_iou:.4f})")

    def fit(self, train_loader, val_loader, epochs=None):
        """完整训练流程"""
        if epochs is None:
            epochs = self.cfg.get('train', {}).get('epochs', 100)
        t0 = time.time()

        # 训练前验证 (评估 baseline)
        print("  Initial validation...")
        vm0 = self.validate(val_loader)

        for ep in range(self.epoch, epochs):
            self.epoch = ep

            # 训练
            loss_info = self.train_epoch(train_loader)

            # 日志
            lr = self.optimizer.param_groups[0]['lr']
            if self.writer:
                self.writer.add_scalar('train/loss', loss_info['loss'], ep)
                self.writer.add_scalar('train/occ_loss', loss_info['occ_loss'], ep)
                self.writer.add_scalar('train/drv_loss', loss_info['drv_loss'], ep)
                self.writer.add_scalar('train/lr', lr, ep)

            # 验证
            vm = None
            val_interval = self.cfg.get('val', {}).get('interval', 5)
            if (ep + 1) % val_interval == 0:
                vm = self.validate(val_loader)
                if self.writer and vm:
                    self.writer.add_scalar('val/occ_iou', vm.get('occ_iou', 0), ep)
                    self.writer.add_scalar('val/drv_miou', vm.get('drv_miou', 0), ep)

            elapsed = time.time() - t0
            occ_str = f"OccIoU {vm['occ_iou']:.4f}" if vm else "no val"
            print(
                f"Epoch {ep:3d}/{epochs:3d} | "
                f"Loss {loss_info['loss']:.4f} | "
                f"{occ_str} | "
                f"LR {lr:.2e} | {elapsed:.0f}s"
            )

            # 保存
            is_best = False
            if (ep + 1) % self.save_interval == 0 or ep == epochs - 1:
                if vm and vm.get('occ_iou', 0) > self.best_occ_iou:
                    self.best_occ_iou = vm['occ_iou']
                    is_best = True
                self.save_checkpoint(is_best=is_best)

        # 最终保存
        self.save_checkpoint(is_best=True)
        if self.writer:
            self.writer.close()
        print(f"Training complete! Best Occ IoU: {self.best_occ_iou:.4f}")


# ============================================================
#  构建函数
# ============================================================

def build_model(cfg):
    """构建 LOT 占用网格网络

    Args:
        cfg: 配置 dict

    Returns:
        model: LOTOccupancyModel
    """
    mc = cfg['model']
    model = LOTOccupancyModel(
        backbone_size=mc.get('backbone_size', 'n'),
        freeze_backbone=mc.get('freeze_backbone', True),
        feat_channels=mc.get('feat_channels', 64),
        num_depth_bins=mc.get('num_depth_bins', 64),
        bev_h=mc.get('bev_h', 100),
        bev_w=mc.get('bev_w', 150),
        bev_res=mc.get('bev_res', 0.2),
        temporal_history=mc.get('temporal_history', 4),
        num_z=mc.get('num_z', 8),
        num_sparse_blocks=mc.get('num_sparse_blocks', 3),
        num_attn_heads=mc.get('num_attn_heads', 4),
        num_classes=mc.get('num_classes', 3),
    )

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params: {total:,} | Trainable: {trainable:,}")
    return model


def build_dataloaders(cfg):
    """构建训练/验证 DataLoader

    Args:
        cfg: 配置 dict

    Returns:
        train_loader, val_loader
    """
    dc = cfg['data']
    input_size = tuple(dc.get('input_size', [640, 640]))
    batch_size = dc.get('batch_size', cfg.get('train', {}).get('batch_size', 4))
    workers = dc.get('workers', 2)

    train_ds = OccupancyPseudoDataset(
        data_dir=dc['train_dir'],
        input_size=input_size,
        is_train=True,
    )
    val_ds = OccupancyPseudoDataset(
        data_dir=dc['val_dir'],
        input_size=input_size,
        is_train=False,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=workers, pin_memory=True, collate_fn=occ_collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True, collate_fn=occ_collate_fn,
    )

    print(f"  Train: {len(train_ds)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_ds)} samples, {len(val_loader)} batches")
    return train_loader, val_loader


# ============================================================
#  入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='LOT Occupancy Network Training')
    parser.add_argument('--cfg', type=str, default='configs/occupancy.yaml',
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

    # 检查伪标签目录
    for dk in ['train_dir', 'val_dir']:
        dp = Path(cfg['data'][dk])
        if not dp.exists():
            print(f"  WARNING: {dk} = {dp} does not exist!")
            print(f"  Run: python scripts/generate_occupancy_pseudo_labels.py")
            return

    # 构建数据加载器
    print("Building dataloaders...")
    train_loader, val_loader = build_dataloaders(cfg)

    # 初始化训练器
    print("Initializing trainer...")
    trainer = OccupancyTrainer(model, cfg, device)

    if args.resume:
        trainer.load_checkpoint(args.resume)

    # 开始训练
    print("Starting training...")
    trainer.fit(train_loader, val_loader)


if __name__ == '__main__':
    main()
