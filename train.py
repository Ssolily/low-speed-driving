#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLOv12-ESR+ 训练入口

用法:
    python train.py --cfg configs/detection.yaml
    python train.py --cfg configs/detection.yaml --resume runs/train/exp/last.pt

支持:
  - 单卡/多卡训练
  - AMP 混合精度
  - EMA 指数移动平均
  - TensorBoard 日志
  - COCO/BDD100K 数据集
"""

import os
import sys
import argparse
import yaml
import torch
from torch.utils.data import DataLoader

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data import COCODataset, BDD100KDataset, TrainTransform, ValTransform, collate_fn
from src.perception import YOLOv12Backbone, RepBiFPAN, DecoupledHead
from src.trainer import Trainer


def build_model(cfg):
    """构建 YOLOv12-ESR+ 模型

    Args:
        cfg: 配置 dict

    Returns:
        model: nn.Module
    """
    mc = cfg['model']
    backbone = YOLOv12Backbone(
        config_name=mc.get('backbone_size', 'n'),
        use_dbb=mc.get('use_dbb', True),
        use_ema=mc.get('use_ema', True),
    )
    neck = RepBiFPAN(
        p3_channels=128, p4_channels=256, p5_channels=512,
        use_lska=mc.get('use_lska', True),
    )
    head = DecoupledHead(nc=mc.get('nc', 10))

    # 组合成完整模型
    from torch import nn

    class YOLOv12ESRPlusModel(nn.Module):
        def __init__(self, backbone, neck, head):
            super().__init__()
            self.backbone = backbone
            self.neck = neck
            self.head = head

        def forward(self, x):
            feats = self.backbone(x)
            neck_feats = self.neck(feats)
            cls_outs, reg_outs = self.head(neck_feats)
            return cls_outs, reg_outs

        def switch_to_deploy(self):
            self.backbone.switch_to_deploy()
            self.neck.switch_to_deploy()

    model = YOLOv12ESRPlusModel(backbone, neck, head)

    # 加载预训练权重
    pt = cfg.get('pretrained', {})
    if pt.get('full'):
        state_dict = torch.load(pt['full'], map_location='cpu')
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        model.load_state_dict(state_dict, strict=False)
        print(f"  Loaded pretrained weights: {pt['full']}")
    elif pt.get('backbone'):
        state_dict = torch.load(pt['backbone'], map_location='cpu')
        model.backbone.load_state_dict(state_dict, strict=False)
        print(f"  Loaded backbone weights: {pt['backbone']}")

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

    train_transform = TrainTransform(
        input_size=input_size,
        hsv_h=dc.get('hsv_h', 0.015),
        hsv_s=dc.get('hsv_s', 0.7),
        hsv_v=dc.get('hsv_v', 0.4),
        degrees=dc.get('degrees', 10.0),
        translate=dc.get('translate', 0.2),
        scale=dc.get('scale', 0.5),
        flip_prob=dc.get('fliplr', 0.5),
    )
    val_transform = ValTransform(input_size=input_size)

    train_dataset = COCODataset(
        img_dir=dc['train_img_dir'],
        ann_file=dc['train_ann'],
        input_size=input_size,
        transforms=train_transform,
    )
    val_dataset = COCODataset(
        img_dir=dc['val_img_dir'],
        ann_file=dc['val_ann'],
        input_size=input_size,
        transforms=val_transform,
    )

    batch_size = cfg.get('train', {}).get('batch_size', 32)
    num_workers = dc.get('workers', 4)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True,
    )

    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_dataset)} samples, {len(val_loader)} batches")
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description='YOLOv12-ESR+ Training')
    parser.add_argument('--cfg', type=str, default='configs/detection.yaml',
                        help='训练配置文件路径')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的 checkpoint 路径')
    parser.add_argument('--epochs', type=int, default=None,
                        help='训练 epoch 数 (覆盖配置文件)')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='batch size (覆盖配置文件)')
    args = parser.parse_args()

    # 加载配置
    with open(args.cfg, 'r') as f:
        cfg = yaml.safe_load(f)

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # 覆盖参数
    if args.epochs:
        cfg['train']['epochs'] = args.epochs
        print(f"  Override epochs: {args.epochs}")
    if args.batch_size:
        cfg['train']['batch_size'] = args.batch_size
        print(f"  Override batch_size: {args.batch_size}")

    print("Building model...")
    model = build_model(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    print("Building dataloaders...")
    train_loader, val_loader = build_dataloaders(cfg)

    print("Initializing trainer...")
    trainer = Trainer(model, cfg, device)

    if args.resume:
        trainer.load_checkpoint(args.resume)

    print("Starting training...")
    trainer.fit(train_loader, val_loader)


if __name__ == '__main__':
    main()
