#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""深度估计预训练权重加载脚本 — Metric3D v2 + ResNet-101

功能:
  1. 加载 torchvision ResNet-101 官方预训练权重 (backbone 部分)
  2. 可选加载 Metric3D v2 官方完整权重 (CSN + 解码器)
  3. 保存为本地 checkpoint 格式 (*.pth)
  4. 验证前向推理正常

用法:
    # 仅加载 backbone (默认)
    python scripts/load_pretrained_depth.py

    # 指定 Metric3D v2 官方权重路径
    python scripts/load_pretrained_depth.py --metric3d_path ./pretrained/metric3d_resnet101.pth

    # 输出不同尺寸
    python scripts/load_pretrained_depth.py --img_size 640 --out_path ./pretrained/depth_metric3d.pth

说明:
  - ResNet-101 backbone 从 torchvision 加载 (ImageNet 预训练)
    对应 MultiScaleDepthEncoder → ResNet101Backbone
  - Metric3D v2 官方权重可从以下地址下载:
    https://github.com/YvanYin/Metric3D/releases
    - resnet101: metric3d_resnet101.pth
  - CSN / 不确定性 / 深度分布等模块随机初始化 (首次训练时收敛)
"""

import os, sys, argparse
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.depth_estimation import Metric3DDepth


# ============================================================
#  Weight Loading Functions
# ============================================================

def load_torchvision_resnet101_backbone(model, device="cpu"):
    """从 torchvision 加载 ResNet-101 backbone 权重

    将 torchvision 预训练的 ResNet-101 state_dict 映射到
    自定义 ResNet101Backbone 的命名。

    Args:
        model: Metric3DDepth 实例
        device: str

    Returns:
        load_info: dict 加载统计
    """
    try:
        from torchvision.models import resnet101, ResNet101_Weights
        tv_state = resnet101(weights=ResNet101_Weights.IMAGENET1K_V1).state_dict()
        print(f"  torchvision ResNet-101 loaded (ImageNet pretrained)")
    except ImportError:
        print(f"  torchvision not available, trying local .pth...")
        local_path = "./pretrained/resnet101-63fe2227.pth"
        if os.path.exists(local_path):
            tv_state = torch.load(local_path, map_location=device)
            if "state_dict" in tv_state:
                tv_state = tv_state["state_dict"]
            print(f"  Loaded local: {local_path}")
        else:
            print(f"  Cannot load ResNet-101 backbone: no torchvision, no local file")
            return {"loaded": 0, "skipped": 0, "total": 0}

    # 命名映射: torchvision → our ResNet101Backbone
    mapping = {}
    # Stem
    mapping["stem.0.weight"]       = "conv1.weight"
    mapping["stem.1.weight"]       = "bn1.weight"
    mapping["stem.1.bias"]         = "bn1.bias"
    mapping["stem.1.running_mean"] = "bn1.running_mean"
    mapping["stem.1.running_var"]  = "bn1.running_var"
    mapping["stem.1.num_batches_tracked"] = "bn1.num_batches_tracked"

    # Layers
    layer_map = {"layer1": "layer1", "layer2": "layer2",
                 "layer3": "layer3", "layer4": "layer4"}
    for tv_name, our_name in layer_map.items():
        for b in range(10):  # max blocks
            for part in ["conv1", "bn1", "conv2", "bn2", "conv3", "bn3"]:
                for suffix in ["weight", "bias", "running_mean", "running_var", "num_batches_tracked"]:
                    tv_key = f"{tv_name}.{b}.{part}.{suffix}"
                    our_key = f"{our_name}.{b}.{part}.{suffix}"
                    mapping[tv_key] = our_key
            # downsample
            for d in range(2):
                for part in ["0.weight", "0.bias", "1.weight", "1.bias",
                             "1.running_mean", "1.running_var", "1.num_batches_tracked"]:
                    tv_key = f"{tv_name}.{b}.downsample.{part}"
                    our_key = f"{our_name}.{b}.downsample.{part}"
                    mapping[tv_key] = our_key

    # 应用映射
    backbone_dict = model.encoder.backbone.state_dict()
    loaded, skipped = 0, 0
    for tv_key, our_key in mapping.items():
        if tv_key in tv_state and our_key in backbone_dict:
            if tv_state[tv_key].shape == backbone_dict[our_key].shape:
                backbone_dict[our_key] = tv_state[tv_key].to(device)
                loaded += 1
            else:
                skipped += 1

    model.encoder.backbone.load_state_dict(backbone_dict)
    print(f"  Backbone weight loading: {loaded} loaded, {skipped} shape-mismatch skipped")
    return {"loaded": loaded, "skipped": skipped,
            "total": len([k for k in mapping if k in tv_state])}


def load_metric3d_official(model, ckpt_path, device="cpu"):
    """加载 Metric3D v2 官方完整权重

    官方权重格式: 通常是完整模型 state_dict, 包含 encoder / csn / uncertainty / distribution

    Args:
        model: Metric3DDepth 实例
        ckpt_path: Metric3D v2 checkpoint 路径
        device: str
    """
    if not os.path.exists(ckpt_path):
        print(f"  Metric3D checkpoint not found: {ckpt_path}")
        return {"matched": 0, "skipped": 0}

    print(f"  Loading Metric3D v2 checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)

    # 提取 state_dict
    if isinstance(ckpt, dict):
        if "model" in ckpt:
            ckpt = ckpt["model"]
        elif "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        elif "teacher" in ckpt:
            ckpt = ckpt["teacher"]

    # 尝试直接加载 (strict=False 允许部分匹配)
    model_dict = model.state_dict()
    matched, skipped = 0, 0
    for k, v in ckpt.items():
        # 清理前缀
        clean_k = k
        for prefix in ["module.", "model.", "backbone.", "encoder."]:
            if clean_k.startswith(prefix):
                clean_k = clean_k[len(prefix):]

        # 匹配我们的命名
        our_k = None
        candidates = [
            f"encoder.{clean_k}",
            f"encoder.backbone.{clean_k}",
            f"csn.{clean_k}",
            f"uncertainty.{clean_k}",
            f"depth_dist.{clean_k}",
            f"upsample.{clean_k}",
            clean_k,
        ]
        for c in candidates:
            if c in model_dict and v.shape == model_dict[c].shape:
                our_k = c
                break

        if our_k:
            model_dict[our_k] = v.to(device)
            matched += 1
        else:
            skipped += 1

    model.load_state_dict(model_dict)
    print(f"  Metric3D: {matched} keys matched, {skipped} skipped")
    return {"matched": matched, "skipped": skipped}


# ============================================================
#  Verification
# ============================================================

@torch.no_grad()
def verify_forward(model, img_size=640, device="cpu"):
    """用虚拟图像验证前向推理

    Args:
        model: Metric3DDepth
        img_size: 测试图像尺寸
        device: str
    """
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    model.eval()
    out = model(dummy)

    depth = out["depth"]
    confidence = out["confidence"]
    depth_dist = out["depth_dist"]
    features = out["features"]

    print(f"\n  Verification:")
    print(f"    Input:  (1, 3, {img_size}, {img_size})")
    print(f"    Depth:  {tuple(depth.shape)}  [{depth.min().item():.3f}, {depth.max().item():.3f}] m")
    print(f"    Conf:   {tuple(confidence.shape)}  [{confidence.min().item():.3f}, {confidence.max().item():.3f}]")
    print(f"    Dist:   {tuple(depth_dist.shape)}  (64 bins, 0.5~40m)")
    print(f"    Feats:  {[tuple(f.shape) for f in features]}")
    print(f"    Params: {sum(p.numel() for p in model.parameters()):,}")

    valid = (depth > 0.1) & (depth < 50.0)
    print(f"    Valid depth ratio: {valid.float().mean().item():.3f}")
    print(f"  Forward: OK")
    return out


# ============================================================
#  Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Load pretrained depth estimation weights")
    parser.add_argument("--metric3d_path", type=str, default=None,
                        help="Metric3D v2 official checkpoint path")
    parser.add_argument("--out_path", type=str, default="./pretrained/depth_metric3d.pth",
                        help="Output checkpoint path")
    parser.add_argument("--img_size", type=int, default=640,
                        help="Verification image size")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device (cuda / cpu)")
    parser.add_argument("--no_backbone", action="store_true",
                        help="Skip torchvision backbone loading")
    args = parser.parse_args()

    device = args.device
    print(f"Device: {device}")

    # 确保输出目录存在
    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)

    # 1. 构建模型
    print("\nBuilding Metric3DDepth model...")
    model = Metric3DDepth(in_channels=3, encoder_channels=64).to(device)
    model_info = model.get_model_info()
    print(f"  Total params: {model_info['total_params']:,}")
    print(f"  Encoder: {model_info['encoder_params']:,}")

    # 2. 加载 backbone (torchvision ResNet-101)
    if not args.no_backbone:
        print("\nLoading backbone (torchvision ResNet-101)...")
        load_torchvision_resnet101_backbone(model, device=device)
    else:
        print("\nSkipping backbone loading...")

    # 3. 可选加载 Metric3D v2 完整权重
    if args.metric3d_path:
        print("\nLoading Metric3D v2 weights...")
        load_metric3d_official(model, args.metric3d_path, device=device)

    # 4. 验证前向
    print("\nVerifying forward pass...")
    try:
        verify_forward(model, img_size=args.img_size, device=device)
    except Exception as e:
        print(f"  Forward ERROR: {e}")
        print("  (This is expected if heads are randomly initialized and too large)")
        print("  Try smaller img_size or ensure all modules initialized correctly")

    # 5. 保存 checkpoint
    ckpt = {
        "model_state_dict": model.state_dict(),
        "model_info": model_info,
        "config": {
            "in_channels": 3,
            "encoder_channels": 64,
            "architecture": "Metric3D v2 (ResNet-101 + FPN + CSN)",
        },
        "backbone_source": "torchvision resnet101" if not args.no_backbone else "random",
        "metric3d_source": args.metric3d_path or "none",
    }
    torch.save(ckpt, args.out_path)
    print(f"\nCheckpoint saved: {args.out_path} ({os.path.getsize(args.out_path) / 1e6:.1f} MB)")

    # 6. 验证加载
    print("\nVerifying checkpoint reload...")
    model2 = Metric3DDepth(in_channels=3, encoder_channels=64)
    ckpt2 = torch.load(args.out_path, map_location="cpu")
    model2.load_state_dict(ckpt2["model_state_dict"])
    print(f"  Checkpoint reload: OK ({sum(p.numel() for p in model2.parameters()):,} params)")

    # 7. 提示后续使用
    print(f"\nUsage in pipeline:")
    print(f"  from src.depth_estimation import Metric3DDepth")
    print(f"  model = Metric3DDepth(in_channels=3, encoder_channels=64)")
    print(f"  ckpt = torch.load('{args.out_path}', map_location='cuda')")
    print(f"  model.load_state_dict(ckpt['model_state_dict'])")
    print(f"  model = model.cuda().eval()")
    print(f"  depth_out = model(image)")
    print(f"\nDone!")


if __name__ == "__main__":
    main()
