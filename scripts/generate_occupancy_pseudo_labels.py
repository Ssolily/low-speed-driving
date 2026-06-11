#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""占用网格伪标签生成脚本 — 从深度图仿真 LiDAR 点云生成占用 GT

原理:
  1. 用当前 depth estimation 模块对图像推理得到稠密深度图
  2. 深度图 + 相机内参 → 3D 点云 (相机坐标系)
  3. 点云投影到 BEV 网格 (150x100, 0.2m分辨率 = 30m×20m)
  4. 每个网格有 3D 点 → occupied=1, 否则 free=0
  5. 高度维度 Z=8 层 (0-2.4m) → 3D 占用体素
  6. 地平面以下点 → drivable, 以上 → non-drivable

用法:
    python scripts/generate_occupancy_pseudo_labels.py
    python scripts/generate_occupancy_pseudo_labels.py --img_dir ./data/occupancy_images --out_dir ./data/pseudo_labels
"""

import os, sys, argparse, json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.depth_estimation import Metric3DDepth, DepthPostProcessor
from src.perception.bev import BEVTransformer, TemporalFusion, OccupancyTransformerEncoder
from src.pipeline import PerceptionPipeline, load_image


# ============================================================
#  配置
# ============================================================

PSEUDO_LABEL_CONFIG = {
    "bev_h": 100,           # BEV 网格高度 (纵向, 行数)
    "bev_w": 150,           # BEV 网格宽度 (横向, 列数)
    "bev_res": 0.2,         # BEV 分辨率 (m/格)
    "num_z": 8,             # 高度层数
    "z_min": 0.0,           # 高度最小值 (m)
    "z_max": 2.4,           # 高度最大值 (m)
    "min_depth": 0.5,       # 最小有效深度 (m)
    "max_depth": 40.0,      # 最大有效深度 (m)
    "ground_height": -1.2,  # 地面高度 (m, 相机坐标系下, 相机安装高度 1.2m)
    "confidence_th": 0.3,   # 深度置信度阈值
    "occupancy_th": 3,      # 每个网格至少需要多少个点才算 occupied

    # 相机参数 (与 BEVTransformer 保持一致)
    "camera": {
        "fx": 300.0, "fy": 300.0,
        "cx": 320.0, "cy": 320.0,
        "height": 1.2,
        "pitch": 5.0,
    },
}

CAMERA_MATRIX = np.array([
    [300.0, 0, 320.0],
    [0, 300.0, 320.0],
    [0, 0, 1.0],
], dtype=np.float32)


# ============================================================
#  LiDAR 仿真: 深度图 → 3D 点云 → 占用网格
# ============================================================

def depth_to_pointcloud(depth_np, K=CAMERA_MATRIX, stride=2):
    """深度图 → 3D 点云 (相机坐标系)

    Args:
        depth_np: (H, W) float32, 深度值 (m)
        K: (3, 3) 相机内参
        stride: 采样步长 (默认 2, 降采样加速)

    Returns:
        points: (N, 3) xyz 点云 (相机坐标系, y向上)
    """
    H, W = depth_np.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # 生成像素网格 (stride 采样)
    u = np.arange(0, W, stride)
    v = np.arange(0, H, stride)
    uv = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2)  # (N_px, 2)
    d = depth_np[uv[:, 1], uv[:, 0]]  # (N_px,)

    # 过滤无效深度
    cfg = PSEUDO_LABEL_CONFIG
    valid = (d >= cfg["min_depth"]) & (d <= cfg["max_depth"])
    u, v, d = uv[valid, 0], uv[valid, 1], d[valid]

    # 像素坐标系 → 相机坐标系
    # 相机坐标系: x=右, y=下, z=前
    x = (u - cx) * d / fx
    y = (v - cy) * d / fy
    z = d

    points = np.stack([x, y, z], axis=1)  # (N, 3)
    return points


def pointcloud_to_bev_occupancy(points, bev_h=100, bev_w=150, bev_res=0.2,
                                 num_z=8, z_min=0.0, z_max=2.4,
                                 ground_height=-1.2, occupancy_th=3):
    """3D 点云 → BEV 占用网格

    将相机坐标系的点云投影到 BEV 网格:
      BEV 坐标: x_bev = -z (前→上), y_bev = -x (右→左)
      网格原点: 车辆中心 (相机正前方)

    Args:
        points: (N, 3) 相机坐标系点云
        bev_h, bev_w: BEV 网格尺寸
        bev_res: 分辨率 (m/格)
        num_z: 高度层数
        z_min, z_max: 高度范围 (m)
        ground_height: 地面高度 (相机坐标系, 负值表示地面在下)
        occupancy_th: 最少点数阈值

    Returns:
        occ_3d: (num_z, bev_h, bev_w) float32 [0,1], 3D 占用
        occ_2d: (bev_h, bev_w) float32 [0,1], 2D 占用 (任意高度)
        drivable_mask: (bev_h, bev_w) bool, 可行驶区域
    """
    if len(points) == 0:
        occ_3d = np.zeros((num_z, bev_h, bev_w), dtype=np.float32)
        occ_2d = np.zeros((bev_h, bev_w), dtype=np.float32)
        drivable_mask = np.ones((bev_h, bev_w), dtype=bool)
        return occ_3d, occ_2d, drivable_mask

    # 相机坐标系 → BEV 网格坐标
    # BEV: x_bev = -z (前向位移), y_bev = -x (横向位移)
    x_bev = -points[:, 2]       # 前方向 (m, 前方为正)
    y_bev = -points[:, 0]       # 左方向 (m, 左侧为正)
    z_cam = points[:, 1]        # 高度 (m, 向下为正)

    # 网格坐标 (原点在网格中心)
    cx, cy = bev_w // 2, bev_h // 2  # 车辆中心在网格中心

    # 网格索引
    grid_x = (y_bev / bev_res + cx).astype(np.int32)  # 横向
    grid_y = (-x_bev / bev_res + cy).astype(np.int32)  # 纵向 (前方向为负y)

    # 过滤超出 BEV 范围的点
    valid = (grid_x >= 0) & (grid_x < bev_w) & (grid_y >= 0) & (grid_y < bev_h)
    grid_x, grid_y, z_cam = grid_x[valid], grid_y[valid], z_cam[valid]

    if len(grid_x) == 0:
        occ_3d = np.zeros((num_z, bev_h, bev_w), dtype=np.float32)
        occ_2d = np.zeros((bev_h, bev_w), dtype=np.float32)
        drivable_mask = np.ones((bev_h, bev_w), dtype=bool)
        return occ_3d, occ_2d, drivable_mask

    # 高度层索引
    z_range = z_max - z_min
    z_idx = ((z_cam - z_min) / z_range * num_z).astype(np.int32)
    z_idx = np.clip(z_idx, 0, num_z - 1)

    # 统计每个网格-高度层的点数
    occ_count = np.zeros((num_z, bev_h, bev_w), dtype=np.int32)
    np.add.at(occ_count, (z_idx, grid_y, grid_x), 1)

    # 2D 占用: 任意高度层有足够点
    occ_count_2d = occ_count.sum(axis=0)  # (bev_h, bev_w)

    # 转换为二值占用
    occ_3d = (occ_count >= occupancy_th).astype(np.float32)
    occ_2d = (occ_count_2d >= occupancy_th).astype(np.float32)

    # 可行驶区域: 地面附近 (z_cam 接近 ground_height) 且无障碍
    # 地面高度附近 ±0.3m
    ground_z_min = ground_height - 0.3
    ground_z_max = ground_height + 0.3
    z_ground_idx_min = int((ground_z_min - z_min) / z_range * num_z)
    z_ground_idx_max = int((ground_z_max - z_min) / z_range * num_z)
    z_ground_idx_min = max(0, min(num_z - 1, z_ground_idx_min))
    z_ground_idx_max = max(0, min(num_z - 1, z_ground_idx_max))

    # 地面层: 无占用 → 可行驶; 有占用 → 障碍物
    ground_occ = occ_count[z_ground_idx_min:z_ground_idx_max + 1].sum(axis=0) >= occupancy_th
    # 高于地面的障碍物
    above_ground_occ = occ_count[max(z_ground_idx_max + 1, 0):].sum(axis=0) >= occupancy_th
    # 可行驶: 地面层无占用 且 上方无占用
    drivable_mask = (~ground_occ) & (~above_ground_occ)

    return occ_3d, occ_2d, drivable_mask


def generate_pseudo_label(image_tensor, pipeline, cfg=None):
    """对一张图像生成占用网格伪标签

    Args:
        image_tensor: (1, 3, H, W) torch, [0, 1]
        pipeline: PerceptionPipeline 实例 (用于获取 depth)

    Returns:
        pseudo_label: dict
            occ_3d: (1, 1, Z, H_bev, W_bev) 3D 占用 GT
            occ_2d: (1, 1, H_bev, W_bev) 2D 占用 GT
            drivable: (1, 3, H_bev, W_bev) 可行驶 GT (one-hot)
    """
    if cfg is None:
        cfg = PSEUDO_LABEL_CONFIG

    # 1. 获取深度图
    with torch.no_grad():
        depth_out = pipeline.depth(image_tensor)
    depth_map = depth_out["depth"]  # (1, 1, H, W)
    depth_conf = depth_out.get("confidence", None)  # (1, 1, H, W)

    # 2. 深度图 → 点云 → 占用网格 (在 CPU/numpy 上处理)
    depth_np = depth_map.squeeze().detach().cpu().numpy()  # (H, W)

    # 过滤低置信度区域
    if depth_conf is not None:
        conf_np = depth_conf.squeeze().detach().cpu().numpy()
        depth_np[conf_np < cfg["confidence_th"]] = 0.0

    # 生成 3D 点云
    points = depth_to_pointcloud(depth_np, K=CAMERA_MATRIX, stride=2)

    # 点云 → BEV 占用
    occ_3d, occ_2d, drivable_mask = pointcloud_to_bev_occupancy(
        points,
        bev_h=cfg["bev_h"], bev_w=cfg["bev_w"], bev_res=cfg["bev_res"],
        num_z=cfg["num_z"], z_min=cfg["z_min"], z_max=cfg["z_max"],
        ground_height=cfg["ground_height"], occupancy_th=cfg["occupancy_th"],
    )

    # 转换为 torch tensor
    occ_3d_t = torch.from_numpy(occ_3d).float().unsqueeze(0).unsqueeze(0)  # (1, 1, Z, H, W)
    occ_2d_t = torch.from_numpy(occ_2d).float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

    # 可行驶 GT: 3-class one-hot
    drv = np.zeros((3, cfg["bev_h"], cfg["bev_w"]), dtype=np.float32)
    drv[0, drivable_mask] = 1.0   # 可行驶
    drv[1, ~drivable_mask] = 1.0  # 不可行驶
    drv[2, :, :] = 0.0            # 不确定 (默认无)
    drivable_t = torch.from_numpy(drv).float().unsqueeze(0)  # (1, 3, H, W)

    return {
        "occ_3d": occ_3d_t,
        "occ_2d": occ_2d_t,
        "drivable": drivable_t,
    }


# ============================================================
#  批量生成伪标签
# ============================================================

def batch_generate(input_dir, output_dir, pipeline):
    """批量生成伪标签

    Args:
        input_dir: 包含输入图像的目录
        output_dir: 保存伪标签的目录
        pipeline: PerceptionPipeline
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = sorted([f for f in input_dir.iterdir() if f.suffix.lower() in image_exts])

    if len(image_files) == 0:
        print(f"  No images found in {input_dir}")
        return []

    print(f"  Found {len(image_files)} images, generating pseudo labels...")
    generated = []

    for img_path in image_files:
        try:
            # 加载图像
            img_tensor, img_original = load_image(
                str(img_path), target_size=(640, 640)
            )
            img_tensor = img_tensor.to(pipeline.device)

            # 生成伪标签
            label = generate_pseudo_label(img_tensor, pipeline)

            # 保存
            stem = img_path.stem
            save_path = output_dir / f"{stem}_pseudo.pt"
            torch.save(label, save_path)

            # 同时保存可视化用的信息
            occ_2d_np = label["occ_2d"][0, 0].numpy() * 255
            occ_vis_path = output_dir / f"{stem}_occ_vis.jpg"
            cv2.imwrite(str(occ_vis_path), occ_2d_np.astype(np.uint8))

            drv_np = label["drivable"][0, 0].numpy() * 255
            drv_vis_path = output_dir / f"{stem}_drv_vis.jpg"
            cv2.imwrite(str(drv_vis_path), drv_np.astype(np.uint8))

            generated.append(str(save_path))
            print(f"    {img_path.name} -> {save_path.name} "
                  f"(occ_3d={tuple(label['occ_3d'].shape)}, "
                  f"occ_2d={tuple(label['occ_2d'].shape)})")

        except Exception as e:
            print(f"    ERROR {img_path.name}: {e}")

    # 保存文件列表
    manifest = {"images": [str(f) for f in image_files], "labels": generated}
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  Manifest saved: {output_dir / 'manifest.json'}")
    print(f"  Generated {len(generated)} / {len(image_files)} pseudo labels")

    return generated


# ============================================================
#  入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Generate occupancy pseudo labels from depth")
    parser.add_argument("--img_dir", type=str, default="test_images",
                        help="输入图像目录")
    parser.add_argument("--out_dir", type=str, default="data/pseudo_labels",
                        help="伪标签输出目录")
    args = parser.parse_args()

    # 初始化 pipeline (仅需要 depth 模块)
    print("Initializing pipeline...")
    pipe = PerceptionPipeline(backbone_size="n")
    total = sum(p.numel() for p in pipe.parameters())
    print(f"  Pipeline total: {total:,} params")

    # 生成伪标签
    print(f"\nGenerating pseudo labels from: {args.img_dir}")
    generated = batch_generate(args.img_dir, args.out_dir, pipe)

    if len(generated) > 0:
        print(f"\nDone! {len(generated)} pseudo labels saved to: {args.out_dir}")
        print(f"  Use: python train_occupancy.py --data_dir {args.out_dir}")
    else:
        print("\nNo pseudo labels generated. Check input images.")


if __name__ == "__main__":
    main()
