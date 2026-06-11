"""可行驶区域分割模块

流程:
  ① BEV 视角转换 (IPM): 前视图 -> BEV 俯视图
  ② 图像叠加: BEV + 前视图 通道叠加 (6通道输入)
  ③ 分割模型推理:
       ├─ SegFormer-B2: MiT-B2 编码器 + MLP 解码器
       └─ PIDNet: 三分支并行架构 (细节/上下文/边界)
  ④ 后处理: 凸包提取 + 置信度评估

当前实现: SegFormer-B2 + PIDNet 双模型分割。
"""

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import cv2

from .bev_transform import BEVImageGenerator, DEFAULT_CAMERA
from .encoder import MiTEncoder, MIT_B2_CONFIG
from .decoder import MLPDecoder
from .pidnet import PIDNet


# ============================================================
#  图像叠加模块
# ============================================================

class ImageStacker:
    """图像叠加模块

    将前视图和 BEV 图在通道维度叠加, 构成 6 通道输入。
    前视图需调整到与 BEV 图相同分辨率。
    """

    def __init__(self, target_size=(200, 200)):
        self.target_h, self.target_w = target_size

    def stack(self, front_rgb, bev_rgb):
        """叠加前视和 BEV 图像

        Args:
            front_rgb: (H, W, 3) uint8 前视 RGB
            bev_rgb: (BH, BW, 3) uint8 BEV RGB
        Returns:
            stacked: (6, H, W) float32 叠加后的张量, 值域 [0,1]
        """
        if front_rgb.shape[:2] != (self.target_h, self.target_w):
            front_rgb = cv2.resize(front_rgb, (self.target_w, self.target_h))
        if bev_rgb.shape[:2] != (self.target_h, self.target_w):
            bev_rgb = cv2.resize(bev_rgb, (self.target_w, self.target_h))
        front_norm = front_rgb.astype(np.float32) / 255.0
        bev_norm = bev_rgb.astype(np.float32) / 255.0
        stacked = np.concatenate([front_norm, bev_norm], axis=2)
        stacked = torch.from_numpy(stacked).permute(2, 0, 1).unsqueeze(0).float()
        return stacked


# ============================================================
#  分割模型 — SegFormer-B2 + PIDNet
# ============================================================

class DrivableSegmentor(nn.Module):
    """可行驶区域分割模型

    双模型架构:
      1. SegFormer-B2: MiT-B2 编码器 + MLP 解码器 (主分割通路)
      2. PIDNet: 三分支并行分割 (边界感知增强)

    输入: 6 通道叠加图像 (前视 3 + BEV 3), 值域 [0,1]
    输出: 3 通道分割图 (可行驶/不可行驶/不确定)

    Args:
        in_channels: 输入通道数 (默认 6)
        num_classes: 输出类别数 (默认 3)
        use_pidnet: 是否启用 PIDNet 辅助分支 (默认 True)
    """
    def __init__(self, in_channels=6, num_classes=3, use_pidnet=True):
        super().__init__()
        self.num_classes = num_classes
        self.use_pidnet = use_pidnet

        # SegFormer-B2: MiT 编码器 + MLP 解码器
        self.encoder = MiTEncoder(in_channels=in_channels, config=MIT_B2_CONFIG)
        self.decoder = MLPDecoder(
            encoder_dims=MIT_B2_CONFIG["embed_dims"],
            hidden_dim=256,
            num_classes=num_classes,
        )

        # PIDNet: 三分支并行分割
        if use_pidnet:
            self.pidnet = PIDNet(in_channels=in_channels, num_classes=num_classes)

    def forward(self, x):
        """前向推理

        Args:
            x: (B, 6, H, W) 叠加后的多视角输入, 值域 [0,1]
        Returns:
            logits: (B, 3, H, W) 三分类分割 logits (已上采样到输入尺寸)
            probs: (B, 3, H, W) Softmax 后的概率
        """
        B, _, H, W = x.shape

        # === SegFormer-B2 通路 ===
        feats = self.encoder(x)           # 4 个尺度特征图
        seg_logits = self.decoder(feats)  # (B, 3, H/4, W/4)
        seg_logits = F.interpolate(seg_logits, size=(H, W), mode='bilinear', align_corners=False)

        # === PIDNet 通路 (可选) ===
        if self.use_pidnet:
            pid_logits, _ = self.pidnet(x)  # (B, 3, H/8, W/8)
            pid_logits = F.interpolate(pid_logits, size=(H, W), mode='bilinear', align_corners=False)
            # 加权融合: SegFormer 为主, PIDNet 增强边界
            logits = seg_logits * 0.7 + pid_logits * 0.3
        else:
            logits = seg_logits

        probs = F.softmax(logits, dim=1)
        return logits, probs

    def get_model_info(self):
        """返回模型信息"""
        seg_params = sum(p.numel() for p in self.encoder.parameters()) + \
                     sum(p.numel() for p in self.decoder.parameters())
        pid_params = sum(p.numel() for p in self.pidnet.parameters()) if self.use_pidnet else 0
        return {
            "segformer_params": seg_params,
            "pidnet_params": pid_params,
            "total_params": seg_params + pid_params,
            "architecture": "SegFormer-B2 + PIDNet" if self.use_pidnet else "SegFormer-B2",
            "in_channels": 6,
            "num_classes": self.num_classes,
        }


# ============================================================
#  后处理: 凸包提取 + 置信度评估
# ============================================================

def convex_hull_to_polygon(hull_points):
    """将凸包顶点 (N,2) 转换为标准多边形格式

    Args:
        hull_points: (N, 2) 凸包顶点数组, 图像坐标系
    Returns:
        polygon: dict
            vertices: list of (x, y) tuples
            area_px: 多边形面积 (像素)
            valid: 多边形是否有效 (>=3 个顶点)
    """
    if hull_points is None or len(hull_points) < 3:
        return {"vertices": [], "area_px": 0, "valid": False}

    vertices = [(int(pt[0]), int(pt[1])) for pt in hull_points]
    area = cv2.contourArea(hull_points[:, None, :].astype(np.float32))
    return {"vertices": vertices, "area_px": area, "valid": True}


def extract_drivable_hull(probs, conf_threshold=0.5, min_area=100):
    """从分割概率图中提取可行驶区域凸包

    Args:
        probs: (3, H, W) Softmax 概率 (可行驶/不可行驶/不确定)
        conf_threshold: 可行驶区域置信度阈值
        min_area: 最小凸包面积 (像素)
    Returns:
        hull_points: (N, 2) 凸包顶点 (图像坐标)
        drivable_area_px: 可行驶区域面积 (像素)
        confidence: 平均置信度
    """
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    drv_prob = probs[0]
    mask = (drv_prob > conf_threshold).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    cts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cts:
        return np.zeros((0, 2), dtype=np.int32), 0, 0.0
    all_pts = np.vstack([c.squeeze(1) for c in cts if len(c) >= 3])
    if len(all_pts) < 3:
        return np.zeros((0, 2), dtype=np.int32), 0, 0.0
    hull = cv2.convexHull(all_pts).squeeze(1)
    area = cv2.contourArea(hull[:, None, :].astype(np.float32))
    if area < min_area:
        return np.zeros((0, 2), dtype=np.int32), 0, 0.0
    mask_bool = drv_prob > conf_threshold
    confidence = float(drv_prob[mask_bool].mean()) if mask_bool.sum() > 0 else 0.0
    return hull, area, confidence


def evaluate_uncertainty(probs, entropy_threshold=0.4):
    """评估不确定区域

    Args:
        probs: (3, H, W) 概率图
        entropy_threshold: 熵阈值 [0,1], 越高越容忍不确定
    Returns:
        uncertain_mask: (H, W) bool, 不确定区域掩码
        uncertain_ratio: float, 不确定区域占比 [0,1]
    """
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    eps = 1e-10
    entropy = -np.sum(probs * np.log(probs + eps), axis=0)
    max_entropy = np.log(3)
    normalized_entropy = entropy / max_entropy
    uncertain = normalized_entropy > entropy_threshold
    ratio = float(uncertain.sum()) / uncertain.size
    return uncertain, ratio


def drivable_fallback_strategy(probs, seg_conf, uncertain_ratio,
                               conf_threshold=0.5, min_area=100,
                               conservative_erode_ratio=0.2):
    """不确定区域回退策略

    三级决策:
      - 高置信度 (conf > 0.7): 直接输出凸包
      - 中置信度 (0.4 < conf <= 0.7): 保守凸包 (内缩 20%)
      - 低置信度 (conf <= 0.4): 回退至空 (安全停车)
      - 高不确定区域占比 (> 0.5): 强制保守模式

    Args:
        probs: (3, H, W) 概率图
        seg_conf: 可行驶区域平均置信度
        uncertain_ratio: 不确定区域占比
        conf_threshold: 可行驶概率阈值
        min_area: 最小凸包面积
        conservative_erode_ratio: 保守模式下凸包内缩比例
    Returns:
        polygon: dict
            vertices: [(x, y), ...] 多边形顶点
            area_px: 面积
            confidence: 平均置信度
            uncertain_ratio: 不确定占比
            decision: "direct" | "conservative" | "fallen_back"
            fallback_reason: str | None
            valid: bool
    """
    decision = "direct"
    fallback_reason = None

    # Step 1: 提取原始凸包
    hull, area_px, confidence = extract_drivable_hull(
        probs, conf_threshold=conf_threshold, min_area=min_area
    )

    # Step 2: 三级决策
    if seg_conf <= 0.4:
        # 低置信度: 回退至空
        decision = "fallen_back"
        fallback_reason = f"low_confidence:{seg_conf:.3f}"
        result = {
            "vertices": [], "area_px": 0, "confidence": seg_conf,
            "uncertain_ratio": uncertain_ratio,
            "decision": decision, "fallback_reason": fallback_reason, "valid": False,
        }
        return result

    if uncertain_ratio > 0.5:
        # 高不确定: 强制保守模式
        decision = "conservative"
        fallback_reason = f"high_uncertainty:{uncertain_ratio:.3f}"

    if seg_conf <= 0.7:
        # 中置信度: 保守模式 (凸包内缩)
        if decision == "direct":
            decision = "conservative"
            fallback_reason = f"medium_confidence:{seg_conf:.3f}"

    # Step 3: 构建多边形
    if hull is None or len(hull) < 3:
        result = {
            "vertices": [], "area_px": 0, "confidence": seg_conf,
            "uncertain_ratio": uncertain_ratio,
            "decision": decision, "fallback_reason": fallback_reason, "valid": False,
        }
        return result

    # 保守模式下内缩凸包
    if decision == "conservative" and len(hull) >= 3:
        # 使用 cv2.erode 缩小掩码, 重新提取凸包
        mask = np.zeros((probs.shape[1], probs.shape[2]), dtype=np.uint8)
        cv2.fillPoly(mask, [hull[:, None, :].astype(np.int32)], 255)
        erode_kernel_size = max(3, int(min(mask.shape) * conservative_erode_ratio / 2) * 2 + 1)
        kernel = np.ones((erode_kernel_size, erode_kernel_size), np.uint8)
        eroded = cv2.erode(mask, kernel, iterations=1)
        cts, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cts:
            all_pts = np.vstack([c.squeeze(1) for c in cts if len(c) >= 3])
            if len(all_pts) >= 3:
                hull_eroded = cv2.convexHull(all_pts).squeeze(1)
                area_eroded = cv2.contourArea(hull_eroded[:, None, :].astype(np.float32))
                if area_eroded >= min_area:
                    hull = hull_eroded
                    area_px = area_eroded

    vertices = [(int(pt[0]), int(pt[1])) for pt in hull]
    result = {
        "vertices": vertices, "area_px": area_px,
        "confidence": confidence,
        "uncertain_ratio": uncertain_ratio,
        "decision": decision,
        "fallback_reason": fallback_reason,
        "valid": True,
    }
    return result


def seg_postprocess(probs, conf_threshold=0.5, min_area=100,
                    entropy_threshold=0.4, conservative_erode_ratio=0.2):
    """完整的可行驶区域后处理管线

    串联: 凸包提取 → 置信度评估 → 不确定区域分析 → 回退策略

    Args:
        probs: (3, H, W) 概率图
        conf_threshold: 可行驶概率阈值
        min_area: 最小凸包面积
        entropy_threshold: 熵阈值
        conservative_erode_ratio: 保守模式下凸包内缩比例
    Returns:
        output: dict
            drivable_polygon: 可行驶区域多边形 (含 vertices, area_px, valid)
            uncertainty: 不确定区域分析 (mask, ratio)
            confidence: 可行驶区域平均置信度
            decision: "direct" | "conservative" | "fallen_back"
            fallback_reason: str | None
    """
    # 1. 基本凸包提取 + 置信度
    hull, area_px, seg_conf = extract_drivable_hull(
        probs, conf_threshold=conf_threshold, min_area=min_area
    )

    # 2. 不确定区域评估
    uncert_mask, uncert_ratio = evaluate_uncertainty(
        probs, entropy_threshold=entropy_threshold
    )

    # 3. 回退策略
    strategy = drivable_fallback_strategy(
        probs, seg_conf, uncert_ratio,
        conf_threshold=conf_threshold, min_area=min_area,
        conservative_erode_ratio=conservative_erode_ratio,
    )

    # 4. 多边形转换
    polygon = convex_hull_to_polygon(hull) if strategy["valid"] else {
        "vertices": [], "area_px": 0, "valid": False
    }

    # 5. 合并输出
    output = {
        "drivable_polygon": strategy,
        "polygon": polygon,
        "confidence": seg_conf,
        "uncertain_mask": uncert_mask,
        "uncertain_ratio": uncert_ratio,
        "decision": strategy["decision"],
        "fallback_reason": strategy["fallback_reason"],
    }
    return output
