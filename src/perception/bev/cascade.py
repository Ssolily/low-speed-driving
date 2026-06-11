import torch
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional


@dataclass
class CascadeResult:
    """级联决策结果"""
    source: str
    hull_pixels: np.ndarray
    hull_bev: np.ndarray
    area_m2: float
    confidence: float
    uncertain_ratio: float
    decision: str
    fallback_reason: Optional[str] = None
    segformer_hull: Optional[np.ndarray] = None
    segformer_confidence: Optional[float] = None


class DrivableCascadeScheduler:
    """粗精两级级联调度器 — LOT DrivableHead(粗估计) → SegFormer(精分割)

    决策流程:
      LOT DrivableHead (2ms)
        ├─ 置信度高 (>=0.85) ──→ 直接输出凸包 (跳过 SegFormer)
        ├─ 置信度中 (0.5-0.85) → 触发 SegFormer 精分割 (20ms)
        └─ 置信度低 (<0.5)     → 触发 SegFormer
                                 ├─ 仍低于 0.5 → 超声雷达 Fallback
                                 └─ >=0.5 → 输出 SegFormer 结果
    """

    def __init__(self, high_conf_thr=0.85, low_conf_thr=0.5,
                 segformer=None, bev_res=0.2, bev_h=100, bev_w=150):
        self.high_conf_thr = high_conf_thr
        self.low_conf_thr = low_conf_thr
        self.segformer = segformer
        self.bev_res = bev_res
        self.bev_h = bev_h
        self.bev_w = bev_w

    def _bev_to_meters(self, pts_pixels):
        if len(pts_pixels) == 0:
            return np.zeros((0, 2))
        x = (pts_pixels[:, 0] - self.bev_w / 2) * self.bev_res
        y = (self.bev_h - pts_pixels[:, 1]) * self.bev_res - 15.0
        return np.stack([x, y], axis=1)

    def _compute_lot_hull(self, drv_probs):
        """从 LOT DrivableHead 输出提取凸包"""
        drivable = drv_probs[0]
        uncertain = drv_probs[2]
        mask = (drivable > 0.5).astype(np.uint8)
        cts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_pixels = np.zeros((0, 2), dtype=np.int32)
        area_m2 = 0.0
        if cts:
            all_pts = np.vstack([c.squeeze(1) for c in cts if len(c) >= 3])
            if len(all_pts) >= 3:
                hull_pixels = cv2.convexHull(all_pts).squeeze(1).astype(np.int32)
                area_px = cv2.contourArea(hull_pixels[:, None, :].astype(np.float32))
                area_m2 = area_px * (self.bev_res ** 2)
        confidence = 0.0
        if hull_pixels.shape[0] >= 3:
            hull_mask = np.zeros(drivable.shape, dtype=np.uint8)
            cv2.fillPoly(hull_mask, [hull_pixels], 1)
            confidence = float(drivable[hull_mask > 0].mean()) if hull_mask.sum() > 0 else 0.0
        total = drivable.shape[0] * drivable.shape[1]
        uncertain_ratio = float((uncertain > 0.4).sum()) / max(total, 1)
        return {"hull_pixels": hull_pixels, "hull_bev": self._bev_to_meters(hull_pixels),
                "area_m2": area_m2, "confidence": confidence,
                "uncertain_ratio": uncertain_ratio}

    def _compute_segformer_result(self, stacked_image):
        from src.segmentation import seg_postprocess
        seg_logits, seg_probs = self.segformer(stacked_image)
        seg_result = seg_postprocess(
            seg_probs[0], conf_threshold=0.5, min_area=100,
            entropy_threshold=0.4, conservative_erode_ratio=0.2)
        hull_pts = seg_result["drivable_polygon"]["vertices"]
        hull = np.array(hull_pts, dtype=np.int32) if hull_pts else np.zeros((0, 2), dtype=np.int32)
        return {"hull_pixels": hull, "area_px": seg_result["drivable_polygon"]["area_px"],
                "confidence": seg_result["confidence"],
                "uncertain_ratio": seg_result["uncertain_ratio"],
                "decision": seg_result["decision"],
                "fallback_reason": seg_result["fallback_reason"]}

    def decide(self, drv_probs, segformer_input=None, lot_only=False):
        """执行级联决策"""
        lot_r = self._compute_lot_hull(drv_probs)
        confidence = lot_r["confidence"]
        lot_hull = lot_r["hull_pixels"]

        if lot_only:
            return CascadeResult(source="lot", hull_pixels=lot_hull,
                hull_bev=lot_r["hull_bev"], area_m2=lot_r["area_m2"],
                confidence=confidence, uncertain_ratio=lot_r["uncertain_ratio"],
                decision="direct" if confidence >= self.high_conf_thr else "conservative")

        if confidence >= self.high_conf_thr:
            return CascadeResult(source="lot", hull_pixels=lot_hull,
                hull_bev=lot_r["hull_bev"], area_m2=lot_r["area_m2"],
                confidence=confidence, uncertain_ratio=lot_r["uncertain_ratio"],
                decision="direct")

        if self.segformer is None or segformer_input is None:
            return CascadeResult(source="lot", hull_pixels=lot_hull,
                hull_bev=lot_r["hull_bev"], area_m2=lot_r["area_m2"],
                confidence=confidence, uncertain_ratio=lot_r["uncertain_ratio"],
                decision="conservative", fallback_reason="segformer_unavailable")

        seg_r = self._compute_segformer_result(segformer_input)
        seg_conf = seg_r["confidence"]

        if seg_conf >= self.low_conf_thr:
            hull = lot_hull if seg_r["hull_pixels"].shape[0] < 3 else seg_r["hull_pixels"]
            return CascadeResult(source="segformer", hull_pixels=hull,
                hull_bev=self._bev_to_meters(hull), area_m2=seg_r["area_px"],
                confidence=seg_conf, uncertain_ratio=seg_r["uncertain_ratio"],
                decision=seg_r["decision"], fallback_reason=seg_r.get("fallback_reason"),
                segformer_hull=seg_r["hull_pixels"], segformer_confidence=seg_conf)

        return CascadeResult(source="fallback",
            hull_pixels=np.zeros((0, 2), dtype=np.int32),
            hull_bev=np.zeros((0, 2)), area_m2=0.0, confidence=seg_conf,
            uncertain_ratio=seg_r["uncertain_ratio"], decision="fallen_back",
            fallback_reason=f"low_confidence_lot:{confidence:.3f}_seg:{seg_conf:.3f}",
            segformer_hull=seg_r["hull_pixels"], segformer_confidence=seg_conf)
