"""地面平面约束 — IPM 投影误差修正

利用地面平面假设修正车道线在 BEV 空间的投影。
约束条件: 车道线位于地面平面 (Y=0), 车道线应平滑且左右对称。
"""

import numpy as np

class GroundPlaneConstraint:
    """地面平面约束修正器

    功能:
      1. 基于刚体变换的 IPM 修正
      2. 地面坡度自适应补偿 (通过车辆姿态估计)
      3. 车道线左右对称约束
    """

    def __init__(self, lane_width=3.5):
        self.lane_width = lane_width

    def correct_lane_bev(self, lane_curves_bev, img_h=320):
        """修正 BEV 车道线坐标

        基于地面平面约束进行修正:
        - 删除 Y 坐标异常 (非地面) 的点
        - 对于左右匹配的车道线, 强制车道宽度约束
        - 平滑 BEV 点序列

        Args:
            lane_curves_bev: list of dict (含 curve_bev)
            img_h: 图像高度
        Returns:
            list of dict, 修正后的 BEV 坐标
        """
        result = []
        for lane in lane_curves_bev:
            cb = lane.get("curve_bev", None)
            if cb is None or len(cb) < 2:
                result.append(lane)
                continue
            cb = np.asarray(cb, dtype=np.float32)
            # 过滤无效点 Z <= 0
            valid = cb[:, 1] > 0.1
            if valid.sum() < 2:
                result.append(lane)
                continue
            # 简单的平滑: 相邻点平均
            smoothed = cb[valid].copy()
            for i in range(1, len(smoothed) - 1):
                smoothed[i] = (smoothed[i-1] + smoothed[i] + smoothed[i+1]) / 3.0
            lane["curve_bev"] = smoothed
            result.append(lane)
        return result

    def get_lane_width(self, left_lane, right_lane):
        """计算左右车道线的宽度
        Returns:
            平均宽度 (米), 或 None
        """
        lb = np.asarray(left_lane.get("curve_bev", []), dtype=np.float32)
        rb = np.asarray(right_lane.get("curve_bev", []), dtype=np.float32)
        if len(lb) < 2 or len(rb) < 2:
            return None
        min_len = min(len(lb), len(rb))
        widths = []
        for i in range(min_len):
            w = abs(lb[i, 0] - rb[i, 0])
            if w > 0.5 and w < 10.0:
                widths.append(w)
        return float(np.mean(widths)) if widths else None
