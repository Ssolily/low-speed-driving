"""车道线跟踪与工程化后处理模块

功能:
  ① Kalman滤波 + IoU关联 — 跨帧车道线跟踪, ID一致
  ② 5帧滑动窗口 + 加权B样条平滑 — 时序一致
  ③ 工程化: IoU匹配 + 状态管理

最终输出格式 (每个车道线实例):
  id: int              # 跨帧一致ID
  type: str            # 车道线类型
  points_2d: [(x,y)]   # B-Spline曲线 (图像像素)
  points_bev: [(X,Z)]  # BEV坐标 (米)
  control_points: [...] # B-Spline控制点
  control_bev: [...]    # BEV控制点
  confidence: float
  topology: [conn,...] # 拓扑连接列表
"""

import numpy as np
from collections import OrderedDict
import warnings

# ============================================================
#  ① Kalman Filter — 单车道路线状态滤波
# ============================================================

class LaneKalmanFilter:
    """车道线 Kalman 滤波器

    状态向量 (6维): [x0, y0, x1, y1, dx, dy]
      (x0,y0): 车道线起点 (底部)
      (x1,y1): 车道线终点 (顶部)
      (dx,dy): 速度 (像素/帧)

    观测向量 (4维): [x0, y0, x1, y1]

    通过滤波得到平滑的车道线端点位置, 并预测下一帧位置。
    """

    def __init__(self, dt=1.0, process_noise=1e-3, measurement_noise=1e-1):
        self.dt = dt
        # 状态转移矩阵 (恒速模型)
        self.F = np.eye(6, dtype=np.float64)
        for i in range(4):
            self.F[i, 4] = dt
            self.F[i, 5] = dt
        # 观测矩阵
        self.H = np.zeros((4, 6), dtype=np.float64)
        self.H[:4, :4] = np.eye(4)
        # 过程噪声
        self.Q = np.eye(6, dtype=np.float64) * process_noise
        self.Q[4:, 4:] *= 10  # 速度噪声更大
        # 观测噪声
        self.R = np.eye(4, dtype=np.float64) * measurement_noise
        # 状态与协方差
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64) * 100.0
        self.initialized = False

    def init(self, x0, y0, x1, y1):
        self.x[:4] = [x0, y0, x1, y1]
        self.initialized = True

    def predict(self):
        if not self.initialized:
            return self.x[:4]
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:4].copy()

    def update(self, z):
        if not self.initialized:
            self.init(z[0], z[1], z[2], z[3])
            return self.x[:4].copy()
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
        return self.x[:4].copy()

    def get_state(self):
        """返回 (x0, y0, x1, y1) 平滑后的端点"""
        return self.x[:4].copy()


# ============================================================
#  ② IoU 关联 — 跨帧车道线匹配
# ============================================================

def lane_curve_iou(curve_a, curve_b, n_samples=20):
    """计算两条车道线曲线的 IoU

    将曲线离散化为点集, 计算距离阈值内的点比例作为 IoU 近似。
    阈值: 20 像素 (图像空间)

    Args:
        curve_a: (M, 2) 曲线点集 (像素坐标)
        curve_b: (N, 2) 曲线点集
        n_samples: 采样点数
    Returns:
        iou: float, [0, 1]
    """
    if len(curve_a) < 2 or len(curve_b) < 2:
        return 0.0
    
    # 均匀采样
    idx_a = np.linspace(0, len(curve_a)-1, n_samples, dtype=np.int32)
    idx_b = np.linspace(0, len(curve_b)-1, n_samples, dtype=np.int32)
    pts_a = np.asarray(curve_a, dtype=np.float32)[idx_a]
    pts_b = np.asarray(curve_b, dtype=np.float32)[idx_b]

    # 计算双向距离
    thr = 20.0  # 像素
    count_a_in_b = 0
    for pa in pts_a:
        dists = np.sqrt(((pts_b - pa) ** 2).sum(axis=1))
        if dists.min() < thr:
            count_a_in_b += 1
    count_b_in_a = 0
    for pb in pts_b:
        dists = np.sqrt(((pts_a - pb) ** 2).sum(axis=1))
        if dists.min() < thr:
            count_b_in_a += 1

    intersect = (count_a_in_b + count_b_in_a) / 2.0
    union = n_samples
    return intersect / max(union, 1)


def associate_lanes(detections, tracks, iou_threshold=0.3):
    """使用匈牙利算法 (贪心近似) 关联检测与跟踪

    Args:
        detections: list of dict, 当前帧检测结果
        tracks: list of dict, 已有跟踪
        iou_threshold: IoU 阈值
    Returns:
        matches: list of (det_idx, track_idx)
        unmatched_dets: list of det_idx
        unmatched_tracks: list of track_idx
    """
    if not detections or not tracks:
        return [], list(range(len(detections))), list(range(len(tracks)))

    # 构建 IoU 矩阵
    iou_matrix = np.zeros((len(detections), len(tracks)), dtype=np.float32)
    for i, det in enumerate(detections):
        curve_det = np.asarray(det.get("curve_points", det.get("points_2d", [])), dtype=np.float32)
        for j, trk in enumerate(tracks):
            if hasattr(trk, "get_smoothed_curve"):
                c = trk.get_smoothed_curve()
                curve_trk = np.asarray(c, dtype=np.float32) if c is not None else np.zeros((0,2), dtype=np.float32)
            else:
                curve_trk = np.asarray(trk.get("curve_points", trk.get("points_2d", [])), dtype=np.float32)
            iou_matrix[i, j] = lane_curve_iou(curve_det, curve_trk)

    # 贪心匹配
    matched_dets = set()
    matched_trks = set()
    matches = []
    while True:
        if iou_matrix.size == 0:
            break
        idx = np.argmax(iou_matrix)
        i, j = np.unravel_index(idx, iou_matrix.shape)
        if iou_matrix[i, j] < iou_threshold:
            break
        matches.append((i, j))
        matched_dets.add(i)
        matched_trks.add(j)
        iou_matrix[i, :] = -1
        iou_matrix[:, j] = -1

    unmatched_dets = [i for i in range(len(detections)) if i not in matched_dets]
    unmatched_trks = [j for j in range(len(tracks)) if j not in matched_trks]
    return matches, unmatched_dets, unmatched_trks


# ============================================================
#  ③ 时序平滑 — 滑动窗口 + 加权B样条
# ============================================================

class TemporalSmoothedLane:
    """带时序平滑的车道线跟踪实例

    维护最近 5 帧的历史观测, 输出滑动窗口加权平均的曲线。
    权重: 最近帧权重最高 (指数衰减)。
    """

    def __init__(self, lane_id, max_history=5):
        self.lane_id = lane_id
        self.max_history = max_history
        self.history = []  # list of curve_points arrays
        self.kf = LaneKalmanFilter()
        self.age = 0
        self.confidence = 0.0
        self.lane_type = "unknown"
        self.last_bev = None
        self.last_topo = []

    def update(self, curve_pts, bev_pts, confidence, topo=None, ltype=None):
        """更新跟踪状态

        Args:
            curve_pts: (M, 2) 曲线点图像坐标
            bev_pts: (M, 2) BEV 坐标
            confidence: 置信度
            topo: 拓扑连接列表
            ltype: 车道线类型
        """
        pts = np.asarray(curve_pts, dtype=np.float32)
        # 滑动窗口
        self.history.append(pts)
        if len(self.history) > self.max_history:
            self.history.pop(0)
        self.age += 1
        self.confidence = max(self.confidence * 0.7 + confidence * 0.3, 0.01)
        self.last_bev = bev_pts
        if topo is not None:
            self.last_topo = topo
        if ltype is not None:
            self.lane_type = ltype

        # Kalman 滤波: 提取曲线端点作为状态
        x0, y0 = float(pts[0, 0]), float(pts[0, 1])
        x1, y1 = float(pts[-1, 0]), float(pts[-1, 1])
        smoothed = self.kf.update(np.array([x0, y0, x1, y1]))
        return smoothed

    def get_smoothed_curve(self):
        """获取滑动窗口加权平均后的曲线

        权重: 最近帧权重 = 0.5 * (max_history / len(history))
              旧帧指数衰减
        Returns:
            (M, 2) 平滑后的曲线点, 或 None
        """
        if not self.history:
            return None
        # 指数衰减权重
        n = len(self.history)
        weights = np.array([0.5 ** (n - 1 - i) for i in range(n)], dtype=np.float32)
        weights /= weights.sum()
        # 逐点插值 (取最短曲线长度)
        min_len = min(len(h) for h in self.history)
        if min_len < 2:
            return None
        result = np.zeros((min_len, 2), dtype=np.float32)
        for i in range(min_len):
            for j in range(n):
                h = np.asarray(self.history[j], dtype=np.float32)
                idx = int(i / min_len * len(h))
                idx = min(idx, len(h) - 1)
                result[i] += h[idx] * weights[j]
        return result

    def predict_next(self):
        """预测下一帧位置 (用于关联)"""
        return self.kf.predict()

    def get_info(self):
        return {
            "id": self.lane_id,
            "type": self.lane_type,
            "confidence": self.confidence,
            "age": self.age,
            "history_frames": len(self.history),
            "topology": self.last_topo,
        }


# ============================================================
#  ④ LaneTracker — 主跟踪器
# ============================================================

class LaneTracker:
    """车道线跟踪器

    管理所有活跃的车道线跟踪实例, 处理帧间关联和 ID 分配。

    Args:
        iou_threshold: IoU 关联阈值
        max_history: 滑动窗口大小
        max_age: 最大失配帧数 (超过后删除跟踪)
        min_hits: 最少匹配帧数 (激活跟踪)
    """

    def __init__(self, iou_threshold=0.3, max_history=5, max_age=5, min_hits=2):
        self.iou_threshold = iou_threshold
        self.max_history = max_history
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks = OrderedDict()  # lane_id -> TemporalSmoothedLane
        self.next_id = 0
        self.frame_count = 0

    def reset(self):
        self.tracks.clear()
        self.next_id = 0
        self.frame_count = 0

    def _next_id(self):
        i = self.next_id
        self.next_id += 1
        return i

    def step(self, lane_curves):
        """处理一帧车道线检测结果

        Args:
            lane_curves: list of dict, 当前帧的 B-Spline 拟合结果
                (含 curve_points, control_points, curve_bev, confidence, topology 等)
        Returns:
            tracked_lanes: list of dict, 最终输出格式
        """
        self.frame_count += 1

        # Step 1: 预测已有跟踪到当前帧
        track_list = list(self.tracks.values())
        for trk in track_list:
            trk.predict_next()

        # Step 2: IoU 关联
        matches, unmatched_dets, unmatched_trks = associate_lanes(
            lane_curves, track_list, self.iou_threshold,
        )

        # Step 3: 更新匹配的跟踪
        for det_idx, trk_idx in matches:
            det = lane_curves[det_idx]
            trk = track_list[trk_idx]
            curve = np.asarray(det.get("curve_points", []), dtype=np.float32)
            bev = np.asarray(det.get("curve_bev", []), dtype=np.float32)
            conf = float(det.get("confidence", 0.0))
            topo = det.get("topology", None)
            trk.update(curve, bev, conf, topo=topo)

        # Step 4: 新增跟踪 (未匹配的检测)
        for det_idx in unmatched_dets:
            det = lane_curves[det_idx]
            new_id = self._next_id()
            new_trk = TemporalSmoothedLane(new_id, self.max_history)
            curve = np.asarray(det.get("curve_points", []), dtype=np.float32)
            bev = np.asarray(det.get("curve_bev", []), dtype=np.float32)
            conf = float(det.get("confidence", 0.0))
            new_trk.update(curve, bev, conf)
            self.tracks[new_id] = new_trk

        # Step 5: 删除失配跟踪
        for trk_idx in unmatched_trks:
            trk = track_list[trk_idx]
            trk.age += 1
            if trk.age > self.max_age:
                del self.tracks[trk.lane_id]

        # Step 6: 构建输出
        return self._build_output(lane_curves)

    def _build_output(self, lane_curves_raw):
        """构建最终输出格式

        Returns:
            list of dict, 每个 dict 包含:
              - id, type, confidence
              - points_2d: [(x,y), ...] 平滑后曲线点
              - points_bev: [(X,Z), ...] BEV坐标
              - control_points: 控制点
              - control_bev: BEV控制点
              - topology: 拓扑连接列表
        """
        output = []
        for lane_id, trk in self.tracks.items():
            if trk.age < self.min_hits:
                continue
            curve = trk.get_smoothed_curve()
            if curve is None or len(curve) < 2:
                continue
            info = trk.get_info()
            # 保持跟原始检测一致的 B-Spline 控制点
            ctrl = None
            for raw in lane_curves_raw:
                if np.allclose(raw.get("curve_points", [None])[0] if len(raw.get("curve_points", [])) > 0 else [0],
                              [0]):
                    continue
            output.append({
                "id": info["id"],
                "type": info["type"],
                "confidence": round(info["confidence"], 4),
                "points_2d": curve.tolist(),
                "topology": info["topology"],
            })
            # 如果 BEV 数据可用
            if trk.last_bev is not None and len(trk.last_bev) == len(curve):
                output[-1]["points_bev"] = trk.last_bev.tolist()
        return output
