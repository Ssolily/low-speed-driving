"""三次均匀B样条曲线拟合模块 (Cubic Uniform B-Spline)

功能:
  基于 CondLaneNet 输出的逐行关键点, 对每条车道线拟合三次均匀B样条曲线。
  利用B样条的局部可控性, 实现平滑且灵活的车道线表示。

算法流程:
  输入: CondLaneNet 逐行提议 (confidences, x_positions, row_indices)
    |
    v
  ① 关键点提取: 对每行取置信度最高的车道点, 过滤低置信度点
    |
    v
  ② 车道实例聚类: 按 x 坐标连续性将点分组为不同车道线
    |
    v
  ③ B样条控制点拟合: 对每条车道线, 用最小二乘法拟合控制点
    |
    v
  ④ 曲线评估: 在密集采样点评估 B 样条, 生成平滑曲线
    |
    v
  输出: 每条车道线的控制点 + 密集采样曲线点 + 类型 + 置信度

B样条数学形式 (Cubic Uniform B-Spline):
  对于控制点 P0, P1, P2, P3:
    P(t) = 1/6 * sum(N_i(t) * P_i)  for i = 0..3
  其中 N_i(t) 是三次均匀B样条基函数, t in [0, 1]
  
  局部可控性: 移动单个控制点只影响附近 4 段曲线
"""

import torch
import numpy as np


def cubic_bspline_basis(t):
    """计算三次均匀 B 样条的 4 个基函数值
    
    简化形式:
      N0(t) = (1-t)^3 / 6
      N1(t) = (3t^3 - 6t^2 + 4) / 6
      N2(t) = (-3t^3 + 3t^2 + 3t + 1) / 6
      N3(t) = t^3 / 6
    
    Args:
        t: 标量或数组, 参数值在 [0, 1]
    Returns:
        basis: (..., 4) 四个基函数值
    """
    t = np.asarray(t, dtype=np.float32)
    orig_shape = t.shape
    t = t.reshape(-1)
    
    t2 = t * t
    t3 = t2 * t
    
    basis = np.zeros((t.shape[0], 4), dtype=np.float32)
    basis[:, 0] = (1 - t) ** 3 / 6.0
    basis[:, 1] = (3*t3 - 6*t2 + 4) / 6.0
    basis[:, 2] = (-3*t3 + 3*t2 + 3*t + 1) / 6.0
    basis[:, 3] = t3 / 6.0
    
    return basis.reshape(*orig_shape, 4)


def evaluate_bspline(control_points, num_eval=100):
    """评估三次均匀B样条曲线
    
    Args:
        control_points: (N, 2) 控制点坐标, N >= 4
        num_eval: 评估点数
    Returns:
        curve: (num_eval, 2) 曲线上的点坐标
    """
    N = len(control_points)
    if N < 4:
        t = np.linspace(0, 1, num_eval)
        result = np.zeros((num_eval, 2), dtype=np.float32)
        for i in range(2):
            result[:, i] = np.interp(t, np.linspace(0, 1, N), control_points[:, i])
        return result
    
    num_segments = N - 3
    total_samples = num_eval
    t_global_arr = np.linspace(0, 1, total_samples, endpoint=False)
    
    result = np.zeros((total_samples, 2), dtype=np.float32)
    
    for i in range(total_samples):
        tg = t_global_arr[i]
        seg_idx = int(tg * num_segments)
        seg_idx = min(seg_idx, num_segments - 1)
        t_local = tg * num_segments - seg_idx
        
        ctrl = control_points[seg_idx:seg_idx + 4]
        basis = cubic_bspline_basis(t_local).reshape(-1)
        result[i] = (basis[:, np.newaxis] * ctrl).sum(axis=0)
    
    return result


def fit_bspline_least_squares(points, num_control_points=None):
    """最小二乘法拟合三次均匀B样条控制点
    
    Args:
        points: (M, 2) 待拟合数据点
        num_control_points: 控制点数量, 默认自适应
    Returns:
        control_points: (N, 2) 拟合控制点
    """
    M = len(points)
    if M < 2:
        return points.copy() if len(points) > 0 else np.zeros((0, 2), dtype=np.float32)
    
    if num_control_points is None:
        num_control_points = min(M, max(4, M // 3))
    
    N = num_control_points
    
    if N < 4:
        t_in = np.linspace(0, 1, M)
        t_out = np.linspace(0, 1, N)
        result = np.zeros((N, 2), dtype=np.float32)
        for i in range(2):
            result[:, i] = np.interp(t_out, t_in, points[:, i])
        return result
    
    # 弦长参数化
    diffs = np.diff(points, axis=0)
    seg_len = np.sqrt((diffs ** 2).sum(axis=1))
    seg_len = np.maximum(seg_len, 1e-8)
    t_params = np.zeros(M)
    t_params[1:] = np.cumsum(seg_len)
    t_params = t_params / t_params[-1]
    
    num_segments = N - 3
    
    # 设计矩阵 A: (M, N)
    A = np.zeros((M, N), dtype=np.float32)
    
    for i in range(M):
        t = t_params[i]
        seg_idx = int(t * num_segments)
        seg_idx = min(seg_idx, num_segments - 1)
        t_local = t * num_segments - seg_idx
        if t_local >= 1.0:
            t_local = 0.999
            seg_idx = num_segments - 1
        
        basis = cubic_bspline_basis(t_local).reshape(-1)
        for k in range(4):
            idx = seg_idx + k
            if idx < N:
                A[i, idx] = basis[k]
    
    # 最小二乘: A * control = points
    try:
        ATA = A.T @ A
        reg = 1e-6 * np.eye(N, dtype=np.float32)
        cx = np.linalg.solve(ATA + reg, A.T @ points[:, 0])
        cy = np.linalg.solve(ATA + reg, A.T @ points[:, 1])
        ctrl = np.stack([cx, cy], axis=1)
    except np.linalg.LinAlgError:
        t_out = np.linspace(0, 1, N)
        ctrl = np.zeros((N, 2), dtype=np.float32)
        for i in range(2):
            ctrl[:, i] = np.interp(t_out, t_params, points[:, i])
    
    return ctrl


def extract_lane_points(confidences, x_positions, conf_threshold=0.5, img_w=480, img_h=320):
    """从 CondLaneNet 输出中提取车道关键点
    
    Args:
        confidences: (H, W) 置信度图
        x_positions: (H, W) 归一化 x 坐标 [0,1]
        conf_threshold: 置信度阈值
        img_w: 原始图像宽度
        img_h: 原始图像高度
    Returns:
        points: (N, 2) 关键点像素坐标 [[x, y], ...]
    """
    H, W = confidences.shape
    points_list = []
    
    for row in range(H):
        row_conf = confidences[row, :]
        row_xpos = x_positions[row, :]
        max_idx = np.argmax(row_conf)
        max_conf = row_conf[max_idx]
        
        if max_conf > conf_threshold:
            x_norm = row_xpos[max_idx]
            x_pixel = x_norm * img_w
            y_pixel = (row / H) * img_h
            points_list.append([x_pixel, y_pixel])
    
    if not points_list:
        return np.zeros((0, 2), dtype=np.float32)
    return np.array(points_list, dtype=np.float32)


def cluster_lane_points(points, max_x_gap=50, min_points=3):
    """将关键点聚类为车道线实例
    
    从下到上扫描, 连续行之间 x 差距小于阈值的归为同一条车道线
    
    Args:
        points: (N, 2) 关键点 [x, y]
        max_x_gap: 相邻行 x 差距阈值
        min_points: 每条车道线最少点数
    Returns:
        lanes: list of (M_i, 2) arrays
    """
    if len(points) < 2:
        return [points] if len(points) >= min_points else []
    
    sorted_idx = np.argsort(points[:, 1])
    sorted_pts = points[sorted_idx]
    
    lanes = []
    used = set()
    
    for i in range(len(sorted_pts)):
        if i in used:
            continue
        
        lane = [sorted_pts[i]]
        used.add(i)
        cur_x = sorted_pts[i, 0]
        cur_y = sorted_pts[i, 1]
        
        for j in range(i + 1, len(sorted_pts)):
            if j in used:
                continue
            dx = abs(sorted_pts[j, 0] - cur_x)
            dy = sorted_pts[j, 1] - cur_y
            if dx < max_x_gap and dy > 0:
                lane.append(sorted_pts[j])
                used.add(j)
                cur_x = sorted_pts[j, 0]
                cur_y = sorted_pts[j, 1]
        
        if len(lane) >= min_points:
            lanes.append(np.array(lane, dtype=np.float32))
    
    return lanes


class LaneBSplineFitter:
    """车道线 B 样条曲线拟合器
    
    对 CondLaneNet 逐行提议进行后处理:
      1. 提取高置信度车道关键点
      2. 聚类为车道线实例
      3. 对每条车道线拟合三次均匀 B 样条
      4. 输出: 控制点 + 密集采样曲线
    
    Args:
        conf_threshold: 置信度阈值
        max_x_gap: 聚类相邻行最大 x 差距
        min_points: 每条车道线最少关键点数
        num_control_points: B 样条控制点数量
        num_eval_points: 曲线采样点数
    """
    def __init__(self, conf_threshold=0.5, max_x_gap=50, min_points=3,
                 num_control_points=None, num_eval_points=100):
        self.conf_threshold = conf_threshold
        self.max_x_gap = max_x_gap
        self.min_points = min_points
        self.num_control_points = num_control_points
        self.num_eval_points = num_eval_points
    
    def fit(self, confidences, x_positions, row_indices, img_w=480, img_h=320):
        """B 样条拟合
        
        Args:
            confidences: (H, W) 或 (1, H, W) 置信度
            x_positions: (H, W) 或 (1, H, W) x 坐标
            row_indices: (H,) 或 (1, H,) 行索引
            img_w: 原始图像宽度
            img_h: 原始图像高度
        Returns:
            lanes: list of dict
                control_points: (N, 2) 控制点像素坐标
                curve_points: (num_eval, 2) 曲线采样点
                key_points: (M, 2) 原始关键点
                confidence: float 平均置信度
                type: str 车道线类型
        """
        if confidences.ndim == 3:
            confidences = confidences[0]
        if x_positions.ndim == 3:
            x_positions = x_positions[0]
        
        conf_np = confidences.detach().cpu().numpy() if hasattr(confidences, 'detach') else confidences
        xpos_np = x_positions.detach().cpu().numpy() if hasattr(x_positions, 'detach') else x_positions
        points = extract_lane_points(conf_np, xpos_np,
                                     conf_threshold=self.conf_threshold,
                                     img_w=img_w, img_h=img_h)
        if len(points) < self.min_points:
            return []
        
        lane_groups = cluster_lane_points(points, max_x_gap=self.max_x_gap,
                                          min_points=self.min_points)
        
        results = []
        for lane_pts in lane_groups:
            lane_pts = lane_pts[np.argsort(lane_pts[:, 1])]
            ctrl_pts = fit_bspline_least_squares(lane_pts, self.num_control_points)
            curve = evaluate_bspline(ctrl_pts, self.num_eval_points)
            
            # 从原始输出收集置信度
            conf_vals = []
            for pt in lane_pts:
                ri = int(pt[1] / img_h * confidences.shape[0])
                ci = int(pt[0] / img_w * confidences.shape[1])
                ri = min(ri, confidences.shape[0] - 1)
                ci = min(ci, confidences.shape[1] - 1)
                conf_vals.append(float(confidences[ri, ci]))
            avg_conf = float(np.mean(conf_vals)) if conf_vals else 0.0
            
            results.append({
                "control_points": ctrl_pts,
                "curve_points": curve,
                "key_points": lane_pts,
                "confidence": avg_conf,
                "type": "unknown",
                "num_control_points": len(ctrl_pts),
            })
        
        return results