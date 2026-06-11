"""双空间映射模块 — IPM 逆透视变换 / BEV 坐标系映射

功能:
  将图像空间的车道线关键点通过 IPM 投影到 BEV 坐标系。
  输出自车坐标系 (X, Z) 下的车道线点序列, 单位米。

IPM 数学原理:
  前视相机位于 (0, h, 0), pitch=theta 向下为正
  地面点 (X, Z) 投影到图像 (u, v):
    z_cam = h*sinθ + Z*cosθ
    y_cam = h*cosθ - Z*sinθ
    u = fx*X/z_cam + cx
    v = fy*y_cam/z_cam + cy

  逆投影 (IPM): 给定 (u, v) -> (X, Z)
    Z = h*(fy*cosθ - (v-cy)*sinθ)/((v-cy)*cosθ + fy*sinθ)
    X = (u-cx)*(h*sinθ + Z*cosθ)/fx
"""

import numpy as np
import math

# ============================================================
#  IPM 核心函数 (直接公式, 无需矩阵求逆)
# ============================================================

DEFAULT_CAMERA = {
    "fx": 300.0,    # 水平焦距 (像素)
    "fy": 300.0,    # 垂直焦距 (像素)
    "cx": 320.0,    # 主点 x
    "cy": 240.0,    # 主点 y (640x480 图像)
    "height": 1.2,  # 相机安装高度 (米)
    "pitch": 5.0,   # 俯仰角 (度, 向下为正)
}


def image_to_bev(u, v, fx=300.0, fy=300.0, cx=320.0, cy=240.0, height=1.2, pitch=5.0):
    """将图像坐标 (u, v) 逆投影到 BEV 坐标 (X, Z)

    Args:
        u: 图像 x 坐标 (像素)
        v: 图像 y 坐标 (像素)
        fx, fy, cx, cy: 相机内参
        height: 相机安装高度 (米)
        pitch: 俯仰角 (度, 向下为正)
    Returns:
        X: 横向坐标 (米, 右为正)
        Z: 纵向坐标 (米, 前为正)
    """
    theta = math.radians(pitch)
    ct = math.cos(theta)
    st = math.sin(theta)
    dv = v - cy
    denom = dv * ct + fy * st
    if abs(denom) < 1e-10:
        return 0.0, 0.0
    Z = height * (fy * ct - dv * st) / denom
    if Z < 0:
        return 0.0, 0.0  # 在地面以下或后方, 无效
    z_cam = height * st + Z * ct
    X = (u - cx) * z_cam / fx
    return X, Z


def compute_bev_bounds(H=320, W=480, camera=None):
    """计算图像四个角在 BEV 的最大范围

    Args:
        H, W: 图像高度、宽度
        camera: 相机参数字典
    Returns:
        x_min, x_max, z_min, z_max: BEV 坐标范围 (米)
    """
    if camera is None:
        camera = DEFAULT_CAMERA
    corners = [(0, 0), (W-1, 0), (0, H-1), (W-1, H-1)]
    xs, zs = [], []
    for u, v in corners:
        X, Z = image_to_bev(u, v, **camera)
        if Z > 0:
            xs.append(X)
            zs.append(Z)
    if not xs:
        return -15.0, 15.0, 0.0, 30.0
    return min(xs), max(xs), min(zs), max(zs)


# ============================================================
#  LaneBEVMapper — 车道线 BEV 映射器
# ============================================================


class LaneBEVMapper:
    """车道线 BEV 映射器

    将图像空间的车道线曲线通过 IPM 投影到 BEV 坐标系。

    Args:
        camera_config: dict, 相机参数
    """

    def __init__(self, camera_config=None):
        if camera_config is None:
            camera_config = DEFAULT_CAMERA.copy()
        self.cam = camera_config

    def map_point(self, u, v):
        return image_to_bev(u, v, **self.cam)

    def map_points(self, image_pts):
        """批量映射图像坐标到 BEV
        Args:
            image_pts: (N, 2) 图像像素坐标 (u, v)
        Returns:
            bev_pts: (N, 2) BEV 坐标 (X, Z), 无效点填充 0
        """
        pts = np.asarray(image_pts, dtype=np.float32)
        if len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        result = np.zeros_like(pts)
        for i in range(len(pts)):
            X, Z = image_to_bev(float(pts[i,0]), float(pts[i,1]), **self.cam)
            result[i] = [X, Z]
        return result

    def map_curve(self, lane_curve):
        """将一条车道线映射到 BEV, 返回新 dict (不修改原对象)"""
        result = {}
        for k, v in lane_curve.items():
            result[k] = v
        curve = np.asarray(lane_curve["curve_points"], dtype=np.float32)
        result["curve_bev"] = self.map_points(curve)
        ctrl = np.asarray(lane_curve["control_points"], dtype=np.float32)
        result["control_bev"] = self.map_points(ctrl)
        return result

    def map_all_curves(self, lane_curves):
        """映射多条车道线到 BEV"""
        return [self.map_curve(c) for c in lane_curves]
