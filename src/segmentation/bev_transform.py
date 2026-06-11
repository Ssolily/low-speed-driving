"""BEV 图像变换模块 — 全图 IPM 逆透视变换

将前视图像通过 IPM 重映射为 BEV 俯视图。
输出 BEV 图像可与原始前视图通道叠加, 构成多视角输入。

映射方式: 对 BEV 网格中的每个点, 计算其在原图中的像素位置,
通过双线性插值采样生成 BEV 图像。

BEV 坐标系:
  X: 横向 (右为正, 单位米)
  Z: 纵向 (前为正, 单位米)
  自车位置: (X=0, Z=0)
"""

import numpy as np
import math
import cv2

# ============================================================
#  IPM 核心 — 前向投影 (BEV → 图像)
# ============================================================

DEFAULT_CAMERA = {
    "fx": 300.0,
    "fy": 300.0,
    "cx": 320.0,
    "cy": 240.0,
    "height": 1.2,
    "pitch": 5.0,
}


def bev_to_image(X, Z, fx=300.0, fy=300.0, cx=320.0, cy=240.0, height=1.2, pitch=5.0):
    """将 BEV 坐标 (X, Z) 投影到图像坐标 (u, v)

    正向投影: 地面点 -> 像素坐标
    Args:
        X: 横向坐标 (米, 右为正)
        Z: 纵向坐标 (米, 前为正)
        fx, fy, cx, cy: 相机内参
        height: 相机安装高度 (米)
        pitch: 俯仰角 (度, 向下为正)
    Returns:
        u: 图像 x 坐标 (像素)
        v: 图像 y 坐标 (像素)
        返回 (-1, -1) 表示投影在图像范围外
    """
    theta = math.radians(pitch)
    ct = math.cos(theta)
    st = math.sin(theta)
    z_cam = height * st + Z * ct
    if z_cam <= 0:
        return -1.0, -1.0
    u = fx * X / z_cam + cx
    v = fy * (height * ct - Z * st) / z_cam + cy
    return u, v


# ============================================================
#  BEV 图像生成器
# ============================================================

class BEVImageGenerator:
    """BEV 俯视图生成器

    对前视 RGB 图像执行 IPM, 生成 BEV 俯视图。
    使用预计算的坐标映射表 (remap) 加速。

    Args:
        camera_config: 相机参数字典
        bev_width: BEV 图像宽度 (像素)
        bev_height: BEV 图像高度 (像素)
        x_range: BEV X 方向范围 (米)
        z_range: BEV Z 方向范围 (米)
        interpolate: 是否双线性插值
    """

    def __init__(self, camera_config=None, bev_width=200, bev_height=200,
                 x_range=(-15.0, 15.0), z_range=(-15.0, 5.0), interpolate=True):
        if camera_config is None:
            camera_config = DEFAULT_CAMERA.copy()
        self.cam = camera_config
        self.bev_w = bev_width
        self.bev_h = bev_height
        self.x_range = x_range
        self.z_range = z_range
        self.interpolate = interpolate
        # 预计算映射表
        self._precompute_map()

    def _precompute_map(self):
        """预计算 BEV 每个像素到原图的坐标映射"""
        map_u = np.zeros((self.bev_h, self.bev_w), dtype=np.float32)
        map_v = np.zeros((self.bev_h, self.bev_w), dtype=np.float32)
        mask = np.zeros((self.bev_h, self.bev_w), dtype=bool)

        for by in range(self.bev_h):
            for bx in range(self.bev_w):
                # BEV 像素 -> 世界坐标 (米)
                X = self.x_range[0] + (bx / self.bev_w) * (self.x_range[1] - self.x_range[0])
                Z = self.z_range[0] + ((self.bev_h - 1 - by) / self.bev_h) * (self.z_range[1] - self.z_range[0])
                # 世界坐标 -> 图像像素
                u, v = bev_to_image(X, Z, **self.cam)
                if 0 <= u < 640 and 0 <= v < 480:
                    map_u[by, bx] = u
                    map_v[by, bx] = v
                    mask[by, bx] = True
        self.map_u = map_u
        self.map_v = map_v
        self.mask = mask

    def generate(self, front_view_bgr):
        """生成 BEV 俯视图

        Args:
            front_view_bgr: (H, W, 3) BGR 前视图像, uint8
        Returns:
            bev_bgr: (bev_h, bev_w, 3) BGR BEV 图像, uint8
            mask: (bev_h, bev_w) bool, 有效像素掩码
        """
        if self.interpolate:
            bev = cv2.remap(front_view_bgr, self.map_u, self.map_v,
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        else:
            map_u_int = self.map_u.astype(np.int32)
            map_v_int = self.map_v.astype(np.int32)
            map_u_int = np.clip(map_u_int, 0, front_view_bgr.shape[1]-1)
            map_v_int = np.clip(map_v_int, 0, front_view_bgr.shape[0]-1)
            bev = front_view_bgr[map_v_int, map_u_int]
        # 无效区域置黑
        bev[~self.mask] = 0
        return bev, self.mask

    def get_bev_grid_info(self):
        return {
            "width": self.bev_w,
            "height": self.bev_h,
            "x_range": self.x_range,
            "z_range": self.z_range,
            "resolution_x": (self.x_range[1] - self.x_range[0]) / self.bev_w,
            "resolution_z": (self.z_range[1] - self.z_range[0]) / self.bev_h,
        }
