"""BEV 变换模块 — 深度引导的 IPM 逆透视变换

输入: Backbone P3 (1/8, 高分辨率语义特征)
输出: BEV 特征图 (150×100, 0.2m分辨率 = 30m×20m)

架构:
  ① DepthHead: P3 → 64-bin 深度分布 (softmax over bins)
  ② IPMGrid: 预计算图像像素 → BEV网格映射索引 (基于相机参数)
  ③ BEVScatter: 按深度分布权重 scatter 像素特征到 BEV 网格
  ④ BEVRefine: 轻量 ConvNeXt 块精炼 BEV 特征
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from ..backbone.csp_block import Conv, autopad
from .occupancy_transformer import OccupancyTransformerEncoder
from .occ_postprocess import MultiTaskHead, OccRasterizer


# ============================================================
#  相机参数 (固定配置, 适用于前视单目摄像头)
# ============================================================

DEFAULT_CAMERA_CONFIG = {
    "fx": 300.0,       # 水平焦距 (pixels, 对应 640@120° FOV)
    "fy": 300.0,       # 垂直焦距
    "cx": 320.0,       # 主点 x (图像中心)
    "cy": 320.0,       # 主点 y (图像中心)
    "height": 1.2,     # 相机安装高度 (m)
    "pitch": 5.0,      # 俯仰角 (度, 向下为正)
    "img_size": 640,   # 图像尺寸 (正方形)
}


# ============================================================
#  DepthHead: 深度分布预测
# ============================================================

class DepthHead(nn.Module):
    """轻量深度预测头

    从 P3 特征预测每像素的 64-bin 深度分布
    深度范围: 0.5m - 40m, 对数间隔

    Args:
        in_channels: P3 输入通道数
        num_bins: 深度 bin 数量 (默认 64)
    """

    def __init__(self, in_channels=128, num_bins=64):
        super().__init__()
        self.num_bins = num_bins

        # 预计算深度 bin 中心值 (对数分布)
        depths = torch.exp(torch.linspace(math.log(0.5), math.log(40.0), num_bins))
        self.register_buffer("depths", depths, persistent=False)

        # 轻量预测头
        self.conv1 = Conv(in_channels, 64, 3)
        self.conv2 = Conv(64, 64, 3)
        self.conv_out = nn.Conv2d(64, num_bins, 1)

    def forward(self, x):
        """预测深度分布

        Args:
            x: (B, C, H, W) P3 特征图

        Returns:
            depth_dist: (B, num_bins, H, W) 深度分布 (softmax over bins)
            depth_map: (B, 1, H, W) 期望深度 = sum(prob * depth_bin)
        """
        x = self.conv1(x)
        x = self.conv2(x)
        logits = self.conv_out(x)  # (B, num_bins, H, W)

        depth_dist = F.softmax(logits, dim=1)  # (B, num_bins, H, W)
        depth_map = (depth_dist * self.depths.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)

        return depth_dist, depth_map


# ============================================================
#  IPMGrid: 预计算 IPM 映射索引
# ============================================================

class IPMGrid(nn.Module):
    """IPM 逆透视变换映射网格

    预计算: 对特征图上每个像素, 在每个深度 bin 投影到 BEV 网格的坐标
    使用二维索引直接查表, 避免逐像素计算

    Args:
        bev_height: BEV 网格高度 (纵向, 行数)
        bev_width: BEV 网格宽度 (横向, 列数)
        bev_resolution: BEV 网格分辨率 (m/格)
        cam_config: 相机参数 dict
    """

    def __init__(self, bev_height=100, bev_width=150, bev_resolution=0.2, cam_config=None):
        super().__init__()
        self.bev_h = bev_height
        self.bev_w = bev_width
        self.res = bev_resolution
        cfg = {**DEFAULT_CAMERA_CONFIG, **(cam_config or {})}

        # 注册非持久缓冲区: 预计算映射索引
        # 在第一次 forward 时惰性构建
        self._mapping = None

    def build_mapping(self, feat_h, feat_w, num_bins, device):
        """预计算映射矩阵

        对特征图上每个像素 (h, w) x 每个深度 bin b:
          计算 BEV 网格坐标 (z_idx, x_idx)
          如果投影点落在 BEV 范围内则记录

        返回:
            mapping: (num_bins, feat_h, feat_w) int, -1 表示无效投影
        """
        cfg = {**DEFAULT_CAMERA_CONFIG}
        fx, fy = cfg["fx"], cfg["fy"]
        cx, cy = cfg["cx"], cfg["cy"]
        cam_h = cfg["height"]
        pitch_rad = math.radians(cfg["pitch"])

        # 特征图 → 像素坐标缩放
        scale = cfg["img_size"] / max(feat_h, feat_w)
        stride_px = scale

        # 深度 bin (在特征图分辨率下)
        depths = torch.linspace(0.5, 40.0, num_bins, device=device)

        # 构建网格
        mapping = torch.full((num_bins, feat_h, feat_w), -1, dtype=torch.long, device=device)

        # 预计算旋转矩阵 (pitch)
        cos_p, sin_p = math.cos(pitch_rad), math.sin(pitch_rad)

        for h in range(feat_h):
            for w in range(feat_w):
                # 像素坐标 (在原始图像分辨率下)
                u = w * stride_px + stride_px / 2
                v = h * stride_px + stride_px / 2

                for b in range(num_bins):
                    d = depths[b].item()

                    # 相机坐标 (Z-forward, X-right, Y-down)
                    x_cam = (u - cx) * d / fx
                    y_cam = (v - cy) * d / fy
                    z_cam = d

                    # 地面坐标 (pitch 旋转 + 高度平移)
                    # Y_ground = z_cam * sin_p - y_cam * cos_p + cam_h
                    y_ground = z_cam * sin_p - y_cam * cos_p + cam_h

                    # 如果在地面以下或以上太多, 跳过
                    if abs(y_ground) > 0.3:
                        continue

                    # 地面坐标 X (right) 和 Z (forward)
                    x_ground = x_cam
                    z_ground = z_cam * cos_p + y_cam * sin_p

                    # 限制范围
                    if z_ground < 0 or z_ground > self.bev_h * self.res:
                        continue
                    if abs(x_ground) > self.bev_w * self.res / 2:
                        continue

                    # BEV 网格索引
                    z_idx = int(z_ground / self.res)
                    x_idx = int(x_ground / self.res) + self.bev_w // 2

                    if 0 <= z_idx < self.bev_h and 0 <= x_idx < self.bev_w:
                        mapping[b, h, w] = z_idx * self.bev_w + x_idx  # 展平索引

        return mapping

    def forward(self, depth_dist, feat):
        """将特征图投影到 BEV 空间

        Args:
            depth_dist: (B, num_bins, H, W) 深度分布
            feat: (B, C, H, W) 特征图

        Returns:
            bev_feat: (B, C, H_bev, W_bev) BEV 特征
        """
        B, C, H, W = feat.shape
        num_bins = depth_dist.shape[1]
        device = feat.device

        # 惰性构建映射
        if self._mapping is None or self._mapping.shape[1:] != (num_bins, H, W):
            self._mapping = self.build_mapping(H, W, num_bins, device)

        # 确保 mapping 在正确设备上
        mapping = self._mapping.to(device)

        # 初始化 BEV 特征和累计权重
        bev_feat = torch.zeros(B, C, self.bev_h, self.bev_w, device=device)
        weight_sum = torch.zeros(1, 1, self.bev_h, self.bev_w, device=device)

        # 逐 bin 投影
        for b in range(num_bins):
            # 当前 bin 的有效投影索引
            valid_mask = mapping[b] >= 0  # (H, W)
            if not valid_mask.any():
                continue

            # 投影目标索引
            target_idx = mapping[b][valid_mask]  # (N,)

            # 当前 bin 的深度权重
            w_b = depth_dist[:, b:b+1]  # (B, 1, H, W)
            w_b_valid = w_b[:, :, valid_mask]  # (B, 1, N)

            # 特征
            feat_b = feat[:, :, valid_mask]  # (B, C, N)

            # Scatter add
            for bi in range(B):
                for ci in range(C):
                    bev_feat[bi, ci].view(-1).index_add_(
                        0, target_idx, feat_b[bi, ci] * w_b_valid[bi, 0]
                    )

            # 权重累计
            weight_sum[0, 0].view(-1).index_add_(
                0, target_idx, w_b_valid.sum(dim=0).squeeze(0)
            )

        # 归一化 (避免除零)
        weight_sum = weight_sum.clamp(min=1e-6)
        bev_feat = bev_feat / weight_sum

        return bev_feat


# ============================================================
#  BEVRefine: BEV 特征精炼
# ============================================================

class BEVRefine(nn.Module):
    """轻量 BEV 精炼模块 (ConvNeXt 风格)"""

    def __init__(self, channels=64):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 7, 1, 3, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.Conv2d(channels, channels * 4, 1, bias=False),
            nn.BatchNorm2d(channels * 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels * 4, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)


# ============================================================
#  BEVTransformer: 完整 BEV 变换
# ============================================================


# ============================================================
#  时间融合模块 (Temporal Fusion)
# ============================================================

class TemporalFusion(nn.Module):
    """时间融合模块: Ring Buffer + ego-motion 对齐 + Conv3D 融合

    维护一个环形缓冲区存储最近 N 帧 BEV 特征,
    基于车身里程计将历史帧对齐到当前坐标系,
    通过 Conv3D 融合时序信息。

    Args:
        channels: BEV 特征通道数
        num_history: 历史帧数 (不含当前帧, 总帧数 = num_history + 1)
        bev_h: BEV 高度
        bev_w: BEV 宽度
    """

    def __init__(self, channels=64, num_history=4, bev_h=100, bev_w=150):
        super().__init__()
        self.channels = channels
        self.num_history = num_history
        self.total_frames = num_history + 1  # history + current
        self.bev_h = bev_h
        self.bev_w = bev_w

        # 注册为缓冲区 (可序列化, 不计入梯度)
        # buffer: (num_history, C, H, W) 历史帧特征
        self.register_buffer("_ring_buffer", torch.zeros(num_history, channels, bev_h, bev_w))
        # 历史帧对应的时间戳/帧序号 (用于循环覆盖)
        self.register_buffer("_buffer_idx", torch.zeros(1, dtype=torch.long))
        # 历史帧数量 (从 0 开始计数)
        self.register_buffer("_num_filled", torch.zeros(1, dtype=torch.long))

        # Conv3D 时序融合
        self.fusion = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(channels),
            nn.SiLU(inplace=True),
        )

        # 输出投影: (B, C, H, W) → (B, C, H, W)
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def reset(self):
        """重置环状缓冲区"""
        self._ring_buffer.zero_()
        self._buffer_idx.zero_()
        self._num_filled.zero_()

    def _make_affine(self, ego_motion, device):
        """从 ego-motion 参数生成 2D 仿射变换矩阵

        ego_motion: (B, 3) = [dx, dz, dyaw]
          dx: 横向位移 (m, 右为正)
          dz: 纵向位移 (m, 前为正)
          dyaw: 航向角变化 (rad, 逆时针为正)

        返回: (B, 2, 3) affine 矩阵, 用于 grid_sample
        """
        B = ego_motion.shape[0]
        dx, dz, dyaw = ego_motion[:, 0], ego_motion[:, 1], ego_motion[:, 2]

        cos_y = torch.cos(dyaw)
        sin_y = torch.sin(dyaw)

        # BEV 网格分辨率 (m/格): 假设 0.2m
        res = 0.2
        dx_cells = dx / res
        dz_cells = dz / res

        # 2D 旋转 + 平移矩阵
        # | cos  -sin  tx |
        # | sin   cos  tz |
        affine = torch.zeros(B, 2, 3, device=device)
        affine[:, 0, 0] = cos_y
        affine[:, 0, 1] = -sin_y
        affine[:, 0, 2] = dx_cells
        affine[:, 1, 0] = sin_y
        affine[:, 1, 1] = cos_y
        affine[:, 1, 2] = dz_cells

        return affine

    def _align_to_current(self, hist_feat, cumulative_motion):
        """将历史帧 BEV 特征对齐到当前坐标系

        通过逆向 warp: 对当前网格的每个位置, 采样历史帧中对应位置

        Args:
            hist_feat: (B, C, H, W) 历史帧 BEV 特征
            cumulative_motion: (B, 3) 从历史帧到当前帧的累计运动

        Returns:
            aligned: (B, C, H, W) 对齐后的特征
        """
        B, C, H, W = hist_feat.shape
        device = hist_feat.device

        # 生成仿射矩阵 (历史→当前)
        affine = self._make_affine(cumulative_motion, device)

        # 生成采样网格: 对当前帧的每个像素, 找到历史帧中对应的位置
        # affine grid 需要的是 "从当前到历史" 的变换 (逆向 warp)
        # 我们对 ego_motion 取逆: 历史→当前 的逆 就是 当前→历史
        inv_affine = torch.zeros(B, 2, 3, device=device)
        for b in range(B):
            a = affine[b, :, :2]  # (2, 2) 旋转部分
            t = affine[b, :, 2]   # (2,) 平移部分
            a_inv = torch.inverse(a)
            t_inv = -a_inv @ t
            inv_affine[b, :, :2] = a_inv
            inv_affine[b, :, 2] = t_inv

        grid = F.affine_grid(inv_affine, (B, C, H, W), align_corners=False)
        aligned = F.grid_sample(hist_feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

        return aligned

    def forward(self, bev_feat, ego_motion=None):
        """前向传播

        维护 Ring Buffer, 更新历史, 对齐, 融合

        Args:
            bev_feat: (B, C, H, W) 当前帧 BEV 特征
            ego_motion: (B, 3) 或 None
                [dx, dz, dyaw] 从上一帧到当前帧的车身运动
                None 时假设无运动 (仅用于初始化)

        Returns:
            fused: (B, C, H, W) 时序融合后的 BEV 特征
            aux: dict, 调试信息
        """
        B, C, H, W = bev_feat.shape
        device = bev_feat.device
        idx = self._buffer_idx.item()
        filled = self._num_filled.item()

        # 1. 将当前帧存入 Ring Buffer
        # 把最旧的帧换出
        if filled < self.num_history:
            # 缓冲区未满, 追加
            self._ring_buffer[filled] = bev_feat[0].detach().cpu()
            self._num_filled += 1
        else:
            # 循环覆盖最旧帧
            self._ring_buffer[idx] = bev_feat[0].detach().cpu()

        # 2. 更新索引
        self._buffer_idx = (self._buffer_idx + 1) % self.num_history

        # 3. 收集所有帧 (当前 + 历史)
        frames = [bev_feat]  # 当前帧

        if filled > 0 and ego_motion is not None:
            # 累积 ego-motion: 从历史帧对齐到当前帧
            # 假设 ego_motion 是上一帧→当前帧的运动
            # 对于更早的帧, 需要累积运动
            cum_motion = ego_motion.clone()  # 上一帧→当前帧

            for h in range(min(filled, self.num_history)):
                # 从 ring buffer 读取历史帧 (是倒序的: 越早的索引越旧)
                hist_idx = (idx - 1 - h) % self.num_history
                hist = self._ring_buffer[hist_idx:hist_idx+1].to(device)
                if hist.ndim == 3:
                    hist = hist.unsqueeze(0).expand(B, -1, -1, -1)
                elif hist.ndim == 4 and hist.shape[0] == 1:
                    hist = hist.expand(B, -1, -1, -1)

                # 对齐到当前帧
                aligned = self._align_to_current(hist, cum_motion)
                frames.append(aligned)

                # 累积更早的运动 (简化: 假设匀速运动)
                cum_motion = cum_motion + ego_motion

        # 4. 时序融合
        # 只有当前帧时直接返回 (单帧/首帧直通)
        if len(frames) == 1:
            fused = bev_feat
        else:
            # frames: [(B, C, H, W), ...] → (B, C, T, H, W)
            x = torch.stack(frames, dim=2)

            # 如果 T < total_frames, pad 到固定长度
            if x.shape[2] < self.total_frames:
                pad = torch.zeros(B, C, self.total_frames - x.shape[2], H, W, device=device)
                x = torch.cat([pad, x], dim=2)

            fused = self.fusion(x)  # (B, C, T, H, W)
            fused = fused.mean(dim=2)  # (B, C, H, W)
            fused = self.out_proj(fused) + bev_feat  # 残差连接

        aux = {
            "num_history": min(filled, self.num_history),
            "buffer_filled": filled,
        }

        return fused, aux


class BEVTransformer(nn.Module):
    """BEV 变换模块: P3/P4 特征 → BEV 特征图

    流程:
      P3 → DepthHead → 深度分布
      P3/P4 → 1×1 Conv 对齐通道 → 深度加权投影 → BEV 特征
      BEV 特征 → BEVRefine × 2 → 输出

    Args:
        p3_channels: P3 输入通道数
        p4_channels: P4 输入通道数
        feat_channels: BEV 特征通道数
        num_depth_bins: 深度 bin 数量
        bev_h: BEV 网格高度
        bev_w: BEV 网格宽度
        bev_res: BEV 分辨率
    """

    def __init__(self, p3_channels=128, p4_channels=128, feat_channels=64,
                 num_depth_bins=64, bev_h=100, bev_w=150, bev_res=0.2):
        super().__init__()
        self.feat_channels = feat_channels

        # 通道对齐
        self.p3_proj = Conv(p3_channels, feat_channels, 1)
        self.p4_proj = Conv(p4_channels, feat_channels, 1)

        # DepthHead
        self.depth_head = DepthHead(in_channels=p3_channels, num_bins=num_depth_bins)

        # IPM 变换
        self.ipm = IPMGrid(
            bev_height=bev_h, bev_width=bev_w,
            bev_resolution=bev_res,
        )

        # BEV 精炼
        self.refine = nn.Sequential(
            BEVRefine(feat_channels),
            BEVRefine(feat_channels),
        )

    def forward(self, backbone_feats):
        """前向传播

        Args:
            backbone_feats: dict, {"P3": (B, C3, H/8, W/8),
                                   "P4": (B, C4, H/16, W/16)}

        Returns:
            bev_feat: (B, feat_channels, bev_h, bev_w) BEV 特征图
            aux: dict, 辅助输出 (深度图等)
        """
        p3 = backbone_feats["P3"]
        p4 = backbone_feats.get("P4", None)

        # 深度分布 (从 P3)
        depth_dist, depth_map = self.depth_head(p3)

        # 对齐通道
        feat_p3 = self.p3_proj(p3)
        if p4 is not None:
            # P4 上采样到 P3 尺寸再融合
            feat_p4 = self.p4_proj(p4)
            feat_p4 = F.interpolate(feat_p4, size=p3.shape[2:], mode="bilinear", align_corners=False)
            feat = feat_p3 + feat_p4
        else:
            feat = feat_p3

        # IPM 投影到 BEV
        bev_feat = self.ipm(depth_dist, feat)

        # BEV 精炼
        bev_feat = self.refine(bev_feat)

        aux = {
            "depth_map": depth_map,
            "depth_dist": depth_dist,
            "bev_before_refine": bev_feat,
        }

        return bev_feat, aux

    def get_model_info(self):
        total = sum(p.numel() for p in self.parameters())
        return {
            "total_params": total,
            "bev_shape": (self.feat_channels, self.ipm.bev_h, self.ipm.bev_w),
        }
