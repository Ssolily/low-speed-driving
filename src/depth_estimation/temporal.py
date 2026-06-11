# -*- coding: utf-8 -*-
"""时序融合 — 多帧深度平滑

框架:
  ① DepthKalmanFilter: 逐像素 Kalman 滤波 (状态=[深度, 速度])
  ② DepthWarp: 基于 ego-motion 的历史帧对齐
  ③ DepthTemporalFusion: 组合 Kalman + 滑动窗口加权平均

输入: 逐帧深度图 (B, 1, H, W) + 置信度 + ego-motion
输出: 时序平滑后的深度图 (B, 1, H, W)
"""

import torch
from torch import nn
import torch.nn.functional as F


class DepthKalmanFilter(nn.Module):
    """逐像素 Kalman 滤波 — 深度时序平滑

    状态向量: [depth, velocity]^T (每个空间位置独立滤波)
    状态转移: d' = d + v * dt, v' = v + noise_v
    观测: Metric3D 输出的单帧深度估计

    Args:
        dt: 时间步长 (默认 1.0)
        process_noise: 过程噪声标准差 (默认 0.01)
        obs_noise_min: 观测噪声下限 (默认 0.05)
        obs_noise_max: 观测噪声上限 (默认 0.5)
    """
    def __init__(self, dt=1.0, process_noise=0.01, obs_noise_min=0.05, obs_noise_max=0.5):
        super().__init__()
        self.dt = dt
        self.process_noise = process_noise
        self.obs_noise_min = obs_noise_min
        self.obs_noise_max = obs_noise_max
        self.register_buffer("F", torch.tensor([[1.0, dt], [0.0, 1.0]]))
        self.register_buffer("H", torch.tensor([[1.0, 0.0]]))
        self.q_depth = process_noise ** 2
        self.q_vel = (process_noise * 0.5) ** 2

    def forward(self, state, cov, depth_obs, confidence):
        B, _, H, W = depth_obs.shape
        device = depth_obs.device

        # Predict
        state_pred = torch.zeros(B, 2, H, W, device=device)
        state_pred[:, 0] = self.F[0, 0] * state[:, 0] + self.F[0, 1] * state[:, 1]
        state_pred[:, 1] = self.F[1, 0] * state[:, 0] + self.F[1, 1] * state[:, 1]

        cov_perm = cov.permute(0, 3, 4, 1, 2)
        F_2d = self.F.view(1, 1, 1, 2, 2).to(device)
        FP = torch.matmul(F_2d, cov_perm)
        FPFT = torch.matmul(FP, F_2d.transpose(-1, -2))
        Q = torch.zeros(B, H, W, 2, 2, device=device)
        Q[... , 0, 0] = self.q_depth
        Q[... , 1, 1] = self.q_vel
        cov_pred_perm = FPFT + Q
        cov_pred = cov_pred_perm.permute(0, 3, 4, 1, 2)

        # Update
        obs_noise = self.obs_noise_min + (1.0 - confidence) * (self.obs_noise_max - self.obs_noise_min)
        innovation = depth_obs - state_pred[:, 0:1]
        P_00 = cov_pred_perm[... , 0, 0]
        R_2d = obs_noise.squeeze(1)
        S = P_00 + R_2d
        K0 = P_00 / (S + 1e-8)
        K1 = cov_pred_perm[... , 1, 0] / (S + 1e-8)
        innov_2d = innovation.squeeze(1)
        new_state = state_pred.clone()
        new_state[:, 0] = state_pred[:, 0] + K0 * innov_2d
        new_state[:, 1] = state_pred[:, 1] + K1 * innov_2d
        IK = torch.zeros(B, H, W, 2, 2, device=device)
        IK[... , 0, 0] = 1.0 - K0
        IK[... , 1, 0] = -K1
        IK[... , 1, 1] = 1.0
        new_cov_perm = torch.matmul(IK, cov_pred_perm)
        new_cov = new_cov_perm.permute(0, 3, 4, 1, 2)
        return new_state, new_cov

class DepthWarp(nn.Module):
    """基于 ego-motion 的前一帧 depth warp 到当前帧

    使用 2D 刚性变换近似

    Args:
        max_offset: 最大位移像素 (默认 64)
    """
    def __init__(self, max_offset=64):
        super().__init__()
        self.max_offset = max_offset

    def forward(self, depth_prev, ego_motion, H, W):
        B, _, H_prev, W_prev = depth_prev.shape
        device = depth_prev.device

        dx_px = -ego_motion[:, 2] * (W / 6.28)
        scale = 1.0 + ego_motion[:, 1] / 10.0
        dx_px = torch.clamp(dx_px, -self.max_offset, self.max_offset)
        scale = torch.clamp(scale, 0.8, 1.2)

        xs = torch.linspace(0, W_prev - 1, W, device=device).view(1, 1, 1, W)
        ys = torch.linspace(0, H_prev - 1, H, device=device).view(1, 1, H, 1)
        center_x = (W_prev - 1) / 2.0
        center_y = (H_prev - 1) / 2.0
        xs_centered = (xs - center_x) / scale.view(B, 1, 1, 1) - dx_px.view(B, 1, 1, 1) + center_x
        ys_centered = (ys - center_y) / scale.view(B, 1, 1, 1) + center_y
        xs_norm = xs_centered / (W_prev - 1) * 2.0 - 1.0
        ys_norm = ys_centered / (H_prev - 1) * 2.0 - 1.0
        grid = torch.stack([
            xs_norm.expand(B, -1, H, W).squeeze(1).clamp(-1.0, 1.0),
            ys_norm.expand(B, -1, H, W).squeeze(1).clamp(-1.0, 1.0)
        ], dim=-1)

        depth_warped = F.grid_sample(
            depth_prev, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        valid_mask = (grid[... , 0].abs() <= 1.0) & (grid[... , 1].abs() <= 1.0)
        valid_mask = valid_mask.unsqueeze(1).float()
        return depth_warped, valid_mask

class DepthTemporalFusion(nn.Module):
    """深度时序融合 — Kalman + 滑动窗口加权平均 + ego-motion 对齐

    Args:
        num_history: 滑动窗口历史帧数 (默认 3)
        weights: 帧权重 (默认 [0.5, 0.3, 0.2])
        kalman_dt: Kalman 时间步长 (默认 1.0)
        kalman_process_noise: Kalman 过程噪声 (默认 0.01)
    """
    def __init__(self, num_history=3, weights=None,
                 kalman_dt=1.0, kalman_process_noise=0.01):
        super().__init__()
        self.num_history = num_history
        if weights is None:
            weights = [0.5, 0.3, 0.2]
        if len(weights) < num_history:
            weights = weights + [0.0] * (num_history - len(weights))
        w = torch.tensor(weights[:num_history], dtype=torch.float32)
        w = w / w.sum()
        self.register_buffer("frame_weights", w)
        self.kalman = DepthKalmanFilter(dt=kalman_dt, process_noise=kalman_process_noise)
        self.warp = DepthWarp(max_offset=64)
        self._state_buffer = None
        self._cov_buffer = None
        self._frame_buffer = []

    def reset(self):
        self._state_buffer = None
        self._cov_buffer = None
        self._frame_buffer = []

    def _resize_state(self, B, H, W, device):
        """处理分辨率变化时的状态重采样"""
        if self._state_buffer is None:
            return
        if self._state_buffer.shape[-2:] != (H, W):
            d = F.interpolate(self._state_buffer[:, 0:1], size=(H, W),
                              mode="bilinear", align_corners=False)
            self._state_buffer = torch.cat([d, torch.zeros(B, 1, H, W, device=device)], dim=1)
        if self._cov_buffer.shape[-2:] != (H, W):
            c0 = F.interpolate(self._cov_buffer[:, 0, 0:1], size=(H, W),
                               mode="bilinear", align_corners=False)
            c1 = F.interpolate(self._cov_buffer[:, 1, 1:2], size=(H, W),
                               mode="bilinear", align_corners=False)
            nc = torch.zeros(B, 2, 2, H, W, device=device)
            nc[:, 0, 0] = c0[:, 0]
            nc[:, 1, 1] = c1[:, 0]
            self._cov_buffer = nc
        for i in range(len(self._frame_buffer)):
            if self._frame_buffer[i].shape[-2:] != (H, W):
                self._frame_buffer[i] = F.interpolate(
                    self._frame_buffer[i], size=(H, W),
                    mode="bilinear", align_corners=False)

    def step(self, depth_obs, confidence, ego_motion=None):
        B, _, H, W = depth_obs.shape
        device = depth_obs.device
        aux = {"kalman_depth": depth_obs, "num_frames": 0, "warp_valid": 0.0}

        # --- Kalman 更新 ---
        if self._state_buffer is None:
            state = torch.zeros(B, 2, H, W, device=device)
            state[:, 0] = depth_obs[:, 0]
            cov = torch.zeros(B, 2, 2, H, W, device=device)
            cov[:, 0, 0] = 0.1
            cov[:, 1, 1] = 0.01
            self._state_buffer = state
            self._cov_buffer = cov
            kalman_depth = depth_obs
        else:
            self._resize_state(B, H, W, device)
            if ego_motion is not None:
                state_warped, _ = self.warp(self._state_buffer[:, 0:1], ego_motion, H, W)
                self._state_buffer[:, 0] = state_warped[:, 0]
            new_state, new_cov = self.kalman(
                self._state_buffer, self._cov_buffer, depth_obs, confidence)
            self._state_buffer = new_state
            self._cov_buffer = new_cov
            kalman_depth = new_state[:, 0:1]

        # --- 滑动窗口更新 ---
        self._frame_buffer.append(depth_obs.detach().clone())
        if len(self._frame_buffer) > self.num_history:
            self._frame_buffer.pop(0)

        num_frames = len(self._frame_buffer)
        aux["num_frames"] = num_frames
        warp_valid = 0.0
        if num_frames == 1:
            depth_smoothed = kalman_depth
        else:
            aligned_frames = [depth_obs]
            if ego_motion is not None and num_frames > 1:
                cum_motion = ego_motion
                for i in range(1, min(num_frames, self.num_history)):
                    hist_warped, valid = self.warp(
                        self._frame_buffer[-(1 + i)], cum_motion, H, W)
                    aligned_frames.append(hist_warped)
                    cum_motion = cum_motion + ego_motion
                    warp_valid += valid.mean().item()
            else:
                for i in range(1, min(num_frames, self.num_history)):
                    aligned_frames.append(self._frame_buffer[-(1 + i)])

            # 加权平均
            weights = self.frame_weights[:len(aligned_frames)].view(1, -1, 1, 1, 1).to(device)
            stack = torch.stack(aligned_frames, dim=1)
            slide_avg = (stack * weights).sum(dim=1)

            # 融合 Kalman + 滑动窗口
            # 高置信度: 信任 Kalman; 低置信度: 信任最近帧
            conf_weight = confidence.mean(dim=(1, 2, 3), keepdim=True)
            kalman_weight = conf_weight * 0.6 + 0.2
            kalman_weight = torch.clamp(kalman_weight, 0.2, 0.8)
            depth_smoothed = kalman_weight * kalman_depth + (1 - kalman_weight) * slide_avg

        aux["kalman_depth"] = kalman_depth
        aux["warp_valid"] = warp_valid / max(num_frames - 1, 1)
        return depth_smoothed, aux


if __name__ == "__main__":
    # 快速自检
    B, H, W = 1, 40, 60
    fusion = DepthTemporalFusion()
    for i in range(5):
        d = torch.rand(B, 1, H, W) * 10.0 + 5.0
        c = torch.rand(B, 1, H, W) * 0.5 + 0.5
        em = torch.randn(1, 3) * 0.1
        out, aux = fusion.step(d, c, em)
        print(f"Frame {i}: shape={list(out.shape)}, num_frames={aux['num_frames']}")
    print("DepthTemporalFusion self-test passed!")
