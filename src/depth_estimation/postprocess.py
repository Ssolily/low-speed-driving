# -*- coding: utf-8 -*-
"""后处理与3D投影模块

Step 6: 深度后处理 + 3D点云投影

  1. GroundPlaneCorrector: 地面平面约束 -> 尺度漂移修正
  2. MultiViewConsistency: 多视角一致性校验 (多摄像头版本)
  3. PointCloudProjector: 深度图 -> 3D点云投影
"""

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np


class GroundPlaneCorrector(nn.Module):
    """地面平面约束 -> 尺度漂移修正
    通过对深度图底部区域的RANSAC平面拟合, 估计地面平面参数。
    """
    def __init__(self, inlier_thresh=0.1, ransac_iters=100,
                 min_inliers=0.3, max_scale_correction=0.2,
                 ground_region_ratio=0.3):
        super().__init__()
        self.inlier_thresh = inlier_thresh
        self.ransac_iters = ransac_iters
        self.min_inliers = min_inliers
        self.max_scale = max_scale_correction
        self.ground_ratio = ground_region_ratio

    def _pixel_to_point(self, depth, K):
        B, _, H, W = depth.shape
        device = depth.device
        fx = K[:, 0, 0].view(B, 1, 1)
        fy = K[:, 1, 1].view(B, 1, 1)
        cx = K[:, 0, 2].view(B, 1, 1)
        cy = K[:, 1, 2].view(B, 1, 1)
        u = torch.arange(W, device=device).view(1, 1, W).expand(B, H, W)
        v = torch.arange(H, device=device).view(1, H, 1).expand(B, H, W)
        d = depth.squeeze(1)
        x = (u - cx) * d / fx
        y = (v - cy) * d / fy
        z = d
        return torch.stack([x, y, z], dim=-1)

    @torch.no_grad()
    def forward(self, depth, K=None, confidence=None):
        B, _, H, W = depth.shape
        device = depth.device
        if K is None:
            K = torch.zeros(B, 3, 3, device=device)
            K[:, 0, 0] = 300.0
            K[:, 1, 1] = 300.0
            K[:, 0, 2] = W / 2.0
            K[:, 1, 2] = H / 2.0
            K[:, 2, 2] = 1.0
        gh = int(H * self.ground_ratio)
        dg = depth[:, :, H-gh:, :]
        pts = self._pixel_to_point(dg, K)
        sf = torch.ones(B, device=device)
        gp = [None]*B
        for b in range(B):
            p = pts[b].reshape(-1,3).detach().cpu().numpy()
            v = np.isfinite(p[:,2]) & (p[:,2] > 0.1)
            p = p[v]
            if len(p) < 100: continue
            bi, bp = 0, None
            for _ in range(self.ransac_iters):
                ix = np.random.choice(len(p), 3, replace=False)
                p1,p2,p3 = p[ix]
                n = np.cross(p2-p1, p3-p1)
                if np.linalg.norm(n) < 1e-6: continue
                n = n / np.linalg.norm(n)
                d = -np.dot(n, p1)
                ii = (np.abs(p @ n + d) < self.inlier_thresh).sum()
                if ii > bi: bi, bp = ii, (n,d)
            if bp is None or bi < len(p)*self.min_inliers: continue
            n,d = bp
            if n[1] < 0: n,d = -n, -d
            he = abs(d)
            if he > 0.5:
                sc = float(min(max(1.2/he, 1-self.max_scale), 1+self.max_scale))
                sf[b] = torch.tensor(sc, device=device); gp[b] = np.concatenate([n,[d]])
        return depth * sf.view(B,1,1,1), sf, gp


class PointCloudProjector(nn.Module):
    """深度图 -> 3D点云投影"""
    def __init__(self, max_depth=40.0, min_depth=0.5, stride=2):
        super().__init__()
        self.max_d = max_depth
        self.min_d = min_depth
        self.s = stride

    def forward(self, depth, K, confidence=None):
        B,_,H,W = depth.shape; device = depth.device
        fx=K[:,0,0].view(B,1,1); fy=K[:,1,1].view(B,1,1)
        cx=K[:,0,2].view(B,1,1); cy=K[:,1,2].view(B,1,1)
        Hs, Ws = H//self.s, W//self.s
        u=torch.arange(0,W,self.s,device=device).view(1,1,-1).expand(B,Hs,-1)
        v=torch.arange(0,H,self.s,device=device).view(1,-1,1).expand(B,-1,Ws)
        ds=depth[:,:,::self.s,::self.s].squeeze(1)
        ok=(ds>=self.min_d)&(ds<=self.max_d)
        if confidence is not None:
            ok=ok&(confidence[:,:,::self.s,::self.s].squeeze(1)>0.3)
        x=(u-cx)*ds/fx; y=(v-cy)*ds/fy; z=ds
        ret=[]
        for b in range(B):
            m=ok[b]; p=torch.stack([x[b][m],y[b][m],z[b][m]],-1)
            ret.append(p.detach().cpu().numpy())
        return ret,[len(r) for r in ret]


class DepthPostProcessor(nn.Module):
    """深度后处理管线: 地面修正 + 点云投影"""
    def __init__(self, enable_ground=True, enable_pointcloud=True, pc_stride=2):
        super().__init__()
        self.eg = enable_ground; self.ep = enable_pointcloud
        self.gc = GroundPlaneCorrector()
        self.pc = PointCloudProjector(stride=pc_stride)

    def forward(self, depth_out, K=None, confidence=None, image=None):
        d = depth_out["depth"]; c = depth_out.get("confidence") if confidence is None else confidence
        B,_,H,W = d.shape; device = d.device
        if K is None:
            K = torch.zeros(B,3,3,device=device)
            K[:,0,0]=300.0; K[:,1,1]=300.0
            K[:,0,2]=W/2.0; K[:,1,2]=H/2.0; K[:,2,2]=1.0
        if self.eg:
            dc,sf,gp = self.gc(d,K,c)
            depth_out["depth_corrected"] = dc
            depth_out["scale_factor"] = sf
            depth_out["ground_planes"] = gp
        else:
            depth_out["depth_corrected"] = d
        if self.ep:
            pts,cnt = self.pc(depth_out["depth_corrected"],K,c)
            depth_out["pointcloud"] = pts
            depth_out["pointcloud_counts"] = cnt
        return depth_out


