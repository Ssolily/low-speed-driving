"""LOT Step 5-6: Multi-Task Head + Rasterization Post-processing

BEV 空间 (统一标准):
  网格: bw=150(横向) x bh=100(纵向), res=0.2m/pixel
  物理: X=[-15m,15m]=30m(横向) x Y=[-15m,5m]=20m(纵向, 5m前~15m后)
  坐标: x=(col-bw/2)*res, y=(bh-row)*res-15.0
  自车位置: (col=75, row~75)
"""

import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, cv2


class OccupancyHead(nn.Module):
    def __init__(self, fc=64):
        super().__init__()
        self.c1 = nn.Conv3d(fc, fc//2, 3, 1, 1)
        self.b1 = nn.BatchNorm3d(fc//2)
        self.c2 = nn.Conv3d(fc//2, 1, 1)
        self.a = nn.ReLU(True)
    def forward(self, v):
        o3 = torch.sigmoid(self.c2(self.a(self.b1(self.c1(v)))))
        o2 = o3.max(dim=2, keepdim=False)[0]
        return o3, o2
        return o3, o2
        self.b1 = nn.BatchNorm3d(fc//2)

class DrivableHead(nn.Module):
    def __init__(self, fc=64):
        super().__init__()
        self.c1 = nn.Conv3d(fc, fc//2, 3, 1, 1)
        self.b1 = nn.BatchNorm3d(fc//2)
        self.c2 = nn.Conv3d(fc//2, 3, 3, 1, 1)
        self.b2 = nn.BatchNorm3d(3)
        self.a = nn.ReLU(True)
    def forward(self, v):
        x = self.a(self.b1(self.c1(v)))
        x = self.b2(self.c2(x)).max(dim=2, keepdim=False)[0]
        return F.softmax(x, dim=1)

        self.c2 = nn.Conv3d(fc//2, 3, 3, 1, 1)
        self.b2 = nn.BatchNorm3d(3)
        self.a = nn.ReLU(True)
    def forward(self, v):
        x = self.a(self.b1(self.c1(v)))
        x = self.b2(self.c2(x)).max(dim=2, keepdim=False)[0]
        return F.softmax(x, dim=1)

class MultiTaskHead(nn.Module):
    def __init__(self, fc=64):
        super().__init__()
        self.oc = OccupancyHead(fc)
        self.dr = DrivableHead(fc)
    def forward(self, v):
        o3, o2 = self.oc(v)
        d = self.dr(v)
        return {"occ_3d": o3, "occ_2d": o2, "drivable": d}
    def get_model_info(self):
        t = sum(p.numel() for p in self.parameters())
        return {"total_params": t}

def crf_smooth(occ, n=3, s=3.0):
    for _ in range(n):
        b = cv2.GaussianBlur(occ, (0,0), s)
        occ = 0.7*occ + 0.3*b
    return occ

class OccRasterizer:
    def __init__(self, th=0.5, min_a=10, crf_n=3, crf_s=3.0, res=0.2, bh=100, bw=150):
        self.th = th; self.min_a = min_a; self.crf_n = crf_n
        self.crf_s = crf_s; self.res = res; self.bh = bh; self.bw = bw
    def __call__(self, occ_2d, drv):
        B = occ_2d.shape[0]; occ_n = occ_2d.detach().cpu().numpy()
        drv_n = drv.detach().cpu().numpy(); res = []
        for b in range(B):
            op = occ_n[b,0]
            ob = (op > self.th).astype(np.uint8)
            os_ = crf_smooth(op, self.crf_n, self.crf_s)
            osb = (os_ > self.th).astype(np.uint8)
            om = drv_n[b,1] > self.th
            om2 = (om | (osb > 0)).astype(np.uint8)
            cts, _ = cv2.findContours(om2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            pols = [cv2.approxPolyDP(c, 0.5*cv2.arcLength(c,True),True).squeeze(1) for c in cts if cv2.contourArea(c)>=self.min_a]
            pols_m = []
            for p in pols:
                x = (p[:,0] - self.bw/2) * self.res
                y = (self.bh - p[:,1]) * self.res - 15.0
                pols_m.append(np.stack([x,y],1))
            dm = drv_n[b,0] > 0.5
            cts2, _ = cv2.findContours(dm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cts2:
                valid_cts = [c.squeeze(1) for c in cts2 if len(c)>=3]
                if valid_cts:
                    try:
                        pts = np.vstack(valid_cts)
                        if len(pts) >= 3:
                            h = cv2.convexHull(pts).squeeze(1)
                            ha = cv2.contourArea(h[:,None,:])
                            hx = (h[:,0] - self.bw/2) * self.res
                            hy = (self.bh - h[:,1]) * self.res - 15.0
                            hm = np.stack([hx, hy], 1)
                        else:
                            hm = np.zeros((0,2)); ha = 0.0
                    except Exception:
                        hm = np.zeros((0,2)); ha = 0.0
                else:
                    hm = np.zeros((0,2)); ha = 0.0
            else:
                hm = np.zeros((0,2)); ha = 0.0
            res.append({"occ_prob":op,"occ_binary":ob,"occ_smoothed":os_,"obstacle_polygons":pols_m,"drivable_hull":hm,"drivable_area_m2":ha*self.res**2})
        return res
