"""DBB重参数化卷积 — 训练多分支→推理融合 (简化版)

分支:
  1. origin: kxk 卷积 + BN 
  2. 1x1:   1x1 卷积 + BN → 填充为 kxk
  3. avg:   AvgPool + BN (通道对齐时加 1x1 conv)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DBBConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, groups=1, deploy=False):
        super().__init__()
        self.deploy = deploy
        self.kernel_size = kernel_size
        self.out_channels = out_channels
        self.groups = groups
        self.padding = kernel_size // 2
        self.stride = stride

        if deploy:
            self.reparam_conv = nn.Conv2d(
                in_channels, out_channels, kernel_size,
                stride, self.padding, groups=groups, bias=True)
        else:
            self.branch_origin = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size,
                          stride, self.padding, groups=groups, bias=False),
                nn.BatchNorm2d(out_channels))
            self.branch_1x1 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, groups=groups, bias=False),
                nn.BatchNorm2d(out_channels))
            if in_channels == out_channels:
                self.branch_avg = nn.Sequential(
                    nn.AvgPool2d(kernel_size, stride=stride, padding=self.padding),
                    nn.BatchNorm2d(out_channels))
            else:
                self.branch_avg = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 1, 1, 0, groups=groups, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.AvgPool2d(kernel_size, stride=stride, padding=self.padding))

    def _fuse_bn(self, conv_w, bn):
        w = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        b = bn.bias - bn.running_mean * w
        return conv_w * w.view(-1, 1, 1, 1), b

    def get_equivalent_kernel_bias(self):
        w0, b0 = self._fuse_bn(self.branch_origin[0].weight, self.branch_origin[1])
        w1, b1 = self._fuse_bn(self.branch_1x1[0].weight, self.branch_1x1[1])
        w1 = F.pad(w1, [self.padding] * 4)
        k = self.kernel_size
        avg_w = torch.ones((self.out_channels, 1, k, k), device=w0.device) / (k * k)
        if len(self.branch_avg) == 3:
            # conv + bn + avgpool
            cw, cb = self._fuse_bn(self.branch_avg[0].weight, self.branch_avg[1])
            cw = F.pad(cw, [self.padding] * 4)
            w2 = avg_w + cw
            b2 = cb
        else:
            # avgpool + bn
            w2, b2 = self._fuse_bn(avg_w, self.branch_avg[1])
        w = w0 + w1 + w2
        b = (b0 if b0 is not None else 0) + (b1 if b1 is not None else 0) + (b2 if b2 is not None else 0)
        return w, b

    def switch_to_deploy(self):
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam_conv = nn.Conv2d(
            self.branch_origin[0].in_channels, self.out_channels,
            self.kernel_size, self.stride, self.padding,
            groups=self.groups, bias=True)
        self.reparam_conv.weight.data = kernel
        self.reparam_conv.bias.data = bias
        del self.branch_origin, self.branch_1x1, self.branch_avg
        self.deploy = True

    def forward(self, x):
        if self.deploy:
            return self.reparam_conv(x)
        out = self.branch_origin(x)
        out += self.branch_1x1(x)
        out += self.branch_avg(x)
        return out
