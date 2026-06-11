"""CondLaneNet 车道线检测模块 — 条件卷积 + 逐行提议

架构参考 (CondLaneNet, CVPR 2023):
  ┌─ 条件卷积: 根据行位置动态生成卷积调制参数
  └─ 逐行提议: 对每一行独立预测车道点位置和置信度

输入输出:
  输入: (B, 3, H, W)  RGB 图像, 值域 [0, 1]
  输出: dict
    row_indices: (B, H_feat)          行索引
    confidences: (B, H_feat, W_feat)  每行各位置的车道点置信度
    x_positions: (B, H_feat, W_feat)  每行各位置的车道点 x 坐标(归一化[0,1])
    features:    (B, C, H_feat, W_feat)  中间特征
    backbone_feats: dict              多尺度特征
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ConvBnSiLU(nn.Module):
    """Conv2d + BatchNorm + SiLU"""
    def __init__(self, in_c, out_c, k=3, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.silu = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.silu(self.bn(self.conv(x)))


class RowEmbedding(nn.Module):
    """行位置编码模块

    为特征图中每一行生成可学习的嵌入向量 + 正弦位置编码,
    用于后续条件卷积生成行特定的调制参数。

    支持动态行数: 在 forward 时传入实际行数即可生成对应数量的行嵌入。
    """
    def __init__(self, max_rows=100, embed_dim=64, use_sinusoidal=True):
        super().__init__()
        self.max_rows = max_rows
        self.embed_dim = embed_dim
        self.use_sinusoidal = use_sinusoidal

        # 可学习行嵌入 (足够覆盖最大行数)
        self.row_embed = nn.Embedding(max_rows, embed_dim)

        if use_sinusoidal:
            pe = torch.zeros(max_rows, embed_dim)
            position = torch.arange(0, max_rows, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, embed_dim, 2).float() *
                                 (-math.log(10000.0) / embed_dim))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe, persistent=False)

    def forward(self, num_rows=None):
        """
        Args:
            num_rows: int, 特征图的行数. 默认用 max_rows.
        Returns:
            embeddings: (H, embed_dim)
        """
        device = self.row_embed.weight.device
        if num_rows is None:
            num_rows = self.max_rows
        row_indices = torch.arange(num_rows, device=device)
        learned = self.row_embed(row_indices)
        if self.use_sinusoidal:
            pe = self.pe[:num_rows].to(device)
            return learned + pe
        return learned


class CondConvBlock(nn.Module):
    """条件卷积模块 — FiLM 风格行条件通道调制

    核心思想:
      对特征图的每一行, 根据行嵌入生成通道维度的 scale 和 shift 参数:
        out[row] = in[row] * scale[row] + shift[row]
      使不同行位置对车道线有不同响应, 适应弯道/坡道场景。

    条件卷积的完整形式 (生成动态卷积核) 计算成本过高,
    本实现采用行条件通道调制 (Cond-Channel-Modulation) 近似。
    """
    def __init__(self, in_channels, embed_dim, hidden_dim=64):
        super().__init__()
        self.in_channels = in_channels

        self.modulation_net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, in_channels * 2),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modulation_net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                nn.init.zeros_(m.bias)

    def forward(self, x, row_embeds):
        """
        Args:
            x: (B, C, H, W) 特征图
            row_embeds: (H, embed_dim) 行嵌入
        Returns:
            out: (B, C, H, W) 条件调制后的特征
        """
        B, C, H, W = x.shape

        # 生成每行的调制参数
        mod_params = self.modulation_net(row_embeds)  # (H, C*2)
        scale, shift = mod_params.chunk(2, dim=-1)    # each (H, C)

        # Reshape: (1, C, H, 1) for broadcasting with (B, C, H, W)
        scale = scale.unsqueeze(0).unsqueeze(-1).permute(0, 2, 1, 3)
        shift = shift.unsqueeze(0).unsqueeze(-1).permute(0, 2, 1, 3)

        return x * scale + shift


class CondLaneBackbone(nn.Module):
    """CondLaneNet 轻量级 Backbone

    结构:
      Stem:   Conv(3->32, 3, 2)        -> 1/2
      Stage1: Conv(32->64, 3, 2)       -> 1/4, Bottleneck x2
      Stage2: Conv(64->128, 3, 2)      -> 1/8 (主输出 P3), Bottleneck x4
      Stage3: Conv(128->128, 3, 2)     -> 1/16 (辅助 P4)
    """
    def __init__(self, in_channels=3, base_channels=32):
        super().__init__()
        self.stem = ConvBnSiLU(in_channels, base_channels, k=3, s=2)
        self.s1_conv = ConvBnSiLU(base_channels, base_channels * 2, k=3, s=2)
        self.s1_b1 = ConvBnSiLU(base_channels * 2, base_channels * 2, k=3)
        self.s1_b2 = ConvBnSiLU(base_channels * 2, base_channels * 2, k=3)
        self.s2_conv = ConvBnSiLU(base_channels * 2, base_channels * 4, k=3, s=2)
        self.s2_blocks = nn.Sequential(*[
            ConvBnSiLU(base_channels * 4, base_channels * 4, k=3) for _ in range(4)
        ])
        self.s3_conv = ConvBnSiLU(base_channels * 4, base_channels * 4, k=3, s=2)
        self.s3_block = ConvBnSiLU(base_channels * 4, base_channels * 4, k=3)

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) 输入图像
        Returns:
            p3: (B, 128, H/8, W/8)  主输出 1/8
            p4: (B, 128, H/16, W/16) 辅助输出 1/16
        """
        x = self.stem(x)            # 1/2
        x = self.s1_conv(x)         # 1/4
        x = self.s1_b1(x)
        x = self.s1_b2(x)
        x = self.s2_conv(x)         # 1/8
        p3 = self.s2_blocks(x)
        p4 = self.s3_conv(p3)       # 1/16
        p4 = self.s3_block(p4)
        return p3, p4

    def get_feat_channels(self):
        return {"P3": 128, "P4": 128}


class RowProposalHead(nn.Module):
    """逐行车道线提议头

    对特征图的每一行, 独立预测:
      - 车道点存在置信度: 该行某位置存在车道线的概率
      - 车道点 x 坐标: 该行车道线的 x 位置 (归一化 [0,1])

    逐行处理:
      row_feat = x[:, :, h, :]  (B, C, W)
      cls_head: (B, 1, W) -> sigmoid -> 车道线存在概率
      reg_head: (B, 1, W) -> sigmoid -> x 坐标偏移
    """
    def __init__(self, in_channels, mid_channels=32, num_types=6):
        super().__init__()
        self.conv_reduce = nn.Conv2d(in_channels, mid_channels, 1)
        self.type_head = nn.Conv1d(mid_channels, num_types, 1)
        self.cls_head = nn.Sequential(
            nn.Conv1d(mid_channels, mid_channels, 3, padding=1),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid_channels, 1, 1),
        )
        self.reg_head = nn.Sequential(
            nn.Conv1d(mid_channels, mid_channels, 3, padding=1),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid_channels, 1, 1),
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) 特征图
        Returns:
            confidences: (B, H, W)  逐行车道点存在概率 [0,1]
            x_positions: (B, H, W)  逐行车道点 x 坐标 [0,1]
        """
        B, C, H, W = x.shape
        feat = self.conv_reduce(x)  # (B, mid, H, W)

        conf_list, reg_list, type_list = [], [], []
        for h in range(H):
            row_feat = feat[:, :, h, :]            # (B, mid, W)
            cls_out = self.cls_head(row_feat)      # (B, 1, W)
            conf = cls_out.sigmoid().squeeze(1)    # (B, W)
            reg_out = self.reg_head(row_feat)      # (B, 1, W)
            reg = reg_out.sigmoid().squeeze(1)      # (B, W)
            conf_list.append(conf)
            reg_list.append(reg)
            type_logit = self.type_head(row_feat)         # (B, num_types, W)
            type_list.append(type_logit)

        confidences = torch.stack(conf_list, dim=1)  # (B, H, W)
        x_positions = torch.stack(reg_list, dim=1)   # (B, H, W)
        type_logits = torch.stack(type_list, dim=2)   # (B, num_types, H, W)
        return confidences, x_positions, type_logits


class CondLaneNet(nn.Module):
    """CondLaneNet 车道线检测模型 — 第一阶段: 条件卷积 + 逐行提议

    流程:
      1. CondLaneBackbone 提取特征
      2. RowEmbedding 生成行位置编码
      3. CondConvBlock x 2 行条件通道调制
      4. RowProposalHead 逐行预测车道点

    Args:
        in_channels: 输入图像通道数 (默认 3)
        base_channels: backbone 基础通道数
        embed_dim: 行嵌入维度
        use_cond_conv: 是否使用条件卷积调制
    """
    def __init__(self, in_channels=3, base_channels=32, embed_dim=64, use_cond_conv=True):
        super().__init__()
        self.use_cond_conv = use_cond_conv
        self.backbone = CondLaneBackbone(in_channels, base_channels)
        feat_channels = self.backbone.get_feat_channels()["P3"]
        self.row_embed = RowEmbedding(max_rows=100, embed_dim=embed_dim)
        if use_cond_conv:
            self.cond_conv1 = CondConvBlock(feat_channels, embed_dim)
            self.cond_conv2 = CondConvBlock(feat_channels, embed_dim)
        self.proposal_head = RowProposalHead(feat_channels, num_types=6)

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) 输入 RGB 图像, [0, 1]
        Returns:
            dict:
              row_indices: (B, H_feat)          行索引
              confidences: (B, H_feat, W_feat)  逐行车道点置信度 [0,1]
              x_positions: (B, H_feat, W_feat)  逐行 x 坐标 [0,1]
              features:    (B, C, H_feat, W_feat) 中间特征
              backbone_feats: dict               多尺度特征
        """
        B = x.shape[0]
        p3, p4 = self.backbone(x)  # p3: (B, 128, H/8, W/8)
        H_rows = p3.shape[2]
        row_embeds = self.row_embed(num_rows=H_rows)  # (H, embed_dim)

        feat = self.cond_conv1(p3, row_embeds) if self.use_cond_conv else p3
        feat = self.cond_conv2(feat, row_embeds) if self.use_cond_conv else feat

        confidences, x_positions, type_logits = self.proposal_head(feat)
        H_feat = confidences.shape[1]
        row_indices = torch.arange(H_feat, device=x.device).unsqueeze(0).expand(B, -1)

        return {
            "row_indices": row_indices,
            "confidences": confidences,
            "x_positions": x_positions,
            "features": feat,
            "backbone_feats": {"P3": p3, "P4": p4},
            "type_logits": type_logits,
        }

    def get_model_info(self):
        total = sum(p.numel() for p in self.parameters())
        return {"total_params": total, "model": "CondLaneNet"}
