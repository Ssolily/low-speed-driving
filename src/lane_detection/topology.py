"""车道拓扑理解模块 (Lane Topology) — GNN 拓扑推理头

功能:
  基于 CondLaneNet 检测 + B-Spline 拟合的车道线实例,
  使用 GNN 推理车道间拓扑连接关系。
  输出每条车道线的连接关系: 直行/左转/右转/汇入。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

TOPOLOGY_CLASSES = ["none", "straight", "left_turn", "right_turn", "merge"]
NUM_TOPOLOGY_CLASSES = len(TOPOLOGY_CLASSES)


def extract_lane_geometry(curve_points, control_points):
    """从车道线曲线提取几何特征 (11维)
    起点/终点/长度/曲率/方向/x_range/y_range/控制点数量
    """
    if len(curve_points) < 2:
        return np.zeros(11, dtype=np.float32)
    pts = np.asarray(curve_points, dtype=np.float32)
    ctrl = np.asarray(control_points, dtype=np.float32)
    start_pt = pts[0]
    end_pt = pts[-1]
    diffs = np.diff(pts, axis=0)
    seg_lens = np.sqrt((diffs ** 2).sum(axis=1))
    curve_len = float(seg_lens.sum())
    angles = np.arctan2(diffs[:, 1], diffs[:, 0])
    angle_diffs = np.diff(angles)
    angle_diffs = (angle_diffs + np.pi) % (2 * np.pi) - np.pi
    curvature = float(np.abs(angle_diffs).mean()) if len(angle_diffs) > 0 else 0.0
    direction = float(np.arctan2(end_pt[1] - start_pt[1], end_pt[0] - start_pt[0]))
    if len(ctrl) > 0:
        x_range = float(ctrl[:, 0].max() - ctrl[:, 0].min())
        y_range = float(ctrl[:, 1].max() - ctrl[:, 1].min())
    else:
        x_range = float(pts[:, 0].max() - pts[:, 0].min())
        y_range = float(pts[:, 1].max() - pts[:, 1].min())
    feat = np.array([
        start_pt[0], start_pt[1], end_pt[0], end_pt[1],
        curve_len, curvature, direction, x_range, y_range,
        float(len(ctrl)),
    ], dtype=np.float32)
    return feat

def extract_lane_visual_features(curve_points, features):
    """从特征图沿车道曲线提取视觉特征 (平均池化16个采样点)"""
    if len(curve_points) < 2 or features is None:
        return np.zeros(128, dtype=np.float32)
    C, H, W = features.shape
    num_samples = min(16, len(curve_points))
    indices = np.linspace(0, len(curve_points) - 1, num_samples, dtype=np.int32)
    pts = np.asarray(curve_points, dtype=np.float32)[indices]
    fx = pts[:, 0] / 8.0
    fy = pts[:, 1] / 8.0
    fx = np.clip(fx, 0, W - 1)
    fy = np.clip(fy, 0, H - 1)
    feat_vectors = []
    for k in range(len(fx)):
        x0, y0 = int(fx[k]), int(fy[k])
        x1 = min(x0 + 1, W - 1)
        y1 = min(y0 + 1, H - 1)
        xf = fx[k] - x0
        yf = fy[k] - y0
        vec = (features[:, y0, x0] * (1 - xf) * (1 - yf) +
               features[:, y0, x1] * xf * (1 - yf) +
               features[:, y1, x0] * (1 - xf) * yf +
               features[:, y1, x1] * xf * yf)
        feat_vectors.append(vec)
    if feat_vectors:
        return np.mean(feat_vectors, axis=0)
    return np.zeros(128, dtype=np.float32)

def extract_edge_features(curve_i, curve_j):
    """提取两条车道线之间的边特征 (8维)
    端点距离/角度差/左右关系/y差距/平均距离
    """
    ci = np.asarray(curve_i, dtype=np.float32)
    cj = np.asarray(curve_j, dtype=np.float32)
    d_start = float(np.sqrt(((ci[0] - cj[0]) ** 2).sum()))
    d_end = float(np.sqrt(((ci[-1] - cj[-1]) ** 2).sum()))
    d_min = min(
        float(np.sqrt(((ci[0] - cj[-1]) ** 2).sum())),
        float(np.sqrt(((ci[-1] - cj[0]) ** 2).sum())),
    )
    dir_i = float(np.arctan2(ci[-1,1]-ci[0,1], ci[-1,0]-ci[0,0]))
    dir_j = float(np.arctan2(cj[-1,1]-cj[0,1], cj[-1,0]-cj[0,0]))
    angle_diff = (dir_i - dir_j + np.pi) % (2 * np.pi) - np.pi
    mid_i = ci[len(ci)//2]
    mid_j = cj[len(cj)//2]
    is_left = float(1.0 if mid_i[0] < mid_j[0] else 0.0)
    num_pts = min(len(ci), len(cj))
    idx = np.linspace(0, num_pts - 1, num_pts, dtype=np.int32)
    dists = np.sqrt((ci[idx,0]-cj[idx,0])**2 + (ci[idx,1]-cj[idx,1])**2)
    avg_d = float(dists.mean())
    return np.array([d_start, d_end, d_min, angle_diff, is_left, avg_d], dtype=np.float32)

class GNNTopologyHead(nn.Module):
    """GNN 车道拓扑推理头
    2层消息传递 + 边分类器 (5类)
    """
    def __init__(self, node_in_dim=139, edge_in_dim=8, hidden_dim=64,
                 num_classes=NUM_TOPOLOGY_CLASSES, num_layers=2):
        super().__init__()
        self.node_in_dim = node_in_dim
        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gnn_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.gnn_layers.append(nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            ))
        self.edge_classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, node_features, edge_features, edge_index):
        """
        node_features: (N, D_node)
        edge_features: (E, D_edge)
        edge_index: (2, E)
        Returns: (N, H), (E, num_classes)
        """
        N = node_features.shape[0]
        h = self.node_encoder(node_features)
        E = edge_index.shape[1]
        for gnn_layer in self.gnn_layers:
            src_idx = edge_index[0]
            dst_idx = edge_index[1]
            h_aggr = torch.zeros_like(h)
            for dst in range(N):
                mask = dst_idx == dst
                if mask.sum() > 0:
                    h_aggr[dst] = h[src_idx][mask].mean(dim=0)
            h = gnn_layer(torch.cat([h, h_aggr], dim=1))
        h_src = h[edge_index[0]]
        h_dst = h[edge_index[1]]
        edge_input = torch.cat([h_src, h_dst, edge_features], dim=1)
        edge_logits = self.edge_classifier(edge_input)
        return h, edge_logits

class LaneTopologyInferrer:
    """车道拓扑推理器
    构建图 -> GNN推理 -> 解析输出
    """
    def __init__(self, geo_dim=10, vis_dim=128, hidden_dim=64, conf_th=0.3):
        self.geo_dim = geo_dim
        self.vis_dim = vis_dim
        self.node_dim = geo_dim + vis_dim
        self.hidden_dim = hidden_dim
        self.conf_th = conf_th
        self.gnn = GNNTopologyHead(
            node_in_dim=self.node_dim, edge_in_dim=6,
            hidden_dim=hidden_dim,
        )
        self.gnn.eval()

    def to(self, device):
        self.gnn = self.gnn.to(device)
        return self

    def build_node_features(self, lane_curves, features=None):
        """从车道线构建节点特征 (N, geo_dim + vis_dim)"""
        N = len(lane_curves)
        if N == 0:
            return np.zeros((0, self.node_dim), dtype=np.float32)
        feat_list = []
        for lane in lane_curves:
            geo = extract_lane_geometry(lane['curve_points'], lane['control_points'])
            if features is not None and len(lane['curve_points']) > 0:
                vis = extract_lane_visual_features(lane['curve_points'], features)
            else:
                vis = np.zeros(self.vis_dim, dtype=np.float32)
            feat_list.append(np.concatenate([geo, vis]))
        return np.stack(feat_list, axis=0)

    def build_graph(self, lane_curves):
        """构建全连接图, 返回 valid_indices, edge_index, edge_features"""
        valid = [i for i, l in enumerate(lane_curves) if l['confidence'] >= self.conf_th]
        vc = [lane_curves[i] for i in valid]
        N = len(vc)
        if N < 2:
            return valid, None, None
        edge_list, ef_list = [], []
        for i in range(N):
            for j in range(i + 1, N):
                edge_list.append((i, j))
                ci = vc[i]['curve_points']
                cj = vc[j]['curve_points']
                ef_list.append(extract_edge_features(ci, cj))
        edge_index = np.array(edge_list, dtype=np.int64).T
        edge_features = np.stack(ef_list, axis=0) if ef_list else np.zeros((0,6), dtype=np.float32)
        return valid, edge_index, edge_features

    @torch.no_grad()
    def infer(self, lane_curves, features=None):
        """推理车道拓扑连接"""
        if not lane_curves:
            return {'num_lanes': 0, 'topology': []}
        N_total = len(lane_curves)
        feat_np = None
        if features is not None:
            feat_np = features.detach().cpu().numpy() if hasattr(features, 'detach') else features
        node_features = self.build_node_features(lane_curves, feat_np)
        valid_idx, edge_index, edge_features = self.build_graph(lane_curves)
        topology = []
        for i in range(N_total):
            topology.append({
                'lane_id': i,
                'confidence': lane_curves[i]['confidence'],
                'connections': [],
            })
        if valid_idx is None or len(valid_idx) < 2:
            return {'num_lanes': N_total, 'topology': topology, 'message': '不足2条车道线'}
        device = next(self.gnn.parameters()).device
        node_t = torch.from_numpy(node_features).float().to(device)
        edge_t = torch.from_numpy(edge_features).float().to(device)
        edge_idx_t = torch.from_numpy(edge_index).long().to(device)
        _, edge_logits = self.gnn(node_t, edge_t, edge_idx_t)
        edge_probs = F.softmax(edge_logits, dim=1)
        edge_preds = edge_logits.argmax(dim=1)
        idx_to_valid = {local: orig for local, orig in enumerate(valid_idx)}
        for e in range(edge_index.shape[1]):
            pred = int(edge_preds[e])
            if pred == 0:
                continue
            local_src = int(edge_index[0, e])
            local_dst = int(edge_index[1, e])
            orig_src = valid_idx[local_src]
            orig_dst = valid_idx[local_dst]
            tp = TOPOLOGY_CLASSES[pred]
            prob = float(edge_probs[e, pred])
            topology[orig_src]['connections'].append({'target': orig_dst, 'type': tp, 'prob': prob})
            topology[orig_dst]['connections'].append({'target': orig_src, 'type': tp, 'prob': prob})
        type_counts = {}
        for t in topology:
            for c in t['connections']:
                type_counts[c['type']] = type_counts.get(c['type'], 0) + 1
        return {
            'num_lanes': N_total, 'num_valid_lanes': len(valid_idx),
            'topology': topology, 'type_counts': type_counts,
        }
