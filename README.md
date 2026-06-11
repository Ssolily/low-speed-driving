# 低速4轮无人驾驶系统 — 视觉感知系统

基于纯视觉的低速无人驾驶感知系统，面向园区接驳车、配送机器人等 10-30 km/h 低速场景。

## 系统架构

```
输入图像 (640x640)
    |
    v
(1) Lightweight Heatmap — 小目标区域检测预热
    |  (快速扫描全图，定位小目标区域)
    v
(2) SR-Frontend — 区域自适应超分 (RRDB-tiny)
    |  (仅对 ROI 区域执行超分，节省约 40% 算力)
    v
(3) YOLOv12 Enhanced Backbone — CSP + EMA + DBB
    |  +--> LOT Occupancy Network (BEV + 占用网格)
    v
(4) RepBiFPAN Neck — SPPF-LSKA + 重参数化 BiFPN
    v
(5) DecoupledHead — DFL + Shape-IoU -> NMS
```

### 其他视觉模块
| 模块 | 算法 | 功能 |
|------|------|------|
| 车道线检测 | CondLaneNet | 条件卷积 + B样条拟合 + GNN拓扑 + Kalman跟踪 |
| 可行驶区域分割 | SegFormer-B2 + PIDNet | 三分类分割 + 粗精两级级联调度 |
| 深度估计 | Metric3D v2 | CSN 归一化 + 不确定性估计 + 时序融合 + 3D投影 |

## 快速开始

```bash
pip install torch torchvision opencv-python numpy pyyaml scipy

# 运行端到端测试
python demo/run_detection.py
```

## 项目结构

```
demo/run_detection.py    # 主演示脚本
src/
  pipeline.py          # 核心管线调度
  heatmap/             # (1) 小目标区域检测预热
  sr_frontend/         # (2) 超分前置模块 (RRDB-tiny)
  perception/          # (3)(4)(5) YOLOv12-ESR+ 检测框架
    backbone/          # CSP + EMA + DBB
    neck/              # RepBiFPAN + SPPF-LSKA
    head/              # DecoupledHead + DFL
    bev/               # LOT 占用网格网络
  lane_detection/      # CondLaneNet 车道线检测
  segmentation/        # SegFormer + PIDNet 分割
  depth_estimation/    # Metric3D 深度估计
  data/                # 数据加载与增强
  trainer/             # 训练框架
configs/               # 配置文件
train.py               # 训练入口
```
