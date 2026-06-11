"""Pipeline：低速4轮无人驾驶系统核心框架

集成:
  Step① Lightweight Heatmap — 小目标区域预热
  Step② SR-Frontend — 区域自适应超分 (RRDB-tiny)
  Step③ YOLOv12 Enhanced Backbone — CSP 主干网络 (含 EMA/DBB) ← 共享给 LOT
  Step④ RepBiFPAN Neck — 重参数化双向特征金字塔 (含 SPPF-LSKA)
  Step⑤ DecoupledHead — 解耦检测头 (含 DFL + Shape-IoU)
  LOT   Occupancy Network — 共享 Backbone, BEV 变换 + 占用网格
  CondLaneNet — 条件卷积 + 逐行提议车道线检测
  其余感知模块 — Conv 桩
"""

import torch
import cv2
import numpy as np
from src.perception import (
    YOLOv12Backbone, RepBiFPAN, DecoupledHead, BEVTransformer,
)
from src.perception.head import post_process
from src.heatmap import LightweightHeatmap
from src.sr_frontend import SRFrontend
from src.lane_detection.bspline import LaneBSplineFitter
from src.lane_detection.topology import LaneTopologyInferrer
from src.lane_detection.bev_mapping import LaneBEVMapper
from src.lane_detection.tracking import LaneTracker
from src.lane_detection.ground_constraint import GroundPlaneConstraint
from src.depth_estimation import Metric3DDepth, DepthTemporalFusion, DepthPostProcessor
from src.segmentation import (
    BEVImageGenerator, ImageStacker, DrivableSegmentor,
)
from src.perception.bev import TemporalFusion, OccupancyTransformerEncoder, MultiTaskHead, OccRasterizer
from src.perception.bev.cascade import DrivableCascadeScheduler
from src.lane_detection import CondLaneNet
from src.multi_camera import (
    SurroundViewPreprocessor, MultiViewBEVFusion,
    available_cameras,
)


def load_image(path, target_size=None):
    with open(path, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot load image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    original = img.copy()
    if target_size:
        img = cv2.resize(img, (target_size[1], target_size[0]))
    img = img.astype(np.float32) / 255.0
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return img, original


def get_backbone_channels(backbone_size):
    width_factors = {"n": 0.25, "s": 0.50, "m": 1.00, "l": 1.00, "x": 1.50}
    max_channels_map = {"n": 1024, "s": 1024, "m": 512, "l": 512, "x": 512}
    w = width_factors.get(backbone_size, 0.50)
    mc = max_channels_map.get(backbone_size, 1024)
    return {
        "P3": min(max(round(512 * w), 1), mc),
        "P4": min(max(round(512 * w), 1), mc),
        "P5": min(max(round(1024 * w), 1), mc),
    }


class PerceptionPipeline:
    def __init__(self, backbone_size="n", use_dbb=True, use_ema=True, use_lska=True, nc=10, multi_camera=False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone_size = backbone_size
        ch = get_backbone_channels(backbone_size)
        p3_channels = ch["P3"]

        self.heatmap = LightweightHeatmap(in_channels=128, use_dw=True).to(self.device)
        self.sr = SRFrontend(scale=2, feat_channels=48, num_blocks=4).to(self.device)
        self.backbone = YOLOv12Backbone(config_name=backbone_size, use_dbb=use_dbb, use_ema=use_ema).to(self.device)
        self.neck = RepBiFPAN(p3_channels=ch["P3"], p4_channels=ch["P4"], p5_channels=ch["P5"], use_lska=use_lska).to(self.device)
        self.head = DecoupledHead(nc=nc).to(self.device)

        # LOT: 共享 Backbone, 从 P3/P4 做 BEV 变换 + 时序融合
        self.bev = BEVTransformer(p3_channels=ch["P3"], p4_channels=ch["P4"], feat_channels=64).to(self.device)
        self.temporal = TemporalFusion(channels=64, num_history=4, bev_h=100, bev_w=150).to(self.device)
        self.occ_encoder = OccupancyTransformerEncoder(fc=64, nl=8, nb=3, nh=4).to(self.device)
        self.multi_task_head = MultiTaskHead(fc=64).to(self.device)
        self.occ_rasterizer = OccRasterizer(th=0.5, min_a=10, crf_n=3, crf_s=3.0)

        # CondLaneNet: 独立的车道线检测模型 (含轻量级 backbone)
        self.lane = CondLaneNet(in_channels=3, base_channels=32, embed_dim=64).to(self.device)
        # BSpline: 对 CondLaneNet 逐行关键点拟合三次均匀 B-Spline
        self.lane_bspline = LaneBSplineFitter(conf_threshold=0.4, max_x_gap=50, min_points=3)
        # LaneTopology: 基于 GNN 的车道线拓扑推理
        self.lane_topo = LaneTopologyInferrer(geo_dim=10, vis_dim=128, conf_th=0.3)
        # LaneBEVMapper: 双空间映射 图像 -> BEV
        self.lane_bev = LaneBEVMapper()
        # LaneTracker: 工程化后处理 (Kalman滤波 + 时序平滑 + 跨帧ID)
        self.lane_tracker = LaneTracker(iou_threshold=0.3, max_history=5, max_age=5, min_hits=1)
        # GroundPlaneConstraint: 地面平面约束修正 IPM 投影
        self.lane_ground = GroundPlaneConstraint(lane_width=3.5)
        # DrivableAreaSegmentation: BEV 变换 + 图像叠加 + 分割
        self.bev_img_gen = BEVImageGenerator(bev_width=200, bev_height=200,
                                             x_range=(-15.0, 15.0), z_range=(-15.0, 5.0))
        self.img_stacker = ImageStacker(target_size=(200, 200))
        self.segmentor = DrivableSegmentor(in_channels=6, num_classes=3, use_pidnet=True).to(self.device)
        # 粗精两级级联调度: LOT(粗) -> SegFormer(精)
        self.multi_camera = multi_camera
        if multi_camera:
            self.surround_pre = SurroundViewPreprocessor(target_size=(640, 640))
            self.multi_fusion = MultiViewBEVFusion(
                feat_channels=64, bev_h=100, bev_w=150, fusion_mode="max",
            )
        self.cascade = DrivableCascadeScheduler(
            high_conf_thr=0.85, low_conf_thr=0.5,
            segformer=self.segmentor,
            bev_res=0.2, bev_h=100, bev_w=150,
        )

        self.depth = Metric3DDepth(in_channels=3).to(self.device)
        self.depth_temporal = DepthTemporalFusion(num_history=3).to(self.device)
        self.depth_state = {}  # 跨帧状态
        self.depth_postprocessor = DepthPostProcessor(pc_stride=2)

        self.eval()

    def eval(self):
        for m in [self.heatmap, self.sr, self.backbone, self.neck, self.head, self.bev, self.temporal,
                  self.occ_encoder, self.multi_task_head, self.lane, self.segmentor, self.depth, self.depth_temporal]:
            m.eval()

    @torch.no_grad()
    def run(self, image, return_vis=False, multi_view=None):
        if image.ndim == 3:
            image = image.unsqueeze(0)
        image = image.to(self.device)
        B, C, H, W = image.shape

        # Step①: Heatmap
        H_hm, W_hm = H // 16, W // 16
        shallow_feat = torch.randn(B, 128, H_hm, W_hm, device=self.device)
        heatmap = self.heatmap(shallow_feat)
        rois = self.heatmap.extract_rois(heatmap, threshold=0.3, max_rois=5, padding=16, stride=16)

        # Step②: SR-Frontend
        enhanced, applied_rois = self.sr(image, rois)

        # Step③: Backbone (共享给检测 + LOT)
        backbone_feats = self.backbone(enhanced)

        # 多视角融合: 若有多目输入, 分别过 Backbone + BEVTransform 后融合 BEV 特征
        if self.multi_camera and multi_view is not None:
            front_name = "F"
            multi_bevs = [bev_feat]
            multi_confs = [bev_aux["depth_map"].mean(dim=1, keepdim=True)]
            for cam_name, cam_img in multi_view.items():
                if cam_name == front_name:
                    continue
                cam_img = cam_img.to(self.device)
                cam_feats = self.backbone(cam_img)
                cam_bev, cam_aux = self.bev(cam_feats)
                multi_bevs.append(cam_bev)
                multi_confs.append(cam_aux["depth_map"].mean(dim=1, keepdim=True))
            bev_feat = self.multi_fusion(multi_bevs, confidences=multi_confs)

        # LOT: 从 Backbone P3/P4 做 BEV 变换
        bev_feat, bev_aux = self.bev(backbone_feats)

        # LOT 时序融合: Ring Buffer + ego-motion 对齐 + Conv3D
        ego_motion = torch.zeros(1, 3, device=self.device)  # [dx, dz, dyaw]
        bev_feat, temporal_aux = self.temporal(bev_feat, ego_motion=ego_motion)

        # LOT Step 4: Occupancy Transformer Encoder
        voxel_feat, occ_aux = self.occ_encoder(bev_feat)
        head_out = self.multi_task_head(voxel_feat)
        raster_out = self.occ_rasterizer(head_out['occ_2d'], head_out['drivable'])

        # Step④: Neck
        neck_feats = self.neck(backbone_feats)

        # Step⑤: Detection Head
        head_input = [neck_feats["P3"], neck_feats["P4"], neck_feats["P5"]]
        if not hasattr(self.head, "_stride_set") or not self.head._stride_set:
            with torch.no_grad():
                strides = []
                for k in ["P3", "P4", "P5"]:
                    fh, fw = neck_feats[k].shape[2:]
                    s = max(image.shape[-2] / fh, image.shape[-1] / fw)
                    strides.append(s)
                self.head.stride.data = torch.tensor(strides, device=self.device)
            self.head._stride_set = True
        boxes, scores = self.head(head_input)

        # Step⑥: NMS
        stride_tensor = []
        for k in ["P3", "P4", "P5"]:
            fh, fw = neck_feats[k].shape[2:]
            s = image.shape[-2] / fh
            n = fh * fw
            stride_tensor.append(torch.full((n, 1), s, device=self.device))
        stride_tensor = torch.cat(stride_tensor)
        detections = post_process(boxes, scores, stride_tensor=stride_tensor,
                                  conf_threshold=0.25, iou_threshold=0.5, max_det=100)

        # CondLaneNet: 直接处理 SR 增强后的图像，逐行车道线检测
        lane_out = self.lane(enhanced)
        # BSpline: 基于 CondLaneNet 逐行关键点拟合三次均匀 B-Spline
        _, _, H, W = image.shape
        lane_curves = self.lane_bspline.fit(
            lane_out["confidences"],
            lane_out["x_positions"],
            lane_out["row_indices"],
            img_w=W, img_h=H,
        )
        # LaneTopology: GNN 推理车道拓扑连接
        lane_topos = self.lane_topo.infer(lane_curves, features=backbone_feats.get("P3")[0])
        # LaneBEVMapper: 双空间映射, 将车道线曲线投影到 BEV
        lane_curves_bev = self.lane_bev.map_all_curves(lane_curves)
        # GroundPlaneConstraint: 地面平面约束修正 BEV 投影
        lane_curves_bev = self.lane_ground.correct_lane_bev(lane_curves_bev)
        # LaneTracker: 工程化后处理 (Kalman滤波 + IoU跟踪 + 时序平滑)
        tracked_lanes = self.lane_tracker.step(lane_curves_bev)

        # 粗精两级级联: LOT DrivableHead(粗) -> SegFormer(精)
        drv_probs = head_out["drivable"][0].detach().cpu().numpy()
        enhanced_np = enhanced[0].detach().cpu().permute(1, 2, 0).numpy()
        enhanced_np = np.clip(enhanced_np * 255, 0, 255).astype(np.uint8)
        enhanced_rgb = cv2.cvtColor(enhanced_np, cv2.COLOR_BGR2RGB)
        bev_img, bev_mask = self.bev_img_gen.generate(enhanced_np)
        stacked = self.img_stacker.stack(enhanced_rgb, cv2.cvtColor(bev_img, cv2.COLOR_BGR2RGB))
        cascade_r = self.cascade.decide(drv_probs, segformer_input=stacked.to(self.device))
        seg_hull = cascade_r.hull_pixels
        seg_area_px = int(cascade_r.area_m2 / (0.2 ** 2))
        seg_conf = cascade_r.confidence
        uncert_mask = np.zeros((1, 1), dtype=np.uint8)
        uncert_ratio = cascade_r.uncertain_ratio
        seg_decision = cascade_r.decision
        seg_fallback_reason = cascade_r.fallback_reason
        if len(raster_out) > 0:
            raster_out[0]["drivable_hull"] = cascade_r.hull_bev
            raster_out[0]["drivable_area_m2"] = cascade_r.area_m2
            raster_out[0]["drivable_source"] = cascade_r.source
            raster_out[0]["drivable_confidence"] = cascade_r.confidence

        p3 = neck_feats["P3"]
        depth_out = self.depth(enhanced)  # Metric3DDepth: RGB -> depth map
        depth = depth_out["depth"]
        depth_conf = depth_out["confidence"]

        # Step 5: Depth Temporal Fusion
        ego_motion_depth = torch.zeros(1, 3, device=self.device)  # [dx, dz, dyaw]
        depth_smooth, depth_temporal_aux = self.depth_temporal.step(
            depth, depth_conf, ego_motion=ego_motion_depth
        )
        depth_out["depth_smooth"] = depth_smooth
        depth_out["depth_temporal_frames"] = depth_temporal_aux["num_frames"]
        depth_out["depth_temporal_warp"] = depth_temporal_aux["warp_valid"]
        # Step 6: Depth Post-Processing (ground plane correction + 3D point cloud)
        depth_out = self.depth_postprocessor(depth_out, K=None, confidence=depth_conf)


        result = {
            "input_shape": image.shape,
            "heatmap_shape": heatmap.shape,
            "rois_detected": [len(r) for r in rois],
            "rois_applied": [len(r) for r in applied_rois],
            "pixel_diff": (enhanced - image).abs().sum().item(),
            "backbone_feats": {k: v.shape for k, v in backbone_feats.items()},
            "neck_feats": {k: v.shape for k, v in neck_feats.items()},
            "boxes": boxes.shape, "scores": scores.shape,
            "num_boxes": boxes.shape[-1], "detection": boxes.shape,
            "detections": detections,
            "num_detections": len(detections[0]["scores"]) if len(detections) > 0 else 0,
            "bev_feat": bev_feat.shape,
            "voxel_feat": voxel_feat.shape,
            "occ_2d": head_out["occ_2d"].shape,
            "n_obstacles": len(raster_out[0]["obstacle_polygons"]),
            "drivable_area_m2": raster_out[0]["drivable_area_m2"],
            "depth_map": bev_aux["depth_map"].shape,
            # CondLaneNet 输出
            "lane_row_indices": lane_out["row_indices"].shape,       # (B, 60)
            "lane_confidences": lane_out["confidences"].shape,       # (B, 60, 80)
            "lane_x_positions": lane_out["x_positions"].shape,       # (B, 60, 80)
            "lane_num_rows": lane_out["row_indices"].shape[1],       # 60
            "lane_conf_mean": lane_out["confidences"].mean().item(),
            # BSpline 拟合结果
            "lane_curves": lane_curves,
            "num_lane_curves": len(lane_curves), # 平均置信度
            # 其余感知
            # LaneTopology 结果
            "lane_topology": lane_topos,
            "num_lane_topology_connections": lane_topos.get("total_connections", 0),
            "lane_topology_types": lane_topos.get("type_counts", {}),
            # 双空间映射结果
            "lane_curves_bev": lane_curves_bev,
            "num_lane_curves_bev": len(lane_curves_bev),
            # 工程化后处理结果
            "tracked_lanes": tracked_lanes,
            "num_tracked_lanes": len(tracked_lanes),
            # 可行驶区域分割
            "seg_hull": seg_hull,
            "seg_area_px": seg_area_px,
            "seg_confidence": seg_conf,
            "seg_decision": seg_decision,
            "seg_fallback_reason": seg_fallback_reason,
            "uncertain_ratio": uncert_ratio,
            "bev_img_shape": bev_img.shape,
            "depth": depth.shape, "depth_conf": depth_conf,
            "depth_smooth": depth_out.get("depth_smooth", depth).shape,
            "depth_temporal_frames": depth_out.get("depth_temporal_frames", 0),
            "depth_temporal_warp": depth_out.get("depth_temporal_warp", 0.0),
            "depth_corrected": depth_out.get("depth_corrected", depth).shape,
            "scale_factor": depth_out.get("scale_factor", torch.ones(1)).tolist(),
            "pointcloud_counts": depth_out.get("pointcloud_counts", [0]),

        }
        if return_vis:
            vis = {"image": image, "heatmap": heatmap, "rois": rois,
                   "applied_rois": applied_rois, "enhanced": enhanced,
                   "lane": lane_out, "lane_curves": lane_curves, "lane_topology": lane_topos, "lane_curves_bev": lane_curves_bev, "tracked_lanes": tracked_lanes, "seg_probs": torch.zeros(1,3,40,60, device=self.device), "bev_img": bev_img, "stacked_input": stacked, "seg_hull": seg_hull, "seg_confidence": seg_conf, "seg_decision": seg_decision, "seg_fallback_reason": seg_fallback_reason, "uncertain_ratio": uncert_ratio, "seg_probs_mean": [0,0,0], "depth": depth,
                   "bev_feat": bev_feat, "depth_map": bev_aux["depth_map"], "depth_conf": depth_conf, "depth_smooth": depth_out.get("depth_smooth", depth),
                   "head_out": head_out, "raster_out": raster_out[0]}
            return result, vis
        return result

    def summary(self):
        total = 0
        infos = {}
        for name, m in [("heatmap", self.heatmap), ("sr", self.sr),
                        ("backbone", self.backbone), ("neck", self.neck),
                        ("head", self.head), ("bev", self.bev), ("temporal", self.temporal), ("depth_temporal", self.depth_temporal),
                        ("occ_encoder", self.occ_encoder), ("multi_task_head", self.multi_task_head),
                        ("lane", self.lane),
                        ("depth", self.depth),
                        ]:
            p = sum(p.numel() for p in m.parameters())
            infos[name] = p
            total += p
        return {**infos, "total_params": total}

    def switch_to_deploy(self):
        self.backbone.switch_to_deploy()
        self.neck.switch_to_deploy()



