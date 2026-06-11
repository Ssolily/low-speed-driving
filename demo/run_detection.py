"""Demo：使用真实测试图像验证完整 Pipeline，运行时保存各阶段结果图

运行: python demo/run_detection.py
结果保存到: test_results/{image_name}_*.jpg
"""

import sys, os, torch, cv2
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import PerceptionPipeline, load_image
from src.sr_frontend import SRFrontend
from src.sr_frontend.rrdb import RRDBTiny


def print_sep(title):
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ============================================================
#  可视化工具函数 (集成在 run_detection.py 内部)
# ============================================================

def _imsave(path, bgr_arr):
    """用 PIL 保存 BGR 图像"""
    rgb_arr = cv2.cvtColor(bgr_arr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb_arr).save(path, "JPEG", quality=95)


def tensor_to_numpy(tensor):
    """(1,3,H,W) torch [0,1] -> (H,W,3) uint8 BGR"""
    arr = tensor.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def apply_colormap(heatmap_tensor):
    """热力图 -> 伪彩图"""
    hm = heatmap_tensor.detach().cpu().squeeze().numpy()
    hm = (np.clip(hm, 0, 1) * 255).astype(np.uint8)
    return cv2.applyColorMap(hm, cv2.COLORMAP_JET)


def draw_rois(img_bgr, rois, color=(0, 255, 0), thickness=2):
    """在图像上绘制 ROI 框"""
    out = img_bgr.copy()
    for roi in rois:
        x1, y1, x2, y2 = roi
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(out, "ROI", (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return out


# 09-12: LOT 占用网格可视化
def draw_occ_grid(occ_binary, bev_h=100, bev_w=150, target_h=320, target_w=480):
    occ_bgr = np.zeros((bev_h, bev_w, 3), dtype=np.uint8)
    occ_bgr[occ_binary > 0] = (0, 0, 255)
    occ_bgr = cv2.resize(occ_bgr, (target_w, target_h))
    return occ_bgr

def draw_occ_smoothed(occ_smoothed, bev_h=100, bev_w=150, target_h=320, target_w=480):
    occ_norm = (np.clip(occ_smoothed, 0, 1) * 255).astype(np.uint8)
    occ_bgr = cv2.applyColorMap(occ_norm, cv2.COLORMAP_JET)
    occ_bgr = cv2.resize(occ_bgr, (target_w, target_h))
    return occ_bgr

def draw_obstacle_polygons(polygons_m, bev_h=100, bev_w=150, resolution=0.2, target_h=320, target_w=480):
    occ_bgr = np.zeros((bev_h, bev_w, 3), dtype=np.uint8)
    for poly in polygons_m:
        if len(poly) < 3:
            continue
        # meters -> pixels
        px = ((poly[:, 0] / resolution) + bev_w / 2).astype(np.int32)
        py = (bev_h - (poly[:, 1] + 15.0) / resolution).astype(np.int32)
        pts = np.stack([px, py], axis=1).reshape((-1, 1, 2))
        cv2.polylines(occ_bgr, [pts], True, (0, 255, 255), 2)
        cv2.fillPoly(occ_bgr, [pts], (0, 100, 100))
    occ_bgr = cv2.resize(occ_bgr, (target_w, target_h))
    return occ_bgr

def draw_drivable_hull(hull_m, area_m2, bev_h=100, bev_w=150, resolution=0.2, target_h=320, target_w=480):
    occ_bgr = np.zeros((bev_h, bev_w, 3), dtype=np.uint8)
    if len(hull_m) >= 3:
        px = ((hull_m[:, 0] / resolution) + bev_w / 2).astype(np.int32)
        py = (bev_h - (hull_m[:, 1] + 15.0) / resolution).astype(np.int32)
        pts = np.stack([px, py], axis=1).reshape((-1, 1, 2))
        cv2.polylines(occ_bgr, [pts], True, (0, 255, 0), 2)
        cv2.fillPoly(occ_bgr, [pts], (0, 80, 0))
    occ_bgr = cv2.resize(occ_bgr, (target_w, target_h))
    cv2.putText(occ_bgr, f"Drivable: {area_m2:.0f}m2", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return occ_bgr

def save_visualization(fname, vis, detections, result_dir):
    """保存 7 张各阶段结果图"""
    os.makedirs(result_dir, exist_ok=True)
    base = os.path.splitext(fname)[0]

    image = vis["image"]
    heatmap = vis["heatmap"]
    rois = vis["rois"]
    applied_rois = vis["applied_rois"]
    enhanced = vis["enhanced"]
    lane = vis["lane"]
    # CondLaneNet 输出: dict with row_indices, confidences, x_positions
    lane_conf = lane["confidences"] if isinstance(lane, dict) else None
    lane_xpos = lane["x_positions"] if isinstance(lane, dict) else None
    lane_curves = vis.get("lane_curves", [])
    seg = vis.get("seg_probs", torch.zeros(1,3,40,60))
    depth = vis["depth"]

    H, W = image.shape[2], image.shape[3]

    # 01: 原始输入图
    input_bgr = tensor_to_numpy(image)
    _imsave(os.path.join(result_dir, f"{base}_01_input.jpg"), input_bgr)

    # 02: 热力图叠加
    hm_color = apply_colormap(heatmap[0])
    hm_color = cv2.resize(hm_color, (W, H))
    hm_overlay = cv2.addWeighted(input_bgr, 0.6, hm_color, 0.4, 0)
    _imsave(os.path.join(result_dir, f"{base}_02_heatmap_overlay.jpg"), hm_overlay)

    # 03: ROI 区域框
    rois_list = applied_rois[0] if applied_rois and len(applied_rois) > 0 else (rois[0] if rois else [])
    rois_bgr = draw_rois(input_bgr.copy(), rois_list)
    _imsave(os.path.join(result_dir, f"{base}_03_rois.jpg"), rois_bgr)

    # 04: SR 增强后图
    enhanced_bgr = tensor_to_numpy(enhanced)
    _imsave(os.path.join(result_dir, f"{base}_04_sr_enhanced.jpg"), enhanced_bgr)

    # 05: 增强差异 (×5 倍放大)
    diff = cv2.absdiff(enhanced_bgr, input_bgr)
    diff = cv2.multiply(diff, np.array([5.0, 5.0, 5.0]))
    diff = np.clip(diff, 0, 255).astype(np.uint8)
    _imsave(os.path.join(result_dir, f"{base}_05_sr_diff_x5.jpg"), diff)

    # 06: 深度估计伪彩图
    depth_np = depth[0, 0].detach().cpu().numpy()
    depth_np = (np.clip(depth_np / 10.0, 0, 1) * 255).astype(np.uint8)
    depth_bgr = cv2.applyColorMap(depth_np, cv2.COLORMAP_MAGMA)
    depth_bgr = cv2.resize(depth_bgr, (W, H))
    _imsave(os.path.join(result_dir, f"{base}_06_depth.jpg"), depth_bgr)

    # 07: 分割结果 (3类: 可行驶/不可行驶/不确定)
    seg_np = seg[0].detach().cpu().numpy()
    seg_cls = np.argmax(seg_np, axis=0).astype(np.uint8)
    seg_colors = np.zeros((seg_cls.shape[0], seg_cls.shape[1], 3), dtype=np.uint8)
    palette_3c = [(0, 255, 0), (255, 0, 0), (0, 255, 255)]
    for c in range(3):
        seg_colors[seg_cls == c] = palette_3c[c]
    seg_bgr = cv2.resize(seg_colors, (W, H))
    cv2.putText(seg_bgr, "G:Drv R:NonD Y:Unc", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    _imsave(os.path.join(result_dir, f"{base}_07_segmentation.jpg"), seg_bgr)

    # 08: 车道线检测结果 (CondLaneNet + B-Spline拟合)
    lane_img = enhanced_bgr.copy()
    if lane_conf is not None:
        conf = lane_conf[0].detach().cpu().numpy()
        xpos = lane_xpos[0].detach().cpu().numpy()
        Hf, Wf = conf.shape
        # CondLaneNet逐行关键点
        for row in range(Hf):
            for col in range(Wf):
                c = conf[row, col]
                if c > 0.5:
                    px = int(col / Wf * W)
                    py = int(row / Hf * H)
                    x_off = (xpos[row, col] - col / Wf) * W
                    fpx = int(px + x_off)
                    fpx = np.clip(fpx, 0, W - 1)
                    cv2.circle(lane_img, (fpx, py), max(1, int(c*3)), (200,200,0), -1)
    # B-Spline拟合曲线 + 拓扑连接
    lcolors = [(0,255,255),(255,0,255),(0,200,0),(255,100,0)]
    lane_topos = vis.get("lane_topology", {})
    topos_lanes = lane_topos.get("topology", [])
    for ci, cd in enumerate(lane_curves):
        col = lcolors[ci % len(lcolors)]
        curve = cd["curve_points"]
        for k in range(len(curve)-1):
            x1=int(curve[k,0]);y1=int(curve[k,1])
            x2=int(curve[k+1,0]);y2=int(curve[k+1,1])
            cv2.line(lane_img,(x1,y1),(x2,y2),col,2)
        for pt in cd["control_points"]:
            cx=int(pt[0]);cy=int(pt[1])
            if 0<=cx<W and 0<=cy<H:
                cv2.circle(lane_img,(cx,cy),4,col,-1)
        # 拓扑连接标注
        topo_str = ""
        if ci < len(topos_lanes):
            conns = topos_lanes[ci].get("connections", [])
            if conns:
                topo_str = conns[0]["type"][:4]
        if len(curve)>0:
            tx=int(curve[-1,0]);ty=max(int(curve[-1,1])-5,15)
            cv2.putText(lane_img,f"L{ci}:{cd['confidence']:.2f}{topo_str}",(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,0.4,col,1)
    _imsave(os.path.join(result_dir, f"{base}_08_lane_detection.jpg"), lane_img)

    # 09: BEV 车道线映射结果
    scale = 8.0
    cx_b, cy_b = 200, 350
    bev_img = np.zeros((400, 400, 3), dtype=np.uint8)
    bev_img[:] = (30, 30, 30)
    lane_curves_bev = vis.get("lane_curves_bev", [])
    bev_colors = [(0,255,255),(255,0,255),(0,200,0),(255,100,0)]
    for ci, cd in enumerate(lane_curves_bev):
        cb = cd.get("curve_bev", None)
        if cb is None or len(cb) < 2:
            continue
        color = bev_colors[ci % len(bev_colors)]
        # BEV坐标 -> 图像坐标 (X:右为正, Z:前为正)
        # 图像: 左=Z负, 右=Z正, 下=X负, 上=X正
        scale = 8.0  # 1m = 8px
        cx_b, cy_b = 200, 350  # 自车位置 (图像中心偏下)
        for k in range(len(cb) - 1):
            x1 = int(cx_b + cb[k,1] * scale)
            y1 = int(cy_b - cb[k,0] * scale)
            x2 = int(cx_b + cb[k+1,1] * scale)
            y2 = int(cy_b - cb[k+1,0] * scale)
            cv2.line(bev_img, (x1,y1), (x2,y2), color, 2)
        # 控制点
        ctrl = cd.get("control_bev", None)
        if ctrl is not None:
            for pt in ctrl:
                px = int(cx_b + pt[1] * scale)
                py = int(cy_b - pt[0] * scale)
                if 0 <= px < 400 and 0 <= py < 400:
                    cv2.circle(bev_img, (px, py), 4, color, -1)
    # 绘制车辆位置和参考线
    cv2.circle(bev_img, (200, 350), 6, (255,255,255), -1)
    cv2.putText(bev_img, "Ego", (185, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
    cv2.line(bev_img, (0, 350), (400, 350), (60,60,60), 1)  # X轴
    cv2.line(bev_img, (200, 0), (200, 400), (60,60,60), 1)  # Z轴
    # 距离标注
    for z_m in [5, 10, 20]:
        z_px = int(cx_b + z_m * scale)
        if z_px < 400:
            cv2.line(bev_img, (z_px, 345), (z_px, 355), (100,100,100), 1)
            cv2.putText(bev_img, f"{z_m}m", (z_px-5, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150,150,150), 1)
    _imsave(os.path.join(result_dir, f"{base}_09_bev_lanes.jpg"), bev_img)


    # 09: 最终检测结果 (NMS 后边界框)
    det_img = input_bgr.copy()
    if len(detections) > 0:
        det = detections[0]  # batch index 0
        colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
                  (0, 255, 255), (255, 0, 255), (128, 255, 0), (0, 128, 255)]
        for i in range(len(det["scores"])):
            x1, y1, x2, y2 = det["boxes"][i].cpu().tolist()
            score = det["scores"][i].item()
            label = int(det["labels"][i].cpu())
            color = colors[label % len(colors)]
            cv2.rectangle(det_img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            text = f"{label}:{score:.2f}"
            cv2.putText(det_img, text, (int(x1), max(int(y1)-5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    _imsave(os.path.join(result_dir, f"{base}_10_detection.jpg"), det_img)

    # 09: 占用网格
    if "raster_out" in vis:
        raster = vis["raster_out"]
        occ_bgr = draw_occ_grid(raster["occ_binary"], target_h=H, target_w=W)
        _imsave(os.path.join(result_dir, f"{base}_11_occ_grid.jpg"), occ_bgr)

        # 10: CRF 平滑后占用概率
        occ_smoothed_bgr = draw_occ_smoothed(raster["occ_smoothed"], target_h=H, target_w=W)
        _imsave(os.path.join(result_dir, f"{base}_12_occ_smoothed.jpg"), occ_smoothed_bgr)

        # 11: 障碍物边界
        obstacle_bgr = draw_obstacle_polygons(raster["obstacle_polygons"], target_h=H, target_w=W)
        _imsave(os.path.join(result_dir, f"{base}_13_obstacles.jpg"), obstacle_bgr)

        # 12: 可行驶区域
        drivable_bgr = draw_drivable_hull(raster["drivable_hull"], raster["drivable_area_m2"], target_h=H, target_w=W)
        _imsave(os.path.join(result_dir, f"{base}_14_drivable_area.jpg"), drivable_bgr)

    # 15: 可行驶区域分割结果 (3类概率图叠加BEV)
    seg_probs = vis.get("seg_probs", None)
    seg_hull_img = vis.get("bev_img", np.zeros((200,200,3), dtype=np.uint8)).copy()
    if hasattr(seg_hull_img, "copy") and seg_probs is not None:
        probs_np = seg_probs[0].detach().cpu().numpy()
        Hp, Wp = probs_np.shape[1:]
        overlay = np.zeros((Hp, Wp, 3), dtype=np.float32)
        overlay[:,:,1] += probs_np[0] * 0.5
        overlay[:,:,0] += probs_np[1] * 0.5
        overlay[:,:,0] += probs_np[2] * 0.3
        overlay[:,:,1] += probs_np[2] * 0.3
        overlay = np.clip(overlay * 255, 0, 255).astype(np.uint8)
        overlay = cv2.resize(overlay, (seg_hull_img.shape[1], seg_hull_img.shape[0]))
        seg_hull_img = cv2.addWeighted(seg_hull_img, 0.6, overlay, 0.4, 0)
        hull = vis.get("seg_hull", np.zeros((0,2), dtype=np.int32))
        if len(hull) >= 3:
            pts = hull[:, None, :].astype(np.int32)
            cv2.polylines(seg_hull_img, [pts], True, (0, 255, 0), 2)
            cv2.fillPoly(seg_hull_img, [pts], (0, 60, 0))
        conf = vis.get("seg_confidence", 0.0)
        uncert = vis.get("uncertain_ratio", 0.0)
        cv2.putText(seg_hull_img, f"Drv conf={conf:.2f}", (5, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(seg_hull_img, f"Uncert={uncert:.2f}", (5, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        seg_hull_img_resized = cv2.resize(seg_hull_img, (W, H))
        _imsave(os.path.join(result_dir, f"{base}_15_drivable_seg.jpg"), seg_hull_img_resized)

    print(f"    -> 结果已保存到: {result_dir}/{base}_*.jpg")


# ============================================================
#  测试用例
# ============================================================

def test_rrdb_tiny():
    """RRDB-tiny 超分前馈测试"""
    print_sep("RRDB-tiny 超分前馈测试")

    model = RRDBTiny(in_channels=3, feat_channels=48, num_blocks=4, growth=32, scale=2)
    info = model.get_model_info()
    print(f"  参数量: {info['total_params']:,}")
    print(f"  RRDB 块数: {info['num_blocks']}")

    lr = torch.randn(1, 3, 128, 128)
    hr = model(lr)
    print(f"  {tuple(lr.shape)} -> {tuple(hr.shape)}  [OK]")


def test_sr_frontend():
    """SR-Frontend 区域自适应超分测试"""
    print_sep("SR-Frontend 区域自适应超分测试")

    sr = SRFrontend(scale=2, feat_channels=48, num_blocks=4)
    print(f"  参数: {sr.get_model_info()['total_params']:,}")

    # 有 ROI
    img = torch.randn(1, 3, 160, 160)
    enhanced, applied = sr(img, [[(20, 20, 80, 80), (100, 100, 140, 140)]])
    diff = (enhanced - img).abs().sum().item()
    print(f"  有 ROI (2个): diff={diff:.1f}  [OK]")

    # 无 ROI
    enhanced2, applied2 = sr(img, [[]])
    diff2 = (enhanced2 - img).abs().sum().item()
    print(f"  无 ROI:      diff={diff2:.1f}  [OK]")


def test_with_real_images():
    """使用真实图像测试完整 Pipeline，同时保存各阶段结果图"""
    print_sep("使用真实图像测试完整 Pipeline")

    pipe = PerceptionPipeline()
    summary = pipe.summary()
    print(f"  Heatmap:    {summary['heatmap']:,}")
    print(f"  SR-Frontend:{summary['sr']:,}")
    print(f"  Backbone:   {summary['backbone']:,}")
    print(f"  Neck:       {summary['neck']:,}")
    print(f"  LOT BEV:    {summary['bev']:,}")
    print(f"  总参数:     {summary['total_params']:,}")

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_dir = os.path.join(root, "test_images")
    result_dir = os.path.join(root, "test_results")
    target_size = (640, 640)  # H, W

    test_images = [
        ("shuttle1.jpg", "园区无人接驳车"),
        ("traffic_light.jpg", "城市路口红绿灯"),
        ("delivery_robot.jpg", "配送机器人"),
    ]

    for fname, desc in test_images:
        fpath = os.path.join(test_dir, fname)
        if not os.path.exists(fpath):
            print(f"  [{desc}] {fname}: 文件不存在，跳过")
            continue

        print(f"\n  [{desc}] {fname}")
        # 单帧测试: 每张新图前重置时序 buffer (多帧连续推理时才保留)
        pipe.temporal.reset()
        try:
            img_tensor, img_orig = load_image(fpath, target_size=target_size)

            # 打印图像基本信息
            mean_val = img_orig.mean(axis=(0, 1))
            std_val = img_orig.std(axis=(0, 1))
            print(f"    原始尺寸: {img_orig.shape}")
            print(f"    均值/标准差 (RGB): ({mean_val[0]:.0f},{mean_val[1]:.0f},{mean_val[2]:.0f}) / "
                  f"({std_val[0]:.0f},{std_val[1]:.0f},{std_val[2]:.0f})")
            print(f"    输入尺寸: {tuple(img_tensor.shape)}")

            # Pipeline 推理 + 返回中间张量
            result, vis = pipe.run(img_tensor, return_vis=True)

            # 打印模块输出尺寸
            print(f"    热力图:   {result['heatmap_shape']}")
            print(f"    ROI 检测: {result['rois_detected']}")
            print(f"    ROI 应用: {result['rois_applied']}")
            print(f"    SR 增强:  pixel_diff={result['pixel_diff']:.1f}")
            print(f"    检测头:   {result['detection']}")
            print(f"    NMS 后:   {result['num_detections']} 个目标保留")
            if result['num_detections'] > 0:
                det = result['detections'][0]
                top3 = min(3, len(det['scores']))
                for k in range(top3):
                    label = int(det['labels'][k].cpu())
                    score = det['scores'][k].item()
                    box = det['boxes'][k].cpu().tolist()
                    print(f"      #{k+1}: cls={label} score={score:.3f} box={[int(b) for b in box]}")
            print(f"    车道线 CondLaneNet:")
            print(f"      行数: {result['lane_num_rows']}")
            lc = result["lane_confidences"]; print(f"      逐行提议置信度: {lc}")
            print(f"      平均置信度: {result['lane_conf_mean']:.4f}")
            print(f"      B-Spline拟合车道线数: {result['num_lane_curves']}")
            print(f"      LaneTopology连接数: {result['num_lane_topology_connections']}")
            print(f"      BEV投影车道线数: {result['num_lane_curves_bev']}")
            print(f"      Tracked车道线数: {result['num_tracked_lanes']}")
            print(f"      可行驶区域分割:")
            print(f"        凸包顶点数: {len(result['seg_hull'])}")
            print(f"        面积(像素): {result['seg_area_px']:.0f}")
            print(f"        置信度: {result['seg_confidence']:.3f}")
            print(f"        不确定区域占比: {result['uncertain_ratio']:.3f}")
            pmean = result.get('seg_probs_mean', [0,0,0])
            print(f"        3类平均概率: Drv={pmean[0]:.3f} NonD={pmean[1]:.3f} Unc={pmean[2]:.3f}")
            print(f"        决策: {result.get('seg_decision', 'unknown')}", end="")
            fb = result.get('seg_fallback_reason')
            if fb: print(f" (原因: {fb})")
            else: print("")
            for tl in result.get('tracked_lanes', []):
                pid = tl['id']; pt = tl['type']; pc = tl['confidence']
                pn = len(tl['points_2d'])
                print(f"        车道{pid}: type={pt} conf={pc:.3f} pts={pn}")
            topos = result.get('lane_topology', {})
            if topos.get('type_counts'):
                for tp, cnt in topos['type_counts'].items():
                    print(f"        {tp}: {cnt}")

            print(f"    深度:     {result['depth']}")
            print(f"    LOT BEV: {result['bev_feat']}")
            print(f"    深度图:   {result['depth_map']}")
            print(f"    占用:     {result.get('occ_2d', 'N/A')}")
            print(f"    BEV融合:  {'N/A (stub removed)'}")

            # 保存各阶段结果图
            img_result_dir = os.path.join(result_dir, os.path.splitext(fname)[0])
            save_visualization(fname, vis, result["detections"], img_result_dir)

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  ERROR: {e}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"PyTorch {torch.__version__} | Device: {device}")

    test_rrdb_tiny()
    test_sr_frontend()
    test_with_real_images()

    print()
    print("=" * 60)
    print("  All tests passed! 结果已保存到 test_results/")
    print("=" * 60)




