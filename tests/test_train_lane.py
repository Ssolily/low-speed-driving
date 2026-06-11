"""CondLaneNet 车道线训练集成测试 — 对应 train_lane.py"""

import pytest
import torch
import tempfile


class TestLaneTraining:

    def test_build_model(self, lane_cfg):
        from train_lane import build_model
        model = build_model(lane_cfg)
        total = sum(p.numel() for p in model.parameters())
        assert total > 0, f"Zero params: {total}"

    def test_forward(self, lane_cfg):
        from train_lane import build_model
        model = build_model(lane_cfg)
        model.eval()
        x = torch.randn(1, 3, 320, 800)
        with torch.no_grad():
            out = model(x)
        required = {"row_indices", "confidences", "x_positions", "features", "backbone_feats"}
        assert required.issubset(out.keys()), f"Missing: {required - set(out.keys())}"
        assert out["confidences"].shape == (1, 40, 100)
        assert out["x_positions"].shape == (1, 40, 100)
        assert out["features"].shape == (1, 128, 40, 100)

    def test_loss(self, lane_cfg):
        from train_lane import build_model
        from src.lane_detection.loss import CondLaneLoss
        model = build_model(lane_cfg)
        model.train()
        x = torch.randn(2, 3, 320, 800)
        out = model(x)
        loss_fn = CondLaneLoss(cls_weight=1.0, reg_weight=1.0)
        targets = {
            "conf_gt": (torch.rand(2, 40, 100) > 0.9).float(),
            "x_gt": torch.rand(2, 40, 100),
        }
        ld = loss_fn(
            {"confidences": out["confidences"], "x_positions": out["x_positions"]},
            targets,
        )
        assert ld["loss"].item() > 0
        ld["loss"].backward()
        grad_count = sum(p.grad is not None for p in model.parameters() if p.requires_grad)
        assert grad_count > 0, "No gradients flowing"

    def test_checkpoint_roundtrip(self, lane_cfg):
        from train_lane import build_model
        model = build_model(lane_cfg)
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            ckpt_path = f.name
        torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

        model2 = build_model(lane_cfg)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model2.load_state_dict(ckpt["model_state_dict"])
        import os; os.unlink(ckpt_path)

        x = torch.randn(1, 3, 320, 800)
        with torch.no_grad():
            o1 = model(x)
            o2 = model2(x)
        for k in o1:
            if isinstance(o1[k], torch.Tensor):
                assert (o1[k] - o2[k]).abs().max().item() < 1e-6, f"{k} mismatch"

    def test_trainer_init(self, lane_cfg, tmp_log_dir):
        from train_lane import build_model, LaneTrainer
        device = torch.device("cpu")
        model = build_model(lane_cfg)
        lane_cfg["log"]["project"] = tmp_log_dir
        lane_cfg["log"]["name"] = "test"
        trainer = LaneTrainer(model, lane_cfg, device)
        assert trainer.optimizer is not None

    def test_metric(self):
        from src.lane_detection.loss import CondLaneMetric
        metric = CondLaneMetric()
        B, H, W = 2, 40, 100
        preds = {
            "confidences": torch.sigmoid(torch.randn(B, H, W)),
            "x_positions": torch.rand(B, H, W),
        }
        targets = {
            "conf_gt": (torch.rand(B, H, W) > 0.9).float(),
            "x_gt": torch.rand(B, H, W),
        }
        m = metric(preds, targets)
        assert "f1_score" in m
        assert "accuracy" in m
