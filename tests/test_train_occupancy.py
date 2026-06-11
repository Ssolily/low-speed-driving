"""LOT 占用网格网络训练集成测试 — 对应 train_occupancy.py"""

import pytest
import torch
import tempfile


class TestOccupancyTraining:

    def test_build_model(self, occupancy_cfg):
        from train_occupancy import build_model
        model = build_model(occupancy_cfg)
        total = sum(p.numel() for p in model.parameters())
        assert total > 0

    def test_forward_no_temporal(self, occupancy_cfg):
        from train_occupancy import build_model
        model = build_model(occupancy_cfg)
        model.eval()
        x = torch.randn(1, 3, 640, 640)
        with torch.no_grad():
            head_out, aux = model.forward_no_temporal(x)
        assert "occ_2d" in head_out
        assert "drivable" in head_out
        assert "occ_3d" in head_out
        assert head_out["occ_2d"].shape == (1, 1, 100, 150)
        assert head_out["drivable"].shape == (1, 3, 100, 150)
        assert head_out["occ_3d"].shape == (1, 1, 8, 100, 150)

    def test_full_forward(self, occupancy_cfg):
        from train_occupancy import build_model
        model = build_model(occupancy_cfg)
        model.eval()
        x = torch.randn(1, 3, 640, 640)
        with torch.no_grad():
            head_out, aux = model(x)
        assert "occ_2d" in head_out
        assert head_out["occ_2d"].shape == (1, 1, 100, 150)

    def test_loss(self, occupancy_cfg):
        from train_occupancy import build_model
        from src.perception.bev.loss import OccupancyLoss
        model = build_model(occupancy_cfg)
        model.train()
        x = torch.randn(1, 3, 640, 640)
        head_out, _ = model.forward_no_temporal(x)

        loss_fn = OccupancyLoss()
        B, Z, H, W = 1, 8, 100, 150
        targets = {
            "occ_2d": (torch.rand(B, 1, H, W) > 0.7).float(),
            "occ_3d": (torch.rand(B, 1, Z, H, W) > 0.8).float(),
            "drivable": torch.nn.functional.one_hot(
                torch.randint(0, 3, (B, H, W)), 3
            ).permute(0, 3, 1, 2).float(),
        }
        ld = loss_fn(head_out, targets)
        assert ld["loss"].item() > 0
        ld["loss"].backward()
        grad_count = sum(p.grad is not None for p in model.occ_encoder.parameters())
        assert grad_count > 0

    def test_checkpoint_roundtrip(self, occupancy_cfg):
        """仅验证 backbone + encoder 可保存加载 (跳过 temporal buffer)"""
        from train_occupancy import build_model
        model = build_model(occupancy_cfg)
        model.eval()

        # 只保存非 temporal 部分
        sd = {}
        for k, v in model.state_dict().items():
            if "temporal" not in k:
                sd[k] = v.clone()

        model2 = build_model(occupancy_cfg)
        model2.eval()
        model2.load_state_dict(sd, strict=False)

        # 对比 backbone 参数
        for (n1, p1), (n2, p2) in zip(
            model.backbone.named_parameters(),
            model2.backbone.named_parameters(),
        ):
            assert (p1 - p2).abs().max().item() < 1e-6, f"backbone.{n1} mismatch"

        # 对比 occ_encoder 参数
        for (n1, p1), (n2, p2) in zip(
            model.occ_encoder.named_parameters(),
            model2.occ_encoder.named_parameters(),
        ):
            assert (p1 - p2).abs().max().item() < 1e-6, f"occ_encoder.{n1} mismatch"

    def test_backbone_frozen(self, occupancy_cfg):
        """验证 backbone 默认冻结"""
        from train_occupancy import build_model
        model = build_model(occupancy_cfg)
        for p in model.backbone.parameters():
            assert not p.requires_grad, "backbone should be frozen"

    def test_trainer_init(self, occupancy_cfg, tmp_log_dir):
        from train_occupancy import build_model, OccupancyTrainer
        device = torch.device("cpu")
        model = build_model(occupancy_cfg)
        occupancy_cfg["log"]["project"] = tmp_log_dir
        occupancy_cfg["log"]["name"] = "test"
        trainer = OccupancyTrainer(model, occupancy_cfg, device)
        assert trainer.optimizer is not None
