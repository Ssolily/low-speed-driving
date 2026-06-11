"""YOLOv12-ESR+ 检测训练集成测试 — 对应 train.py"""

import pytest
import torch
import tempfile


class TestDetectionTraining:

    def test_build_model(self, detection_cfg):
        """验证模型构建"""
        from train import build_model
        model = build_model(detection_cfg)
        total = sum(p.numel() for p in model.parameters())
        assert total > 0

    def test_backbone_forward(self):
        """验证 backbone 子模块前向"""
        from src.perception.backbone import YOLOv12Backbone
        model = YOLOv12Backbone(config_name="n").eval()
        x = torch.randn(1, 3, 640, 640)
        with torch.no_grad():
            out = model(x)
        assert set(out.keys()) == {"P3", "P4", "P5"}

    def test_neck_forward(self):
        """验证 neck 子模块前向"""
        from src.perception.neck import RepBiFPAN
        neck = RepBiFPAN(p3_channels=128, p4_channels=128, p5_channels=256).eval()
        feats = {
            "P3": torch.randn(1, 128, 40, 60),
            "P4": torch.randn(1, 128, 20, 30),
            "P5": torch.randn(1, 256, 10, 15),
        }
        with torch.no_grad():
            out = neck(feats)
        for k in feats:
            assert out[k].shape == feats[k].shape

    def test_head_forward(self):
        """验证 head 子模块前向"""
        from src.perception.head import DecoupledHead
        head = DecoupledHead(nc=10, reg_max=16).eval()
        head.stride.data = torch.tensor([8.0, 16.0, 32.0])
        head._stride_set = True
        feats = [
            torch.randn(1, 128, 40, 60),
            torch.randn(1, 128, 20, 30),
            torch.randn(1, 256, 10, 15),
        ]
        with torch.no_grad():
            boxes, scores = head(feats)
        assert boxes.shape == (1, 4, 3150)
        assert scores.shape == (1, 10, 3150)

    def test_model_params(self):
        """验证各子模块参数量"""
        from src.perception.backbone import YOLOv12Backbone
        from src.perception.neck import RepBiFPAN
        from src.perception.head import DecoupledHead
        bb = YOLOv12Backbone(config_name="n")
        nk = RepBiFPAN(p3_channels=128, p4_channels=128, p5_channels=256)
        hd = DecoupledHead(nc=10)
        assert sum(p.numel() for p in bb.parameters()) > 0
        assert sum(p.numel() for p in nk.parameters()) > 0
        assert sum(p.numel() for p in hd.parameters()) > 0

    def test_deploy_backbone(self):
        """验证 backbone deploy 模式"""
        from src.perception.backbone import YOLOv12Backbone
        model = YOLOv12Backbone(config_name="n", use_dbb=True).eval()
        model.switch_to_deploy()
        assert model.deploy
        x = torch.randn(1, 3, 128, 128)
        with torch.no_grad():
            out = model(x)
        assert set(out.keys()) == {"P3", "P4", "P5"}

    def test_deploy_neck(self):
        """验证 neck deploy 模式"""
        from src.perception.neck import RepBiFPAN
        neck = RepBiFPAN(p3_channels=128, p4_channels=128, p5_channels=256).eval()
        neck.switch_to_deploy()
        assert neck.deploy
        feats = {
            "P3": torch.randn(1, 128, 40, 60),
            "P4": torch.randn(1, 128, 20, 30),
            "P5": torch.randn(1, 256, 10, 15),
        }
        with torch.no_grad():
            out = neck(feats)
        for k in feats:
            assert out[k].shape == feats[k].shape

    def test_trainer_init(self, detection_cfg, tmp_log_dir):
        """验证 Trainer 初始化"""
        from train import build_model
        from src.trainer import Trainer
        model = build_model(detection_cfg)
        detection_cfg["log"]["project"] = tmp_log_dir
        detection_cfg["log"]["name"] = "test"
        trainer = Trainer(model, detection_cfg, torch.device("cpu"))
        assert trainer.optimizer is not None
