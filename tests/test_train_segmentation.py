"""SegFormer-B2 可行驶区域分割训练集成测试 — 对应 train_segmentation.py"""

import pytest
import torch
import tempfile


class TestSegmentationTraining:

    def test_build_model(self, segmentation_cfg):
        from train_segmentation import build_model
        model = build_model(segmentation_cfg)
        total = sum(p.numel() for p in model.parameters())
        assert total > 0

    def test_forward(self, segmentation_cfg):
        from train_segmentation import build_model
        model = build_model(segmentation_cfg)
        model.eval()
        x = torch.randn(1, 3, 64, 128)
        with torch.no_grad():
            logits, probs = model(x)
        assert logits.shape == (1, 3, 64, 128)
        assert probs.shape == (1, 3, 64, 128)
        assert (probs.sum(dim=1) - 1).abs().max().item() < 1e-5

    def test_loss(self, segmentation_cfg):
        from train_segmentation import build_model, SegmentationTrainer
        device = torch.device("cpu")
        model = build_model(segmentation_cfg).to(device)
        model.train()
        x = torch.randn(2, 3, 64, 128)
        gt = torch.randint(0, 3, (2, 64, 128))
        logits, probs = model(x)
        criterion = torch.nn.CrossEntropyLoss(ignore_index=255)
        loss = criterion(logits, gt)
        assert loss.item() > 0
        loss.backward()
        grad_count = sum(p.grad is not None for p in model.parameters() if p.requires_grad)
        assert grad_count > 0

    def test_checkpoint_roundtrip(self, segmentation_cfg):
        from train_segmentation import build_model
        model = build_model(segmentation_cfg)
        model.eval()
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            ckpt_path = f.name
        torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

        model2 = build_model(segmentation_cfg)
        model2.eval()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model2.load_state_dict(ckpt["model_state_dict"])
        import os; os.unlink(ckpt_path)

        x = torch.randn(1, 3, 64, 128)
        with torch.no_grad():
            o1 = model(x)
            o2 = model2(x)
        for a, b in zip(o1, o2):
            assert (a - b).abs().max().item() < 1e-6

    def test_trainer_init(self, segmentation_cfg, tmp_log_dir):
        from train_segmentation import build_model, SegmentationTrainer
        device = torch.device("cpu")
        model = build_model(segmentation_cfg)
        segmentation_cfg["log"]["project"] = tmp_log_dir
        segmentation_cfg["log"]["name"] = "test"
        trainer = SegmentationTrainer(model, segmentation_cfg, device)
        assert trainer.optimizer is not None

    def test_dataset(self):
        from train_segmentation import CityscapesSegDataset
        import os
        test_dir = "./data/cityscapes/leftImg8bit/train"
        if not os.path.exists(test_dir):
            pytest.skip(f"Cityscapes data not found: {test_dir}")
        ds = CityscapesSegDataset(
            img_dir=test_dir,
            mask_dir=test_dir.replace("leftImg8bit", "gtFine"),
            input_size=(64, 128), crop_size=(64, 128), is_train=True,
        )
        assert len(ds) > 0
