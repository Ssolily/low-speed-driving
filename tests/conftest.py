"""pytest 公共 fixtures — 用于训练脚本集成测试"""

import sys, os, tempfile
import pytest
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── 基础 fixtures ──

@pytest.fixture(scope="session")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def dummy_img():
    return torch.randn(1, 3, 640, 640)


@pytest.fixture(scope="session")
def dummy_small():
    return torch.randn(1, 3, 128, 128)


# ── 配置文件 fixtures ──

@pytest.fixture(scope="module")
def detection_cfg():
    with open("configs/detection.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["train"]["batch_size"] = 2
    cfg["train"]["epochs"] = 1
    return cfg


@pytest.fixture(scope="module")
def segmentation_cfg():
    with open("configs/segmentation.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["train"]["batch_size"] = 2
    cfg["train"]["epochs"] = 1
    return cfg


@pytest.fixture(scope="module")
def lane_cfg():
    with open("configs/lane.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["train"]["batch_size"] = 2
    cfg["train"]["epochs"] = 1
    return cfg


@pytest.fixture(scope="module")
def occupancy_cfg():
    with open("configs/occupancy.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["train"]["batch_size"] = 2
    cfg["train"]["epochs"] = 1
    return cfg


# ── 临时目录 fixtures ──

@pytest.fixture
def tmp_log_dir():
    """临时日志目录 (避免污染 runs/)"""
    d = tempfile.mkdtemp(prefix="test_train_")
    yield d
    import shutil
    shutil.rmtree(d, ignore_errors=True)
