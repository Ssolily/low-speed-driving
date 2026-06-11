"""ONNX / TensorRT 导出工具

功能:
  1. 将 CondLaneNet 模型导出为 ONNX 格式
  2. 提供 TensorRT 推理配置参考
  3. 验证 ONNX 导出的正确性

目标: 推理 < 5ms @ Jetson Orin (FP16)
"""

import torch
import numpy as np
import os


def export_condlanenet_onnx(model, output_path, input_size=(1, 3, 480, 640)):
    """将 CondLaneNet 导出为 ONNX

    Args:
        model: CondLaneNet 模型 (eval 模式)
        output_path: 输出 .onnx 文件路径
        input_size: 输入张量形状
    Returns:
        output_path: 导出路径
    """
    model.eval()
    device = next(model.parameters()).device
    dummy = torch.randn(input_size, device=device)

    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["input"],
        output_names=["row_indices", "confidences", "x_positions", "features"],
        dynamic_axes={
            "input": {0: "batch_size", 2: "height", 3: "width"},
            "confidences": {0: "batch_size"},
            "x_positions": {0: "batch_size"},
        },
        opset_version=17,
    )
    print(f"[ONNX] 已导出: {output_path}")
    return output_path


def verify_onnx(onnx_path):
    """验证 ONNX 模型 (检查模型结构)"""
    try:
        import onnx
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
        print(f"[ONNX] 模型验证通过: {onnx_path}")
        print(f"      输入: {[i.name for i in model.graph.input]}")
        return True
    except ImportError:
        print("[ONNX] 请安装 onnx 包: pip install onnx")
        return False
    except Exception as e:
        print(f"[ONNX] 验证失败: {e}")
        return False
