#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Build an INT8 QDQ ResNet-18 for the stage-4 layer-by-layer tests.

ResNet-18 is defined here (torchvision has no wheel for this Python), loaded with the
ImageNet weights published by PyTorch (resnet18-f37072fd.pth), exported to ONNX and
quantized statically with ONNX Runtime (QDQ, per-channel symmetric INT8 weights).

Calibration uses 32 *synthetic* images (smoothed noise, ImageNet-normalized) because no
ImageNet data is downloaded: the quantization parameters are therefore not
representative for accuracy, and accuracy is NOT evaluated. What stage 4 measures on
this model is bit-exactness of every convolution against ONNX Runtime and the cycle
count of each layer.

Outputs (git-ignored): benchmarks/models/resnet18-f37072fd.pth, resnet18_fp32.onnx,
resnet18_int8.onnx.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "benchmarks" / "models"
URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


def build():
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(cout)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(cout)
            self.downsample = None
            if stride != 1 or cin != cout:
                self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                                nn.BatchNorm2d(cout))

        def forward(self, x):
            idt = x if self.downsample is None else self.downsample(x)
            y = self.relu(self.bn1(self.conv1(x)))
            return self.relu(self.bn2(self.conv2(y)) + idt)

    class ResNet18(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(3, 2, 1)
            chans = [(64, 64, 1), (64, 128, 2), (128, 256, 2), (256, 512, 2)]
            for i, (ci, co, s) in enumerate(chans, 1):
                setattr(self, f"layer{i}", nn.Sequential(Block(ci, co, s), Block(co, co, 1)))
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(512, 1000)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            return self.fc(self.avgpool(x).flatten(1))

    return ResNet18()


def synthetic_images(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (n, 3, 56, 56)).astype(np.float32)
    x = np.repeat(np.repeat(x, 4, axis=2), 4, axis=3)            # smooth 4x4 blocks
    return x.astype(np.float32)


def main() -> None:
    import onnx
    import torch
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    MODELS.mkdir(parents=True, exist_ok=True)
    model = build()
    sd = torch.hub.load_state_dict_from_url(URL, model_dir=str(MODELS), progress=False)
    model.load_state_dict(sd)
    model.eval()
    fp32, pre, int8 = (MODELS / f"resnet18_{s}.onnx" for s in ("fp32", "pre", "int8"))
    torch.onnx.export(model, torch.zeros(1, 3, 224, 224), fp32, input_names=["x"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    quant_pre_process(str(fp32), str(pre))
    data = synthetic_images(32)

    class Calib(CalibrationDataReader):
        def __init__(self):
            self.it = iter(data[:, None])

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"x": x}

    quantize_static(str(pre), str(int8), Calib(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8,
                    extra_options={"WeightSymmetric": True, "ActivationSymmetric": False})
    onnx.checker.check_model(onnx.load(int8))
    print(f"wrote {int8}")


if __name__ == "__main__":
    main()
