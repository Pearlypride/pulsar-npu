#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Build the stage-4 MNIST model: download MNIST, train a small PULSAR-friendly CNN,
export ONNX (fp32) and quantize it statically with ONNX Runtime (QDQ, INT8, per-channel
symmetric weights, asymmetric activations).

PULSAR has no pooling hardware yet, so the model downsamples with stride-2 convolutions:
  conv3x3(1->16, s1)+ReLU -> conv3x3(16->32, s2)+ReLU -> conv3x3(32->32, s2)+ReLU
  -> flatten -> FC(1568->64)+ReLU -> FC(64->10)

Outputs (git-ignored): benchmarks/data/mnist/*.gz, benchmarks/models/mnist_cnn_fp32.onnx,
benchmarks/models/mnist_cnn_int8.onnx, benchmarks/models/mnist_cnn.json (float accuracy).
Requires: torch (CPU), onnx, onnxruntime.   Usage: python benchmarks/models/mnist_cnn.py
"""
from __future__ import annotations

import gzip
import json
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "benchmarks" / "data" / "mnist"
MODELS = ROOT / "benchmarks" / "models"
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {"train_x": "train-images-idx3-ubyte.gz", "train_y": "train-labels-idx1-ubyte.gz",
         "test_x": "t10k-images-idx3-ubyte.gz", "test_y": "t10k-labels-idx1-ubyte.gz"}


def load_mnist() -> dict[str, np.ndarray]:
    DATA.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, name in FILES.items():
        path = DATA / name
        if not path.exists():
            urllib.request.urlretrieve(MIRROR + name, path)
        raw = gzip.open(path).read()
        if key.endswith("_x"):
            out[key] = np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 1, 28, 28)
        else:
            out[key] = np.frombuffer(raw, np.uint8, offset=8).astype(np.int64)
    return out


def build_model():
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, 1, 1), nn.ReLU(),
        nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 10))


def main() -> None:
    import onnx
    import torch
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    torch.manual_seed(0)
    d = load_mnist()
    xtr = torch.tensor(d["train_x"], dtype=torch.float32) / 255.0
    ytr = torch.tensor(d["train_y"])
    xte = torch.tensor(d["test_x"], dtype=torch.float32) / 255.0
    yte = torch.tensor(d["test_y"])

    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for epoch in range(3):
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 128):
            idx = perm[i:i + 128]
            loss = torch.nn.functional.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        acc = (model(xte).argmax(1) == yte).float().mean().item()
    print(f"fp32 test accuracy: {acc:.4f}")

    MODELS.mkdir(parents=True, exist_ok=True)
    fp32 = MODELS / "mnist_cnn_fp32.onnx"
    pre = MODELS / "mnist_cnn_pre.onnx"
    int8 = MODELS / "mnist_cnn_int8.onnx"
    torch.onnx.export(model, xte[:1], fp32, input_names=["x"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    quant_pre_process(str(fp32), str(pre))

    class Calib(CalibrationDataReader):
        def __init__(self):
            self.it = iter(xtr[:1024].numpy()[:, None])  # [1, 1, 28, 28] each

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"x": x}

    quantize_static(str(pre), str(int8), Calib(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8,
                    extra_options={"WeightSymmetric": True, "ActivationSymmetric": False})
    onnx.checker.check_model(onnx.load(int8))
    (MODELS / "mnist_cnn.json").write_text(json.dumps({"fp32_test_accuracy": acc}, indent=2))
    print(f"wrote {int8}")


if __name__ == "__main__":
    main()
