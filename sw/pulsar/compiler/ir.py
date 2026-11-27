# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""PULSAR compiler IR (ADR-0010).

A network is a sequence of quantized layers over activation tensors. Every layer
that the hardware runs today is a :class:`ConvLayer` (a fully-connected layer is a
convolution whose kernel covers the whole input). Tensor formats are explicit so
that later backends can add INT4 weights with group scales, GEMV dataflow for
batch-1 transformer layers and DDR-resident state (KV cache) without changing the
frontend (see docs/compiler.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class DType(Enum):
    INT8 = "int8"
    INT32 = "int32"
    INT4 = "int4"   # reserved for PULSAR v2 (weights with group-wise scales)


@dataclass
class TensorSpec:
    """Activation tensor in HWC order, per-tensor affine quantization."""
    name: str
    h: int
    w: int
    c: int
    scale: float
    zero_point: int
    dtype: DType = DType.INT8

    def quantize(self, x: np.ndarray) -> np.ndarray:
        """float -> int8 exactly like ONNX QuantizeLinear (round half to even)."""
        q = np.rint(np.asarray(x, np.float32) / np.float32(self.scale)).astype(np.int64) \
            + self.zero_point
        return np.clip(q, -128, 127).astype(np.int64)

    def dequantize(self, q: np.ndarray) -> np.ndarray:
        return (np.asarray(q, np.float64) - self.zero_point) * self.scale


@dataclass
class ConvLayer:
    """y = act(requant(conv(x - zp_x, w) + bias)) with per-output-channel scales.

    w: [kh, kw, c_in, c_out] int8 (symmetric); bias: int32 in the accumulator domain
    (scale = x.scale * w_scale[c]); the requantization scale per channel is
    x.scale * w_scale[c] / y.scale.
    """
    name: str
    x: TensorSpec
    y: TensorSpec
    w: np.ndarray
    w_scale: np.ndarray
    bias: np.ndarray
    stride: int = 1
    pad: int = 0
    func: str = "none"          # "none" | "relu"
    weight_dtype: DType = DType.INT8
    meta: dict = field(default_factory=dict)

    @property
    def kh(self) -> int:
        return self.w.shape[0]

    @property
    def kw(self) -> int:
        return self.w.shape[1]

    @property
    def requant_scale(self) -> np.ndarray:
        return (np.float64(self.x.scale) * np.asarray(self.w_scale, np.float64)
                / np.float64(self.y.scale))

    def check(self) -> None:
        kh, kw, ci, co = self.w.shape
        assert ci == self.x.c and co == self.y.c, f"{self.name}: channel mismatch"
        oh = (self.x.h + 2 * self.pad - kh) // self.stride + 1
        ow = (self.x.w + 2 * self.pad - kw) // self.stride + 1
        assert (oh, ow) == (self.y.h, self.y.w), f"{self.name}: output shape mismatch"
        assert np.abs(self.w).max() <= 127 and len(self.bias) == co


@dataclass
class Network:
    name: str
    layers: list[ConvLayer]

    @property
    def input(self) -> TensorSpec:
        return self.layers[0].x

    @property
    def output(self) -> TensorSpec:
        return self.layers[-1].y

    def check(self) -> None:
        for a, b in zip(self.layers, self.layers[1:]):
            assert a.y is b.x or a.y.name == b.x.name, f"{a.name} -> {b.name} not chained"
        for layer in self.layers:
            layer.check()
