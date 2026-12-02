# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""PULSAR compiler IR (ADR-0010).

A network is a list of quantized layers in topological order over named activation
tensors (a DAG: a tensor may feed several layers, e.g. residual connections). Layers:
:class:`ConvLayer` (a fully-connected layer is a convolution whose kernel covers the
whole input), :class:`PoolLayer` (max / average pooling) and :class:`AddLayer`
(element-wise sum of two tensors, ADR-0017). Tensor formats are explicit so
that later backends can add GEMV dataflow for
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
    INT4 = "int4"   # historical marker; packed weight formats are ConvLayer.wq (ADR-0024)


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
    wq: object = None           # pulsar.wfmt.quant.WeightQuant: packed weights (ADR-0024);
                                # w then holds the effective INT8 weights the decoder produces

    @property
    def kh(self) -> int:
        return self.w.shape[0]

    @property
    def kw(self) -> int:
        return self.w.shape[1]

    @property
    def inputs(self) -> list[TensorSpec]:
        return [self.x]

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
        # INT8 weights are symmetric (ONNX); decoded packed weights may also be -128.
        w = np.asarray(self.w)
        assert w.max() <= 127 and w.min() >= (-128 if self.wq is not None else -127)
        assert len(self.bias) == co


@dataclass
class PoolLayer:
    """y = requant(pool(x)) over k x k windows (same channels).

    kind "max": max of the window (padding never wins: it holds the minimum INT8 or a
    value <= every real input, see the backend); kind "avg": mean of the k*k window
    (no padding; global average pooling is k = H = W).
    """
    name: str
    x: TensorSpec
    y: TensorSpec
    kind: str                   # "max" | "avg"
    k: int
    stride: int = 1
    pad: int = 0
    meta: dict = field(default_factory=dict)

    func = "none"

    @property
    def kh(self) -> int:
        return self.k

    @property
    def kw(self) -> int:
        return self.k

    @property
    def inputs(self) -> list[TensorSpec]:
        return [self.x]

    def check(self) -> None:
        assert self.kind in ("max", "avg"), self.kind
        assert self.x.c == self.y.c, f"{self.name}: channel mismatch"
        assert self.kind == "max" or self.pad == 0, f"{self.name}: padded average pooling"
        oh = (self.x.h + 2 * self.pad - self.k) // self.stride + 1
        ow = (self.x.w + 2 * self.pad - self.k) // self.stride + 1
        assert (oh, ow) == (self.y.h, self.y.w), f"{self.name}: output shape mismatch"


@dataclass
class AddLayer:
    """y = act(quantize(dequantize(x) + dequantize(x2))): residual connection."""
    name: str
    x: TensorSpec
    x2: TensorSpec
    y: TensorSpec
    func: str = "none"          # "none" | "relu"
    meta: dict = field(default_factory=dict)

    @property
    def inputs(self) -> list[TensorSpec]:
        return [self.x, self.x2]

    def check(self) -> None:
        for t in self.inputs:
            assert (t.h, t.w, t.c) == (self.y.h, self.y.w, self.y.c), f"{self.name}: shape"


Layer = ConvLayer | PoolLayer | AddLayer


@dataclass
class Network:
    name: str
    layers: list[Layer]

    @property
    def input(self) -> TensorSpec:
        return self.layers[0].x

    @property
    def output(self) -> TensorSpec:
        return self.layers[-1].y

    def producers(self) -> dict[str, int]:
        """Tensor name -> index of the layer producing it."""
        return {L.y.name: i for i, L in enumerate(self.layers)}

    def check(self) -> None:
        known = {self.input.name}
        for layer in self.layers:
            for t in layer.inputs:
                assert t.name in known, f"{layer.name}: input {t.name} not produced earlier"
            assert layer.y.name not in known, f"{layer.y.name} produced twice"
            known.add(layer.y.name)
            layer.check()
