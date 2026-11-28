# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Independent NumPy reference of a Network: explicit im2col per layer + the
post-processing contract. Shares nothing with the backend except the IR and
``quantize_multiplier``; used to check compiled programs."""
from __future__ import annotations

import numpy as np

from ..golden.postproc import FUNC_NONE, FUNC_RELU, quantize_multiplier, requant
from .ir import AddLayer, ConvLayer, Network, PoolLayer
from .layers import ConvSpec, add_multipliers, conv_reference


def pool_reference(layer: PoolLayer, xq: np.ndarray) -> np.ndarray:
    k, s, p = layer.k, layer.stride, layer.pad
    xp = np.pad(np.asarray(xq, np.int64), ((p, p), (p, p), (0, 0)), constant_values=-128)
    oh, ow = layer.y.h, layer.y.w
    win = np.stack([xp[ky:ky + s * oh:s, kx:kx + s * ow:s, :]
                    for ky in range(k) for kx in range(k)])
    if layer.kind == "max":
        red, bias, scale = win.max(axis=0), -layer.x.zero_point, layer.x.scale / layer.y.scale
    else:
        red, bias = win.sum(axis=0), -k * k * layer.x.zero_point
        scale = layer.x.scale / (k * k * layer.y.scale)
    m, sh = quantize_multiplier(float(scale))
    return requant(red, bias, m, sh, layer.y.zero_point, FUNC_NONE)


def add_reference(layer: AddLayer, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ma, mb, scale = add_multipliers(layer.x.scale, layer.x2.scale, layer.y.scale)
    acc = ma * (np.asarray(a, np.int64) - layer.x.zero_point) \
        + mb * (np.asarray(b, np.int64) - layer.x2.zero_point)
    m, sh = quantize_multiplier(scale)
    func = {"none": FUNC_NONE, "relu": FUNC_RELU}[layer.func]
    return requant(acc, 0, m, sh, layer.y.zero_point, func)


def layer_reference(layer, *xs: np.ndarray) -> np.ndarray:
    if isinstance(layer, PoolLayer):
        return pool_reference(layer, xs[0])
    if isinstance(layer, AddLayer):
        return add_reference(layer, xs[0], xs[1])
    xq = xs[0]
    spec = ConvSpec(layer.x.h, layer.x.w, layer.x.c, layer.y.c, layer.kh, layer.kw,
                    layer.stride, layer.pad)
    acc = conv_reference(xq, layer.w, layer.bias, layer.x.zero_point, spec)
    qm = [quantize_multiplier(float(s)) for s in layer.requant_scale]
    func = {"none": FUNC_NONE, "relu": FUNC_RELU}[layer.func]
    return requant(acc, 0, [m for m, _ in qm], [s for _, s in qm], layer.y.zero_point, func)


def network_reference(net: Network, xq: np.ndarray, keep: bool = False):
    vals = {net.input.name: np.asarray(xq, np.int64)}
    outs = []
    for layer in net.layers:
        y = layer_reference(layer, *(vals[t.name] for t in layer.inputs))
        vals[layer.y.name] = y
        outs.append(y)
    return outs if keep else outs[-1]
