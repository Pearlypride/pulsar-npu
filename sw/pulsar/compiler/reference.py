# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Independent NumPy reference of a Network: explicit im2col per layer + the
post-processing contract. Shares nothing with the backend except the IR and
``quantize_multiplier``; used to check compiled programs."""
from __future__ import annotations

import numpy as np

from ..golden.postproc import FUNC_NONE, FUNC_RELU, quantize_multiplier, requant
from .ir import ConvLayer, Network
from .layers import ConvSpec, conv_reference


def layer_reference(layer: ConvLayer, xq: np.ndarray) -> np.ndarray:
    spec = ConvSpec(layer.x.h, layer.x.w, layer.x.c, layer.y.c, layer.kh, layer.kw,
                    layer.stride, layer.pad)
    acc = conv_reference(xq, layer.w, layer.bias, layer.x.zero_point, spec)
    qm = [quantize_multiplier(float(s)) for s in layer.requant_scale]
    func = {"none": FUNC_NONE, "relu": FUNC_RELU}[layer.func]
    return requant(acc, 0, [m for m, _ in qm], [s for _, s in qm], layer.y.zero_point, func)


def network_reference(net: Network, xq: np.ndarray, keep: bool = False):
    outs = []
    for layer in net.layers:
        xq = layer_reference(layer, xq)
        outs.append(xq)
    return outs if keep else xq
