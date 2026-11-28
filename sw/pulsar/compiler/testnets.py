# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Random quantized networks for tests and the board self-test."""
from __future__ import annotations

import numpy as np

from .ir import ConvLayer, Network, TensorSpec

# (c_out, k, stride, pad, func); k=None: full-kernel conv (= fully connected)
SHAPES = [(8, 3, 1, 1, "relu"), (12, 3, 2, 1, "relu"), (6, 1, 1, 0, "none"),
          (16, 3, 2, 1, "relu"), (20, None, 1, 0, "relu"), (10, 1, 1, 0, "none")]


def random_net(rng, shapes=SHAPES, h=12, w=10, c=3, name="rand") -> Network:
    """Random weights / scales / zero points for the layer ``shapes``."""
    layers = []
    x = TensorSpec("in", h, w, c, float(rng.uniform(0.01, 0.05)), int(rng.integers(-20, 20)))
    for i, (co, k, s, p, func) in enumerate(shapes):
        kh = x.h if k is None else k
        kw = x.w if k is None else k
        oh, ow = (x.h + 2 * p - kh) // s + 1, (x.w + 2 * p - kw) // s + 1
        y = TensorSpec(f"t{i}", oh, ow, co, float(rng.uniform(0.02, 0.1)),
                       -128 if func == "relu" else int(rng.integers(-10, 10)))
        wt = rng.integers(-127, 128, (kh, kw, x.c, co))
        ws = rng.uniform(0.5, 2.0, co) / (np.sqrt(kh * kw * x.c) * 127 * 4)
        bias = rng.integers(-2000, 2000, co)
        layers.append(ConvLayer(f"L{i}", x, y, wt, ws * (y.scale / x.scale) * 4, bias, s, p, func))
        x = y
    return Network(name, layers)
