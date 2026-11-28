# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Random quantized networks for tests and the board self-test."""
from __future__ import annotations

import numpy as np

from .ir import AddLayer, ConvLayer, Network, PoolLayer, TensorSpec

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


def random_resnet(rng, h=12, w=12, c=3, width=(8, 12), classes=10, name="resnet",
                  stem_relu: bool = True) -> Network:
    """ResNet-shaped random DAG: stem conv + max pool 3x3 s2 p1, an identity residual
    block, a strided block with a 1x1 projection, global average pooling, FC.
    stem_relu=False: the pooled tensor can hold values below its zero point, so the
    max-pool padding must be -128 (border fill path of the backend)."""
    def spec(nm, hh, ww, cc, relu):
        return TensorSpec(nm, hh, ww, cc, float(rng.uniform(0.02, 0.1)),
                          -128 if relu else int(rng.integers(-20, 20)))

    def conv(nm, x, co, k, s, p, relu):
        oh, ow = (x.h + 2 * p - k) // s + 1, (x.w + 2 * p - k) // s + 1
        y = spec(nm, oh, ow, co, relu)
        wt = rng.integers(-127, 128, (k, k, x.c, co))
        ws = rng.uniform(0.5, 2.0, co) / (np.sqrt(k * k * x.c) * 127 * 4)
        layers.append(ConvLayer(nm, x, y, wt, ws * (y.scale / x.scale) * 4,
                                rng.integers(-2000, 2000, co), s, p, "relu" if relu else "none"))
        return y

    def add(nm, a, b):
        y = spec(nm, a.h, a.w, a.c, True)
        layers.append(AddLayer(nm, a, b, y))
        return y

    layers: list = []
    x0 = spec("in", h, w, c, False)
    t = conv("stem", x0, width[0], 3, 1, 1, stem_relu)
    oh = (t.h + 2 - 3) // 2 + 1
    p = TensorSpec("pool", oh, (t.w + 2 - 3) // 2 + 1, t.c, t.scale, t.zero_point)
    layers.append(PoolLayer("maxpool", t, p, "max", 3, 2, 1))
    u = conv("b1.c1", p, width[0], 3, 1, 1, True)
    u = conv("b1.c2", u, width[0], 3, 1, 1, False)
    b1 = add("b1.add", u, p)
    v = conv("b2.c1", b1, width[1], 3, 2, 1, True)
    v = conv("b2.c2", v, width[1], 3, 1, 1, False)
    d = conv("b2.down", b1, width[1], 1, 2, 0, False)
    b2 = add("b2.add", v, d)
    g = spec("gap", 1, 1, b2.c, False)
    layers.append(PoolLayer("gap", b2, g, "avg", b2.h))
    conv("fc", g, classes, 1, 1, 0, False)
    return Network(name, layers)
