# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Compiler backend: whole networks on the golden machine vs the NumPy reference,
token balance, and termination/timing of the cycle model."""
import numpy as np
import pytest

from pulsar.compiler.backend import compile_network
from pulsar.compiler.ir import ConvLayer, Network, TensorSpec
from pulsar.compiler.reference import network_reference
from pulsar.config import PulsarConfig
from pulsar.golden.machine import Machine
from pulsar.isa.encoding import Queue, Sync, encode
from pulsar.perf.axi_mem import MemTiming
from pulsar.perf.cyclesim import simulate


def random_net(rng, shapes, h=12, w=10, c=3):
    """shapes: list of (c_out, k, stride, pad, func) ; 'fc' as k=None -> full-kernel conv."""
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
    return Network("rand", layers)


CFGS = {
    "N4": PulsarConfig(n=4, axi_w=32, wbuf_rows=512, abuf_rows=512, acc_rows=128, pbuf_rows=48),
    "N4-tiny": PulsarConfig(n=4, axi_w=32, wbuf_rows=64, abuf_rows=256, acc_rows=64, pbuf_rows=12),
    "N8": PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256, pbuf_rows=48),
    "N4-narrow": PulsarConfig(n=4, axi_w=32, wbuf_rows=256, abuf_rows=96, acc_rows=32, pbuf_rows=12),
}
SHAPES = [(8, 3, 1, 1, "relu"), (12, 3, 2, 1, "relu"), (6, 1, 1, 0, "none"),
          (16, 3, 2, 1, "relu"), (20, None, 1, 0, "relu"), (10, 1, 1, 0, "none")]


@pytest.mark.parametrize("cfg_name", list(CFGS))
def test_network_on_machine_matches_reference(cfg_name):
    cfg = CFGS[cfg_name]
    rng = np.random.default_rng(1)
    net = random_net(rng, SHAPES)
    cm = compile_network(net, cfg, dram_size=1 << 20)
    if cfg_name == "N4-narrow":
        assert any(not p.full_width for p in cm.plans), "must exercise width tiling"
    if cfg_name == "N4-tiny":
        assert any(not p.whole for p in cm.plans), "tiny config must exercise weight chunking"
        assert any(len(p.tiles) > 1 for p in cm.plans)
    for trial in range(3):
        xq = rng.integers(-128, 128, (net.input.h, net.input.w, net.input.c))
        ref = network_reference(net, xq, keep=True)
        mach = Machine(cfg, cm.image_with_input(xq)).run(cm.program)
        for i, p in enumerate(cm.plans):
            got = cm.read_tensor(mach.dram, p.yout)
            np.testing.assert_array_equal(got, ref[i], err_msg=f"layer {p.layer.name}")


@pytest.mark.parametrize("cfg_name", list(CFGS))
def test_tokens_balanced_and_timing_terminates(cfg_name):
    cfg = CFGS[cfg_name]
    net = random_net(np.random.default_rng(2), SHAPES)
    cm = compile_network(net, cfg, dram_size=1 << 20)
    for q in Queue:
        for ch in range(4):
            waits = sum(isinstance(i, Sync) and i.queue == q and i.wait and i.chan == ch
                        for i in cm.program)
            sigs = sum(isinstance(i, Sync) and i.queue != q and i.signal and i.chan == ch
                       for i in cm.program)
            assert waits == sigs, (q, ch, waits, sigs)   # exactly balanced across layers
    res = simulate([encode(i) for i in cm.program], cfg, MemTiming(), prog_addr=0)
    assert res.counters["array_rows"] == sum(
        p.layer.y.h * p.layer.y.w * p.cbo * p.cbi * p.layer.kh * p.layer.kw for p in cm.plans)
