# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Stage 7 (ADR-0017): POOL instruction, residual Add on the array, DAG networks.

Golden machine vs the independent NumPy reference for ResNet-shaped random networks
(max-pool padding with the zero point and with -128, width tiling, weight chunking,
shared requantization lanes), POOL encoding, Add multipliers, and the ONNX frontend on
the real ResNet-18 (if built locally)."""
from pathlib import Path

import numpy as np
import pytest

from pulsar.compiler.backend import compile_network
from pulsar.compiler.ir import AddLayer, ConvLayer, Network, PoolLayer, TensorSpec
from pulsar.compiler.layers import add_multipliers
from pulsar.compiler.reference import network_reference
from pulsar.compiler.testnets import random_resnet
from pulsar.config import PulsarConfig
from pulsar.golden.machine import Machine
from pulsar.isa.encoding import Op, Pool, decode, encode
from pulsar.perf.axi_mem import MemTiming
from pulsar.perf.cyclesim import simulate

ROOT = Path(__file__).resolve().parents[2]
CFGS = {
    "N4": PulsarConfig(n=4, axi_w=32, wbuf_rows=512, abuf_rows=512, acc_rows=128, pbuf_rows=48),
    "N4-tiny": PulsarConfig(n=4, axi_w=32, wbuf_rows=64, abuf_rows=128, acc_rows=32,
                            pbuf_rows=48),
    "N8": PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256, pbuf_rows=48),
    "N8-rq1": PulsarConfig(n=8, axi_w=64, wbuf_rows=512, abuf_rows=2048, acc_rows=256,
                           pbuf_rows=48, rq_lanes=1),
    "N16": PulsarConfig(),
}


def _check(net, cfg, rng, trials=2):
    cm = compile_network(net, cfg, dram_size=1 << 21)
    for _ in range(trials):
        xq = rng.integers(-128, 128, (net.input.h, net.input.w, net.input.c))
        dram = Machine(cfg, cm.image_with_input(xq)).run(cm.program).dram
        for p, ref in zip(cm.plans, network_reference(net, xq, keep=True)):
            assert np.array_equal(cm.read_tensor(dram, p.yout), ref), p.layer.name
    return cm


@pytest.mark.parametrize("cfg_name", list(CFGS))
@pytest.mark.parametrize("stem_relu", [True, False])
def test_random_resnet_on_machine(cfg_name, stem_relu):
    cfg = CFGS[cfg_name]
    net = random_resnet(np.random.default_rng(4), stem_relu=stem_relu)
    cm = _check(net, cfg, np.random.default_rng(1))
    assert cm.tensor("stem").border == (-128 if not stem_relu else net.layers[0].y.zero_point)
    if cfg_name == "N4-tiny":
        assert any(not p.whole for p in cm.plans) and len(cm.plans[1].tiles) > 1
    # The cycle model terminates and every queue drains (no token imbalance).
    sim = simulate(cm.words, cfg, MemTiming(), cm.prog_addr)
    assert sim.counters["insns"] == len(cm.program) - 1


def test_width_tiled_add_with_pad_offset():
    """Add whose sources have different pads (one read with an offset), width tiled."""
    rng = np.random.default_rng(2)
    x = TensorSpec("in", 5, 40, 6, 0.05, 3)
    y = TensorSpec("c", 5, 40, 6, 0.04, -5)
    z = TensorSpec("s", 5, 40, 6, 0.07, -128)
    p = TensorSpec("p", 3, 20, 6, 0.07, -128)
    net = Network("addw", [
        ConvLayer("conv", x, y, rng.integers(-127, 128, (3, 3, 6, 6)), rng.uniform(1e-3, 3e-3, 6),
                  rng.integers(-500, 500, 6), 1, 1, "none"),
        AddLayer("add", y, x, z, "relu"), PoolLayer("mp", z, p, "max", 3, 2, 1)])
    for ab, acc in ((64, 16), (48, 8), (256, 64)):
        cfg = PulsarConfig(n=4, axi_w=32, wbuf_rows=128, abuf_rows=ab, acc_rows=acc, pbuf_rows=48)
        cm = _check(net, cfg, rng, trials=1)
        assert not cm.plans[1].full_width and cm.plans[1].offset(1) == 1


def test_pool_encoding_roundtrip():
    i = Pool(a_base=123, acc_addr=45, m_x=17, m_y=9, a_stride_x=2, a_stride_y=230, k_x=3,
             k_y=7, tap_dy=115, sum=True, act=False, p_addr=33)
    w = encode(i)
    assert w & 0xF == Op.POOL and decode(w) == i
    with pytest.raises(ValueError):
        encode(Pool(a_base=0, acc_addr=0, m_x=1, k_x=9))


def test_add_multipliers():
    for sa, sb in ((0.052, 0.0285), (0.0121, 0.0102), (0.07, 0.0127), (1.0, 1.0)):
        ma, mb, scale = add_multipliers(sa, sb, 0.03)
        assert 1 <= ma <= 127 and 1 <= mb <= 127
        assert abs(ma / mb / (sa / sb) - 1) < 2e-3
        assert abs(scale * ma * 0.03 / sa - 1) < 2e-3
    with pytest.raises(NotImplementedError):
        add_multipliers(1.0, 1000.0, 1.0)


def test_maxpool_padding_conflict_is_rejected():
    """A tensor that a conv pads with its zero point and a max pool pads too, when its
    values may lie below the zero point: no single border value is correct."""
    rng = np.random.default_rng(0)
    x = TensorSpec("in", 6, 6, 4, 0.05, 3)
    y = TensorSpec("p", 3, 3, 4, 0.05, 3)
    z = TensorSpec("c", 6, 6, 4, 0.05, 0)
    net = Network("conflict", [
        PoolLayer("mp", x, y, "max", 3, 2, 1),
        ConvLayer("conv", x, z, rng.integers(-127, 128, (3, 3, 4, 4)), np.full(4, 1e-3),
                  np.zeros(4, np.int64), 1, 1, "none")])
    with pytest.raises(NotImplementedError, match="max-pool padding"):
        compile_network(net, CFGS["N4"])


@pytest.mark.skipif(not (ROOT / "benchmarks/models/resnet18_int8.onnx").exists(),
                    reason="ResNet-18 not built (benchmarks/models/resnet18.py)")
def test_resnet18_frontend_whole_network():
    from pulsar.compiler.onnx_frontend import load_qdq
    net = load_qdq(str(ROOT / "benchmarks/models/resnet18_int8.onnx"), "resnet18")
    kinds = [type(L).__name__ for L in net.layers]
    assert len(net.layers) == 31 and kinds.count("AddLayer") == 8
    assert kinds.count("PoolLayer") == 2 and kinds.count("ConvLayer") == 21
    cm = compile_network(net, PulsarConfig(), dram_size=1 << 26)
    assert cm.stats["macs"] == 1_814_073_344
