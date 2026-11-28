# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Compiler backend: whole networks on the golden machine vs the NumPy reference,
token balance, and termination/timing of the cycle model."""
import numpy as np
import pytest

from pulsar.compiler.backend import compile_network
from pulsar.compiler.reference import network_reference
from pulsar.compiler.testnets import SHAPES, random_net  # noqa: F401 (re-exported)
from pulsar.config import PulsarConfig
from pulsar.golden.machine import Machine
from pulsar.isa.encoding import Queue, Sync, encode
from pulsar.perf.axi_mem import MemTiming
from pulsar.perf.cyclesim import simulate


CFGS = {
    "N4": PulsarConfig(n=4, axi_w=32, wbuf_rows=512, abuf_rows=512, acc_rows=128, pbuf_rows=48),
    "N4-tiny": PulsarConfig(n=4, axi_w=32, wbuf_rows=64, abuf_rows=256, acc_rows=64, pbuf_rows=12),
    "N8": PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256, pbuf_rows=48),
    "N4-narrow": PulsarConfig(n=4, axi_w=32, wbuf_rows=256, abuf_rows=96, acc_rows=32, pbuf_rows=12),
}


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
