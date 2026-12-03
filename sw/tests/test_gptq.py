# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""GPTQ for the packed weight formats (ADR-0025): the codes stay inside the format, the
layer output error drops against rounding, the result is deterministic to the byte and
the compiled program has the cycle count of the rounded one."""
from __future__ import annotations

import numpy as np
import pytest

from pulsar import wfmt
from pulsar.compiler.backend import compile_network
from pulsar.compiler.reference import network_reference
from pulsar.compiler.testnets import SHAPES, random_net
from pulsar.config import PulsarConfig
from pulsar.golden.machine import Machine
from pulsar.perf.axi_mem import MemTiming
from pulsar.perf.cyclesim import simulate
from pulsar.wfmt import Fmt
from pulsar.wfmt.gptq import collect_hessians, conv_cols, layer_nmse
from pulsar.wfmt.select import (Calibration, apply_formats, choose_formats, total_weight_bytes,
                                uniform_formats)

CFG = PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256, pbuf_rows=48,
                   w_pack=True)
FORMATS = ["INT4", "INT3", "INT2", "CB4", "CB3", "CB2", "TERN"]


def _xs(seed0: int, count: int) -> list:
    """Inputs with correlated channels and positions (white noise has a diagonal Hessian,
    on which GPTQ is rounding)."""
    out = []
    for k in range(count):
        r = np.random.default_rng(seed0 + k)
        base = r.normal(0, 40, (12, 10, 1)) + r.normal(0, 25, (1, 1, 3))
        x = base + r.normal(0, 12, (12, 10, 3))
        out.append(np.clip(np.rint(x), -128, 127).astype(np.int64))
    return out


@pytest.fixture(scope="module")
def setup():
    base = random_net(np.random.default_rng(5), SHAPES)
    xs = _xs(0, 12)
    return base, xs, collect_hessians(base, xs, workers=1)


def test_hessian_is_the_second_moment(setup):
    base, xs, hs = setup
    L = base.layers[0]
    cols = np.concatenate([conv_cols(L, x) for x in xs])
    h = hs[L.name]
    assert h.count == len(cols) and np.allclose(h.xx, cols.T @ cols)
    assert np.allclose(h.matrix(False), cols.T @ cols / len(cols))
    assert np.allclose(h.matrix(True), np.cov(cols.T, bias=True))
    # the same sums with worker processes (sums of integers: exact in any order)
    h2 = collect_hessians(base, xs, workers=3)[L.name]
    assert np.array_equal(h2.xx, h.xx) and np.array_equal(h2.x, h.x)


@pytest.mark.parametrize("fmt", FORMATS)
def test_gptq_codes_and_error(setup, fmt):
    base, xs, hs = setup
    rnd = apply_formats(base, uniform_formats(base, fmt), 8)
    gq = apply_formats(base, uniform_formats(base, fmt), 8, hs, method="gptq")
    gain = []
    for L8, Lr, Lg in zip(base.layers, rnd.layers, gq.layers):
        wq = Lg.wq
        assert wq.meta["method"] == "gptq" and wq.fmt == Lr.wq.fmt
        assert np.array_equal(wq.shifts, Lr.wq.shifts)            # same scale groups
        if wfmt.is_codebook(wq.fmt):
            k = 1 << wfmt.bits_of(wq.fmt)
            assert wq.codes.min() >= 0 and wq.codes.max() < k and (wq.tables[:, 0] == 0).all()
            assert np.abs(wq.tables).max() <= 128 and (wq.tables[:, k:] == 0).all()
        else:
            lo, hi = (-1, 1) if wq.ternary else wfmt.code_range(wq.fmt)
            assert wq.codes.min() >= lo and wq.codes.max() <= hi
        assert Lg.w.min() >= -128 and Lg.w.max() <= 127
        wf = np.asarray(L8.w, np.float64) * L8.w_scale
        e_r = layer_nmse(wf, Lr.w, Lr.w_scale, hs[L8.name])
        e_g = layer_nmse(wf, Lg.w, Lg.w_scale, hs[L8.name])
        assert abs(e_g - wq.meta["layer_nmse"]) < 1e-9
        gain.append(e_g / e_r if e_r > 0 else 1.0)
    assert max(gain) <= 1.02 and min(gain) < 0.9, gain        # never worse, somewhere better
    # the golden machine runs the GPTQ program and gives the reference result
    cm = compile_network(gq, CFG, dram_size=1 << 21)
    mach = Machine(CFG, cm.image_with_input(xs[0])).run(cm.program)
    assert np.array_equal(cm.read_tensor(mach.dram), network_reference(gq, xs[0]))


def test_gptq_is_deterministic_and_keeps_the_cycles(setup):
    """Same input -> the same image byte for byte; GPTQ changes weight values only, so the
    program, its size and its cycle count are those of the rounded network."""
    base, xs, hs = setup
    fm = {L.name: f for L, f in zip(base.layers, ["INT4", "CB3", "INT2", "CB4", "INT3"])}
    a = compile_network(apply_formats(base, fm, 8, hs, method="gptq"), CFG, dram_size=1 << 21)
    hs2 = collect_hessians(base, xs, workers=2)
    b = compile_network(apply_formats(base, fm, 8, hs2, method="gptq"), CFG, dram_size=1 << 21)
    assert a.words == b.words and np.array_equal(a.dram.data, b.dram.data)
    r = compile_network(apply_formats(base, fm, 8), CFG, dram_size=1 << 21)
    assert len(a.words) == len(r.words) and not np.array_equal(a.dram.data, r.dram.data)
    assert total_weight_bytes(apply_formats(base, fm, 8, hs, method="gptq"), 8) == \
        total_weight_bytes(apply_formats(base, fm, 8), 8)
    for t in (MemTiming(),):
        assert simulate(a.words, CFG, t, a.prog_addr).cycles == \
            simulate(r.words, CFG, t, r.prog_addr).cycles


def test_gptq_lowers_the_network_error(setup):
    base, xs, hs = setup
    test = Calibration(base, _xs(100, 16))
    for fmt in ("INT3", "INT2", "CB2"):
        rnd = apply_formats(base, uniform_formats(base, fmt), 8)
        gq = apply_formats(base, uniform_formats(base, fmt), 8, hs, method="gptq")
        assert test.score(gq).nmse < test.score(rnd).nmse, fmt


def test_choose_formats_with_gptq(setup):
    base, xs, hs = setup
    b8 = total_weight_bytes(base, 8)
    sel, qn = choose_formats(base, xs, 8, max_bytes=b8 // 3, workers=1, hessians=hs,
                             method="gptq")
    sel2, qn2 = choose_formats(base, xs, 8, max_bytes=b8 // 3, workers=2, hessians=hs,
                               method="gptq")
    assert sel.meets_bytes and sel.config_json() == sel2.config_json()
    assert sel.config()["options"]["method"] == "gptq"
    assert all(np.array_equal(a.w, b.w) for a, b in zip(qn.layers, qn2.layers))
    assert any(L.wq is not None and L.wq.meta.get("method") == "gptq" for L in qn.layers)


def test_gptq_needs_a_hessian(setup):
    base, _, _ = setup
    with pytest.raises(ValueError):
        apply_formats(base, uniform_formats(base, "INT4"), 8, method="gptq")
    assert Fmt.INT4 == 1


def test_quantize_all_memo_gives_the_same_network(setup):
    """Layers quantized in parallel and reused through the memo are the layers that
    apply_formats builds itself, and the automatic choice does not change with them."""
    from pulsar.wfmt.select import quantize_all
    base, xs, hs = setup
    memo = quantize_all(base, 8, ("INT4", "CB3"), hs, workers=2, method="gptq")
    for fmt in ("INT4", "CB3"):
        a = compile_network(apply_formats(base, uniform_formats(base, fmt), 8, hs,
                                          method="gptq"), CFG, dram_size=1 << 21)
        b = compile_network(apply_formats(base, uniform_formats(base, fmt), 8, hs, memo=memo,
                                          method="gptq"), CFG, dram_size=1 << 21)
        assert a.words == b.words and np.array_equal(a.dram.data, b.dram.data)
    kw = dict(max_drop=0.5, hessians=hs, method="gptq", workers=1)
    s1, _ = choose_formats(base, xs, 8, **kw)
    s2, _ = choose_formats(base, xs, 8, memo=quantize_all(base, 8, ("INT4", "CB4", "INT3", "CB3",
                                                                    "INT2", "CB2"), hs, workers=2,
                                                          method="gptq"), **kw)
    assert s1.config_json() == s2.config_json()
