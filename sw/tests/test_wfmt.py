# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Packed weight formats (ADR-0024): packing, the decoder model, quantizers, the golden
machine on packed programs, the compiler backend and the per-layer format selection."""
from __future__ import annotations

import numpy as np
import pytest

from pulsar import wfmt
from pulsar.compiler.backend import compile_network
from pulsar.compiler.layers import ConvSpec, conv_program, gemm_program
from pulsar.compiler.reference import network_reference
from pulsar.compiler.testnets import SHAPES, random_net, random_resnet
from pulsar.config import PulsarConfig
from pulsar.golden.machine import Machine, MachineError
from pulsar.isa.encoding import Conv, Gemm, decode, encode
from pulsar.perf.axi_mem import KV260_DDR, MemTiming
from pulsar.perf.cyclesim import simulate
from pulsar.wfmt import Fmt
from pulsar.wfmt.quant import (quantize_affine, quantize_codebook, quantize_int, quantize_layer,
                               quantize_ternary, weight_bytes)
from pulsar.wfmt.select import (Calibration, apply_formats, bias_correct, choose_formats,
                                move_sequence, total_weight_bytes, uniform_formats)

CFG = PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256, pbuf_rows=48,
                   w_pack=True, w_aff=True, w_zp=True)
CFG_V1 = PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256, pbuf_rows=48,
                      w_pack=True)                       # decoder v1: no affine formats
CFG_RAW = PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256, pbuf_rows=48)


def _codes(r, fmt, shape):
    lo, hi = wfmt.code_range(fmt)
    c = r.integers(lo, hi + 1, shape)
    return np.where(r.random(shape) < 0.3, r.choice([lo, hi, 0], shape), c)


def _sides(r, blocks, n, groups):
    """Random side bytes m << 4 | z, extremes present (m = 0 and 15, z = 0 and 15)."""
    sd = r.integers(0, 256, (blocks * n, groups))
    sd.reshape(-1)[:4] = [0x00, 0xFF, 0xF0, 0x0F]
    return sd


def _tables(r, blocks):
    t = r.integers(-128, 128, (blocks, wfmt.CB_ENTRIES))
    t[:, 0], t[:, 1], t[:, 2] = 0, -128, 127
    return t


@pytest.mark.parametrize("n", [4, 8, 16, 32])
@pytest.mark.parametrize("fmt", list(Fmt))
def test_pack_unpack(n, fmt):
    r = np.random.default_rng(n * 10 + fmt)
    lo, hi = wfmt.code_range(fmt)
    for codes in (r.integers(lo, hi + 1, (n, n)), np.full((n, n), lo), np.full((n, n), hi)):
        rows = wfmt.pack_tile(codes, fmt)
        assert rows.shape == (wfmt.tile_rows(n, fmt), n)
        b = wfmt.bits_of(fmt)
        assert np.array_equal(wfmt.unpack_tile(rows, n, fmt), codes & ((1 << b) - 1))
        if wfmt.is_codebook(fmt):
            t = r.integers(-128, 128, wfmt.CB_ENTRIES)
            assert np.array_equal(wfmt.decode_tile(rows, n, fmt, 0, t), t[codes])
            assert np.array_equal(wfmt.table_from_row(wfmt.table_row(t, n)), t)
        elif wfmt.is_affine(fmt):        # (code - z) * m modulo 2**8, per lane (stage 12)
            side = r.integers(0, 256, n)
            m, z = side >> 4, side & 15
            ref = (((codes - z[None, :]) * m[None, :] + 128) % 256) - 128
            assert np.array_equal(wfmt.decode_tile(rows, n, fmt, side=side), ref)
            zs = 1 << (b - 1)                                    # a build without W_ZP
            ref = (((codes - zs) * m[None, :] + 128) % 256) - 128
            assert np.array_equal(wfmt.decode_tile(rows, n, fmt, side=side, zp=False), ref)
            g = r.integers(0, 256, (3, n))
            row = wfmt.side_row(g, n)
            assert all(np.array_equal(wfmt.side_from_row(row, k), g[k]) for k in range(3))
            assert wfmt.from_isa(*wfmt.isa_fields(fmt, 0, 2)) == (fmt, 0, 2)
        else:
            for sh in range(wfmt.max_shift(fmt) + 1):
                assert np.array_equal(wfmt.decode_tile(rows, n, fmt, sh), codes << sh)


def test_int8_layout_is_unchanged():
    """Format 0 is the plain INT8 row layout: old programs and images stay valid."""
    r = np.random.default_rng(0)
    w = r.integers(-128, 128, (16, 16))
    assert np.array_equal(wfmt.pack_tile(w, Fmt.INT8), w.astype(np.int8).view(np.uint8))
    assert wfmt.tile_rows(16, Fmt.INT8) == 16 and wfmt.tile_rows(16, Fmt.INT3) == 6
    assert wfmt.tile_rows(4, Fmt.INT3) == 2 and wfmt.tile_rows(32, Fmt.INT2) == 8


def test_isa_fields_roundtrip():
    c = Conv(w_addr=5, a_base=7, acc_addr=3, m_x=4, m_y=2, w_fmt=6, w_shift=5, p_addr=9)
    assert decode(encode(c)) == c
    g = Gemm(w_addr=5, a_base=7, acc_addr=3, m=4, w_fmt=2, w_shift=3)
    assert decode(encode(g)) == g
    assert encode(Conv(w_addr=5, a_base=7, acc_addr=3, m_x=4)) >> 122 == 0


@pytest.mark.parametrize("fmt", list(Fmt))
def test_machine_matches_reference(fmt):
    """Packed GEMM and convolution: golden machine == NumPy reference on the effective
    weights; the cycle model runs the program on both memory models."""
    r = np.random.default_rng(100 + fmt)
    n = CFG.n
    cb = wfmt.is_codebook(fmt)
    af = wfmt.is_affine(fmt)
    ms = wfmt.max_shift(fmt)
    m, k, p = 2 * n + 3, 3 * n - 1, 2 * n - 3
    lp = gemm_program(CFG, r.integers(-128, 128, (m, k)), _codes(r, fmt, (k, p)),
                      r.integers(-9000, 9000, p), r.uniform(1e-4, 8e-4, p), zp_out=2, func="relu",
                      w_fmt=fmt, w_shift=None if cb or af else r.integers(0, ms + 1, (2, 3)),
                      w_table=_tables(r, 2) if cb else None,
                      w_side=_sides(r, 2, n, 3) if af else None, w_group=1)
    mach = Machine(CFG, lp.dram.data).run(lp.program)
    assert np.array_equal(lp.output(mach.dram), lp.expected)
    spec = ConvSpec(7, 6, n + 2, n + 1, 3, 3, 1, 1)
    lp = conv_program(CFG, r.integers(-128, 128, (spec.h, spec.w, spec.c_in)),
                      _codes(r, fmt, (3, 3, spec.c_in, spec.c_out)),
                      r.integers(-30000, 30000, spec.c_out), r.uniform(1e-5, 6e-5, spec.c_out),
                      spec, zp_a=-3, zp_out=4, tile_h=2, w_fmt=fmt,
                      w_shift=None if cb or af else r.integers(0, ms + 1, (2, 3, 3, 2)),
                      w_table=_tables(r, 2) if cb else None,
                      w_side=_sides(r, 2, n, 9) if af else None, w_group=2)    # 18 tiles, 9 groups
    mach = Machine(CFG, lp.dram.data).run(lp.program)
    assert np.array_equal(lp.output(mach.dram), lp.expected)
    words = [encode(i) for i in lp.program]
    img = lp.dram
    addr = img.alloc(16 * (len(words) + 8))
    assert simulate(words, CFG, MemTiming(), addr).cycles > 0


def test_affine_needs_w_aff():
    """Decoder v1 builds reject the affine formats (compiler and golden machine)."""
    r = np.random.default_rng(3)
    with pytest.raises(AssertionError):
        gemm_program(CFG_V1, r.integers(-8, 8, (4, 8)), r.integers(0, 15, (8, 8)),
                     np.zeros(8), np.full(8, 1e-3), w_fmt=Fmt.AF4, w_side=np.zeros((8, 1), int))
    lp = gemm_program(CFG, r.integers(-8, 8, (4, 8)), r.integers(0, 15, (8, 8)),
                      np.zeros(8), np.full(8, 1e-3), w_fmt=Fmt.AF4, w_side=np.full((8, 1), 0x18))
    with pytest.raises(Exception, match="weight format"):
        Machine(CFG_V1, lp.dram.data).run(lp.program)


def test_affine_without_zero_point():
    """A W_AFF build without W_ZP ignores z: the same program decodes with z = 2**(b-1)."""
    r = np.random.default_rng(4)
    cfg = PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256,
                       pbuf_rows=48, w_pack=True, w_aff=True)
    for fmt in (Fmt.AF4, Fmt.AF3):
        lp = gemm_program(cfg, r.integers(-128, 128, (9, 20)), _codes(r, fmt, (20, 11)),
                          r.integers(-900, 900, 11), r.uniform(1e-4, 8e-4, 11), w_fmt=fmt,
                          w_side=_sides(r, 2, 8, 3), w_group=1)
        mach = Machine(cfg, lp.dram.data).run(lp.program)
        assert np.array_equal(lp.output(mach.dram), lp.expected)


def test_packed_needs_w_pack():
    r = np.random.default_rng(1)
    with pytest.raises(AssertionError):
        gemm_program(CFG_RAW, r.integers(-8, 8, (4, 8)), r.integers(-8, 8, (8, 8)),
                     np.zeros(8), np.full(8, 1e-3), w_fmt=Fmt.INT4)
    lp = gemm_program(CFG, r.integers(-8, 8, (4, 8)), r.integers(-8, 8, (8, 8)),
                      np.zeros(8), np.full(8, 1e-3), w_fmt=Fmt.INT4)
    with pytest.raises(MachineError):
        Machine(CFG_RAW, lp.dram.data).run(lp.program)
    net = apply_formats(random_net(np.random.default_rng(5)), {"L0": "INT4"}, 8)
    with pytest.raises(NotImplementedError):
        compile_network(net, CFG_RAW, dram_size=1 << 21)


def _wf(r, shape=(3, 3, 11, 19)):
    return r.normal(0, 0.05, shape) * r.uniform(0.2, 3.0, shape[3])


@pytest.mark.parametrize("fmt", [Fmt.INT4, Fmt.INT3, Fmt.INT2])
@pytest.mark.parametrize("group", ["tile", "block", "layer"])
def test_quantize_int(fmt, group):
    r = np.random.default_rng(3)
    wf = _wf(r)
    wq, w8, s = quantize_int(wf, fmt, 8, group)
    lo, hi = wfmt.code_range(fmt)
    assert wq.codes.min() >= lo and wq.codes.max() <= hi
    assert wq.shifts.min() >= 0 and wq.shifts.max() <= wfmt.max_shift(fmt)
    assert w8.min() >= -128 and w8.max() <= 127 and (s > 0).all()
    assert not wq.codes[:, :, 11:, :].any() and not wq.codes[:, :, :, 19:].any()   # padding = 0
    if group == "layer":
        assert len(np.unique(wq.shifts)) == 1
    err = ((w8 * s - wf) ** 2).sum() / (wf ** 2).sum()
    assert err < {4: 0.03, 3: 0.12, 2: 0.45}[wfmt.bits_of(fmt)]


def test_shift_groups_help():
    """A layer whose input-channel blocks differ in magnitude: a shift per tile is at
    least as good as one per layer."""
    r = np.random.default_rng(4)
    wf = r.normal(0, 0.05, (1, 1, 32, 8))
    wf[:, :, :8] *= 0.05
    e = {}
    for g in ("tile", "layer"):
        _, w8, s = quantize_int(wf, Fmt.INT4, 8, g)
        e[g] = ((w8 * s - wf) ** 2).sum()
    assert e["tile"] < 0.9 * e["layer"]


@pytest.mark.parametrize("fmt", [Fmt.CB4, Fmt.CB3, Fmt.CB2])
def test_quantize_codebook(fmt):
    r = np.random.default_rng(5)
    wf = _wf(r)
    wq, w8, s = quantize_codebook(wf, fmt, 8, seed=0)
    k = 1 << wfmt.bits_of(fmt)
    assert wq.codes.min() >= 0 and wq.codes.max() < k
    assert (wq.tables[:, 0] == 0).all() and not wq.tables[:, k:].any()
    assert np.abs(wq.tables).max() <= 128 and (s > 0).all()
    assert not wq.codes[:, :, 11:, :].any() and not wq.codes[:, :, :, 19:].any()
    wq2, w82, s2 = quantize_codebook(wf, fmt, 8, seed=0)          # deterministic
    assert np.array_equal(wq.codes, wq2.codes) and np.array_equal(wq.tables, wq2.tables)
    assert np.array_equal(w8, w82) and np.array_equal(s, s2)
    err = ((w8 * s - wf) ** 2).sum() / (wf ** 2).sum()
    assert err < {4: 0.03, 3: 0.08, 2: 0.3}[wfmt.bits_of(fmt)]
    _, w8i, si = quantize_int(wf, Fmt(fmt - 3), 8)                 # same bits, uniform grid
    assert err < 1.5 * ((w8i * si - wf) ** 2).sum() / (wf ** 2).sum()


def test_quantize_ternary_and_zero_layer():
    r = np.random.default_rng(6)
    wf = _wf(r)
    wq, w8, s = quantize_ternary(wf, 8)
    assert wq.ternary and wq.fmt == Fmt.INT2 and set(np.unique(wq.codes)) <= {-1, 0, 1}
    assert set(np.unique(w8)) <= {-64, 0, 64}
    zero = np.zeros((1, 1, 8, 8))
    for q in (lambda: quantize_int(zero, Fmt.INT4, 8, fallback_scale=np.full(8, 0.01)),
              lambda: quantize_codebook(zero, Fmt.CB4, 8, fallback_scale=np.full(8, 0.01)),
              lambda: quantize_ternary(zero, 8, np.full(8, 0.01))):
        _, w8, s = q()
        assert not w8.any() and np.allclose(s, 0.01)


MIXED = ["INT4", "CB4", "INT8", "INT3", "CB2", "TERN"]


@pytest.mark.parametrize("cfg", [CFG, PulsarConfig(n=4, axi_w=32, wbuf_rows=512, abuf_rows=512,
                                                   acc_rows=128, pbuf_rows=48, w_pack=True)],
                         ids=["N8", "N4"])
def test_compiled_mixed_network(cfg):
    """A different format in every layer: golden machine == network reference on every
    layer; fewer weight bytes and no more cycles than INT8 on the same hardware."""
    base = random_net(np.random.default_rng(5), SHAPES)
    fm = {L.name: f for L, f in zip(base.layers, MIXED) if f != "INT8"}
    net = apply_formats(base, fm, cfg.n)
    cm = compile_network(net, cfg, dram_size=1 << 21)
    cm8 = compile_network(base, cfg, dram_size=1 << 21)
    xq = np.random.default_rng(1).integers(-128, 128, (net.input.h, net.input.w, net.input.c))
    mach = Machine(cfg, cm.image_with_input(xq)).run(cm.program)
    ref = network_reference(net, xq, keep=True)
    for p, y in zip(cm.plans, ref):
        assert np.array_equal(cm.read_tensor(mach.dram, p.yout), y), p.layer.name
    assert cm.stats["weight_bytes"] == total_weight_bytes(net, cfg.n)
    assert cm.stats["weight_bytes"] < 0.6 * cm8.stats["weight_bytes"]
    fmts = {int(i.w_fmt) for i in cm.program if isinstance(i, Conv)}
    assert fmts == {Fmt.INT8, Fmt.INT4, Fmt.INT3, Fmt.INT2, Fmt.CB4, Fmt.CB2}
    for timing in (MemTiming(), KV260_DDR.ideal(), KV260_DDR.wcet()):
        assert simulate(cm.words, cfg, timing, cm.prog_addr).cycles > 0
    ideal = simulate(cm.words, cfg, KV260_DDR.ideal(), cm.prog_addr).cycles
    bound = simulate(cm.words, cfg, KV260_DDR.wcet(), cm.prog_addr).cycles
    for ph in (0, 7, 500, 1949):
        from dataclasses import replace
        c = simulate(cm.words, cfg, replace(KV260_DDR, refresh_phase=ph), cm.prog_addr).cycles
        assert ideal <= c <= bound


def test_decoder_latency_in_the_model():
    """The same INT8 program on hardware with and without the decoder: the decoder only
    adds its fixed latency where a burst limits the tile period."""
    base = random_net(np.random.default_rng(5), SHAPES)
    raw = PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256, pbuf_rows=48)
    cm = compile_network(base, raw, dram_size=1 << 21)
    c0 = simulate(cm.words, raw, MemTiming(), cm.prog_addr).cycles
    c1 = simulate(cm.words, CFG, MemTiming(), cm.prog_addr).cycles
    tiles = sum(isinstance(i, Conv) for i in cm.program)
    assert c0 <= c1 <= c0 + wfmt.WDEC_LATENCY * tiles
    assert CFG.wdec_latency == wfmt.WDEC_LATENCY and raw.wdec_latency == 0


def test_residual_network_packed():
    base = random_resnet(np.random.default_rng(4))
    net = apply_formats(base, uniform_formats(base, "CB3"), 8, cb_group=2)
    cm = compile_network(net, CFG, dram_size=1 << 21)
    xq = np.random.default_rng(2).integers(-128, 128, (net.input.h, net.input.w, net.input.c))
    mach = Machine(CFG, cm.image_with_input(xq)).run(cm.program)
    assert np.array_equal(cm.read_tensor(mach.dram), network_reference(net, xq))


def test_quantize_layer_keeps_the_function():
    """INT4 weights: the network output stays close to the INT8 network's."""
    base = random_net(np.random.default_rng(5), SHAPES)
    net = apply_formats(base, uniform_formats(base, "INT4"), 8)
    assert quantize_layer(net.layers[0], "INT8", 8) is net.layers[0]
    again = apply_formats(net, uniform_formats(base, "INT4"), 8)     # from the INT8 layer again
    assert all(np.array_equal(a.w, b.w) for a, b in zip(net.layers, again.layers))
    xs = [np.random.default_rng(k).integers(-128, 128, (12, 10, 3)) for k in range(8)]
    cal = Calibration(base, xs)
    sc = cal.score(net)
    assert sc.nmse < 0.2 and cal.score(base).nmse == 0.0
    assert weight_bytes(net.layers[0], 8) * 2 == weight_bytes(base.layers[0], 8)


def test_choose_formats_budget_and_determinism():
    base = random_net(np.random.default_rng(5), SHAPES)
    xs = [np.random.default_rng(k).integers(-128, 128, (12, 10, 3)) for k in range(6)]
    b8 = total_weight_bytes(base, 8)
    sel, qn = choose_formats(base, xs, 8, max_bytes=b8 // 3, workers=1)
    assert sel.meets_bytes and sel.bytes <= b8 // 3 and sel.bytes == total_weight_bytes(qn, 8)
    assert sel.bytes_int8 == b8 and set(sel.formats) == {L.name for L in base.layers}
    sel2, qn2 = choose_formats(base, xs, 8, max_bytes=b8 // 3, workers=2)   # same result
    assert sel.config_json() == sel2.config_json() and sel.table == sel2.table
    assert all(np.array_equal(a.w, b.w) for a, b in zip(qn.layers, qn2.layers))
    # a larger budget never needs more moves; the move costs are sorted
    sel3, _ = choose_formats(base, xs, 8, max_bytes=b8 // 2, table=sel.table)
    assert sel3.moves_applied <= sel.moves_applied and sel3.bytes <= b8 // 2
    mv = move_sequence(sel.table)
    cost = [m[3] / m[2] for m in mv]
    assert cost == sorted(cost)
    # allowed loss: the result is measured to be inside it
    sel4, _ = choose_formats(base, xs, 8, max_drop=0.0, table=sel.table)
    assert sel4.meets_drop and sel4.loss <= 0.0
    assert "| layer | format |" in sel.report() and '"layers"' in sel.config_json()
    cm = compile_network(qn, CFG, dram_size=1 << 21)
    mach = Machine(CFG, cm.image_with_input(xs[0])).run(cm.program)
    assert np.array_equal(cm.read_tensor(mach.dram), network_reference(qn, xs[0]))


def test_compiled_image_is_deterministic():
    """Same network, same formats -> the same program and the same DRAM image, byte for byte."""
    base = random_net(np.random.default_rng(5), SHAPES)
    fm = {L.name: f for L, f in zip(base.layers, MIXED) if f != "INT8"}
    a = compile_network(apply_formats(base, fm, 8), CFG, dram_size=1 << 21)
    b = compile_network(apply_formats(base, fm, 8), CFG, dram_size=1 << 21)
    assert a.words == b.words and np.array_equal(a.dram.data, b.dram.data)


def test_bias_correction():
    """Bias correction on a calibration set lowers the output distortion on other inputs,
    changes only biases, is deterministic, and the result still compiles and runs."""
    base = random_net(np.random.default_rng(5), SHAPES)
    xs = [np.random.default_rng(k).integers(-128, 128, (12, 10, 3)) for k in range(8)]
    test = Calibration(base, [np.random.default_rng(100 + k).integers(-128, 128, (12, 10, 3))
                              for k in range(16)])
    for fmt, gain in (("INT3", 0.9), ("INT2", 0.9)):
        qn = apply_formats(base, uniform_formats(base, fmt), 8)
        qb = bias_correct(qn, xs)
        assert test.score(qb).nmse < gain * test.score(qn).nmse
        assert all(np.array_equal(a.w, b.w) and a.wq is b.wq for a, b in zip(qn.layers, qb.layers))
        qb2 = bias_correct(qn, xs, Calibration(base, xs).base)
        assert all(np.array_equal(a.bias, b.bias) for a, b in zip(qb.layers, qb2.layers))
    cm = compile_network(qb, CFG, dram_size=1 << 21)
    mach = Machine(CFG, cm.image_with_input(xs[0])).run(cm.program)
    assert np.array_equal(cm.read_tensor(mach.dram), network_reference(qb, xs[0]))


@pytest.mark.parametrize("zp", [True, False], ids=["zp", "nozp"])
@pytest.mark.parametrize("group", [1, 3])
def test_compiled_affine_network(zp, group):
    """Affine formats (stage 12, ADR-0027) through the compiler: golden machine == network
    reference on every layer, bytes == the accounting, every tile decodes inside INT8."""
    cfg = PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256,
                       pbuf_rows=48, w_pack=True, w_aff=True, w_zp=zp)
    base = random_net(np.random.default_rng(5), SHAPES)
    fm = {L.name: f for L, f in zip(base.layers, ["AF4", "AF3", "INT8", "AF4", "INT4", "AF3"])
          if f != "INT8"}
    net = apply_formats(base, fm, cfg.n, aff_group=group, zp=zp)
    cm = compile_network(net, cfg, dram_size=1 << 21)
    xq = np.random.default_rng(2).integers(-128, 128, (net.input.h, net.input.w, net.input.c))
    mach = Machine(cfg, cm.image_with_input(xq)).run(cm.program)
    ref = network_reference(net, xq, keep=True)
    for p, y in zip(cm.plans, ref):
        assert np.array_equal(cm.read_tensor(mach.dram, p.yout), y), p.layer.name
    assert cm.stats["weight_bytes"] == total_weight_bytes(net, cfg.n)
    assert {int(i.w_fmt) for i in cm.program if isinstance(i, Conv)} >= {wfmt.ISA_AFFINE, 1}
    for timing in (MemTiming(), KV260_DDR.wcet()):
        assert simulate(cm.words, cfg, timing, cm.prog_addr).cycles > 0
    # a build without W_ZP refuses zero points
    if zp:
        no = PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256,
                          pbuf_rows=48, w_pack=True, w_aff=True)
        with pytest.raises(NotImplementedError):
            compile_network(net, no, dram_size=1 << 21)


def test_affine_quantizer():
    """AF4 / AF3: (m, z) in range, w8 = (code - z) * m inside INT8, rounding and GPTQ
    deterministic; GPTQ beats rounding on the layer output; finer groups fit better."""
    from pulsar.wfmt import affine as A
    from pulsar.wfmt.gptq import Hessian
    r = np.random.default_rng(9)
    wf = r.standard_t(3, (3, 3, 20, 12)) * 0.05
    d = 3 * 3 * 20
    x = r.standard_normal((400, d)) @ (np.eye(d) + 0.3 * r.standard_normal((d, d)) / np.sqrt(d))
    h = Hessian(x.T @ x, x.sum(axis=0), len(x))
    errs = {}
    for fmt in (Fmt.AF4, Fmt.AF3):
        for group in (1, 9):
            wq, w8, s = quantize_affine(wf, fmt, 8, group)
            sd = wq.side
            m, z = sd >> 4, sd & 15
            assert m.min() >= 1 and m.max() <= 15 and z.max() < (1 << wfmt.bits_of(fmt))
            assert w8.min() >= -128 and w8.max() <= 127
            errs[(fmt, group)] = float((((w8 * s - wf) ** 2).sum()))
            wq2, w8g, sg = quantize_affine(
                wf, fmt, 8, group, hess=h)
            _, w8h, _ = quantize_affine(
                wf, fmt, 8, group, hess=h)
            assert np.array_equal(w8g, w8h)
            hm = h.matrix(True)
            oerr = lambda w: float(np.einsum("ij,jk,ik->", (w - wf).reshape(-1, 12).T, hm,  # noqa: E731
                                             (w - wf).reshape(-1, 12).T))
            assert oerr(w8g * sg) < oerr(w8 * s)
    assert errs[(Fmt.AF4, 1)] < errs[(Fmt.AF4, 9)] and errs[(Fmt.AF4, 1)] < errs[(Fmt.AF3, 1)]
    # layout: the last tile reads the requantization rows, every tile its side row
    rows, tiles, off = A.layout(11, 2)
    assert rows == 2 and off == [4, 3] and tiles[-1] == (0, 1) and tiles[0] == (1, 0)
    assert all(t[0] + 3 == off[(k // 2) // 4] for k, t in enumerate(tiles))


def test_affine_conv_short_rows():
    """The RTL-test shapes (sim/top wfmt_layers): one-row output tiles, groups of 2 tiles,
    side bytes given per tile (the builder keeps one column per group)."""
    from pulsar.compiler.layers import ConvSpec
    for cfg in (CFG, PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256,
                                  pbuf_rows=48, w_pack=True, w_aff=True)):
        n = cfg.n
        for seed in range(3):
            r = np.random.default_rng(seed)
            spec = ConvSpec(5, 4, n + 2, n + 1, 3, 3, 1, 1)
            lp = conv_program(cfg, r.integers(-128, 128, (5, 4, n + 2)),
                              _codes(r, Fmt.AF4, (3, 3, n + 2, n + 1)), r.integers(-30000, 30000, n + 1),
                              r.uniform(1e-5, 6e-5, n + 1), spec, zp_a=-3, zp_out=4, func="relu",
                              tile_h=1, w_fmt=Fmt.AF4, w_side=_sides(r, 2, n, 18), w_group=2)
            mach = Machine(cfg, lp.dram.data).run(lp.program)
            assert np.array_equal(lp.output(mach.dram), lp.expected)
