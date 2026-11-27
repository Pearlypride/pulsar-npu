# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""ISA encoding, post-processing model, functional machine and layer generators."""
import random

import numpy as np
import pytest

from pulsar.compiler.layers import ConvSpec, conv_program, gemm_program
from pulsar.config import PulsarConfig
from pulsar.golden.machine import Machine
from pulsar.golden.postproc import gelu_lut, quantize_multiplier, requant
from pulsar.isa.encoding import (
    Act, Buf, Conv, End, Gemm, Load, Nop, Program, Queue, Store, Sync, decode, encode,
)


# ------------------------------------------------------------------ encoding
def test_encode_decode_roundtrip():
    rng = random.Random(0)
    for _ in range(500):
        i = rng.choice([
            Load(Buf(rng.randrange(4)), rng.randrange(1 << 16), rng.randrange(1 << 32),
                 rng.randrange(1, 1 << 16), rng.randrange(1, 1 << 16), rng.randrange(1 << 32)),
            Store(rng.randrange(1 << 16), rng.randrange(1 << 32), rng.randrange(1, 9),
                  rng.randrange(1, 9), rng.randrange(1 << 32)),
            Conv(rng.randrange(1 << 16), rng.randrange(1 << 16), rng.randrange(1 << 16),
                 rng.randrange(1, 4096), rng.randrange(1, 4096), rng.randrange(1 << 16),
                 rng.randrange(1 << 16), bool(rng.randrange(2)), bool(rng.randrange(2)),
                 rng.randrange(1 << 12)),
            Gemm(1, 2, 3, rng.randrange(1, 4096), True, False, 7),
            Act(rng.randrange(1 << 16), rng.randrange(1, 4096), rng.randrange(1 << 12)),
            Sync(Queue(rng.randrange(2)), bool(rng.randrange(2)), bool(rng.randrange(2)),
                 rng.randrange(4)),
            End(), Nop()])
        w = encode(i)
        assert w < (1 << 128)
        assert decode(w) == i


def test_field_overflow_rejected():
    with pytest.raises(ValueError):
        encode(Conv(w_addr=1 << 16, a_base=0, acc_addr=0, m_x=1))
    with pytest.raises(ValueError):
        encode(Gemm(0, 0, 0, m=4096))


def test_program_bytes_roundtrip():
    p = Program([Load(Buf.A, 1, 0x1000, 2, 3, 0x40), Sync(Queue.COMPUTE, wait=True, chan=2), End()])
    assert len(p.to_bytes()) == 48
    assert Program.from_bytes(p.to_bytes()) == p


# ------------------------------------------------------------------ post-processing
def _requant_scalar(acc, bias, mult, shift, zp, func, lut):
    s = (acc + bias + (1 << 31)) % (1 << 32) - (1 << 31)
    prod = s * mult
    r = (prod + (1 << (shift - 1))) >> shift if shift else prod
    y = max(-128, min(127, r + zp))
    if func == 1:
        y = max(y, zp)
    elif func == 2:
        v = int(lut[y & 0xFF]) & 0xFF
        y = v - 256 if v >= 128 else v
    return y


def test_requant_matches_scalar_definition():
    rng = np.random.default_rng(3)
    lut = rng.integers(-128, 128, 256)
    for _ in range(3000):
        acc = int(rng.choice([rng.integers(-2**31, 2**31), rng.integers(-5000, 5000),
                              2**31 - 1, -2**31]))
        bias = int(rng.integers(-2**31, 2**31))
        mult = int(rng.integers(0, 1 << 24))
        shift = int(rng.integers(0, 64))
        zp = int(rng.integers(-128, 128))
        func = int(rng.integers(0, 3))
        got = requant(np.array([acc]), bias, mult, shift, zp, func, lut)[0]
        assert got == _requant_scalar(acc, bias, mult, shift, zp, func, lut)


@pytest.mark.parametrize("scale", [1e-5, 3.3e-4, 0.0123, 0.5, 0.999999, 1.0, 7.5])
def test_quantize_multiplier_precision(scale):
    mult, shift = quantize_multiplier(scale)
    assert (1 << 23) <= mult < (1 << 24)
    assert abs(mult / 2**shift - scale) / scale < 2**-23


def test_quantize_multiplier_tiny_scale():
    mult, shift = quantize_multiplier(3.5e-14)
    assert shift == 63 and 0 < mult < (1 << 23)
    acc = np.array([2**31 - 1, -2**31, 123456])
    assert np.all(requant(acc, 0, mult, shift, 5, 0) == 5)


def test_gelu_lut_shape():
    t = gelu_lut(0.05, 0, 0.05, 0)
    assert t.min() >= -128 and t.max() <= 127 and t[0] == 0 and t[100] == 100


# ------------------------------------------------------------------ machine + generators
CFGS = [PulsarConfig(n=4, axi_w=32, wbuf_rows=512, abuf_rows=512, acc_rows=128, pbuf_rows=48),
        PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256, pbuf_rows=48),
        PulsarConfig(n=16, axi_w=128, wbuf_rows=2048, abuf_rows=4096, acc_rows=1024)]


@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: f"N{c.n}")
@pytest.mark.parametrize("func", ["none", "relu", "lut"])
def test_gemm_program_on_machine(cfg, func):
    rng = np.random.default_rng(cfg.n)
    m, k, p = 13, 3 * cfg.n - 1, 2 * cfg.n + 1
    a = rng.integers(-128, 128, (m, k))
    w = rng.integers(-128, 128, (k, p))
    bias = rng.integers(-5000, 5000, p)
    lut = gelu_lut(0.04, 0, 0.05, -3) if func == "lut" else None
    lp = gemm_program(cfg, a, w, bias, rng.uniform(1e-4, 1e-3, p), zp_out=-3, func=func, lut=lut)
    mach = Machine(cfg, lp.dram.data).run(lp.program)
    np.testing.assert_array_equal(lp.output(mach.dram), lp.expected)
    assert np.abs(lp.meta["y"]).max() > 10  # the scale actually exercises the int8 range


@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: f"N{c.n}")
@pytest.mark.parametrize("stride,pad,kh", [(1, 1, 3), (2, 1, 3), (1, 0, 1), (2, 2, 5)])
@pytest.mark.parametrize("nbuf", [1, 2])
def test_conv_program_on_machine(cfg, stride, pad, kh, nbuf):
    rng = np.random.default_rng(stride * 10 + kh)
    spec = ConvSpec(h=11, w=9, c_in=cfg.n + 3, c_out=cfg.n + 2, kh=kh, kw=kh, stride=stride, pad=pad)
    x = rng.integers(-128, 128, (spec.h, spec.w, spec.c_in))
    wt = rng.integers(-128, 128, (kh, kh, spec.c_in, spec.c_out))
    bias = rng.integers(-20000, 20000, spec.c_out)
    lp = conv_program(cfg, x, wt, bias, rng.uniform(2e-5, 1e-4, spec.c_out), spec,
                      zp_a=-7, zp_out=5, func="relu", tile_h=3, nbuf=nbuf)
    assert lp.meta["tiles"] > 1
    mach = Machine(cfg, lp.dram.data).run(lp.program)
    np.testing.assert_array_equal(lp.output(mach.dram), lp.expected)


def test_conv_sync_tokens_balance():
    """Every WAIT in one queue has a matching SIGNAL from the other queue, per channel."""
    cfg = CFGS[0]
    rng = np.random.default_rng(0)
    spec = ConvSpec(h=8, w=8, c_in=8, c_out=12)
    lp = conv_program(cfg, rng.integers(-5, 5, (8, 8, 8)), rng.integers(-5, 5, (3, 3, 8, 12)),
                      np.zeros(12), 0.01, spec, tile_h=2, nbuf=2)
    for q in Queue:
        for ch in range(4):
            waits = sum(1 for i in lp.program if isinstance(i, Sync) and i.queue == q
                        and i.wait and i.chan == ch)
            sigs = sum(1 for i in lp.program if isinstance(i, Sync) and i.queue != q
                       and i.signal and i.chan == ch)
            assert waits <= sigs, (q, ch, waits, sigs)
