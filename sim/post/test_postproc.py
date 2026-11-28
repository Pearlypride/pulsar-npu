# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""pulsar_postproc vs pulsar.golden.postproc.requant (bit-exact, fixed latency 6).

cocotb tests:
  random_rows      random accumulators/parameters per lane incl. INT32 extremes, all funcs
  extremes         shift 0 / 63, mult 0 / max, saturation both ways, ReLU at zp
"""
from __future__ import annotations

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

import simlib
from pulsar.golden.postproc import requant

LATENCY = 6


def pack(vals, w):
    word = 0
    for i, v in enumerate(vals):
        word |= (int(v) & ((1 << w) - 1)) << (i * w)
    return word


def unpack_s8(word, n):
    out = [(word >> (8 * i)) & 0xFF for i in range(n)]
    return np.array([v - 256 if v >= 128 else v for v in out])


class TB:
    def __init__(self, dut):
        self.dut = dut
        self.n = simlib.param("N", 16)
        self.lut_w = simlib.param("LUT_W", 128)
        self.rng = np.random.default_rng(simlib.seed_from_env())
        self.lut = np.zeros(256, np.int64)

    async def start(self):
        d = self.dut
        Clock(d.clk_i, 10, unit="ns").start(start_high=False)
        for s in ("prm_we_i", "lut_we_i", "in_valid_i", "in_grp_i"):
            getattr(d, s).value = 0
        d.rst_i.value = 1
        await FallingEdge(d.clk_i)
        await FallingEdge(d.clk_i)
        d.rst_i.value = 0

    async def set_lut(self, lut):
        d, e = self.dut, self.lut_w // 8
        self.lut = np.asarray(lut)
        for r in range(256 // e):
            d.lut_we_i.value = 1
            d.lut_row_i.value = r
            d.lut_data_i.value = pack(self.lut[r * e:(r + 1) * e], 8)
            await FallingEdge(d.clk_i)
        d.lut_we_i.value = 0

    async def set_params(self, bias, mult, shift, zp, func):
        d = self.dut
        cfg = [(int(s) & 0x3F) | ((int(z) & 0xFF) << 8) | (int(f) << 16)
               for s, z, f in zip(shift, zp, func)]
        for sel, row in enumerate((bias, mult, cfg)):
            d.prm_we_i.value = 1
            d.prm_sel_i.value = sel
            d.prm_row_i.value = pack(row, 32)
            await FallingEdge(d.clk_i)
        d.prm_we_i.value = 0
        self.params = (np.asarray(bias), np.asarray(mult), np.asarray(shift),
                       np.asarray(zp), np.asarray(func))

    async def run_rows(self, rows):
        """Stream rows back-to-back with random bubbles; check each output row."""
        d, n = self.dut, self.n
        expected = requant(np.asarray(rows), *self.params, lut=self.lut)
        sent, got = [], []
        pending = list(enumerate(rows))
        cycle = 0
        while pending or len(got) < len(rows):
            if pending and self.rng.random() < 0.8:
                k, row = pending.pop(0)
                d.in_valid_i.value = 1
                d.in_tag_i.value = k
                d.in_acc_i.value = pack(row, 32)
                sent.append(cycle)
            else:
                d.in_valid_i.value = 0
            await RisingEdge(d.clk_i)
            await FallingEdge(d.clk_i)
            cycle += 1
            if int(d.out_valid_o.value):
                k = int(d.out_tag_o.value)
                assert cycle - sent[k] == LATENCY, f"row {k} latency {cycle - sent[k]}"
                y = unpack_s8(int(d.out_row_o.value), n)
                assert np.array_equal(y, expected[k]), f"row {k}: {y} != {expected[k]}"
                got.append(k)
            assert cycle < 10 * len(rows) + 50
        d.in_valid_i.value = 0
        assert got == list(range(len(rows)))


@cocotb.test()
async def random_rows(dut):
    tb = TB(dut)
    await tb.start()
    n, rng = tb.n, tb.rng
    await tb.set_lut(rng.integers(-128, 128, 256))
    for _ in range(12):
        bias = rng.integers(-2**31, 2**31, n)
        mult = rng.integers(0, 1 << 24, n)
        shift = rng.integers(20, 50, n)
        zp = rng.integers(-128, 128, n)
        func = rng.integers(0, 3, n)
        await tb.set_params(bias, mult, shift, zp, func)
        rows = rng.integers(-2**31, 2**31, (40, n))
        rows[rng.random(rows.shape) < 0.3] = rng.integers(-3000, 3000)
        await tb.run_rows(rows)


@cocotb.test()
async def extremes(dut):
    tb = TB(dut)
    await tb.start()
    n, rng = tb.n, tb.rng
    await tb.set_lut(np.arange(256)[::-1] - 128)
    lanes = lambda *v: np.resize(np.array(v), n)  # noqa: E731
    cases = [
        (lanes(0, 2**31 - 1, -2**31, 5), lanes(1, (1 << 24) - 1, 0, 1 << 23), lanes(0, 63, 1, 62)),
        (lanes(-1, 1, 0, 0), lanes((1 << 24) - 1), lanes(0, 1, 2, 63)),
    ]
    rows = np.array([[0] * n, [2**31 - 1] * n, [-2**31] * n, [1] * n, [-1] * n,
                     rng.integers(-2**31, 2**31, n)])
    for bias, mult, shift in cases:
        for func in (0, 1, 2):
            await tb.set_params(bias, mult, shift, lanes(-128, 127, 0, -5), lanes(func))
            await tb.run_rows(rows)


@pytest.mark.parametrize("n,lut_w", [(4, 32), (16, 128)])
def test_postproc(n, lut_w):
    simlib.run("pulsar_postproc", "test_postproc", {"N": n, "LUT_W": lut_w}, block="post")
