# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""pulsar_systolic_array: RTL vs golden models.

Every cycle all outputs are compared with the cycle-accurate ArrayModel; every
valid output row is additionally compared with NumPy (tile_matmul / full GEMM).

cocotb tests:
  gemm_tiled            A[MxK] @ W[KxP] with K, P not multiples of N, tiled and
                        accumulated in INT32 by the testbench, vs NumPy
  int8_extremes         all -128 / +127 / mixed-sign corner tiles
  back_to_back_util     M in {1, 4, 16, 64} at the minimum legal tile period;
                        measures utilization, writes utilization.json
  random_gaps           random bubbles in bursts, activation streams and between tiles
  reset_mid_stream      reset during traffic, then a clean GEMM
"""
from __future__ import annotations

import json
import random

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

import simlib
from pulsar.golden.array import (
    ArrayInputs, ArrayModel, Tile, build_schedule, latency, steady_state_utilization,
    tile_matmul, wrap_array,
)

CORNERS8 = np.array([-128, -127, -1, 0, 1, 126, 127])


def pack(values, width: int) -> int:
    word = 0
    for i, v in enumerate(values):
        word |= (int(v) & ((1 << width) - 1)) << (i * width)
    return word


def unpack(word: int, n: int, width: int) -> np.ndarray:
    mask, half = (1 << width) - 1, 1 << (width - 1)
    out = [(word >> (i * width)) & mask for i in range(n)]
    return np.array([v - (1 << width) if v >= half else v for v in out], dtype=np.int64)


class ArrayTestbench:
    def __init__(self, dut):
        self.dut = dut
        self.n = simlib.param("N", 16)
        self.in_w = simlib.param("IN_W", 8)
        self.acc_w = simlib.param("ACC_W", 32)
        self.model = ArrayModel(self.n, self.in_w, self.acc_w)
        self.rng = simlib.int_rng()
        self.np_rng = np.random.default_rng(simlib.seed_from_env())
        self.cycles = 0
        self.rows_checked = 0
        assert len(dut.a_row_i) == self.n * self.in_w
        assert len(dut.out_row_o) == self.n * self.acc_w

    async def start(self):
        self.dut._log.info("N=%d IN_W=%d ACC_W=%d PULSAR_SEED=%s", self.n, self.in_w,
                           self.acc_w, simlib.seed_from_env())
        Clock(self.dut.clk_i, 10, unit="ns").start(start_high=False)
        await FallingEdge(self.dut.clk_i)
        for _ in range(2):
            await self.cycle(ArrayInputs(), rst=True)

    def _drive(self, i: ArrayInputs, rst: bool) -> None:
        d, n = self.dut, self.n
        d.rst_i.value = int(rst)
        d.w_valid_i.value = int(i.w_valid)
        d.w_last_i.value = int(i.w_last)
        d.w_row_i.value = pack(i.w_row if i.w_row is not None else [0] * n, self.in_w)
        d.a_valid_i.value = int(i.a_valid)
        d.a_flip_i.value = int(i.a_flip)
        d.a_row_i.value = pack(i.a_row if i.a_row is not None else [0] * n, self.in_w)

    async def cycle(self, i: ArrayInputs, rst: bool = False):
        """One clock; returns the output row if out_valid_o, else None."""
        self._drive(i, rst)
        await RisingEdge(self.dut.clk_i)
        self.model.step(i, rst=rst)
        await FallingEdge(self.dut.clk_i)
        self.cycles += 1
        exp, d = self.model.outputs(), self.dut
        where = f"cycle {self.cycles}"
        assert int(d.out_valid_o.value) == exp.valid, f"out_valid_o @ {where}"
        assert int(d.out_flip_o.value) == exp.flip, f"out_flip_o @ {where}"
        if not exp.valid:
            return None
        got = unpack(int(d.out_row_o.value), self.n, self.acc_w)
        assert np.array_equal(got, exp.row), f"out_row_o @ {where}: {got} != {exp.row}"
        return got

    async def run(self, sch):
        """Drive a schedule; check rows vs NumPy expectation and the fixed latency."""
        rows, out_cycles = [], []
        start = self.cycles
        for inp in sch.inputs:
            row = await self.cycle(inp)
            if row is not None:
                rows.append(row)
                out_cycles.append(self.cycles - 1 - start)
        assert len(rows) == len(sch.expected), f"{len(rows)} rows, expected {len(sch.expected)}"
        for k, (got, exp) in enumerate(zip(rows, sch.expected)):
            assert np.array_equal(got, exp), f"row {k}: {got} != {exp}"
        lat = [o - a for o, a in zip(out_cycles, sch.a_cycles)]
        assert set(lat) == {latency(self.n) - 1}, f"latency {set(lat)}"
        assert self.model.hazards == [], self.model.hazards[:5]
        self.rows_checked += len(rows)
        return rows, out_cycles

    def rand_mat(self, shape, corner_prob=0.25):
        lo, hi = -(1 << (self.in_w - 1)), 1 << (self.in_w - 1)
        x = self.np_rng.integers(lo, hi, size=shape)
        corners = np.clip(CORNERS8, lo, hi - 1)
        mask = self.np_rng.random(shape) < corner_prob
        return np.where(mask, self.np_rng.choice(corners, size=shape), x)


@cocotb.test()
async def gemm_tiled(dut):
    tb = ArrayTestbench(dut)
    await tb.start()
    n = tb.n
    for m, k, p in ((7, 3 * n + 1, 2 * n - 1), (2 * n + 3, n, n), (1, 2 * n, 3)):
        a, w = tb.rand_mat((m, k)), tb.rand_mat((k, p))
        kt, pt = -(-k // n), -(-p // n)
        a_pad = np.zeros((m, kt * n), np.int64)
        a_pad[:, :k] = a
        w_pad = np.zeros((kt * n, pt * n), np.int64)
        w_pad[:k, :p] = w
        tiles = [Tile(w=w_pad[i * n:(i + 1) * n, j * n:(j + 1) * n], a=a_pad[:, i * n:(i + 1) * n])
                 for j in range(pt) for i in range(kt)]
        rows, _ = await tb.run(build_schedule(tiles, n, tb.acc_w))
        # Testbench-side accumulation over K tiles (what the accumulator buffer will do).
        c = np.zeros((m, pt * n), np.int64)
        for t, (j, i) in enumerate((j, i) for j in range(pt) for i in range(kt)):
            part = np.stack(rows[t * m:(t + 1) * m])
            c[:, j * n:(j + 1) * n] = wrap_array(c[:, j * n:(j + 1) * n] + part, tb.acc_w)
        assert np.array_equal(c[:, :p], tile_matmul(a, w, tb.acc_w)), f"GEMM {m}x{k}x{p}"
        dut._log.info("gemm %dx%dx%d: %d tiles OK", m, k, p, len(tiles))


@cocotb.test()
async def int8_extremes(dut):
    tb = ArrayTestbench(dut)
    await tb.start()
    n = tb.n
    lo, hi = -(1 << (tb.in_w - 1)), (1 << (tb.in_w - 1)) - 1
    full = lambda v, shape: np.full(shape, v, np.int64)  # noqa: E731
    checker = np.indices((n, n)).sum(axis=0) % 2
    tiles = [
        Tile(w=full(lo, (n, n)), a=full(lo, (n, n))),                 # max positive sum
        Tile(w=full(hi, (n, n)), a=full(lo, (n, n))),                 # max negative sum
        Tile(w=np.where(checker, lo, hi), a=np.where(checker.T, hi, lo)),
        Tile(w=full(0, (n, n)), a=full(lo, (n, n))),
        Tile(w=np.eye(n, dtype=np.int64) * lo, a=tb.rand_mat((n, n))),  # -128 * identity
    ]
    await tb.run(build_schedule(tiles, n, tb.acc_w))
    if tb.acc_w == 32:
        assert tb.model.outputs() is not None
        assert tile_matmul(full(lo, (1, n)), full(lo, (n, n)))[0, 0] == n * 16384


@cocotb.test()
async def back_to_back_util(dut):
    tb = ArrayTestbench(dut)
    await tb.start()
    n, results = tb.n, []
    for m in (1, 4, 16, 64):
        tiles = [Tile(w=tb.rand_mat((n, n)), a=tb.rand_mat((m, n))) for _ in range(16)]
        sch = build_schedule(tiles, n, tb.acc_w)
        _, out_cycles = await tb.run(sch)
        span = out_cycles[-1] + 1  # schedule starts at cycle 0 with the first burst
        rows = len(sch.expected)
        util = rows / span
        steady = steady_state_utilization(m, n, "dropoff")
        periods = sorted(set(np.diff(sch.tile_starts).tolist()))
        assert periods == [max(m, n)], periods
        results.append({"N": n, "M": m, "tiles": len(tiles), "rows": rows, "cycles": span,
                        "utilization": util, "steady_state": steady,
                        "steady_broadcast": steady_state_utilization(m, n, "broadcast"),
                        "steady_colskew": steady_state_utilization(m, n, "colskew"),
                        "tile_period": max(m, n)})
        dut._log.info("UTIL N=%d M=%d: %d rows in %d cycles -> %.1f%% (steady-state %.1f%%)",
                      n, m, rows, span, 100 * util, 100 * steady)
    with open("utilization.json", "w") as f:
        json.dump(results, f, indent=2)


@cocotb.test()
async def random_gaps(dut):
    tb = ArrayTestbench(dut)
    await tb.start()
    n = tb.n
    tiles = [Tile(w=tb.rand_mat((n, n)), a=tb.rand_mat((tb.rng.randint(1, 2 * n), n)))
             for _ in range(12)]
    sch = build_schedule(tiles, n, tb.acc_w, rng=random.Random(tb.rng.random()), gap_prob=0.3)
    await tb.run(sch)
    dut._log.info("random_gaps: %d rows in %d cycles", len(sch.expected), len(sch.inputs))


@cocotb.test()
async def reset_mid_stream(dut):
    tb = ArrayTestbench(dut)
    await tb.start()
    n = tb.n
    tiles = [Tile(w=tb.rand_mat((n, n)), a=tb.rand_mat((n, n))) for _ in range(3)]
    sch = build_schedule(tiles, n, tb.acc_w)
    cut = len(sch.inputs) // 2
    for inp in sch.inputs[:cut]:
        await tb.cycle(inp)
    for _ in range(3):
        await tb.cycle(sch.inputs[cut], rst=True)
    for _ in range(latency(n) + 1):  # pipeline must be empty after reset
        assert await tb.cycle(ArrayInputs()) is None
    tb.model.hazards.clear()  # flips that never happened are expected after an abort
    tb.model.fresh[...] = False
    await tb.run(build_schedule([Tile(w=tb.rand_mat((n, n)), a=tb.rand_mat((5, n)))],
                                n, tb.acc_w))


# ----------------------------------------------------------------------------- pytest side
@pytest.mark.parametrize(
    "n,acc_w",
    [(2, 32), (4, 32), (8, 32), (12, 32), (16, 32),
     (4, 16)],  # ACC_W = 2*IN_W: accumulator wraps on most extreme tiles
)
def test_array(n, acc_w):
    simlib.run("pulsar_systolic_array", "test_array", {"N": n, "IN_W": 8, "ACC_W": acc_w},
               block="array")
