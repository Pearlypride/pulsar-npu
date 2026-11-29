# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""pulsar_pe: cycle-by-cycle, bit-exact comparison against pulsar.golden.pe.

cocotb tests (run inside the simulator):
  reset_clears_control   control outputs are 0 during and right after reset
  exhaustive_products    every IN_W x IN_W product, with corner/random psum_i
  accumulator_wrap       directed overflow / underflow at ACC_W boundaries
  drop_off_bursts        weight bursts of length 1..6 with gaps: capture first, forward rest
  random_traffic         random valid/flip/weight/reset traffic, corner-biased data

pytest entry point (``test_pe``) builds the PE for several (IN_W, ACC_W) pairs.
"""
from __future__ import annotations

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

import simlib
from pulsar.golden.pe import PEInputs, PEModel, signed_range


class PETestbench:
    """Drives inputs on the falling edge, steps the model on the rising edge and
    compares every output on the next falling edge."""

    def __init__(self, dut):
        self.dut = dut
        self.in_w = simlib.param("IN_W", 8)
        self.acc_w = simlib.param("ACC_W", 32)
        self.model = PEModel(self.in_w, self.acc_w)
        self.rng = simlib.int_rng()
        self.cycles = 0
        self.psum_checks = 0  # cycles where psum_o was compared
        self.mac_checks = 0   # ... of which carried a multiply (a_valid, not in reset)
        assert len(dut.a_i) == self.in_w and len(dut.psum_o) == self.acc_w

    async def start(self):
        self.dut._log.info("IN_W=%d ACC_W=%d PULSAR_SEED=%s (re-run with PULSAR_SEED=<n>)",
                           self.in_w, self.acc_w, simlib.seed_from_env())
        Clock(self.dut.clk_i, 10, unit="ns").start(start_high=False)
        await FallingEdge(self.dut.clk_i)
        for _ in range(2):
            await self.cycle(PEInputs(), rst=True)

    def _drive(self, i: PEInputs, rst: bool) -> None:
        d = self.dut
        d.rst_i.value = int(rst)
        d.a_valid_i.value = int(i.a_valid)
        d.a_flip_i.value = int(i.a_flip)
        simlib.drive(d.a_i, i.a)
        d.w_valid_i.value = int(i.w_valid)
        d.w_last_i.value = int(i.w_last)
        simlib.drive(d.w_i, i.w)
        simlib.drive(d.psum_i, i.psum)

    def _check(self) -> None:
        d, exp = self.dut, self.model.outputs()
        where = f"cycle {self.cycles}"
        assert int(d.a_valid_o.value) == exp.a_valid, f"a_valid_o @ {where}"
        assert int(d.a_flip_o.value) == exp.a_flip, f"a_flip_o @ {where}"
        assert int(d.w_valid_o.value) == exp.w_valid, f"w_valid_o @ {where}"
        assert int(d.w_last_o.value) == exp.w_last, f"w_last_o @ {where}"
        if exp.a is not None:
            assert simlib.read_signed(d.a_o) == exp.a, f"a_o @ {where}"
        if exp.w is not None:
            assert simlib.read_signed(d.w_o) == exp.w, f"w_o @ {where}"
        if exp.psum is not None:
            got = simlib.read_signed(d.psum_o)
            assert got == exp.psum, f"psum_o @ {where}: got {got}, expected {exp.psum}"
            self.psum_checks += 1

    async def cycle(self, i: PEInputs, rst: bool = False) -> None:
        self._drive(i, rst)
        await RisingEdge(self.dut.clk_i)
        self.model.step(i, rst=rst)
        await FallingEdge(self.dut.clk_i)
        self.cycles += 1
        before = self.psum_checks
        self._check()
        if i.a_valid and self.psum_checks > before:
            self.mac_checks += 1

    def rand_psum(self) -> int:
        return simlib.rand_signed(self.rng, self.acc_w, corner_prob=0.3)


@cocotb.test()
async def reset_clears_control(dut):
    tb = PETestbench(dut)
    await tb.start()
    # Valid/flip asserted while in reset must not propagate.
    for _ in range(3):
        await tb.cycle(PEInputs(a_valid=True, a_flip=True, a=1, w_valid=True, w_last=True, w=1), rst=True)
        assert int(dut.a_valid_o.value) == 0 and int(dut.a_flip_o.value) == 0
    await tb.cycle(PEInputs(a_valid=True, a=1))
    assert int(dut.a_valid_o.value) == 1


@cocotb.test()
async def exhaustive_products(dut):
    tb = PETestbench(dut)
    await tb.start()
    values = list(signed_range(tb.in_w))
    weights = values[:]
    tb.rng.shuffle(weights)
    # Preload the first weight, then for each weight stream every activation.
    # The next weight is shifted in during the current tile (double-buffering).
    await tb.cycle(PEInputs(w_valid=True, w_last=True, w=weights[0]))
    for n, w in enumerate(weights):
        nxt = weights[(n + 1) % len(weights)]
        for k, a in enumerate(values):
            await tb.cycle(PEInputs(a_valid=True, a_flip=(k == 0), a=a, psum=tb.rand_psum(),
                                    w_valid=(k == len(values) // 2), w_last=True, w=nxt))
        assert tb.model.w_active_q == w
    expected = len(values) ** 2
    assert tb.mac_checks == expected, f"{tb.mac_checks} of {expected} products checked"
    dut._log.info("exhaustive_products: %d products checked in %d cycles",
                  tb.mac_checks, tb.cycles)


@cocotb.test()
async def accumulator_wrap(dut):
    tb = PETestbench(dut)
    await tb.start()
    lo_a, hi_a = -(1 << (tb.in_w - 1)), (1 << (tb.in_w - 1)) - 1
    lo_p, hi_p = -(1 << (tb.acc_w - 1)), (1 << (tb.acc_w - 1)) - 1
    for w in (lo_a, hi_a, -1):
        await tb.cycle(PEInputs(w_valid=True, w_last=True, w=w))
        first = True
        for a in (lo_a, hi_a, 1, -1):
            for p in (lo_p, hi_p, 0):
                await tb.cycle(PEInputs(a_valid=True, a_flip=first, a=a, psum=p))
                first = False
    assert tb.mac_checks == 3 * 4 * 3


@cocotb.test()
async def drop_off_bursts(dut):
    tb = PETestbench(dut)
    await tb.start()
    rng = tb.rng
    for _ in range(200):
        burst = [simlib.rand_signed(rng, tb.in_w) for _ in range(rng.randint(1, 6))]
        for k, w in enumerate(burst):
            while rng.random() < 0.3:  # bubbles inside the burst
                await tb.cycle(PEInputs())
            await tb.cycle(PEInputs(w_valid=True, w_last=(k == len(burst) - 1), w=w))
        assert tb.model.w_shadow_q == burst[0]
        assert not tb.model.taken_q
        # Use the captured weight once so the next burst is not an overwrite.
        await tb.cycle(PEInputs(a_valid=True, a_flip=True, a=1, psum=0))
        assert simlib.read_signed(dut.psum_o) == burst[0]


@cocotb.test()
async def random_traffic(dut):
    tb = PETestbench(dut)
    await tb.start()
    rng = tb.rng
    n_cycles = 20_000
    for _ in range(n_cycles):
        i = PEInputs(
            a_valid=rng.random() < 0.8,
            a_flip=rng.random() < 0.05,
            a=simlib.rand_signed(rng, tb.in_w),
            w_valid=rng.random() < 0.2,
            w_last=rng.random() < 0.4,
            w=simlib.rand_signed(rng, tb.in_w),
            psum=tb.rand_psum(),
        )
        await tb.cycle(i, rst=rng.random() < 0.002)
    assert tb.mac_checks > n_cycles // 2
    dut._log.info("random_traffic: %d cycles, %d psum comparisons (%d with a multiply)",
                  tb.cycles, tb.psum_checks, tb.mac_checks)


# ----------------------------------------------------------------------------- pytest side
@pytest.mark.parametrize(
    "in_w,acc_w,use_dsp",
    [(8, 32, 0),   # MVP configuration
     (8, 16, 0),   # minimum legal ACC_W: wrap-around exercised constantly
     (4, 12, 0),   # non-default widths
     (8, 32, 1)],  # USE_DSP: the use_dsp branch (Vivado mapping only, same arithmetic)
)
def test_pe(in_w, acc_w, use_dsp):
    params = {"IN_W": in_w, "ACC_W": acc_w, **({"USE_DSP": 1} if use_dsp else {})}
    simlib.run("pulsar_pe", "test_pe", params, block="pe")
