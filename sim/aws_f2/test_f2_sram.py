# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""The on-chip memory of the F2 CL (fpga/aws_f2/pulsar_f2_sram.sv) in lock-step with its
timing contract: DetAxiMem with MemTiming(rd_latency = RD_LAT, rd_gap = 1, wr_gap = 1,
b_latency = B_LAT), the model the cycle predictions of the SRAM-only mode use (ADR-0028).

Random traffic from one master: read bursts of 1-64 beats with random R backpressure
(long stalls included, so the read-ahead runs out of credits and resumes), write bursts
with random strobes, gaps between W beats and random B backpressure, up to 12 bursts in
flight per direction. Every cycle, every output of the RTL must equal the model's: WREADY,
RVALID / RID / RLAST / RDATA, BVALID / BID, and ARREADY = AWREADY = 1 (the queues never
fill). Data: the memory is written in full first (its initial state is random), reads in
the random phase go to a region nobody writes, and at the end the written region is read
back, so the compare against the model's bytes checks addresses, strobes and order.
"""
from __future__ import annotations

import os
import random
from collections import deque

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge

import simlib
from pulsar.perf.axi_mem import AxiMasterSignals, MemTiming
from pulsar.perf.f2 import DDR_BEAT, _IdDetAxiMem

MAX_OUT = 12


def _rd(d, name):
    return int(getattr(d, name).value)


class Master:
    def __init__(self, rng, beats_total: int):
        self.rng, self.n = rng, beats_total
        self.ar = self.aw = None
        self.wq: deque = deque()          # [data list, strb list, next beat]
        self.r_out = self.b_out = 0
        self.rready = self.bready = False
        self.stall = 0                    # cycles of forced R backpressure left
        self.p_w = 0.7

    def burst(self, lo: int, hi: int, max_beats: int = 64):
        a = self.rng.randrange(lo, hi)
        return a, min(self.rng.randint(1, max_beats), hi - a)

    def plan(self, reads, writes, p_ar=0.12, p_aw=0.08, strobes=True):
        r = self.rng
        if self.ar is None and reads and self.r_out < MAX_OUT and r.random() < p_ar:
            a, beats = self.burst(*reads)
            self.ar = (r.getrandbits(16), a * DDR_BEAT, beats - 1)
        if self.aw is None and writes and self.b_out < MAX_OUT and r.random() < p_aw:
            a, beats = self.burst(*writes)
            data = [r.getrandbits(512) for _ in range(beats)]
            strb = [r.getrandbits(64) if strobes and r.random() < 0.3 else (1 << 64) - 1
                    for _ in range(beats)]
            self.aw = (r.getrandbits(16), a * DDR_BEAT, beats - 1, data, strb)
        if self.stall:
            self.stall -= 1
            self.rready = False
        else:
            if r.random() < 0.004:
                self.stall = r.randint(20, 80)
            self.rready = r.random() < 0.8
        self.bready = r.random() < 0.6
        self.w_now = bool(self.wq) and r.random() < self.p_w

    def signals(self) -> AxiMasterSignals:
        m = AxiMasterSignals(rready=self.rready, bready=self.bready)
        if self.ar:
            m.arvalid, (m.arid, m.araddr, m.arlen) = True, self.ar
        if self.aw:
            m.awvalid, (m.awid, m.awaddr, m.awlen) = True, self.aw[:3]
        if self.w_now:
            data, strb, k = self.wq[0]
            m.wvalid, m.wdata, m.wstrb, m.wlast = True, data[k], strb[k], k == len(data) - 1
        return m

    def fired(self, m: AxiMasterSignals, o) -> None:
        if m.arvalid:
            self.ar = None
            self.r_out += 1
        if o.rvalid and m.rready and o.rlast:
            self.r_out -= 1
        if m.wvalid and o.wready:
            w = self.wq[0]
            w[2] += 1
            if w[2] == len(w[0]):
                self.wq.popleft()
        if m.awvalid:
            self.wq.append([self.aw[3], self.aw[4], 0])
            self.aw = None
            self.b_out += 1
        if o.bvalid and m.bready:
            self.b_out -= 1

    @property
    def idle(self) -> bool:
        return not (self.ar or self.aw or self.wq or self.r_out or self.b_out)


@cocotb.test()
async def lockstep(dut):
    aw = simlib.param("AW", 8)
    timing = MemTiming(rd_latency=simlib.param("RD_LAT", 10), rd_gap=1, wr_gap=1,
                       b_latency=simlib.param("B_LAT", 4))
    beats = 1 << aw
    half = beats // 2
    cycles = int(os.environ.get("PULSAR_LOCKSTEP_CYCLES", "30000"))
    rng = random.Random(simlib.seed_from_env())
    model = _IdDetAxiMem(timing, DDR_BEAT, bytearray(beats * DDR_BEAT))
    # stage 23: only the first NBANK banks are there; the others read as zero, writes are dropped
    there = simlib.param("NBANK", 0) << simlib.param("BANK_AW", 14)
    gone = bytes((beats - there) * DDR_BEAT) if there else b""
    ms = Master(rng, beats)
    d = dut
    Clock(d.clk_i, 4, unit="ns").start(start_high=False)
    for name in ("s_arvalid", "s_awvalid", "s_wvalid", "s_rready", "s_bready"):
        getattr(d, name).value = 0
    d.rst_i.value = 1
    await ClockCycles(d.clk_i, 3)
    d.rst_i.value = 0

    stats = {"r": 0, "w": 0, "ar": 0, "aw": 0, "mism": 0}
    init = deque(range(0, beats, 16))      # phase 0: the whole memory, 16 beats a burst
    readback = None
    phase, c = 0, 0
    while True:
        await FallingEdge(d.clk_i)
        o = model.outputs()
        got = {"arready": _rd(d, "s_arready"), "awready": _rd(d, "s_awready"),
               "wready": _rd(d, "s_wready"), "rvalid": _rd(d, "s_rvalid"),
               "bvalid": _rd(d, "s_bvalid"), "q_full": _rd(d, "q_full_o")}
        exp = {"arready": 1, "awready": 1, "wready": int(o.wready), "rvalid": int(o.rvalid),
               "bvalid": int(o.bvalid), "q_full": 0}
        if o.rvalid:
            got["r"] = (_rd(d, "s_rid"), _rd(d, "s_rdata"), _rd(d, "s_rlast"), _rd(d, "s_rresp"))
            exp["r"] = (o.rid, o.rdata, int(o.rlast), 0)
        if o.bvalid:
            got["b"] = (_rd(d, "s_bid"), _rd(d, "s_bresp"))
            exp["b"] = (o.bid, 0)
        if got != exp:
            diff = {k: (got.get(k), exp[k]) for k in exp if got.get(k) != exp[k]}
            dut._log.error("cycle %d (phase %d): RTL != model (got, expected): %s", c, phase,
                           diff)
            stats["mism"] += 1
            assert stats["mism"] < 5, "RTL and model diverge"

        # ---------------- the master's plan for this cycle
        if phase == 0:                     # fill: plain bursts, no strobes
            ms.plan(None, None)
            if ms.aw is None and init and ms.b_out < MAX_OUT:
                a = init.popleft()
                ms.aw = (rng.getrandbits(16), a * DDR_BEAT, 15,
                         [rng.getrandbits(512) for _ in range(16)], [(1 << 64) - 1] * 16)
            if not init and ms.idle:
                phase = 1
        elif phase == 1:                   # random: reads below `half`, writes above
            ms.plan((0, half), (half, beats))
            if c >= cycles:
                phase = 2
        elif phase == 2:                   # drain
            ms.plan(None, None)
            if ms.idle:
                phase, readback = 3, deque(range(half, beats, 32))
        else:                              # read the written half back
            ms.plan(None, None)
            if ms.ar is None and readback and ms.r_out < MAX_OUT:
                ms.ar = (rng.getrandbits(16), readback.popleft() * DDR_BEAT, 31)
            if not readback and ms.idle:
                break
        m = ms.signals()
        d.s_arvalid.value = int(m.arvalid)
        d.s_arid.value = m.arid
        d.s_araddr.value = m.araddr
        d.s_arlen.value = m.arlen
        d.s_awvalid.value = int(m.awvalid)
        d.s_awid.value = m.awid
        d.s_awaddr.value = m.awaddr
        d.s_awlen.value = m.awlen
        d.s_wvalid.value = int(m.wvalid)
        d.s_wdata.value = m.wdata
        d.s_wstrb.value = m.wstrb
        d.s_wlast.value = int(m.wlast)
        d.s_rready.value = int(m.rready)
        d.s_bready.value = int(m.bready)
        stats["ar"] += m.arvalid
        stats["aw"] += m.awvalid
        stats["r"] += o.rvalid and m.rready
        stats["w"] += m.wvalid and o.wready
        await RisingEdge(d.clk_i)
        model.edge(m)
        if gone:
            model.data[there * DDR_BEAT:] = gone
        ms.fired(m, o)
        c += 1
        assert c < cycles + 200_000, "the test does not finish"
    assert stats["mism"] == 0
    assert stats["r"] > 1000 and stats["w"] > 1000, stats
    dut._log.info("lockstep: %d cycles, %d read bursts / %d beats, %d write bursts / %d beats, "
                  "RD_LAT %d, B_LAT %d: every output equal to DetAxiMem", c, stats["ar"],
                  stats["r"], stats["aw"], stats["w"], timing.rd_latency, timing.b_latency)


def _run(params: dict):
    simlib.run("pulsar_f2_sram", "test_f2_sram", params, block="aws_f2_sram",
               filelist=simlib.ROOT / "fpga" / "aws_f2" / "cl_core.f")


def test_f2_sram():
    """The parameters of the F2 build (pulsar.perf.f2.F2_SRAM), on a small array."""
    _run({"AW": 8, "RD_LAT": 10, "B_LAT": 4})


def test_f2_sram_banks():
    """Several banks behind the register tree (stage 15): 8 banks of 32 beats, the latency of
    the 16 MiB memory."""
    _run({"AW": 8, "BANK_AW": 5, "RD_LAT": 16, "B_LAT": 4, "ODEPTH": 32})


def test_f2_sram_banks_tight():
    """16 banks at the smallest latency the pipeline allows (RD_LAT = NS + 3)."""
    _run({"AW": 8, "BANK_AW": 4, "RD_LAT": 14, "B_LAT": 3, "RPIPE": 1, "ODEPTH": 16})


def test_f2_sram_mixed():
    """Stage 23 (ADR-0033): 8 banks of 4,096 beats of which 7 are there: 4 UltraRAM, 3 block
    RAM; the eighth reads as zero. The timing of the 16 MiB memory."""
    _run({"AW": 15, "BANK_AW": 12, "RD_LAT": 16, "B_LAT": 4, "ODEPTH": 32, "NBANK": 7, "NBRAM": 3})


def test_f2_sram_mixed_bram():
    """The same with block RAM banks on the side that is read while it is written to."""
    _run({"AW": 15, "BANK_AW": 12, "RD_LAT": 16, "B_LAT": 4, "ODEPTH": 32, "NBANK": 8, "NBRAM": 7})


def test_f2_sram_tight():
    """The smallest latencies the module accepts: nothing in the contract depends on slack."""
    _run({"AW": 7, "RD_LAT": 8, "B_LAT": 3, "RPIPE": 1, "ODEPTH": 8})
