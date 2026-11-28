# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Lock-step check of the cycle-exact LiteDRAM model (pulsar.perf.litedram, ADR-0019)
against the generated LiteDRAM core with its PHY model (fpga/sim/pulsar_ddr3_mem.sv,
the same clocking as the board's PLL).

A randomized AXI master (bursts of reads and writes with streaming, row-hit, row-miss
and bank-rotation address patterns, back-pressure on R / B, gaps in W, idle stretches
so that refreshes land in every situation) drives the RTL and the model with the same
signals; every AXI output of the slave (ARREADY, AWREADY, RVALID / RID / RLAST,
WREADY, BVALID) must be equal in every PULSAR cycle. The model starts from the RTL's
state at an idle moment (refresh / ZQCS timers, refresh sequence in progress,
multiplexer state, open rows, arbiter positions, timing counters: capture_state).
"""
from __future__ import annotations

import os
import random
from collections import deque

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, ReadOnly, RisingEdge

import simlib
from litedram_state import _v, capture_state, debug_state
from pulsar.perf import litedram as ld
from pulsar.perf.axi_mem import AxiMasterSignals

OSC_NS = 5
LITEDRAM = simlib.ROOT / "build" / "litedram" / "sim"


class Master:
    """Randomized AXI master (PULSAR-like: W beats follow accepted AWs in order)."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.ar = None
        self.aw = None
        self.wq: deque = deque()          # beats left per accepted AW
        self.seq = 0
        self.mode_left = 0
        self.mode = "idle"
        self.base = 0

    def _addr(self) -> int:
        r = self.rng
        if self.mode in ("stream", "writes"):
            a = self.base
            self.base += 16 * r.choice((4, 8, 16))
            return a % (1 << 26)
        if self.mode == "rowhit":
            return (self.base & ~0x7FF) + 16 * r.randrange(128)
        if self.mode == "rowmiss":         # same bank, other rows
            return (self.base & 0x3800) | (r.randrange(64) << 14) | 16 * r.randrange(128)
        return 16 * r.randrange(1 << 22)  # random

    def step(self, o) -> AxiMasterSignals:
        r = self.rng
        if self.mode_left == 0:
            self.mode = r.choice(("idle", "stream", "rowhit", "rowmiss", "random", "stream",
                                  "writes"))
            self.mode_left = r.randrange(20, 400)
            self.base = 16 * r.randrange(1 << 22)
            self.p_ar, self.p_aw = r.choice((0.9, 0.5, 0.2)), r.choice((0.6, 0.3, 0.1, 0.0))
            self.p_r, self.p_w = r.choice((1.0, 1.0, 0.7)), r.choice((1.0, 0.8, 0.5))
            if self.mode == "writes":         # store-heavy: fills the W buffer
                self.p_ar, self.p_aw, self.p_w = 0.05, 1.0, 1.0
        self.mode_left -= 1
        busy = self.mode != "idle"
        if self.ar is None and busy and r.random() < self.p_ar:
            self.ar = (r.randrange(2), self._addr(), r.choice((0, 0, 1, 3, 7, 15, 31)))
        if self.aw is None and busy and r.random() < self.p_aw:
            self.aw = (self._addr(), r.choice((0, 0, 1, 3, 7, 15, 31)))
        wvalid = bool(self.wq) and r.random() < self.p_w
        m = AxiMasterSignals(
            arvalid=self.ar is not None, arid=self.ar[0] if self.ar else 0,
            araddr=self.ar[1] if self.ar else 0, arlen=self.ar[2] if self.ar else 0,
            rready=r.random() < self.p_r,
            awvalid=self.aw is not None, awaddr=self.aw[0] if self.aw else 0,
            awlen=self.aw[1] if self.aw else 0,
            wvalid=wvalid, wlast=wvalid and self.wq[0] == 1,
            bready=r.random() < 0.8)
        # handshakes of this cycle
        if m.arvalid and o.arready:
            self.ar = None
        if m.awvalid and o.awready:
            self.wq.append(self.aw[1] + 1)
            self.aw = None
        if wvalid and o.wready:
            self.wq[0] -= 1
            if self.wq[0] == 0:
                self.wq.popleft()
        return m


def _drive(dut, m: AxiMasterSignals) -> None:
    dut.axi_arvalid.value = int(m.arvalid)
    dut.axi_arid.value = m.arid
    dut.axi_araddr.value = m.araddr
    dut.axi_arlen.value = m.arlen
    dut.axi_rready.value = int(m.rready)
    dut.axi_awvalid.value = int(m.awvalid)
    dut.axi_awid.value = 0
    dut.axi_awaddr.value = m.awaddr
    dut.axi_awlen.value = m.awlen
    dut.axi_wvalid.value = int(m.wvalid)
    dut.axi_wlast.value = int(m.wlast)
    dut.axi_wdata.value = 0
    dut.axi_wstrb.value = 0xFFFF
    dut.axi_bready.value = int(m.bready)


@cocotb.test()
async def lockstep(dut):
    seed = simlib.seed_from_env()
    rng = random.Random(seed)
    cycles = int(os.environ.get("LOCKSTEP_CYCLES", "20000"))
    Clock(dut.clk_osc_i, OSC_NS, unit="ns").start()
    dut.rst_i.value = 0
    _drive(dut, AxiMasterSignals())
    for n in ("wb_cyc", "wb_stb", "wb_we", "ctrl_awvalid", "ctrl_wvalid", "ctrl_arvalid"):
        getattr(dut, n).value = 0
    dut.ctrl_bready.value = 1
    dut.ctrl_rready.value = 1
    pclk = dut.pulsar_clk_o
    await ClockCycles(pclk, 100 + rng.randrange(1000))
    await RisingEdge(pclk)
    await ReadOnly()
    core = dut.u_core
    model = ld.LiteDramAxi(capture_state(core))
    master = Master(rng)
    names = ("arready", "awready", "rvalid", "wready", "bvalid")
    hist: deque = deque(maxlen=12)
    stats = {"ar": 0, "aw": 0, "r": 0, "w": 0, "b": 0}
    cov: dict = {}
    for c in range(cycles):
        await FallingEdge(pclk)
        rtl = {n: _v(dut, f"axi_{n}") for n in names}
        if rtl["rvalid"]:
            rtl["rid"], rtl["rlast"] = _v(dut, "axi_rid"), _v(dut, "axi_rlast")
        o = model.outputs()
        mod = {n: int(getattr(o, n)) for n in names}
        if mod["rvalid"]:
            mod["rid"], mod["rlast"] = int(o.rid), int(o.rlast)
        if rtl != mod:
            raise AssertionError(
                f"seed {seed}: mismatch at cycle {c}: rtl {rtl} model {mod}\n"
                f"last cycles (master, rtl):\n" + "\n".join(map(str, hist)) +
                "\nstate:\n" + debug_state(core, model))
        m = master.step(o)
        hist.append((c, {k: int(v) for k, v in vars(m).items() if v and k not in ("wdata", "wstrb")},
                     rtl))
        stats["ar"] += m.arvalid and o.arready
        stats["aw"] += m.awvalid and o.awready
        stats["r"] += o.rvalid and m.rready
        stats["w"] += m.wvalid and o.wready
        stats["b"] += o.bvalid and m.bready
        _drive(dut, m)
        model.edge(m)
        _cover(cov, model, m, o)
    dut._log.info(f"seed {seed}: {cycles} cycles equal; handshakes {stats}, "
                  f"refreshes {model.refreshes}; coverage {dict(sorted(cov.items()))}")
    missing = [k for k in COVER if not cov.get(k)]
    assert not missing, f"traffic did not reach {missing}"


# Not listed: tFAW blocking and two bank machines busy at once. With a single active
# port the crossbar keeps the port on one bank until that bank's queue is empty (bank
# lock), so only one bank machine has pending commands at a time; four ACTs cannot fall
# into one tFAW window (sampled anyway as 'tfaw_block' / 'xbar_bank_lock').
COVER = ("bank_precharge", "bank_autoprecharge", "mux_rtw", "mux_wtr", "max_read_time",
         "ar_backpressure", "w_backpressure", "read_reservation_full", "refresh_with_traffic")


def _cover(cov: dict, model: ld.LiteDramAxi, m, o) -> None:
    """Which LiteDRAM mechanisms the traffic exercised (sampled once per cycle)."""
    st = [b.state for b in model.banks]
    pending = any(b.lah or b.cb_v for b in model.banks)
    for k, hit in (("bank_precharge", ld.BM_PRECHARGE in st),
                   ("bank_autoprecharge", ld.BM_AUTOPRE in st),
                   ("mux_rtw", model.mx >= ld.MX_RTW), ("mux_wtr", model.mx == ld.MX_WTR),
                   ("max_read_time", model.mx == ld.MX_READ and model.time0 == 0 and pending),
                   ("tfaw_block", not model.tfaw_ready),
                   ("ar_backpressure", m.arvalid and not o.arready),
                   ("w_backpressure", m.wvalid and not o.wready),
                   ("read_reservation_full", model.r_lvl == ld.AXI_BUF),
                   ("refresh_with_traffic", model.mx == ld.MX_REFRESH and pending),
                   ("xbar_bank_lock", sum(bool(b.lah or b.cb_v) for b in model.banks) > 1)):
        if hit:
            cov[k] = cov.get(k, 0) + 1


def test_litedram_model(tmp_path):
    pytest.importorskip("litedram")
    if not (LITEDRAM / "pulsar_litedram_sim.v").exists():
        import subprocess
        import sys
        subprocess.run([sys.executable, str(simlib.ROOT / "fpga/litedram/gen_litedram.py"),
                        "--target", "sim", "--out", str(LITEDRAM)], check=True)
    f = tmp_path / "litedram_model.f"
    f.write_text(f"{simlib.ROOT / 'fpga/litedram/generated.vlt'}\n"
                 f"{LITEDRAM / 'pulsar_litedram_sim.v'}\n"
                 f"{simlib.ROOT / 'fpga/sim/pulsar_ddr3_mem.sv'}\n")
    simlib.run("pulsar_ddr3_mem", "test_litedram_model", {}, block="litedram-model",
               filelist=f, testcase="lockstep",
               extra_env={"LOCKSTEP_CYCLES": os.environ.get("LOCKSTEP_CYCLES", "20000")})
