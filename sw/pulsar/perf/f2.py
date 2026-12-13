# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""PULSAR's memory path on an AWS EC2 F2 FPGA, cycle-exact (fpga/aws_f2, ADR-0021).

    PULSAR AXI master (AXI_DATA_W) -> pulsar_f2_upsizer -> pulsar_f2_mux (port 0)
                                   -> pulsar_f2_axi_pipe -> sh_ddr (DDR4, 512 bit)
                                                          | pulsar_f2_sram (on-chip)

The three CL modules are transcribed register by register (every output of theirs is a
register output: pulsar_fifo full / empty and state), and checked in lock-step against the
RTL with random traffic on both mux ports (sim/aws_f2). Behind the pipe sits the DDR4
controller of the F2 shell (sh_ddr: AMD DDR4 IP + clock crossing, encrypted, not
simulable here); it is represented by ``DetAxiMem`` at the sh_ddr port with ``F2_DDR4``
timing, an assumption-based model to be calibrated on an F2 instance (ADR-0021, list of
assumptions). So: exact for the CL, assumption for the DDR4.

Stage 14 (ADR-0028): the CL can also serve the path from a memory on the chip
(pulsar_f2_sram, UltraRAM, same clock). That memory IS ``DetAxiMem`` with ``F2_SRAM``
timing (lock-step test sim/aws_f2/test_f2_sram.py), so with it selected the whole model is
a transcription of RTL: one cycle count per program, no set, no assumption.

``F2Path`` implements the memory interface of ``pulsar.perf.cyclesim`` (outputs / edge /
copy); the PCIS port is idle in a prediction (the host does not touch the card memory while
PULSAR runs). For the lock-step test, ``edge`` also takes the PCIS master's signals.
"""
from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, replace

from .axi_mem import AxiMasterSignals, AxiSlaveSignals, DetAxiMem, MemTiming

F2_MHZ = 250.0          # clk_main_a0: fixed at 250 MHz in the F2 shell (all recipes A0-A2)
DDR_BEAT = 64           # sh_ddr AXI data width, bytes

# DDR4 behind sh_ddr, in clk_main_a0 cycles (4 ns).
#
# F2_DDR4_ASSUMED: what stages 8-12 used before the card was available. ASSUMPTIONS
# (ADR-0021 lists each with its source):
#   DIMM: 64 GB RDIMM M393A8G40BB4-CWE (2 ranks of x4 16 Gb devices, ECC), run by the
#   shell's DDR4 IP at tCK 938 ps (DDR4-2133), CL 15, CWL 11, 4:1 controller clock, address
#   map ROW_COLUMN_BANK_INTLV, read-priority arbitration (aws-fpga-resources cl_ddr4.xci).
#   rd_latency  32  = 128 ns from AR at the sh_ddr port to the first R beat, row open
#   b_latency   16  = 64 ns from the last W beat to BVALID
#   row_miss     8  = tRP + tRCD = 2 x 15 tCK = 28.1 ns, plus a cycle of controller time
#   row_bits    17, banks 1: consecutive 64-byte bursts rotate over the 16 banks of a rank
#                     (bank-group interleaving), so a 128 KiB window holds one open row per
#                     bank; touching another 128 KiB window re-opens rows
#   t_refi    1950  = tREFI 7.8 us;  t_rfc 138 = tRFC 550 ns of 16 Gb devices
#   wc_extra    16  = bound only: effects the model does not describe
F2_DDR4_ASSUMED = MemTiming(rd_latency=32, rd_gap=1, wr_gap=1, b_latency=16, row_miss=8,
                            row_bits=17, banks=1, t_refi=1950, t_rfc=138, wc_extra=16)

# F2_DDR4: MEASURED on AWS F2 (VU47P), stage 13 (f2.6xlarge, us-east-1a, shell 0x10212415,
# AFI agfi-0004fac1139abe576, 2026-12-11; benchmarks/f2_hw.py, benchmarks/results/f2_hw.md).
# Fitted to the cycle counters of 85 short programs (pulsar.f2.hw.micro_programs*), each run
# 1,000-2,000 times, and to 200,000 runs of a one-burst program (pulsar.f2.calib):
#   rd_latency  35  = 140 ns, row open (the mode; single runs differ by a cycle because the
#                     250 <-> 266.5 MHz crossing is asynchronous)
#   b_latency   15  = 60 ns from the last W beat to BVALID; does not depend on the row
#   row_miss     9  = 36 ns more for a read of a row that is not open
#   miss_serial 12  : reads of rows that are not open are served one after another, 12
#                     cycles apart (in the assumed model they overlapped)
#   row_bits    17, banks 1: confirmed - a 128 KiB window behaves as one open row, and the
#                     open row survives from one run to the next
#   t_refi     870, t_rfc 106: every 3.48 us the controller holds DRAM commands back for
#                     424 ns (assumed: 7.8 us / 552 ns). Read data already commanded keeps
#                     coming and write data is still accepted (cmd_refresh). The period is
#                     close to tREFI / 2, the refresh of two ranks in turn; the cause was
#                     not identified, only the timing was measured.
#   rd_cmd      16  : NOT measurable from the counters (4 .. 28 fit equally); an estimate
#   wc_extra    16  = bound only. The longest delay of a one-burst run over its mode was 116
#                     cycles in 600,000 runs = t_rfc + 10; 16 is kept.
# What the model does not describe: the +-1 cycle of the clock crossing, and why networks
# take about 1 % (MNIST) to 3 % (self-test) more cycles than it predicts (see f2_hw.md).
F2_DDR4 = MemTiming(rd_latency=35, rd_gap=1, wr_gap=1, b_latency=15, row_miss=9,
                    row_bits=17, banks=1, t_refi=870, t_rfc=106, wc_extra=16,
                    cmd_refresh=True, rd_cmd=16, miss_serial=12)

# The same with the shared command path of the controller, fitted in stage 14 on the micro
# programs of the stage-13 session (benchmarks/f2_bus.py, results/f2_bus.md): four command
# machines (the bank groups), a partly written 64-byte word keeps its machine for 27 cycles.
# A second description next to F2_DDR4, not a replacement: the bound of stage 13 (F2_DDR4.wcet())
# is what the card was checked against.
F2_DDR4_BUS = replace(F2_DDR4, wr_groups=4, wr_part=27, wr_full=8, wr_gq=1, wr_cmd=22, wq_depth=10)

# On-chip memory of the CL (fpga/aws_f2/pulsar_f2_sram.sv, parameters RD_LAT / B_LAT):
# EXACT, the RTL is written to this contract and checked in lock-step against DetAxiMem.
# No rows, no refresh, no second clock: ideal() == wcet() == the timing itself.
F2_SRAM = MemTiming(rd_latency=10, rd_gap=1, wr_gap=1, b_latency=4)
SRAM_AW = 14            # 2**14 beats of 64 bytes = 1 MiB (32 UltraRAM blocks)
# The 16 MiB memory of stage 15 (ADR-0029): 16 banks of 1 MiB behind a register tree, six
# more stages in the read pipeline, so the read latency is 16 cycles. As exact as F2_SRAM.
F2_SRAM16 = MemTiming(rd_latency=16, rd_gap=1, wr_gap=1, b_latency=4)
SRAM16_AW = 18          # 2**18 beats = 16 MiB (512 UltraRAM blocks)

INFO = 16               # pulsar_f2_upsizer INFO
ALIGN = ~63             # pulsar_f2_mux: PCIS addresses aligned to 64 bytes


class _Fifo:
    """pulsar_fifo: show-ahead, ``full`` / ``empty`` from state; a push when full and a
    pop when empty are ignored (decided on the state before the edge)."""
    __slots__ = ("q", "depth")

    def __init__(self, depth: int):
        self.q = deque()
        self.depth = depth

    @property
    def full(self) -> bool:
        return len(self.q) >= self.depth

    def __bool__(self) -> bool:
        return bool(self.q)

    def head(self):
        return self.q[0]


@dataclass
class PcisSignals:
    """Master signals on the PCIS port (mux port 1, after its two pipe stages)."""
    arvalid: bool = False
    arid: int = 0
    araddr: int = 0
    arlen: int = 0
    rready: bool = False
    awvalid: bool = False
    awid: int = 0
    awaddr: int = 0
    awlen: int = 0
    wvalid: bool = False
    wdata: int = 0
    wstrb: int = 0
    wlast: bool = False
    bready: bool = False


PROBE = ["ar", "r", "aw", "w", "b", "t_ar0", "t_r0", "t_r1", "t_w1", "t_b1", "ar_stall",
         "aw_stall", "w_stall", "r_wait", "r_gap", "w_busy"]
# Run time t of pulsar_f2_probe (t = 0 in the first busy cycle, its inputs registered
# once) for an event in cycle c of the cycle model: t = c + PROBE_T0. Found in the CL
# simulation (sim/aws_f2/test_cl.py checks every probe register against the model).
PROBE_T0 = 0


class PortProbe:
    """fpga/aws_f2/pulsar_f2_probe.sv in the cycle model: what crossed the memory port
    during a run, and when (register names: ``PROBE``)."""

    def __init__(self):
        self.v = dict.fromkeys(PROBE, 0)
        self._rd_out = self._wr_out = self._gap = 0

    def edge(self, c: int, ar: bool, r: bool, rlast: bool, aw: bool, w: bool, b: bool,
             w_stall: bool) -> None:
        v, t = self.v, c + PROBE_T0
        if ar:
            if not v["ar"]:
                v["t_ar0"] = t
            v["ar"] += 1
        if r:
            if not v["r"]:
                v["t_r0"] = t
            v["r"] += 1
            v["t_r1"] = t
        if aw:
            v["aw"] += 1
        if w:
            v["w"] += 1
            v["t_w1"] = t
        if b:
            v["b"] += 1
            v["t_b1"] = t
        v["w_stall"] += w_stall
        if self._rd_out and not r:
            v["r_wait"] += 1
            self._gap += 1
            v["r_gap"] = max(v["r_gap"], self._gap)
        else:
            self._gap = 0
        v["w_busy"] += self._wr_out != 0
        self._rd_out += int(ar) - int(r and rlast)
        self._wr_out += int(aw) - int(b)


class F2Path:
    """Upsizer + mux + pipe + memory model (DetAxiMem at the sh_ddr port, or the on-chip
    memory with ``F2_SRAM``). ``probe``: a PortProbe that watches the memory port."""

    def __init__(self, timing: MemTiming = F2_DDR4, beat_bytes: int = 16,
                 data: bytearray | None = None, cycle: int = 0,
                 probe: PortProbe | None = None):
        self.probe = probe
        if DDR_BEAT % beat_bytes:
            raise ValueError("AXI_DATA_W must divide 512")
        self.beat_bytes = beat_bytes
        self.r = DDR_BEAT // beat_bytes                  # narrow lanes per wide beat
        self.timing = timing
        self.ddr = _IdDetAxiMem(timing, DDR_BEAT, data, cycle=cycle)
        self.cycle = cycle
        self.beats = 0                                   # narrow R + W beats at PULSAR's port
        # upsizer
        self.u_arq, self.u_ri, self.u_rq = _Fifo(2), _Fifo(INFO), _Fifo(2)
        self.r_act, self.r_lane, self.r_left = False, 0, 0
        self.u_awq, self.u_wi, self.u_bi = _Fifo(2), _Fifo(INFO), _Fifo(INFO)
        self.u_wq, self.u_bq = _Fifo(2), _Fifo(2)
        self.w_act, self.w_lane, self.w_left = False, 0, 0
        self.acc_data, self.acc_strb = 0, 0
        # mux
        self.m_arq, self.m_rq, self.m_awq, self.m_wq, self.m_bq = (_Fifo(2) for _ in range(5))
        self.r_own, self.r_sw, self.r_out = 0, False, 0
        self.w_own, self.w_sw, self.w_out, self.w_pend = 0, False, 0, 0
        # DDR pipe
        self.p_ar, self.p_aw, self.p_w, self.p_b, self.p_r = (_Fifo(2) for _ in range(5))

    def copy(self) -> "F2Path":
        return copy.deepcopy(self)

    # ------------------------------------------------------------ PULSAR side
    def _lane_of(self, addr: int) -> int:
        return (addr // self.beat_bytes) % self.r

    def outputs(self) -> AxiSlaveSignals:
        o = AxiSlaveSignals()
        o.arready = not self.u_arq.full and not self.u_ri.full
        o.awready = not self.u_awq.full and not self.u_wi.full and not self.u_bi.full
        if self.u_rq and self.u_ri:
            rid, lane0, ln = self.u_ri.head()
            lane = self.r_lane if self.r_act else lane0
            left = self.r_left if self.r_act else ln
            o.rvalid, o.rid, o.rlast = True, rid, left == 0
            data = self.u_rq.head()[0]
            bits = 8 * self.beat_bytes
            o.rdata = (data >> (bits * lane)) & ((1 << bits) - 1)
        o.wready = not self.u_wq.full and bool(self.u_wi)
        o.bvalid = bool(self.u_bq) and bool(self.u_bi)
        o.bid = self.u_bi.head() if self.u_bi else 0
        return o

    def pcis_outputs(self) -> dict:
        """Signals of mux port 1 toward the PCIS master (lock-step test)."""
        rq, bq = self.m_rq, self.m_bq
        return {"arready": self.r_own == 1 and not self.r_sw and not self.m_arq.full,
                "awready": self.w_own == 1 and not self.w_sw and not self.m_awq.full,
                "wready": self.w_own == 1 and not self.m_wq.full and self.w_pend != 0,
                "rvalid": self.r_own == 1 and bool(rq),
                "rid": rq.head()[0] if rq else None, "rdata": rq.head()[1] if rq else None,
                "rlast": rq.head()[3] if rq else None,
                "bvalid": self.w_own == 1 and bool(bq), "bid": bq.head()[0] if bq else None}

    def ddr_outputs(self) -> dict:
        """Master signals at the sh_ddr port (lock-step test)."""
        return {"arvalid": bool(self.p_ar), "ar": self.p_ar.head() if self.p_ar else None,
                "awvalid": bool(self.p_aw), "aw": self.p_aw.head() if self.p_aw else None,
                "wvalid": bool(self.p_w), "w": self.p_w.head() if self.p_w else None,
                "rready": not self.p_r.full, "bready": not self.p_b.full}

    # ------------------------------------------------------------ one clock edge
    def edge(self, m: AxiMasterSignals, pc: PcisSignals | None = None) -> None:
        pc = pc or _IDLE
        bb, R = self.beat_bytes, self.r
        o = self.outputs()
        ddr_o = self.ddr.outputs()

        # ---------------- fires (all from the state before the edge)
        # PULSAR <-> upsizer
        s_ar = m.arvalid and o.arready
        s_r = o.rvalid and m.rready
        s_aw = m.awvalid and o.awready
        s_w = m.wvalid and o.wready
        s_b = o.bvalid and m.bready
        # upsizer -> mux port 0, PCIS -> mux port 1
        u_arvalid, u_awvalid, u_wvalid = bool(self.u_arq), bool(self.u_awq), bool(self.u_wq)
        u_rready, u_bready = not self.u_rq.full, not self.u_bq.full
        r_own, w_own = self.r_own, self.w_own
        arv = (u_arvalid, pc.arvalid)
        awv = (u_awvalid, pc.awvalid)
        wv = (u_wvalid, pc.wvalid)
        rr = (u_rready, pc.rready)
        br = (u_bready, pc.bready)
        mx_arready = not self.r_sw and not self.m_arq.full
        mx_awready = not self.w_sw and not self.m_awq.full
        mx_wready = not self.m_wq.full and self.w_pend != 0
        ar_fire = arv[r_own] and mx_arready
        aw_fire = awv[w_own] and mx_awready
        w_fire = wv[w_own] and mx_wready
        mr_fire = bool(self.m_rq) and rr[r_own]
        mb_fire = bool(self.m_bq) and br[w_own]
        # mux -> DDR pipe
        p_ar_push = bool(self.m_arq) and not self.p_ar.full
        p_aw_push = bool(self.m_awq) and not self.p_aw.full
        p_w_push = bool(self.m_wq) and not self.p_w.full
        m_r_push = bool(self.p_r) and not self.m_rq.full
        m_b_push = bool(self.p_b) and not self.m_bq.full
        # DDR pipe <-> DDR model (arready = awready = 1)
        d_ar = bool(self.p_ar)
        d_aw = bool(self.p_aw)
        d_w = bool(self.p_w) and ddr_o.wready
        d_r = ddr_o.rvalid and not self.p_r.full
        d_b = ddr_o.bvalid and not self.p_b.full

        if self.probe is not None:
            self.probe.edge(self.cycle, d_ar, d_r, ddr_o.rlast, d_aw, d_w, d_b,
                            bool(self.p_w) and not ddr_o.wready)

        # ---------------- DDR model edge (master = the pipe's outputs)
        dm = AxiMasterSignals(rready=not self.p_r.full, bready=not self.p_b.full)
        if d_ar:
            dm.arvalid = True
            dm.arid, dm.araddr, dm.arlen = self.p_ar.head()
        if d_aw:
            dm.awvalid = True
            dm.awid, dm.awaddr, dm.awlen = self.p_aw.head()
        if self.p_w:
            dm.wvalid = True
            dm.wdata, dm.wstrb, dm.wlast = self.p_w.head()
        self.ddr.edge(dm)

        # ---------------- DDR pipe
        if d_ar:
            self.p_ar.q.popleft()
        if d_aw:
            self.p_aw.q.popleft()
        if d_w:
            self.p_w.q.popleft()
        r_item = self.p_r.q.popleft() if m_r_push else None
        b_item = self.p_b.q.popleft() if m_b_push else None
        if p_ar_push:
            self.p_ar.q.append(self.m_arq.q.popleft())
        if p_aw_push:
            self.p_aw.q.append(self.m_awq.q.popleft())
        if p_w_push:
            self.p_w.q.append(self.m_wq.q.popleft())
        if d_r:
            self.p_r.q.append((ddr_o.rid, ddr_o.rdata, 0, ddr_o.rlast))
        if d_b:
            self.p_b.q.append((ddr_o.bid, 0))

        # ---------------- mux
        r_done = mr_fire and self.m_rq.head()[3]
        mr_item = self.m_rq.q.popleft() if mr_fire else None
        mb_item = self.m_bq.q.popleft() if mb_fire else None
        if r_item is not None:
            self.m_rq.q.append(r_item)
        if b_item is not None:
            self.m_bq.q.append(b_item)
        if ar_fire:
            if r_own == 0:
                addr, ln = self.u_arq.head()
                self.m_arq.q.append((0, addr, ln))
            else:
                self.m_arq.q.append((pc.arid, pc.araddr & ALIGN, pc.arlen))
        if aw_fire:
            if w_own == 0:
                addr, ln = self.u_awq.head()
                self.m_awq.q.append((0, addr, ln))
            else:
                self.m_awq.q.append((pc.awid, pc.awaddr & ALIGN, pc.awlen))
        w_done = False
        if w_fire:
            if w_own == 0:
                item = self.u_wq.head()
            else:
                item = (pc.wdata, pc.wstrb, pc.wlast)
            w_done = item[2]
            self.m_wq.q.append(item)
        r_out0 = self.r_out
        self.r_out += int(ar_fire) - int(r_done)
        if r_out0 == 0 and r_own == 1 and not pc.arvalid:
            self.r_own, self.r_sw = 0, False
        elif self.r_sw and r_out0 == 0:
            self.r_own, self.r_sw = 1 - r_own, False
        elif not self.r_sw and arv[1 - r_own]:
            self.r_sw = True
        w_out0 = self.w_out
        self.w_out += int(aw_fire) - int(mb_fire)
        self.w_pend += int(aw_fire) - int(w_done)
        if w_out0 == 0 and w_own == 1 and not pc.awvalid:
            self.w_own, self.w_sw = 0, False
        elif self.w_sw and w_out0 == 0:
            self.w_own, self.w_sw = 1 - w_own, False
        elif not self.w_sw and awv[1 - w_own]:
            self.w_sw = True
        self.pcis_r = mr_item if (mr_item is not None and r_own == 1) else None
        self.pcis_b = mb_item if (mb_item is not None and w_own == 1) else None

        # ---------------- upsizer, wide side
        if ar_fire and r_own == 0:
            self.u_arq.q.popleft()
        if aw_fire and w_own == 0:
            self.u_awq.q.popleft()
        if w_fire and w_own == 0:
            self.u_wq.q.popleft()
        # ---------------- upsizer, narrow side
        if s_r:
            rid, lane0, ln = self.u_ri.head()
            lane = self.r_lane if self.r_act else lane0
            left = self.r_left if self.r_act else ln
            last = left == 0
            if last or lane == R - 1:
                self.u_rq.q.popleft()
            if last:
                self.u_ri.q.popleft()
            self.r_act, self.r_lane, self.r_left = not last, (lane + 1) % R, (left - 1) & 0xFF
            self.beats += 1
        if mr_fire and r_own == 0:
            self.u_rq.q.append((mr_item[1], mr_item[2]))
        if s_ar:
            lane0 = self._lane_of(m.araddr)
            self.u_arq.q.append((m.araddr // DDR_BEAT * DDR_BEAT, (lane0 + m.arlen) // R))
            self.u_ri.q.append((m.arid, lane0, m.arlen))
        if s_w:
            lane0, ln = self.u_wi.head()
            lane = self.w_lane if self.w_act else lane0
            left = self.w_left if self.w_act else ln
            last = left == 0
            bits = 8 * bb
            data = (self.acc_data & ~(((1 << bits) - 1) << (bits * lane))) | \
                (m.wdata << (bits * lane))
            strb = (self.acc_strb & ~(((1 << bb) - 1) << (bb * lane))) | (m.wstrb << (bb * lane))
            if last or lane == R - 1:
                self.u_wq.q.append((data, strb, last))
                self.acc_strb = 0
            else:
                self.acc_strb = strb
            self.acc_data = data
            if last:
                self.u_wi.q.popleft()
            self.w_act, self.w_lane, self.w_left = not last, (lane + 1) % R, (left - 1) & 0xFF
            self.beats += 1
        if s_aw:
            lane0 = self._lane_of(m.awaddr)
            self.u_awq.q.append((m.awaddr // DDR_BEAT * DDR_BEAT, (lane0 + m.awlen) // R))
            self.u_wi.q.append((lane0, m.awlen))
            self.u_bi.q.append(m.awid)
        if s_b:
            self.u_bq.q.popleft()
            self.u_bi.q.popleft()
        if mb_fire and w_own == 0:
            self.u_bq.q.append(mb_item[1])
        self.cycle += 1


_IDLE = PcisSignals()


class _IdDetAxiMem(DetAxiMem):
    """DetAxiMem that also returns write IDs (BID), in order (PCIS needs its IDs back)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._bids: deque = deque()
        self._b_pending: deque = deque()

    def outputs(self) -> AxiSlaveSignals:
        o = super().outputs()
        o.bid = self._b_pending[0] if (o.bvalid and self._b_pending) else 0
        return o

    def edge(self, m: AxiMasterSignals) -> None:
        o = super().outputs()
        bq_before = len(self._bq)
        if m.awvalid:
            self._bids.append(m.awid)
        super().edge(m)
        # a burst's last W beat moved its B into _bq: its ID follows, in order
        done = len(self._bq) - bq_before + (1 if (o.bvalid and m.bready) else 0)
        for _ in range(done):
            self._b_pending.append(self._bids.popleft())
        if o.bvalid and m.bready:
            self._b_pending.popleft()


def f2_path(timing: MemTiming = F2_DDR4, beat_bytes: int = 16) -> F2Path:
    """A fresh (idle, reset) F2 memory path: the state at a program start (the mux parks on
    PULSAR once the host's PCIS traffic is done)."""
    return F2Path(timing, beat_bytes)
