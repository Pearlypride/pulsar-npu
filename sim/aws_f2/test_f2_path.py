# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""PULSAR's F2 memory path (fpga/aws_f2/pulsar_f2_path.sv: upsizer + mux + DDR pipe) in
lock-step with its cycle model (pulsar.perf.f2.F2Path), ADR-0021.

Random traffic on both mux ports at once: a PULSAR-like narrow master (two IDs, INCR
bursts of 1-64 beats within 4 KiB, random R/B backpressure) and a PCIS-like 512-bit master
(16-bit IDs, unaligned addresses, sparse bursts), so the owner switching, parking and the
drain rule are exercised. The DDR4 port is served by a DetAxiMem with refresh, row misses
and W backpressure; the model has its own copy. Every cycle, every output of the RTL on
all three ports must equal the model's. Functional checks on top (the model is a
transcription, so lock-step alone would not catch a wrong lane): reads of a read-only
region return its contents, and after the run the DDR holds exactly the writes of each
master (disjoint regions) in issue order.
"""
from __future__ import annotations

import os
import random
from collections import deque

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge

import simlib
from pulsar.perf.axi_mem import AxiMasterSignals, MemTiming
from pulsar.perf.f2 import DDR_BEAT, F2Path, PcisSignals, _IdDetAxiMem

MEM = 1 << 20
RO = (0x00000, 0x40000)        # read-only region (reads of both masters)
P_W = (0x40000, 0x80000)       # PULSAR writes
H_W = (0x80000, 0xC0000)       # PCIS writes
TIMING = MemTiming(rd_latency=7, rd_gap=1, wr_gap=2, b_latency=5, row_miss=3, row_bits=12,
                   banks=4, t_refi=300, t_rfc=20)


def _burst(rng, region, bb, max_beats):
    lo, hi = region
    addr = rng.randrange(lo, hi, bb)
    beats = rng.randint(1, max_beats)
    beats = min(beats, (4096 - addr % 4096) // bb)          # never cross 4 KiB
    return addr, beats


class Master:
    """AXI master with valid held until ready; W beats follow AW issue order."""

    def __init__(self, rng, bb, ids, regions, max_beats, p_ar, p_aw, p_rr, p_br, wide):
        self.rng, self.bb, self.ids = rng, bb, ids
        self.ro, self.wr = regions
        self.max_beats, self.p_ar, self.p_aw, self.p_rr, self.p_br = max_beats, p_ar, p_aw, p_rr, p_br
        self.wide = wide
        self.ar = self.aw = None
        self.wq: deque = deque()          # [addr, beats_left, data list]
        self.w = None
        self.rready = self.bready = False
        self.writes: list = []            # (addr, bytes, strb) in issue order
        self.reads = 0
        self.r_expect: deque = deque()    # (addr, beats) per burst, in issue order (single ID 0
        self.r_seen = 0                   # on the DDR side keeps them in order)

    def plan(self, step):
        r = self.rng
        if self.ar is None and step and r.random() < self.p_ar:
            addr, beats = _burst(r, self.ro, self.bb, self.max_beats)
            if self.wide and r.random() < 0.3:
                addr += r.randrange(0, 64)     # PCIS: byte address, mux aligns it
            self.ar = (r.choice(self.ids), addr, beats - 1)
        if self.aw is None and step and r.random() < self.p_aw:
            addr, beats = _burst(r, self.wr, self.bb, self.max_beats)
            data = [r.getrandbits(8 * self.bb) for _ in range(beats)]
            strb = [r.getrandbits(self.bb) if r.random() < 0.2 else (1 << self.bb) - 1
                    for _ in range(beats)]
            self.aw = (r.choice(self.ids), addr, beats - 1, data, strb)
        if self.w is None and self.wq:
            self.w = self.wq[0]
        self.rready = r.random() < self.p_rr
        self.bready = r.random() < self.p_br

    def w_beat(self):
        if not self.w:
            return None
        addr, k, data, strb = self.w
        return data[k], strb[k], k == len(data) - 1

    def fired(self, ar, aw, w):
        if ar:
            _, addr, ln = self.ar
            self.r_expect.append((addr - addr % self.bb if not self.wide else addr - addr % DDR_BEAT,
                                  ln + 1))
            self.ar = None
        if aw:
            _, addr, ln, data, strb = self.aw
            self.wq.append([addr, 0, data, strb])
            for k in range(ln + 1):
                self.writes.append((addr + k * self.bb, data[k], strb[k]))
            self.aw = None
        if w:
            self.w[1] += 1
            if self.w[1] == len(self.w[2]):
                self.wq.popleft()
            self.w = None


def _mask(strb: int) -> int:
    return sum(0xFF << (8 * k) for k in range(strb.bit_length()) if (strb >> k) & 1)


def _rd(d, name):
    return int(getattr(d, name).value)


@cocotb.test()
async def lockstep(dut):
    nw = simlib.param("NW", 128)
    bb = nw // 8
    cycles = int(os.environ.get("PULSAR_LOCKSTEP_CYCLES", "20000"))
    rng = random.Random(simlib.seed_from_env())
    init = bytearray(rng.getrandbits(8) for _ in range(MEM))
    rtl_ddr = _IdDetAxiMem(TIMING, DDR_BEAT, bytearray(init))
    model = F2Path(TIMING, bb, bytearray(init))
    pm = Master(rng, bb, [0, 1], (RO, P_W), 64, 0.15, 0.08, 0.8, 0.7, wide=False)
    hm = Master(rng, DDR_BEAT, [0x20, 0x01, 0xBEEF], (RO, H_W), 8, 0.02, 0.02, 0.6, 0.6,
                wide=True)

    Clock(dut.clk_i, 4, unit="ns").start(start_high=False)
    d = dut
    for name in ["p_arvalid", "p_awvalid", "p_wvalid", "p_rready", "p_bready", "h_arvalid",
                 "h_awvalid", "h_wvalid", "h_rready", "h_bready"]:
        getattr(d, name).value = 0
    d.rst_i.value = 1
    await ClockCycles(d.clk_i, 3)
    d.rst_i.value = 0

    def drive_ddr():
        o = rtl_ddr.outputs()
        d.ddr_arready.value = 1
        d.ddr_awready.value = 1
        d.ddr_wready.value = int(o.wready)
        d.ddr_rvalid.value = int(o.rvalid)
        d.ddr_rid.value = o.rid
        d.ddr_rdata.value = o.rdata
        d.ddr_rresp.value = 0
        d.ddr_rlast.value = int(o.rlast)
        d.ddr_bvalid.value = int(o.bvalid)
        d.ddr_bid.value = o.bid
        d.ddr_bresp.value = 0

    drive_ddr()
    mism = 0
    switches = [0, 0]
    own = (0, 0)
    for c in range(cycles):
        await FallingEdge(d.clk_i)
        step = c < cycles - 3000          # last cycles: drain, no new requests
        # ---------------- RTL outputs vs model outputs
        mo, ho, do = model.outputs(), model.pcis_outputs(), model.ddr_outputs()
        got = {"p_arready": _rd(d, "p_arready"), "p_awready": _rd(d, "p_awready"),
               "p_wready": _rd(d, "p_wready"), "p_rvalid": _rd(d, "p_rvalid"),
               "p_bvalid": _rd(d, "p_bvalid"), "h_arready": _rd(d, "h_arready"),
               "h_awready": _rd(d, "h_awready"), "h_wready": _rd(d, "h_wready"),
               "h_rvalid": _rd(d, "h_rvalid"), "h_bvalid": _rd(d, "h_bvalid"),
               "ddr_arvalid": _rd(d, "ddr_arvalid"), "ddr_awvalid": _rd(d, "ddr_awvalid"),
               "ddr_wvalid": _rd(d, "ddr_wvalid"), "ddr_rready": _rd(d, "ddr_rready"),
               "ddr_bready": _rd(d, "ddr_bready")}
        exp = {"p_arready": mo.arready, "p_awready": mo.awready, "p_wready": mo.wready,
               "p_rvalid": mo.rvalid, "p_bvalid": mo.bvalid, "h_arready": ho["arready"],
               "h_awready": ho["awready"], "h_wready": ho["wready"], "h_rvalid": ho["rvalid"],
               "h_bvalid": ho["bvalid"], "ddr_arvalid": do["arvalid"],
               "ddr_awvalid": do["awvalid"], "ddr_wvalid": do["wvalid"],
               "ddr_rready": do["rready"], "ddr_bready": do["bready"]}
        if mo.rvalid:
            got.update(p_r=(_rd(d, "p_rid"), _rd(d, "p_rdata"), _rd(d, "p_rlast")))
            exp.update(p_r=(mo.rid, mo.rdata, int(mo.rlast)))
        if mo.bvalid:
            got.update(p_bid=_rd(d, "p_bid"))
            exp.update(p_bid=mo.bid)
        if ho["rvalid"]:
            got.update(h_r=(_rd(d, "h_rid"), _rd(d, "h_rdata"), _rd(d, "h_rlast")))
            exp.update(h_r=(ho["rid"], ho["rdata"], int(ho["rlast"])))
        if ho["bvalid"]:
            got.update(h_bid=_rd(d, "h_bid"))
            exp.update(h_bid=ho["bid"])
        if do["arvalid"]:
            got.update(ddr_ar=(_rd(d, "ddr_arid"), _rd(d, "ddr_araddr"), _rd(d, "ddr_arlen")))
            exp.update(ddr_ar=do["ar"])
        if do["awvalid"]:
            got.update(ddr_aw=(_rd(d, "ddr_awid"), _rd(d, "ddr_awaddr"), _rd(d, "ddr_awlen")))
            exp.update(ddr_aw=do["aw"])
        if do["wvalid"]:
            # data compared under WSTRB (lanes without strobe are don't-care; the RTL's
            # packing register is not reset)
            mw, ms, ml = (int(x) for x in do["w"])
            rs = _rd(d, "ddr_wstrb")
            got.update(ddr_w=(_rd(d, "ddr_wdata") & _mask(rs), rs, _rd(d, "ddr_wlast")))
            exp.update(ddr_w=(mw & _mask(ms), ms, ml))
        exp = {k: (int(v) if isinstance(v, bool) else v) for k, v in exp.items()}
        if got != exp:
            diff = {k: (got[k], exp[k]) for k in exp if got[k] != exp[k]}
            dut._log.error("cycle %d: RTL != model: %s", c, diff)
            mism += 1
            assert mism < 5, "RTL and model diverge"

        # ---------------- masters plan this cycle and drive
        pm.plan(step)
        hm.plan(step)
        m = AxiMasterSignals(rready=pm.rready, bready=pm.bready)
        if pm.ar:
            m.arvalid, (m.arid, m.araddr, m.arlen) = True, pm.ar
        if pm.aw:
            m.awvalid, (m.awid, m.awaddr, m.awlen) = True, pm.aw[:3]
        wb = pm.w_beat()
        if wb:
            m.wvalid, (m.wdata, m.wstrb, m.wlast) = True, wb
        pc = PcisSignals(rready=hm.rready, bready=hm.bready)
        if hm.ar:
            pc.arvalid, (pc.arid, pc.araddr, pc.arlen) = True, hm.ar
        if hm.aw:
            pc.awvalid, (pc.awid, pc.awaddr, pc.awlen) = True, hm.aw[:3]
        hb = hm.w_beat()
        if hb:
            pc.wvalid, (pc.wdata, pc.wstrb, pc.wlast) = True, hb
        for pre, s in (("p", m), ("h", pc)):
            getattr(d, f"{pre}_arvalid").value = int(s.arvalid)
            getattr(d, f"{pre}_arid").value = s.arid
            getattr(d, f"{pre}_araddr").value = s.araddr
            getattr(d, f"{pre}_arlen").value = s.arlen
            getattr(d, f"{pre}_awvalid").value = int(s.awvalid)
            getattr(d, f"{pre}_awid").value = s.awid
            getattr(d, f"{pre}_awaddr").value = s.awaddr
            getattr(d, f"{pre}_awlen").value = s.awlen
            getattr(d, f"{pre}_wvalid").value = int(s.wvalid)
            getattr(d, f"{pre}_wdata").value = s.wdata
            getattr(d, f"{pre}_wstrb").value = s.wstrb
            getattr(d, f"{pre}_wlast").value = int(s.wlast)
            getattr(d, f"{pre}_rready").value = int(s.rready)
            getattr(d, f"{pre}_bready").value = int(s.bready)
        ddr_m = AxiMasterSignals(
            arvalid=bool(_rd(d, "ddr_arvalid")), arid=_rd(d, "ddr_arid"),
            araddr=_rd(d, "ddr_araddr"), arlen=_rd(d, "ddr_arlen"),
            rready=bool(_rd(d, "ddr_rready")), awvalid=bool(_rd(d, "ddr_awvalid")),
            awid=_rd(d, "ddr_awid"), awaddr=_rd(d, "ddr_awaddr"), awlen=_rd(d, "ddr_awlen"),
            wvalid=bool(_rd(d, "ddr_wvalid")), wdata=_rd(d, "ddr_wdata"),
            wstrb=_rd(d, "ddr_wstrb"), wlast=bool(_rd(d, "ddr_wlast")),
            bready=bool(_rd(d, "ddr_bready")))

        # read-data check (the region is never written)
        for mst, valid, rdata, beat in ((pm, mo.rvalid, mo.rdata, bb),
                                        (hm, ho["rvalid"], ho["rdata"], DDR_BEAT)):
            if valid and mst.rready:
                addr, beats = mst.r_expect[0]
                want = int.from_bytes(init[addr + mst.r_seen * beat:
                                           addr + (mst.r_seen + 1) * beat], "little")
                assert rdata == want, f"read data at {addr + mst.r_seen * beat:#x} wrong"
                mst.r_seen += 1
                if mst.r_seen == beats:
                    mst.r_expect.popleft()
                    mst.r_seen = 0
                mst.reads += 1

        # ---------------- edge
        await RisingEdge(d.clk_i)
        pm.fired(m.arvalid and mo.arready, m.awvalid and mo.awready, m.wvalid and mo.wready)
        hm.fired(pc.arvalid and ho["arready"], pc.awvalid and ho["awready"],
                 pc.wvalid and ho["wready"])
        model.edge(m, pc)
        rtl_ddr.edge(ddr_m)
        switches[0] += model.r_own != own[0]
        switches[1] += model.w_own != own[1]
        own = (model.r_own, model.w_own)
        drive_ddr()

    assert mism == 0, f"{mism} cycles where RTL and model differ"
    # ---------------- end state: everything drained, memories equal and as written
    assert not pm.wq and not hm.wq and not pm.r_expect and not hm.r_expect, "traffic not drained"
    assert rtl_ddr.data == model.ddr.data, "DDR contents of RTL and model differ"
    ref = bytearray(init)
    for mst, beat in ((pm, bb), (hm, DDR_BEAT)):
        for addr, data, strb in mst.writes:
            base = addr - addr % beat
            for k in range(beat):
                if (strb >> k) & 1:
                    ref[base + k] = (data >> (8 * k)) & 0xFF
    assert rtl_ddr.data == ref, "DDR contents differ from the masters' writes"
    dut._log.info("NW=%d: %d cycles in lock-step, %d PULSAR / %d PCIS read beats, %d / %d "
                  "write beats, owner changes: read %d, write %d", nw, cycles, pm.reads,
                  hm.reads, len(pm.writes), len(hm.writes), *switches)
    assert min(switches) > 10, "owner switching not exercised"


@pytest.mark.parametrize("nw", [128, 256, 512])
def test_f2_path(nw):
    simlib.run("pulsar_f2_path", "test_f2_path", {"NW": nw}, block="aws_f2_path",
               filelist=simlib.ROOT / "fpga" / "aws_f2" / "cl_core.f")
