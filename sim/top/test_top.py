# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""pulsar_top end-to-end: programs from the Python assembler run on the RTL with a
deterministic AXI4 memory model and are checked three ways:

  * the final DRAM image must equal pulsar.golden.machine byte for byte
    (catches wrong data *and* stray writes);
  * the layer output must equal an independent NumPy reference (explicit im2col);
  * the cycle count and queue traces must equal the static prediction.

cocotb tests:
  csr_id            ID register, START ignored while busy, DONE W1C, IRQ
  gemm_layers       tiled GEMM + post-processing (none / relu / GELU LUT)
  conv_layers       3x3 s1, 3x3 s2, 1x1, 5x5 s2 p2 convolutions, single and double buffered
  act_standalone    GEMM into ACC, then ACT (separate instruction) with the LUT
  pool_ops          POOL max / sum, to OBUF and to ACC (+ ACT), interleaved with GEMMs
  dma_boundaries    LOAD/STORE segments straddling 4 KiB boundaries (identity GEMM)
  throttled_dram    conv with 20-cycle read latency and 25 % DRAM throughput
  perf_conv         KV260-like layer, nbuf 1 vs 2 x DRAM throughput; writes perf.json
  network_random    compiled multi-layer network: per-layer latency predicted vs measured
  network_residual  ResNet-shaped random DAG (max pool, residual adds, GAP, FC), stage 7
  network_mnist     MNIST CNN from ONNX (if built locally): logits, cycles per layer
  resnet_layers     three ResNet-18 convolutions (if built locally, N = 16), exact latency
  resnet18_full     the whole ResNet-18 as one program (opt-in: RESNET18_FULL=1, N = 16)
  ddr_wcet          KV260 DDR model at random refresh phases: exact, and <= latency bound
  mnist_latency     MNIST back to back on DDR for the latency histogram (opt-in)
  gemv_bandwidth    batch-1 FC 64N x 64N: DDR utilization
  wfmt_layers       packed weights (W_PACK builds, ADR-0024): every format on GEMM and
                    convolution, random codes with corner values, shifts and codebooks

Every run also checks determinism: all 10 CSR performance counters and the cycle of
every queue pop must equal the prediction of pulsar.perf.cyclesim (ADR-0011).
"""
from __future__ import annotations

import json
import os
from dataclasses import replace

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge
from cocotbext.axi import AxiLiteBus, AxiLiteMaster

import simlib
from pulsar import wfmt
from pulsar.compiler.backend import compile_network
from pulsar.compiler.layers import ConvSpec, LayerProgram, conv_program, gemm_program
from pulsar.compiler.reference import network_reference
from pulsar.config import PulsarConfig
from pulsar.golden.machine import Machine
from pulsar.golden.postproc import gelu_lut
from pulsar.isa.encoding import (Act, Buf, End, Gemm, Load, Pool, Program, Queue, Store, Sync,
                                 encode)
from pulsar.perf.axi_mem import AxiMasterSignals, DetAxiMem, MemTiming
from pulsar.perf.cyclesim import simulate

CSR_CTRL, CSR_STATUS, CSR_PROG, CSR_ID = 0x00, 0x04, 0x08, 0x0C
CSR_TOKEN, CSR_POS, CSR_NEXT = 0x40, 0x44, 0x48
COUNTERS = ["cycles", "array_rows", "array_wait_data", "array_wait_drain", "array_starve",
            "dma_busy", "dma_wait_sync", "insns", "prologue", "array_wait_data_steady"]


def cfg_from_env() -> PulsarConfig:
    return PulsarConfig(n=simlib.param("N", 16), axi_w=simlib.param("AXI_DATA_W", 128),
                        wbuf_rows=simlib.param("WBUF_ROWS", 1024),
                        abuf_rows=simlib.param("ABUF_ROWS", 4096),
                        acc_rows=simlib.param("ACC_ROWS", 1024),
                        pbuf_rows=simlib.param("PBUF_ROWS", 192),
                        dma_outstanding=simlib.param("DMA_MAX_OUT", 4),
                        rq_lanes=(0 if simlib.param("RQ_LANES", 0) in (0, simlib.param("N", 16))
                                  else simlib.param("RQ_LANES", 0)),
                        w_pack=bool(simlib.param("W_PACK", 0)),
                        w_aff=bool(simlib.param("W_AFF", 0)), w_zp=bool(simlib.param("W_ZP", 0)),
                        tfm=bool(simlib.param("TFM", 0)), kv_rows=simlib.param("KV_ROWS", 65536),
                        kv_lat=simlib.param("KV_LAT", 3), w_par=simlib.param("W_PAR", 1), amax_par=simlib.param("AMAX_PAR", 1))


class TopTB:
    """pulsar_top with a deterministic AXI memory (pulsar.perf.axi_mem, the same model
    the cycle predictor uses) and an AXI4-Lite master for the CSRs."""

    def __init__(self, dut):
        self.dut = dut
        self.cfg = cfg_from_env()
        self.rng = np.random.default_rng(simlib.seed_from_env())
        self.timing = MemTiming()
        self.mem = None
        self.tfm = {"token": 0, "pos": 0}      # host registers and shape of the transformer unit

    async def start(self, dram_size: int, timing: MemTiming | None = None):
        d = self.dut
        Clock(d.clk_i, 10, unit="ns").start(start_high=False)
        self.dram_size = dram_size
        self.axil = AxiLiteMaster(AxiLiteBus.from_prefix(d, "s_axil"), d.clk_i, d.rst_i)
        self.set_timing(timing or MemTiming())
        self._drive(self.mem.outputs())
        d.rst_i.value = 1
        await ClockCycles(d.clk_i, 4)
        d.rst_i.value = 0
        await ClockCycles(d.clk_i, 2)
        self.bursts = {"ar": 0, "aw": 0}
        self.trace = {"busy": 0, "dma": [], "cmp": []}
        cocotb.start_soon(self._axi_mem())

    def set_timing(self, timing: MemTiming):
        """Change the memory timing between programs (keeps the DRAM contents)."""
        data = self.mem.data if self.mem else bytearray(self.dram_size)
        self.timing = timing
        self.mem = DetAxiMem(timing, self.cfg.beat_bytes, data)

    def _drive(self, o):
        d = self.dut
        d.m_axi_arready.value = int(o.arready)
        d.m_axi_awready.value = int(o.awready)
        d.m_axi_rvalid.value = int(o.rvalid)
        d.m_axi_rid.value = o.rid
        d.m_axi_rdata.value = o.rdata
        d.m_axi_rlast.value = int(o.rlast)
        d.m_axi_rresp.value = 0
        d.m_axi_wready.value = int(o.wready)
        d.m_axi_bvalid.value = int(o.bvalid)
        d.m_axi_bid.value = 0
        d.m_axi_bresp.value = 0

    async def _axi_mem(self):
        """Sample the master mid-cycle, apply the edge, drive the next cycle's outputs.
        Also checks AXI rules the model does not enforce and records the queue-pop trace."""
        d, bb = self.dut, self.cfg.beat_bytes
        size = bb.bit_length() - 1
        v = lambda s: int(getattr(d, s).value)  # noqa: E731
        while True:
            await FallingEdge(d.clk_i)
            m = AxiMasterSignals(
                arvalid=bool(v("m_axi_arvalid")), arid=v("m_axi_arid"), araddr=v("m_axi_araddr"),
                arlen=v("m_axi_arlen"), rready=bool(v("m_axi_rready")),
                awvalid=bool(v("m_axi_awvalid")), awaddr=v("m_axi_awaddr"),
                awlen=v("m_axi_awlen"), wvalid=bool(v("m_axi_wvalid")),
                wdata=v("m_axi_wdata"), wstrb=v("m_axi_wstrb"), bready=bool(v("m_axi_bready")))
            for ch in ("ar", "aw"):
                if getattr(m, f"{ch}valid"):
                    addr, beats = getattr(m, f"{ch}addr"), getattr(m, f"{ch}len") + 1
                    assert v(f"m_axi_{ch}size") == size and v(f"m_axi_{ch}burst") == 1
                    assert addr % bb == 0, f"{ch} unaligned {addr:#x}"
                    assert addr // 4096 == (addr + beats * bb - 1) // 4096, \
                        f"{ch} burst {addr:#x}+{beats} beats crosses 4 KiB"
                    self.bursts[ch] += 1
            if v("u_fetch.run_q"):
                if self.trace["start"] is None:
                    self.trace["start"] = self.mem.cycle
                self.trace["busy"] += 1
                t = self.trace["busy"]
                if v("u_dmaq_exec.q_pop_o"):
                    self.trace["dma"].append(t)
                if v("u_compute.q_pop_o"):
                    self.trace["cmp"].append(t)
            await RisingEdge(d.clk_i)
            self.mem.edge(m)
            self._drive(self.mem.outputs())

    async def run_raw(self, image: np.ndarray, words: list[int], prog_addr: int,
                      timeout_cycles: int = 20_000_000):
        """Run a DRAM image whose program starts at prog_addr. Checks that every CSR
        counter and both queue traces equal the static prediction; returns
        (perf, final DRAM, prediction, measured trace)."""
        data = self.mem.data
        data[:len(image)] = bytes(np.asarray(image, np.uint8))
        # Fresh memory state (no open rows, nothing pending); keep the cycle counter so
        # the refresh phase can be aligned with the program start below.
        self.mem = DetAxiMem(self.timing, self.cfg.beat_bytes, data, cycle=self.mem.cycle)
        self.trace = {"busy": 0, "dma": [], "cmp": [], "start": None}
        await self.axil.write_dword(CSR_PROG, prog_addr)
        await self.axil.write_dword(CSR_CTRL, 0b11)  # start + irq enable
        for _ in range(timeout_cycles // 64):
            await ClockCycles(self.dut.clk_i, 64)
            if int(self.dut.irq_o.value):
                break
        else:
            raise AssertionError("program did not finish")
        status = await self.axil.read_dword(CSR_STATUS)
        assert status & 0b110 == 0b010, f"STATUS {status:#x}"
        perf = {name: await self.axil.read_dword(0x10 + 4 * i) for i, name in enumerate(COUNTERS)}
        await self.axil.write_dword(CSR_STATUS, 0b010)  # clear DONE

        # The model starts counting at the first busy cycle; align the refresh phase.
        t = self.timing
        if t.t_refi:
            t = replace(t, refresh_phase=(t.refresh_phase + self.trace["start"]) % t.t_refi)
        predicted = simulate(words, self.cfg, t, prog_addr, tfm=self.tfm)
        # Determinism: the compiler-side model predicted every counter and every queue pop.
        assert perf == predicted.counters, f"measured {perf} != predicted {predicted.counters}"
        assert self.trace["dma"] == [t for t, _ in predicted.dma_pops], "DMA-queue trace differs"
        assert self.trace["cmp"] == [t for t, _ in predicted.cmp_pops], "compute-queue trace differs"
        dram = np.frombuffer(bytes(self.mem.data[:len(image)]), np.uint8)
        return perf, dram, predicted, dict(self.trace)

    async def run_program(self, lp: LayerProgram) -> dict:
        img = lp.dram
        prog = lp.program.to_bytes()
        p_addr = img.alloc(len(prog) + 16 * 8)  # + prefetch overrun after END
        img.put(p_addr, prog)
        perf, dram, _, _ = await self.run_raw(img.data, [encode(i) for i in lp.program], p_addr)
        golden = Machine(self.cfg, img.data).run(lp.program).dram
        diff = np.nonzero(dram != golden)[0]
        assert len(diff) == 0, f"{len(diff)} DRAM bytes differ from golden, first at {diff[0]:#x}"
        assert np.array_equal(lp.output(dram), lp.expected), "output differs from NumPy reference"
        return perf

    async def run_compiled(self, cm, xq: np.ndarray, label: str = ""):
        """Run a compiled network on one input; compare every layer's output tensor with
        the independent NumPy reference and the DRAM image with the golden machine.
        Returns per-layer predicted and measured cycles."""
        image = cm.image_with_input(xq)
        perf, dram, pred, trace = await self.run_raw(image, cm.words, cm.prog_addr)
        golden = Machine(self.cfg, image).run(cm.program).dram
        diff = np.nonzero(dram != golden)[0]
        assert len(diff) == 0, f"{len(diff)} DRAM bytes differ from golden"
        ref = network_reference(cm.net, xq, keep=True)
        for k, p in enumerate(cm.plans):
            assert np.array_equal(cm.read_tensor(dram, p.yout), ref[k]), f"layer {p.layer.name}"
        # Per-layer latency: cycle at which the layer's last STORE retired.
        pos = {idx: k for k, (_, idx) in enumerate(pred.dma_pops)}
        done_meas = [trace["dma"][pos[p.last_store]] for p in cm.plans]
        done_pred = [dict((i, t) for t, i in pred.dma_pops)[p.last_store] for p in cm.plans]
        rows = []
        for k, p in enumerate(cm.plans):
            pm = done_pred[k] - (done_pred[k - 1] if k else 0)
            mm = done_meas[k] - (done_meas[k - 1] if k else 0)
            rows.append({"layer": p.layer.name, "predicted": pm, "measured": mm})
            self.dut._log.info("%s %-12s predicted %7d  measured %7d", label, p.layer.name, pm, mm)
        self.dut._log.info("%s network total: predicted %d, measured %d", label,
                           pred.counters["cycles"], perf["cycles"])
        return perf, rows, dram


def report(dut, name: str, perf: dict, macs: int | None = None):
    c = perf["cycles"]
    dut._log.info("%s: %d cycles, rows %.1f%%, wait-data %.1f%% (steady %.1f%%, prologue "
                  "%d cyc), drain %.1f%%, starve %.1f%%%s",
                  name, c, 100 * perf["array_rows"] / c, 100 * perf["array_wait_data"] / c,
                  100 * perf["array_wait_data_steady"] / c, perf["prologue"],
                  100 * perf["array_wait_drain"] / c, 100 * perf["array_starve"] / c,
                  f", {macs / c:.1f} MAC/cycle" if macs else "")


def rand_conv(tb, spec: ConvSpec, **kw) -> LayerProgram:
    r = tb.rng
    x = r.integers(-128, 128, (spec.h, spec.w, spec.c_in))
    wt = r.integers(-128, 128, (spec.kh, spec.kw, spec.c_in, spec.c_out))
    bias = r.integers(-30000, 30000, spec.c_out)
    scale = r.uniform(1e-5, 6e-5, spec.c_out)
    return conv_program(tb.cfg, x, wt, bias, scale, spec, **kw)


@cocotb.test()
async def csr_id(dut):
    tb = TopTB(dut)
    await tb.start(1 << 16)
    ident = await tb.axil.read_dword(CSR_ID)
    assert ident >> 16 == 0x5053 and ident & 0xFF == tb.cfg.n
    lp = LayerProgram(Program([End()]), __import__("pulsar.compiler.layers", fromlist=["x"])
                      .DramImage(1 << 16), 0, np.zeros(0, np.uint8))
    perf = await tb.run_program(lp)
    assert perf["insns"] == 0 and perf["cycles"] > 0
    assert not int(dut.irq_o.value)  # DONE cleared -> IRQ low


@cocotb.test()
async def gemm_layers(dut):
    tb = TopTB(dut)
    n, r = tb.cfg.n, tb.rng
    await tb.start(1 << 20)
    for func in ("none", "relu", "lut"):
        m, k, p = 19, 2 * n + 3, 2 * n - 1
        lut = gelu_lut(0.05, 0, 0.04, 2) if func == "lut" else None
        lp = gemm_program(tb.cfg, r.integers(-128, 128, (m, k)), r.integers(-128, 128, (k, p)),
                          r.integers(-9000, 9000, p), r.uniform(1e-4, 8e-4, p), zp_out=2,
                          func=func, lut=lut)
        report(dut, f"gemm {m}x{k}x{p} {func}", await tb.run_program(lp))


@cocotb.test()
async def conv_layers(dut):
    tb = TopTB(dut)
    n = tb.cfg.n
    await tb.start(1 << 22)
    for spec, nbuf in [(ConvSpec(9, 8, n + 2, n + 1, 3, 3, 1, 1), 2),
                       (ConvSpec(9, 8, n + 2, n + 1, 3, 3, 1, 1), 1),
                       (ConvSpec(11, 9, n, n, 3, 3, 2, 1), 2),
                       (ConvSpec(6, 7, 2 * n, n, 1, 1, 1, 0), 2),
                       (ConvSpec(9, 9, 3, n, 5, 5, 2, 2), 2)]:
        lp = rand_conv(tb, spec, zp_a=-3, zp_out=4, func="relu", tile_h=2, nbuf=nbuf)
        perf = await tb.run_program(lp)
        report(dut, f"conv {spec} nbuf={nbuf} tiles={lp.meta['tiles']}", perf,
               lp.meta["macs_issued"])


@cocotb.test()
async def act_standalone(dut):
    tb = TopTB(dut)
    cfg, n, r = tb.cfg, tb.cfg.n, tb.rng
    await tb.start(1 << 20)
    # Reuse the GEMM generator for layout and parameters, then rewrite the compute part
    # as GEMM (no act) into ACC + a separate ACT instruction.
    m, k = 23, n
    lut = gelu_lut(0.05, 0, 0.04, 0)
    lp = gemm_program(cfg, r.integers(-128, 128, (m, k)), r.integers(-128, 128, (k, n)),
                      r.integers(-5000, 5000, n), r.uniform(1e-4, 6e-4, n), func="lut", lut=lut)
    prog = Program()
    for i in lp.program:
        if isinstance(i, Gemm):
            prog.append(Gemm(i.w_addr, i.a_base, i.acc_addr, i.m, acc=i.acc, act=False))
            prog.append(Act(acc_addr=i.acc_addr, m=i.m, p_addr=i.p_addr))
        else:
            prog.append(i)
    lp.program = prog
    report(dut, "gemm + ACT", await tb.run_program(lp))


@cocotb.test()
async def pool_ops(dut):
    """POOL (ADR-0017) on a random 10x10 activation tile: max 3x3 s2 and 1x1 through
    post-processing, sum 2x2 s2 into ACC + ACT, sum 8x1, GEMMs before and after."""
    from pulsar.compiler.layers import DramImage, _params_rows, _rows_to_beats, _w_beats
    from pulsar.golden.postproc import requant
    tb = TopTB(dut)
    n, bb, r = tb.cfg.n, tb.cfg.beat_bytes, tb.rng
    await tb.start(1 << 16)
    img = DramImage(1 << 16)
    a = r.integers(-128, 128, (100, n))                       # 10 x 10 pixels
    w = r.integers(-128, 128, (n, n))
    prm = [(r.integers(-500, 500, n), r.integers(1 << 22, 1 << 24, n), r.integers(20, 26, n),
            r.integers(-20, 20, n), r.integers(0, 2, n)) for _ in range(2)]
    a_addr = img.alloc(100 * bb)
    img.put(a_addr, _rows_to_beats(a, bb))
    wr = tb.cfg.tile_rows(0)                                  # WBUF rows of an INT8 tile
    w_addr = img.alloc(wr * bb)
    img.put(w_addr, _w_beats(tb.cfg, w))
    p_addr = img.alloc(6 * 4 * n)
    img.put(p_addr, np.concatenate([_params_rows(tb.cfg, *q) for q in prm]))
    out_addr = img.alloc(128 * bb)
    pp = lambda acc, k: requant(acc, *prm[k])                 # noqa: E731
    exp = np.zeros((128, n), np.int64)
    grid = a.reshape(10, 10, n)
    exp[0:16] = pp(np.stack([grid[2 * y:2 * y + 3, 2 * x:2 * x + 3].max(axis=(0, 1))
                             for y in range(4) for x in range(4)]), 0)
    exp[32:57] = pp(np.stack([grid[2 * y:2 * y + 2, 2 * x:2 * x + 2].sum(axis=(0, 1))
                              for y in range(5) for x in range(5)]), 1)
    exp[64:80] = pp(a[0:16] @ w, 0)
    exp[96:106] = pp(a[10:20], 1)
    exp[112:122] = pp(np.stack([grid[y, 2:10].sum(axis=0) for y in range(10)]), 0)
    prog = Program([
        Load(Buf.W, 0, w_addr, seg_rows=wr), Load(Buf.A, 0, a_addr, seg_rows=100),
        Load(Buf.P, 0, p_addr, seg_rows=6),
        Sync(Queue.DMA, signal=True, chan=0), Sync(Queue.COMPUTE, wait=True, chan=0),
        Gemm(w_addr=0, a_base=50, acc_addr=80, m=8, act=True, p_addr=3),
        Pool(a_base=0, acc_addr=0, m_x=4, m_y=4, a_stride_x=2, a_stride_y=20, k_x=3, k_y=3,
             tap_dy=10, act=True, p_addr=0),
        Gemm(w_addr=0, a_base=0, acc_addr=64, m=16, act=True, p_addr=0),
        Pool(a_base=0, acc_addr=32, m_x=5, m_y=5, a_stride_x=2, a_stride_y=20, k_x=2, k_y=2,
             tap_dy=10, sum=True, act=False),
        Act(acc_addr=32, m=25, p_addr=3),
        Pool(a_base=10, acc_addr=96, m_x=10, act=True, p_addr=3),
        Pool(a_base=2, acc_addr=112, m_x=1, m_y=10, a_stride_y=10, k_x=8, sum=True, act=True),
        Sync(Queue.COMPUTE, signal=True, chan=0), Sync(Queue.DMA, wait=True, chan=0),
        Store(0, out_addr, seg_rows=16), Store(32, out_addr + 32 * bb, seg_rows=25),
        Store(64, out_addr + 64 * bb, seg_rows=16), Store(96, out_addr + 96 * bb, seg_rows=10),
        Store(112, out_addr + 112 * bb, seg_rows=10), End()])
    expected = np.zeros(128 * bb, np.uint8)
    for lo, hi in ((0, 16), (32, 57), (64, 80), (96, 106), (112, 122)):
        expected[lo * bb:hi * bb] = _rows_to_beats(exp[lo:hi], bb)
    lp = LayerProgram(prog, img, out_addr, expected)
    perf = await tb.run_program(lp)
    report(dut, "pool_ops", perf)


@cocotb.test()
async def dma_boundaries(dut):
    """LOAD / STORE segments that straddle 4 KiB boundaries (split by the DMA), passed
    through an identity GEMM: output rows must equal input rows."""
    from pulsar.compiler.layers import DramImage, _params_rows, _rows_to_beats, _w_beats
    tb = TopTB(dut)
    cfg, n, bb = tb.cfg, tb.cfg.n, tb.cfg.beat_bytes
    await tb.start(1 << 16)
    for trial in range(3):
        img = DramImage(1 << 16)
        rows = min(cfg.acc_rows, 3 * 32 + 7)          # > 3 maximum bursts
        a = tb.rng.integers(-128, 128, (rows, n))
        half = rows // 2
        src0 = 2 * 4096 - (5 + trial) * bb             # segment 0 crosses 8 KiB
        stride = 4096 + 3 * bb                         # segment 1 crosses 12 KiB
        img.put(src0, _rows_to_beats(a[:half], bb))
        img.put(src0 + stride, _rows_to_beats(a[half:2 * half], bb))
        img.put(0, _w_beats(cfg, np.eye(n, dtype=np.int64)))
        img.put(1024, _params_rows(cfg, np.zeros(n), np.full(n, 1 << 23), np.full(n, 23),
                                   np.zeros(n), 0))
        dst = 5 * 4096 - (9 + trial) * bb
        img.top = 8 * 4096                             # 64-byte beats: the output ends past 6 pages
        prog = Program([
            Load(Buf.W, 0, 0, seg_rows=cfg.tile_rows(0)), Load(Buf.P, 0, 1024, seg_rows=3),
            Load(Buf.A, 0, src0, seg_count=2, seg_rows=half, dram_stride=stride),
            Sync(Queue.DMA, signal=True), Sync(Queue.COMPUTE, wait=True),
            Gemm(w_addr=0, a_base=0, acc_addr=0, m=2 * half, act=True, p_addr=0),
            Sync(Queue.COMPUTE, signal=True), Sync(Queue.DMA, wait=True),
            Store(0, dst, seg_rows=2 * half), End()])
        lp = LayerProgram(prog, img, dst, _rows_to_beats(a[:2 * half], bb))
        await tb.run_program(lp)
    assert tb.bursts["ar"] > 0 and tb.bursts["aw"] > 0


@cocotb.test()
async def throttled_dram(dut):
    tb = TopTB(dut)
    n = tb.cfg.n
    await tb.start(1 << 22)
    tb.set_timing(MemTiming(rd_latency=20, rd_gap=4, wr_gap=4, b_latency=10))
    lp = rand_conv(tb, ConvSpec(10, 8, n, n, 3, 3, 1, 1), zp_a=1, func="relu", tile_h=3)
    report(dut, "conv @25% DRAM", await tb.run_program(lp))


@cocotb.test()
async def perf_conv(dut):
    """Fraction of cycles the array waits for data: single vs double buffering."""
    tb = TopTB(dut)
    n = tb.cfg.n
    await tb.start(1 << 23)
    spec = ConvSpec(h=16, w=16, c_in=2 * n, c_out=2 * n, kh=3, kw=3, stride=1, pad=1)
    x = tb.rng.integers(-128, 128, (spec.h, spec.w, spec.c_in))
    wt = tb.rng.integers(-128, 128, (3, 3, spec.c_in, spec.c_out))
    bias = tb.rng.integers(-30000, 30000, spec.c_out)
    scale = tb.rng.uniform(1e-5, 4e-5, spec.c_out)
    results = []
    for duty in (1.0, 0.5, 0.25):
        gap = round(1 / duty)
        tb.set_timing(MemTiming(rd_latency=8, rd_gap=gap, wr_gap=gap, b_latency=4))
        for nbuf in (1, 2):
            lp = conv_program(tb.cfg, x, wt, bias, scale, spec, func="relu", tile_h=4, nbuf=nbuf)
            perf = await tb.run_program(lp)
            report(dut, f"perf duty={duty} nbuf={nbuf}", perf, lp.meta["macs_issued"])
            results.append({"N": n, "axi_w": tb.cfg.axi_w, "dram_duty": duty, "nbuf": nbuf,
                            "layer": f"{spec.h}x{spec.w}x{spec.c_in}->{spec.c_out} k3 s1",
                            "tiles": lp.meta["tiles"], "macs_issued": lp.meta["macs_issued"],
                            **perf})
    with open("perf.json", "w") as f:
        json.dump(results, f, indent=2)


@cocotb.test()
async def network_random(dut):
    """Multi-layer random network compiled by the backend (weight streaming, several
    tiles, layer-to-layer prefetch); exact per-layer latency vs prediction."""
    from pulsar.compiler.testnets import SHAPES, random_net
    tb = TopTB(dut)
    await tb.start(1 << 21)
    net = random_net(np.random.default_rng(5), SHAPES)
    cm = compile_network(net, tb.cfg, dram_size=1 << 21)
    for trial in range(2):
        xq = tb.rng.integers(-128, 128, (net.input.h, net.input.w, net.input.c))
        perf, rows, _ = await tb.run_compiled(cm, xq, f"random#{trial}")
    with open("network_random.json", "w") as f:
        json.dump({"layers": rows, "total": perf}, f, indent=2)


@cocotb.test()
async def network_residual(dut):
    """Stage 7 (ADR-0017): ResNet-shaped random network — stem conv, max pool 3x3 s2 p1
    (padding with the zero point and with -128), identity and projection residual adds,
    global average pooling, FC — exact output per layer and exact latency."""
    from pulsar.compiler.testnets import random_resnet
    tb = TopTB(dut)
    await tb.start(1 << 21)
    rows = []
    for stem_relu in (True, False):
        net = random_resnet(np.random.default_rng(4), stem_relu=stem_relu)
        cm = compile_network(net, tb.cfg, dram_size=1 << 21)
        xq = tb.rng.integers(-128, 128, (net.input.h, net.input.w, net.input.c))
        perf, r, _ = await tb.run_compiled(cm, xq, f"resnet(stem_relu={stem_relu})")
        rows.append({"stem_relu": stem_relu, "cycles": perf["cycles"], "layers": r})
    with open("network_residual.json", "w") as f:
        json.dump(rows, f, indent=2)


@cocotb.test()
async def network_mnist(dut):
    """MNIST CNN (benchmarks/models/mnist_cnn_int8.onnx, built by mnist_cnn.py) on RTL.
    Skipped when the model has not been built (CI)."""
    import gzip
    from pathlib import Path
    model = Path(simlib.ROOT) / "benchmarks" / "models" / "mnist_cnn_int8.onnx"
    data = Path(simlib.ROOT) / "benchmarks" / "data" / "mnist" / "t10k-images-idx3-ubyte.gz"
    if not model.exists() or not data.exists() or tb_skip_mnist():
        dut._log.info("network_mnist: model not built, skipping (run benchmarks/models/mnist_cnn.py)")
        return
    from pulsar.compiler.onnx_frontend import load_qdq
    tb = TopTB(dut)
    await tb.start(1 << 21)
    net = load_qdq(str(model), "mnist")
    try:
        cm = compile_network(net, tb.cfg, dram_size=1 << 21)
    except NotImplementedError as e:  # small configs: layers need width tiling (ADR-0010)
        dut._log.info("network_mnist: skipped for this configuration: %s", e)
        return
    imgs = np.frombuffer(gzip.open(data).read(), np.uint8, offset=16).reshape(-1, 28, 28, 1)
    labels = np.frombuffer(gzip.open(str(data).replace("images-idx3", "labels-idx1")).read(),
                           np.uint8, offset=8)
    results = []
    count = simlib.param("MNIST_IMAGES", 4)
    for k in range(count):
        xq = net.input.quantize(imgs[k].astype(np.float32) / 255.0)
        perf, rows, dram = await tb.run_compiled(cm, xq, f"mnist#{k}")
        logits = cm.read_tensor(dram).reshape(-1)
        results.append({"image": k, "label": int(labels[k]), "pred": int(logits.argmax()),
                        "cycles": perf["cycles"], "layers": rows})
    with open("network_mnist.json", "w") as f:
        json.dump(results, f, indent=2)


@cocotb.test()
async def resnet_layers(dut):
    """Three ResNet-18 convolutions (1x1 s2 downsample, 3x3 256->256 with chunked weights,
    3x3 s2 256->512) with real weights/scales on random INT8 inputs; exact latency vs
    prediction. Skipped when benchmarks/models/resnet18_int8.onnx has not been built."""
    from pathlib import Path
    model = Path(simlib.ROOT) / "benchmarks" / "models" / "resnet18_int8.onnx"
    if not model.exists() or simlib.param("RESNET_LAYERS", 1) == 0 or tb_cfg_n() != 16:
        dut._log.info("resnet_layers: model not built, skipping (run benchmarks/models/resnet18.py)")
        return
    from pulsar.compiler.ir import Network
    from pulsar.compiler.onnx_frontend import extract_conv_layers
    tb = TopTB(dut)
    await tb.start(1 << 23)
    wanted = ("layer2.0/downsample", "layer3.1/conv2", "layer4.0/conv1")
    layers = [L for L in extract_conv_layers(str(model)) if any(w in L.name for w in wanted)]
    results = []
    for L in layers:
        try:
            cm = compile_network(Network(L.name, [L]), tb.cfg, dram_size=1 << 23)
        except NotImplementedError as e:  # small configs: width tiling (ADR-0010)
            dut._log.info("resnet_layers: %s skipped for this configuration: %s", L.name, e)
            continue
        xq = tb.rng.integers(-128, 128, (L.x.h, L.x.w, L.x.c))
        perf, rows, _ = await tb.run_compiled(cm, xq, L.name.split("/")[-2])
        results.append({"layer": L.name, "cycles": perf["cycles"], **rows[0]})
    with open("resnet_layers.json", "w") as f:
        json.dump(results, f, indent=2)


@cocotb.test()
async def resnet18_full(dut):
    """Whole ResNet-18 (benchmarks/models/resnet18_int8.onnx) as one program: every
    layer's output tensor vs the NumPy reference, the DRAM image vs the golden machine,
    all counters and queue traces vs the cycle model. Opt-in (~10 M cycles)."""
    from pathlib import Path
    model = Path(simlib.ROOT) / "benchmarks" / "models" / "resnet18_int8.onnx"
    if simlib.param("RESNET18_FULL", 0) == 0 or not model.exists():
        dut._log.info("resnet18_full: opt-in (RESNET18_FULL=1) and needs the built model")
        return
    from pulsar.compiler.onnx_frontend import load_qdq
    tb = TopTB(dut)
    await tb.start(1 << 26)
    net = load_qdq(str(model), "resnet18")
    cm = compile_network(net, tb.cfg, dram_size=1 << 26)
    xq = tb.rng.integers(-128, 128, (net.input.h, net.input.w, net.input.c))
    perf, rows, dram = await tb.run_compiled(cm, xq, "resnet18")
    with open("resnet18_full.json", "w") as f:
        json.dump({"cycles": perf["cycles"], "counters": perf, "layers": rows,
                   "top1": int(cm.read_tensor(dram).argmax())}, f, indent=2)


@cocotb.test()
async def ddr_wcet(dut):
    """KV260 DDR model (refresh + row misses) at random refresh phases: the run must
    equal the phase-aligned prediction exactly and never exceed the latency bound."""
    from pulsar.compiler.testnets import SHAPES, random_net
    from pulsar.perf.axi_mem import KV260_DDR
    tb = TopTB(dut)
    await tb.start(1 << 21, KV260_DDR)
    cm = compile_network(random_net(np.random.default_rng(5), SHAPES), tb.cfg, dram_size=1 << 21)
    ideal = simulate(cm.words, tb.cfg, KV260_DDR.ideal(), cm.prog_addr).cycles
    bound = simulate(cm.words, tb.cfg, KV260_DDR.wcet(), cm.prog_addr).cycles
    seen = []
    for k in range(4):
        tb.set_timing(replace(KV260_DDR, refresh_phase=int(tb.rng.integers(0, KV260_DDR.t_refi))))
        xq = tb.rng.integers(-128, 128, (cm.net.input.h, cm.net.input.w, cm.net.input.c))
        perf, _, _ = await tb.run_compiled(cm, xq, f"ddr#{k}")
        assert ideal <= perf["cycles"] <= bound, (ideal, perf["cycles"], bound)
        seen.append(perf["cycles"])
    dut._log.info("DDR: ideal %d, measured %d..%d, fast bound %d (%.2fx of worst measured)",
                  ideal, min(seen), max(seen), bound, bound / max(seen))


@cocotb.test()
async def mnist_latency(dut):
    """MNIST images back to back on the KV260 DDR model (the refresh phase drifts
    naturally between runs). Writes mnist_latency.json; MNIST_LATENCY_IMAGES (default 0)."""
    import gzip
    from pathlib import Path
    count = simlib.param("MNIST_LATENCY_IMAGES", 0)
    model = Path(simlib.ROOT) / "benchmarks" / "models" / "mnist_cnn_int8.onnx"
    data = Path(simlib.ROOT) / "benchmarks" / "data" / "mnist" / "t10k-images-idx3-ubyte.gz"
    if count == 0 or not model.exists():
        dut._log.info("mnist_latency: skipped (set MNIST_LATENCY_IMAGES and build the model)")
        return
    from pulsar.compiler.onnx_frontend import load_qdq
    from pulsar.perf.axi_mem import KV260_DDR
    tb = TopTB(dut)
    await tb.start(1 << 21, KV260_DDR)
    net = load_qdq(str(model), "mnist")
    wf = os.environ.get("MNIST_LATENCY_FMT", "")      # packed weights (W_PACK build)
    if wf:                                            # "INT4", or "INT4-GPTQ" (ADR-0025)
        from pulsar.wfmt.select import apply_formats, uniform_formats
        fmt, _, how = wf.partition("-")
        opts = {}
        if how == "GPTQ":       # Hessians on the first 1000 training images, as in wfmt_eval
            from pulsar.wfmt.gptq import collect_hessians
            tr = np.frombuffer(gzip.open(data.with_name("train-images-idx3-ubyte.gz")).read(),
                               np.uint8, offset=16).reshape(-1, 28, 28, 1)[:1000]
            hs = collect_hessians(net, [net.input.quantize(x.astype(np.float32) / 255.0)
                                        for x in tr], workers=1)
            opts = {"hessians": hs, "method": "gptq"}
        rounded = apply_formats(net, uniform_formats(net, fmt), tb.cfg.n)
        net = apply_formats(net, uniform_formats(net, fmt), tb.cfg.n, **opts)
        if opts:                # GPTQ changes weight values only: same program, same cycles
            a = compile_network(rounded, tb.cfg, dram_size=1 << 21)
            b = compile_network(net, tb.cfg, dram_size=1 << 21)
            assert len(a.words) == len(b.words) and not np.array_equal(a.dram.data, b.dram.data)
            for t in (KV260_DDR, KV260_DDR.ideal(), KV260_DDR.wcet()):
                assert simulate(a.words, tb.cfg, t, a.prog_addr).cycles == \
                    simulate(b.words, tb.cfg, t, b.prog_addr).cycles
    cm = compile_network(net, tb.cfg, dram_size=1 << 21)
    bound = simulate(cm.words, tb.cfg, KV260_DDR.wcet(), cm.prog_addr).cycles
    imgs = np.frombuffer(gzip.open(data).read(), np.uint8, offset=16).reshape(-1, 28, 28, 1)
    out = []
    # Shards (MNIST_LATENCY_SHARDS > 1): this simulation runs every shards-th image; an
    # idle offset gives each shard its own refresh-phase sequence. One shard = the
    # original back-to-back run.
    shard, shards = simlib.param("MNIST_LATENCY_SHARD", 0), simlib.param("MNIST_LATENCY_SHARDS", 1)
    if shard:
        await ClockCycles(dut.clk_i, 97 * shard)
    for k in range(shard, count, shards):
        xq = net.input.quantize(imgs[k].astype(np.float32) / 255.0)
        image = cm.image_with_input(xq)
        perf, dram, _, trace = await tb.run_raw(image, cm.words, cm.prog_addr)
        assert perf["cycles"] <= bound
        if k % 50 == 0:  # full output check on a subset (each run is already cycle-checked)
            ref = network_reference(net, xq)
            assert np.array_equal(cm.read_tensor(dram), ref)
        out.append({"image": k, "cycles": perf["cycles"], "start_cycle": trace["start"],
                    "pred": int(cm.read_tensor(dram).reshape(-1).argmax())})
    tag = ("_" + wf if wf else "") + (f"_s{shard}of{shards}" if shards > 1 else "")
    with open(f"mnist_latency{tag}.json", "w") as f:
        json.dump({"timing": vars(KV260_DDR), "fast_bound": bound, "runs": out,
                   "weights": wf or "INT8", "w_pack": tb.cfg.w_pack,
                   "ideal": simulate(cm.words, tb.cfg, KV260_DDR.ideal(), cm.prog_addr).cycles}, f)


@cocotb.test()
async def gemv_bandwidth(dut):
    """Batch-1 fully-connected layer 1024 -> 1024 (the LLM-like case): weights stream
    from DDR once; reports DDR utilization (beats per cycle)."""
    from pulsar.compiler.ir import ConvLayer, Network, TensorSpec
    from pulsar.perf.axi_mem import KV260_DDR
    tb = TopTB(dut)
    k = p = 64 * tb.cfg.n
    await tb.start(1 << 22, KV260_DDR)
    r = tb.rng
    x = TensorSpec("x", 1, 1, k, 0.02, 0)
    y = TensorSpec("y", 1, 1, p, 0.05, 0)
    L = ConvLayer("fc", x, y, r.integers(-127, 128, (1, 1, k, p)), np.full(p, 1e-4),
                  r.integers(-1000, 1000, p))
    cm = compile_network(Network("gemv", [L]), tb.cfg, dram_size=1 << 22)
    xq = r.integers(-128, 128, (1, 1, k))
    image = cm.image_with_input(xq)
    perf, dram, pred, _ = await tb.run_raw(image, cm.words, cm.prog_addr)
    assert np.array_equal(cm.read_tensor(dram), network_reference(cm.net, xq))
    util = pred.ddr_utilization
    dut._log.info("GEMV %dx%d, %d bursts in flight: %d cycles, DDR utilization %.1f%%",
                  k, p, tb.cfg.dma_outstanding, perf["cycles"], 100 * util)
    with open("gemv_bandwidth.json", "w") as f:
        json.dump({"k": k, "p": p, "outstanding": tb.cfg.dma_outstanding,
                   "cycles": perf["cycles"], "ddr_utilization": util,
                   "weight_bytes": k * p}, f)


def rand_codes(r, fmt: int, shape) -> np.ndarray:
    """Random codes of a weight format; about a third are the extreme values."""
    lo, hi = wfmt.code_range(fmt)
    c = r.integers(lo, hi + 1, shape)
    corner = r.choice([lo, hi, 0], shape)
    return np.where(r.random(shape) < 0.3, corner, c)


def rand_side(r, blocks: int, n: int, groups: int) -> np.ndarray:
    """Affine side bytes m << 4 | z (decoder v2, ADR-0027); extremes present."""
    sd = r.integers(0, 256, (blocks * n, groups))
    sd.reshape(-1)[:4] = [0x00, 0xFF, 0xF0, 0x0F]
    return sd


def rand_table(r, blocks: int) -> np.ndarray:
    """One 16-entry INT8 table per output block; entry 0 is 0 (padding), extremes present."""
    t = r.integers(-128, 128, (blocks, wfmt.CB_ENTRIES))
    t[:, 0], t[:, 1], t[:, 2] = 0, -128, 127
    return t


@cocotb.test()
async def wfmt_layers(dut):
    """Every packed weight format (ADR-0024) on a GEMM and on convolutions: data against
    the golden machine and the NumPy reference, cycles and queue traces against the model
    (run_program checks all of them)."""
    tb = TopTB(dut)
    if not tb.cfg.w_pack:
        return
    n, r = tb.cfg.n, tb.rng
    await tb.start(1 << 22)
    for fmt in wfmt.Fmt:
        cb = wfmt.is_codebook(fmt)
        af = wfmt.is_affine(fmt)
        if af and not tb.cfg.w_aff:
            continue
        if tb.cfg.w_par != 1 and wfmt.bits_of(fmt) not in (4, 8):
            continue                    # the wide decoder (ADR-0032): 8- and 4-bit codes
        ms = wfmt.max_shift(fmt)
        # GEMM: 3 x 2 tiles with ragged edges, a different shift per tile.
        m, k, p = 2 * n + 5, 3 * n - 1, 2 * n - 3
        kt, pt = -(-k // n), -(-p // n)
        lp = gemm_program(tb.cfg, r.integers(-128, 128, (m, k)), rand_codes(r, fmt, (k, p)),
                          r.integers(-9000, 9000, p), r.uniform(1e-4, 8e-4, p), zp_out=2,
                          func="relu", w_fmt=fmt,
                          w_shift=None if cb or af else r.integers(0, ms + 1, (pt, kt)),
                          w_table=rand_table(r, pt) if cb else None,
                          w_side=rand_side(r, pt, n, kt) if af else None, w_group=1)
        report(dut, f"gemm {wfmt.Fmt(fmt).name} {m}x{k}x{p}", await tb.run_program(lp))
        # Convolutions: short rows (M < N, the burst limits the tile period) and long ones.
        for spec, th in [(ConvSpec(5, 4, n + 2, n + 1, 3, 3, 1, 1), 1),
                         (ConvSpec(9, 8, 2 * n, n + 3, 3, 3, 2, 1), 2),
                         (ConvSpec(6, 7, n, 2 * n, 1, 1, 1, 0), 3)]:
            cbi, cbo = -(-spec.c_in // n), -(-spec.c_out // n)
            lp = conv_program(
                tb.cfg, r.integers(-128, 128, (spec.h, spec.w, spec.c_in)),
                rand_codes(r, fmt, (spec.kh, spec.kw, spec.c_in, spec.c_out)),
                r.integers(-30000, 30000, spec.c_out), r.uniform(1e-5, 6e-5, spec.c_out), spec,
                zp_a=-3, zp_out=4, func="relu", tile_h=th, w_fmt=fmt,
                w_shift=None if cb or af else r.integers(0, ms + 1, (cbo, spec.kh, spec.kw, cbi)),
                w_table=rand_table(r, cbo) if cb else None,
                w_side=rand_side(r, cbo, n, spec.kh * spec.kw * cbi) if af else None,
                w_group=1 + th % 2)
            report(dut, f"conv {wfmt.Fmt(fmt).name} {spec}", await tb.run_program(lp),
                   lp.meta["macs_issued"])


MIXED = ["INT4", "CB4", "INT8", "INT3", "CB2", "INT2"]     # one format per layer of SHAPES


@cocotb.test()
async def network_wfmt(dut):
    """Compiled networks with packed weights (ADR-0024): a different format in every
    layer, each format in every layer, and a residual network — exact output per layer,
    exact latency, and the DDR latency bound at random refresh phases."""
    from pulsar.compiler.testnets import SHAPES, random_net, random_resnet
    from pulsar.perf.axi_mem import KV260_DDR
    from pulsar.wfmt.select import apply_formats, uniform_formats
    tb = TopTB(dut)
    if not tb.cfg.w_pack:
        return
    n = tb.cfg.n
    await tb.start(1 << 21)
    base = random_net(np.random.default_rng(5), SHAPES)
    names = [L.name for L in base.layers]
    rows = {}
    plans = {"mixed": dict(zip(names, MIXED)), "mixed-rev": dict(zip(names, reversed(MIXED)))}
    plans.update({f: uniform_formats(base, f) for f in ("INT4", "INT3", "INT2", "CB4", "CB3",
                                                         "CB2", "TERN")})
    if tb.cfg.w_aff:            # decoder v2 (ADR-0027): affine formats, two group sizes
        plans.update({f: uniform_formats(base, f) for f in ("AF4", "AF3")})
        plans["mixed-aff"] = dict(zip(names, ["AF4", "CB4", "INT8", "AF3", "INT4", "AF4"]))
    for label, fm in plans.items():
        net = apply_formats(base, {k: v for k, v in fm.items() if v != "INT8"}, n,
                            scale_group="tile" if label != "INT3" else "block",
                            aff_group=1 if label == "AF4" else 2, zp=tb.cfg.w_zp)
        cm = compile_network(net, tb.cfg, dram_size=1 << 21)
        xq = tb.rng.integers(-128, 128, (net.input.h, net.input.w, net.input.c))
        perf, _, _ = await tb.run_compiled(cm, xq, f"wfmt {label}")
        rows[label] = {"cycles": perf["cycles"], "weight_bytes": cm.stats["weight_bytes"]}
    res = random_resnet(np.random.default_rng(4))
    net = apply_formats(res, uniform_formats(res, "INT4"), n)
    cm = compile_network(net, tb.cfg, dram_size=1 << 21)
    xq = tb.rng.integers(-128, 128, (net.input.h, net.input.w, net.input.c))
    perf, _, _ = await tb.run_compiled(cm, xq, "wfmt resnet INT4")
    rows["resnet-INT4"] = {"cycles": perf["cycles"], "weight_bytes": cm.stats["weight_bytes"]}
    # GPTQ weights (ADR-0025): other codes in the same formats. The RTL must give the exact
    # output and the cycle count of the rounded network (the timing has no data in it).
    from pulsar.wfmt.gptq import collect_hessians

    def calib(net_, count):
        r = np.random.default_rng(11)
        out = []
        for _ in range(count):
            x = r.normal(0, 40, (net_.input.h, net_.input.w, 1)) + r.normal(0, 25, (1, 1, net_.input.c)) \
                + r.normal(0, 12, (net_.input.h, net_.input.w, net_.input.c))
            out.append(np.clip(np.rint(x), -128, 127).astype(np.int64))
        return out
    hs = collect_hessians(base, calib(base, 8), workers=1)
    for label in ("mixed", "INT4", "CB3", "INT2") + (("AF4", "mixed-aff") if tb.cfg.w_aff else ()):
        fm = {k: v for k, v in plans[label].items() if v != "INT8"}
        ao = {"aff_group": 1 if label == "AF4" else 2, "zp": tb.cfg.w_zp}
        net = apply_formats(base, fm, n, hs, method="gptq", **ao)
        assert any(not np.array_equal(a.w, b.w)
                   for a, b in zip(net.layers, apply_formats(base, fm, n, **ao).layers))
        cm = compile_network(net, tb.cfg, dram_size=1 << 21)
        xq = tb.rng.integers(-128, 128, (net.input.h, net.input.w, net.input.c))
        perf, _, _ = await tb.run_compiled(cm, xq, f"wfmt gptq {label}")
        assert perf["cycles"] == rows[label]["cycles"], (label, perf["cycles"], rows[label])
        rows[f"gptq-{label}"] = {"cycles": perf["cycles"], "weight_bytes": cm.stats["weight_bytes"]}
    net = apply_formats(res, uniform_formats(res, "INT4"), n,
                        collect_hessians(res, calib(res, 8), workers=1), method="gptq")
    cm = compile_network(net, tb.cfg, dram_size=1 << 21)
    xq = tb.rng.integers(-128, 128, (net.input.h, net.input.w, net.input.c))
    perf, _, _ = await tb.run_compiled(cm, xq, "wfmt gptq resnet INT4")
    assert perf["cycles"] == rows["resnet-INT4"]["cycles"]
    rows["gptq-resnet-INT4"] = {"cycles": perf["cycles"], "weight_bytes": cm.stats["weight_bytes"]}
    # Latency bound under DDR (ADR-0012) with the decoder in the weight path.
    net = apply_formats(base, {k: v for k, v in plans["mixed"].items() if v != "INT8"}, n)
    cm = compile_network(net, tb.cfg, dram_size=1 << 21)
    ideal = simulate(cm.words, tb.cfg, KV260_DDR.ideal(), cm.prog_addr).cycles
    bound = simulate(cm.words, tb.cfg, KV260_DDR.wcet(), cm.prog_addr).cycles
    seen = []
    for k in range(4):
        tb.set_timing(replace(KV260_DDR, refresh_phase=int(tb.rng.integers(0, KV260_DDR.t_refi))))
        xq = tb.rng.integers(-128, 128, (net.input.h, net.input.w, net.input.c))
        perf, _, _ = await tb.run_compiled(cm, xq, f"wfmt ddr#{k}")
        assert ideal <= perf["cycles"] <= bound, (ideal, perf["cycles"], bound)
        seen.append(perf["cycles"])
    rows["ddr"] = {"ideal": ideal, "measured": [min(seen), max(seen)], "bound": bound}
    dut._log.info("wfmt DDR: ideal %d, measured %d..%d, fast bound %d", ideal, min(seen),
                  max(seen), bound)
    with open("network_wfmt.json", "w") as f:
        json.dump(rows, f, indent=2)


@cocotb.test()
async def network_wide(dut):
    """ADR-0032: compiled networks on a configuration with several weight rows per beat
    (W_PAR > 1): INT8 and the 4-bit formats, one per layer and each in every layer, and a
    residual network. Exact output per layer and exact latency (run_compiled)."""
    from pulsar.compiler.testnets import SHAPES, random_net, random_resnet
    from pulsar.wfmt.select import apply_formats, uniform_formats
    tb = TopTB(dut)
    if tb.cfg.w_par == 1:
        return
    n = tb.cfg.n
    await tb.start(1 << 22)
    base = random_net(np.random.default_rng(5), SHAPES)
    names = [L.name for L in base.layers]
    plans = {"mixed": dict(zip(names, ["AF4", "CB4", "INT8", "INT4", "AF4", "INT8"])),
             "INT8": {}}
    plans.update({f: uniform_formats(base, f) for f in ("INT4", "CB4", "AF4")})
    for label, fm in plans.items():
        net = apply_formats(base, {k: v for k, v in fm.items() if v != "INT8"}, n,
                            aff_group=1 if label == "AF4" else 2, zp=tb.cfg.w_zp) if fm else base
        cm = compile_network(net, tb.cfg, dram_size=1 << 22)
        xq = tb.rng.integers(-128, 128, (net.input.h, net.input.w, net.input.c))
        perf, _, _ = await tb.run_compiled(cm, xq, f"wide {label}")
        dut._log.info("wide %s: %d cycles", label, perf["cycles"])
    res = random_resnet(np.random.default_rng(4))
    net = apply_formats(res, uniform_formats(res, "AF4"), n, zp=tb.cfg.w_zp)
    cm = compile_network(net, tb.cfg, dram_size=1 << 22)
    xq = tb.rng.integers(-128, 128, (net.input.h, net.input.w, net.input.c))
    await tb.run_compiled(cm, xq, "wide resnet AF4")


@cocotb.test()
async def resnet_gptq_layers(dut):
    """Opt-in (RESNET_GPTQ_SAMPLE=<file written by benchmarks/wfmt_imagenette.py>): real
    ResNet-18 convolutions with GPTQ weights on the activations of a real image, on the
    W_PACK RTL with the KV260 DDR model. Exact output and latency against the model
    (run_compiled), the cycle count of the rounded weights, and the latency bound."""
    import pickle
    path = os.environ.get("RESNET_GPTQ_SAMPLE", "")
    tb = TopTB(dut)
    if not path or not os.path.exists(path) or not tb.cfg.w_pack or tb.cfg.n != 16:
        dut._log.info("resnet_gptq_layers: skipped (set RESNET_GPTQ_SAMPLE, W_PACK N = 16)")
        return
    from pulsar.compiler.ir import Network
    from pulsar.perf.axi_mem import KV260_DDR
    await tb.start(1 << 23, KV260_DDR)
    results = []
    with open(path, "rb") as f:
        sample = pickle.load(f)
    for item in sample:
        Lg, Lr, x = item["gptq"], item["rounded"], item["x"]
        cm = compile_network(Network(Lg.name, [Lg]), tb.cfg, dram_size=1 << 23)
        cr = compile_network(Network(Lr.name, [Lr]), tb.cfg, dram_size=1 << 23)
        assert len(cm.words) == len(cr.words)
        bound = simulate(cm.words, tb.cfg, KV260_DDR.wcet(), cm.prog_addr).cycles
        assert bound == simulate(cr.words, tb.cfg, KV260_DDR.wcet(), cr.prog_addr).cycles
        perf, rows, _ = await tb.run_compiled(cm, x, f"gptq {item['label']}")
        assert perf["cycles"] <= bound
        results.append({"layer": Lg.name, "format": item["label"], "cycles": perf["cycles"],
                        "bound": bound, "weights_changed": int((Lg.w != Lr.w).sum()),
                        "weights": int(Lg.w.size)})
    with open("resnet_gptq_layers.json", "w") as f:
        json.dump(results, f, indent=2)


@cocotb.test()
async def llm_tokens(dut):
    """Stage 18 (ADR-0030): a small random language model compiled to PULSAR programs,
    generated token by token on the RTL. Every token equals the integer reference, every
    counter and queue trace equals the cycle model, and the cycles of a token are one
    number whatever the position and the token."""
    tb = TopTB(dut)
    if not tb.cfg.tfm:
        return
    from pulsar.llm import build as LB
    from pulsar.llm import model as LM
    from pulsar.llm.compile import compile_llm
    sram = MemTiming(rd_latency=16, rd_gap=1, wr_gap=1, b_latency=4)
    small = LM.Config(d=32, layers=2, heads=2, kv_heads=2, ffn=48, vocab=64, rope_theta=100.0, max_seq=16)
    # ADR-0032, option A: a model whose layers take several steps, with the LOADs of step
    # k + 1 before the compute of step k (the DMA fills one half of the buffers while the
    # array reads the other)
    wide = LM.Config(d=128, layers=2, heads=4, kv_heads=4, ffn=192, vocab=64, rope_theta=100.0, max_seq=16)
    await tb.start(1 << 20)
    for mc, fmt, timing, early in ((small, "AF4", MemTiming(), False), (small, "INT8", sram, False),
                                   (wide, "AF4", sram, True)):
        model = LM.random_model(mc, seed=3)
        rng = np.random.default_rng(4)
        wins = [rng.integers(0, mc.vocab, 16) for _ in range(12)]
        cal = LB.Calib(model, wins, rows=8)
        q = LB.quantize(model, cal, wins, fmt, method="round" if fmt == "INT8" else "gptq", aff_group=1)
        img = compile_llm(q, tb.cfg, 1 << 20, early_load=early)
        tb.set_timing(timing)
        await tb.run_raw(img.data, img.words("init"), img.init_addr)
        prompt = [1, 7, 3]
        want = q.generate(prompt, mc.max_seq - len(prompt))
        got, cycles = list(prompt), []
        for pos in range(mc.max_seq):
            tb.tfm.update(token=got[pos], pos=pos)
            await tb.axil.write_dword(CSR_TOKEN, got[pos])
            await tb.axil.write_dword(CSR_POS, pos)
            perf, dram, _, _ = await tb.run_raw(img.data, img.words("token"), img.token_addr)
            assert np.array_equal(dram, img.data), "a token run changed the memory"
            nxt = await tb.axil.read_dword(CSR_NEXT)
            if pos + 1 < mc.max_seq:
                if pos + 1 >= len(got):
                    got.append(nxt)
                assert nxt == want[pos + 1] or pos + 1 < len(prompt), f"{fmt} position {pos}: {nxt}"
            cycles.append(perf["cycles"])
        assert got == want, f"{fmt}: {got} != {want}"
        assert len(set(cycles)) == 1, f"cycles per token differ: {cycles}"
        dut._log.info("llm %s%s: %d tokens equal the reference, %d cycles per token at every position "
                      "(%d instructions, %d steps)", fmt, ", early loads" if early else "", len(got), cycles[0],
                      len(img.token), img.info["steps"])


def tb_cfg_n() -> int:
    return simlib.param("N", 16)


def tb_skip_mnist() -> bool:
    return simlib.param("MNIST_IMAGES", 4) == 0


WIDE = PulsarConfig(axi_w=512, w_par=8, wbuf_rows=256, w_pack=True, w_aff=True, w_zp=True)

TOP_CONFIGS = {
    "N4": PulsarConfig(n=4, axi_w=32, wbuf_rows=512, abuf_rows=512, acc_rows=128, pbuf_rows=48),
    "N8": PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256, pbuf_rows=48),
    "N16": PulsarConfig(),  # KV260 default configuration
    # Colorlight i9 (LFE5U-45F): one shared requantization lane (ADR-0013)
    "N8-i9": PulsarConfig(n=8, axi_w=64, wbuf_rows=512, abuf_rows=2048, acc_rows=256,
                          pbuf_rows=48, rq_lanes=1),
    # AXI port wider than an instruction (2 per beat) and than an array row: the fetch
    # unpacking and DMA path of the F2 N = 32 configuration (256 bit), at a small N
    "N8-w256": PulsarConfig(n=8, axi_w=256, wbuf_rows=512, abuf_rows=1024, acc_rows=256,
                            pbuf_rows=48),
    # Weight decoder builds (W_PACK, ADR-0024): every test above also runs through the
    # decoder with INT8 tiles, plus the packed-format tests.
    "N4-wp": PulsarConfig(n=4, axi_w=32, wbuf_rows=512, abuf_rows=512, acc_rows=128,
                          pbuf_rows=48, w_pack=True),
    "N8-wp": PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256,
                          pbuf_rows=48, w_pack=True, w_aff=True),     # decoder v2, no zero point
}


# Extra configuration that only re-runs the bandwidth test (validates the model at
# another DMA_MAX_OUT).
EXTRA = {"N16-out1": (PulsarConfig(dma_outstanding=1), ["gemv_bandwidth", "network_random"]),
         # KV260 configuration with the weight decoder (ADR-0024)
         "N16-wp": (PulsarConfig(w_pack=True, w_aff=True, w_zp=True),
                    ["gemm_layers", "conv_layers", "network_random", "ddr_wcet", "wfmt_layers",
                     "network_wfmt"]),
         # ADR-0032: a 512-bit port, WBUF rows of one beat, eight weight rows per cycle
         "N16-wide": (WIDE, ["gemm_layers", "conv_layers", "act_standalone", "pool_ops", "dma_boundaries",
                             "network_random", "network_residual", "wfmt_layers", "network_wide"])}


@pytest.mark.parametrize("name", list(TOP_CONFIGS) + list(EXTRA))
def test_top(name):
    cfg, cases = (TOP_CONFIGS[name], None) if name in TOP_CONFIGS else EXTRA[name]
    simlib.run("pulsar_top", "test_top", cfg.rtl_params(), block="top", testcase=cases)


def test_top_llm_wide():
    """ADR-0032: the same on the configuration with eight weight rows per cycle."""
    cfg = replace(WIDE, tfm=True, kv_rows=512)
    simlib.run("pulsar_top", "test_top", cfg.rtl_params(), block="top-llm-wide", testcase="llm_tokens")


def test_top_llm_wide_amax():
    """ADR-0032, option D: the same with ARGMAX over 16 logits per cycle."""
    cfg = replace(WIDE, tfm=True, kv_rows=512, amax_par=16)
    simlib.run("pulsar_top", "test_top", cfg.rtl_params(), block="top-llm-wide-amax", testcase="llm_tokens")


def test_top_llm():
    """N = 16 with the weight decoder and the transformer unit: a language model token by token."""
    cfg = PulsarConfig(w_pack=True, w_aff=True, w_zp=True, tfm=True, kv_rows=512)
    simlib.run("pulsar_top", "test_top", cfg.rtl_params(), block="top-llm", testcase="llm_tokens")


def test_bench_waves():
    """The Lab's virtual bench (PULSAR_BENCH=1): N = 4 top running gemm_layers with a VCD
    trace (build/sim/bench/<params>/dump.vcd)."""
    if os.environ.get("PULSAR_BENCH", "0") == "0":
        pytest.skip("opt-in: PULSAR_BENCH=1 (pulsar-lab virtual bench)")
    simlib.run("pulsar_top", "test_top", TOP_CONFIGS["N4"].rtl_params(), block="bench",
               testcase="gemm_layers", waves=True)


def test_resnet18_full():
    """Opt-in (RESNET18_FULL=1): the whole ResNet-18 on the KV260 configuration RTL."""
    import os
    if os.environ.get("RESNET18_FULL", "0") == "0":
        pytest.skip("set RESNET18_FULL=1 to run")
    simlib.run("pulsar_top", "test_top", PulsarConfig().rtl_params(), block="top-resnet18",
               testcase="resnet18_full", extra_env={"PULSAR_P_RESNET18_FULL": "1"})


def test_resnet_gptq_layers():
    """Opt-in (RESNET_GPTQ_SAMPLE=<file>): ResNet-18 layers with GPTQ weights on the
    W_PACK RTL (make rtl-gptq)."""
    if not os.environ.get("RESNET_GPTQ_SAMPLE"):
        pytest.skip("set RESNET_GPTQ_SAMPLE to run")
    simlib.run("pulsar_top", "test_top", PulsarConfig(w_pack=True, w_aff=True, w_zp=True).rtl_params(),
               block="top-resnet-gptq", testcase="resnet_gptq_layers")


_LAT_SHARDS = int(os.environ.get("MNIST_LATENCY_SHARDS", "1"))


@pytest.mark.parametrize("shard", range(_LAT_SHARDS))
def test_mnist_latency(shard):
    """Opt-in (MNIST_LATENCY_IMAGES=<n>): n MNIST images back to back on the KV260 DDR
    model for the latency histogram (benchmarks/mnist_latency.py). MNIST_LATENCY_SHARDS=<s>
    splits them over s simulations (run with pytest -n); MNIST_LATENCY_FMT=<format> runs
    packed weights on the W_PACK build."""
    import os
    n = int(os.environ.get("MNIST_LATENCY_IMAGES", "0"))
    if n == 0:
        pytest.skip("set MNIST_LATENCY_IMAGES to run")
    wf = os.environ.get("MNIST_LATENCY_FMT", "")      # e.g. INT4: packed weights, W_PACK build
    v2 = wf.startswith("AF")                          # decoder v2 formats (ADR-0027)
    simlib.run("pulsar_top", "test_top",
               PulsarConfig(w_pack=bool(wf), w_aff=v2, w_zp=v2).rtl_params(),
               block=(f"top-latency-wfmt-{wf}" if wf else "top-latency")
               + (f"-s{shard}of{_LAT_SHARDS}" if _LAT_SHARDS > 1 else ""),
               testcase="mnist_latency",
               extra_env={"PULSAR_P_MNIST_LATENCY_IMAGES": str(n), "MNIST_LATENCY_FMT": wf,
                          "PULSAR_P_MNIST_LATENCY_SHARD": str(shard),
                          "PULSAR_P_MNIST_LATENCY_SHARDS": str(_LAT_SHARDS)})
