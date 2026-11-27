# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""pulsar_top end-to-end: programs from the Python assembler run on the RTL with an
AXI4 RAM (cocotbext-axi) and are checked two ways:

  * the final DRAM image must equal pulsar.golden.machine byte for byte
    (catches wrong data *and* stray writes);
  * the layer output must equal an independent NumPy reference (explicit im2col).

cocotb tests:
  csr_id            ID register, START ignored while busy, DONE W1C, IRQ
  gemm_layers       tiled GEMM + post-processing (none / relu / GELU LUT)
  conv_layers       3x3 s1, 3x3 s2, 1x1, 5x5 s2 p2 convolutions, single and double buffered
  act_standalone    GEMM into ACC, then ACT (separate instruction) with the LUT
  dma_boundaries    LOAD/STORE segments straddling 4 KiB boundaries (identity GEMM)
  throttled_dram    conv under 50 % / 25 % DRAM throughput (pause on R and W channels)
  perf_conv         KV260-like layer, nbuf 1 vs 2 x DRAM throughput; writes perf.json
"""
from __future__ import annotations

import itertools
import json

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge
from cocotbext.axi import AxiBus, AxiLiteBus, AxiLiteMaster, AxiRam

import simlib
from pulsar.compiler.layers import ConvSpec, LayerProgram, conv_program, gemm_program
from pulsar.config import PulsarConfig
from pulsar.golden.machine import Machine
from pulsar.golden.postproc import gelu_lut
from pulsar.isa.encoding import Act, Buf, End, Gemm, Load, Program, Queue, Store, Sync

CSR_CTRL, CSR_STATUS, CSR_PROG, CSR_ID = 0x00, 0x04, 0x08, 0x0C
COUNTERS = ["cycles", "array_rows", "array_wait_data", "array_wait_drain", "array_starve",
            "dma_busy", "dma_wait_sync", "insns", "prologue", "array_wait_data_steady"]


def cfg_from_env() -> PulsarConfig:
    return PulsarConfig(n=simlib.param("N", 16), axi_w=simlib.param("AXI_DATA_W", 128),
                        wbuf_rows=simlib.param("WBUF_ROWS", 1024),
                        abuf_rows=simlib.param("ABUF_ROWS", 4096),
                        acc_rows=simlib.param("ACC_ROWS", 1024),
                        pbuf_rows=simlib.param("PBUF_ROWS", 192))


class TopTB:
    def __init__(self, dut):
        self.dut = dut
        self.cfg = cfg_from_env()
        self.rng = np.random.default_rng(simlib.seed_from_env())
        self.ram = None

    async def start(self, dram_size: int):
        d = self.dut
        Clock(d.clk_i, 10, unit="ns").start(start_high=False)
        self.ram = AxiRam(AxiBus.from_prefix(d, "m_axi"), d.clk_i, d.rst_i, size=dram_size)
        self.axil = AxiLiteMaster(AxiLiteBus.from_prefix(d, "s_axil"), d.clk_i, d.rst_i)
        d.rst_i.value = 1
        await ClockCycles(d.clk_i, 4)
        d.rst_i.value = 0
        await ClockCycles(d.clk_i, 2)
        self.bursts = {"ar": 0, "aw": 0}
        cocotb.start_soon(self.axi_protocol_monitor())

    async def axi_protocol_monitor(self):
        """AXI4 rules the RAM model does not enforce: INCR bursts of <= 256 beats that
        never cross a 4 KiB boundary, full-width beats, aligned addresses."""
        d, bb = self.dut, self.cfg.beat_bytes
        size = bb.bit_length() - 1
        while True:
            await RisingEdge(d.clk_i)
            for ch in ("ar", "aw"):
                if int(getattr(d, f"m_axi_{ch}valid").value) and \
                        int(getattr(d, f"m_axi_{ch}ready").value):
                    addr = int(getattr(d, f"m_axi_{ch}addr").value)
                    beats = int(getattr(d, f"m_axi_{ch}len").value) + 1
                    assert int(getattr(d, f"m_axi_{ch}size").value) == size
                    assert int(getattr(d, f"m_axi_{ch}burst").value) == 1
                    assert addr % bb == 0, f"{ch} unaligned {addr:#x}"
                    assert addr // 4096 == (addr + beats * bb - 1) // 4096, \
                        f"{ch} burst {addr:#x}+{beats} beats crosses 4 KiB"
                    self.bursts[ch] += 1

    def throttle(self, duty: float):
        """Let the RAM accept/return data only on a fraction ``duty`` of cycles."""
        if duty >= 1.0:
            return
        k = round(1 / duty)
        pattern = [0] * 1 + [1] * (k - 1)
        self.ram.read_if.r_channel.set_pause_generator(itertools.cycle(pattern))
        self.ram.write_if.w_channel.set_pause_generator(itertools.cycle(pattern))

    async def run_program(self, lp: LayerProgram, timeout_cycles: int = 2_000_000) -> dict:
        img = lp.dram
        prog = lp.program.to_bytes()
        p_addr = img.alloc(len(prog))
        img.put(p_addr, prog)
        self.ram.write(0, img.data.tobytes())

        await self.axil.write_dword(CSR_PROG, p_addr)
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

        dram = np.frombuffer(self.ram.read(0, img.size), np.uint8)
        golden = Machine(self.cfg, img.data).run(lp.program).dram
        diff = np.nonzero(dram != golden)[0]
        assert len(diff) == 0, f"{len(diff)} DRAM bytes differ from golden, first at {diff[0]:#x}"
        out = lp.output(dram)
        assert np.array_equal(out, lp.expected), "output differs from NumPy reference"
        await self.axil.write_dword(CSR_STATUS, 0b010)  # clear DONE
        return perf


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
async def dma_boundaries(dut):
    """LOAD / STORE segments that straddle 4 KiB boundaries (split by the DMA), passed
    through an identity GEMM: output rows must equal input rows."""
    from pulsar.compiler.layers import DramImage, _params_rows, _rows_to_beats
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
        img.put(0, _rows_to_beats(np.eye(n, dtype=np.int64), bb))
        img.put(1024, _params_rows(cfg, np.zeros(n), np.full(n, 1 << 23), np.full(n, 23),
                                   np.zeros(n), 0))
        dst = 5 * 4096 - (9 + trial) * bb
        img.top = 6 * 4096
        prog = Program([
            Load(Buf.W, 0, 0, seg_rows=n), Load(Buf.P, 0, 1024, seg_rows=3),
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
    tb.throttle(0.25)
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
        tb.throttle(duty)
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


TOP_CONFIGS = {
    "N4": PulsarConfig(n=4, axi_w=32, wbuf_rows=512, abuf_rows=512, acc_rows=128, pbuf_rows=48),
    "N8": PulsarConfig(n=8, axi_w=64, wbuf_rows=1024, abuf_rows=1024, acc_rows=256, pbuf_rows=48),
    "N16": PulsarConfig(n=16, axi_w=128, wbuf_rows=1024, abuf_rows=2048, acc_rows=512,
                        pbuf_rows=48),
}


@pytest.mark.parametrize("name", list(TOP_CONFIGS))
def test_top(name):
    simlib.run("pulsar_top", "test_top", TOP_CONFIGS[name].rtl_params(), block="top")
