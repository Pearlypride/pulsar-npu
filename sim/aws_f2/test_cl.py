# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""The whole PULSAR Custom Logic for AWS F2 (fpga/aws_f2/pulsar_cl_core.sv) with models of
the shell's interfaces, running the host software's own sequences (pulsar.f2.session).

  OCL   cocotbext-axi AXI-Lite master (the shell's BAR0 path)
  PCIS  cocotbext-axi AXI4 master, 512 bit, 16-bit IDs (the shell's BAR4 path)
  DDR4  DetAxiMem with the F2_DDR4 timing at the sh_ddr port (the shell's DDR4 controller
        is encrypted and cannot run in Verilator; ADR-0021 lists what this leaves out)
  glcount / ddr_ready: driven by the testbench (4 ns counter; calibration done after a delay)

Checks: CL registers; PCIS reads / writes of the card memory; MNIST (and the random
selftest network, and opt-in ResNet-18) loaded through PCIS, started through OCL, results
read back through PCIS: output tensor bit-exact with the golden model, all ten PULSAR
counters equal to the cycle model of the F2 path (pulsar.perf.f2) for the refresh phase
the program started in.

Configuration n16v2 (stage 14, ADR-0028) adds the on-chip memory, the weight decoder v2
and the port probes: cl_sram runs the networks from the on-chip memory (MEM_SEL) at
random start times: every run of a program has the same ten counters, equal to the model
with F2_SRAM timing, the probe of the on-chip port equals the model's PortProbe, and the
sh_ddr port sees no VALID at all during those runs; then the same networks from the DDR4
model, where the sh_ddr probe equals the model and the on-chip port is silent.
"""
from __future__ import annotations

import logging
import os
from dataclasses import replace

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge
from cocotbext.axi import AxiBus, AxiLiteBus, AxiLiteMaster, AxiMaster

import simlib
from pulsar.board.session import board_network
from pulsar.compiler.predict import predict
from pulsar.f2 import session as ses
from pulsar.f2 import spec as S
from pulsar.f2.cli import compile_for, network_for
from pulsar.golden.machine import Machine
from pulsar.perf.axi_mem import AxiMasterSignals
from pulsar.perf.f2 import DDR_BEAT, F2_DDR4, _IdDetAxiMem

CLK_NS = 4


def _spec() -> S.F2Spec:
    name = os.environ.get("PULSAR_F2_CONFIG")
    if name:
        return S.CONFIGS[name]
    n, w = simlib.param("N", 16), simlib.param("AXI_DATA_W", 128)
    for sp in S.CONFIGS.values():
        if (sp.cfg.n, sp.cfg.axi_w) == (n, w):
            return sp
    raise ValueError(f"no F2 configuration with N = {n}, AXI_DATA_W = {w}")


class ClTB:
    def __init__(self, dut, mem_bytes: int = 1 << 26):
        self.dut = dut
        self.spec = _spec()
        self.timing = F2_DDR4
        self.ddr = _IdDetAxiMem(self.timing, DDR_BEAT, bytearray(mem_bytes))
        self.starts: list[int] = []
        self.memory = S.MEM_DDR4          # what MEM_SEL selects (select())
        self.ddr_valids = 0               # cycles with any VALID of the CL at the sh_ddr port

    async def start(self, ddr_ready_after: int = 200):
        d = self.dut
        Clock(d.clk_i, CLK_NS, unit="ns").start(start_high=False)
        d.ddr_ready_i.value = 0
        d.glcount_i.value = 0
        self.ocl = AxiLiteMaster(AxiLiteBus.from_prefix(d, "ocl"), d.clk_i, d.rst_i)
        self.pcis = AxiMaster(AxiBus.from_prefix(d, "pcis"), d.clk_i, d.rst_i)
        for name in ("ocl", "pcis"):                       # per-transfer INFO lines: off
            logging.getLogger(f"cocotb.{d._name}.{name}").setLevel(logging.WARNING)
        self._drive_ddr()
        d.rst_i.value = 1
        await ClockCycles(d.clk_i, 4)
        d.rst_i.value = 0
        self.ready_at = ddr_ready_after
        cocotb.start_soon(self._ddr_loop())

    def _drive_ddr(self):
        d, o = self.dut, self.ddr.outputs()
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

    async def _ddr_loop(self):
        d = self.dut
        v = lambda s: int(getattr(d, s).value)  # noqa: E731
        running = False
        while True:
            await FallingEdge(d.clk_i)
            c = self.ddr.cycle
            d.glcount_i.value = c
            if c == self.ready_at:
                d.ddr_ready_i.value = 1
            run = bool(v("u_pulsar.u_fetch.run_q"))
            if run and not running:
                # Program start: the path must be idle (the model starts from idle); the
                # DDR's open rows are forgotten (the model starts with all rows closed).
                mem = self.ddr
                assert not (mem._rq or mem._awq or mem._bq), "DDR busy at START"
                mem._open.clear()
                mem._cmd_free = 0
                self.starts.append(c)
            running = run
            m = AxiMasterSignals(
                arvalid=bool(v("ddr_arvalid")), arid=v("ddr_arid"), araddr=v("ddr_araddr"),
                arlen=v("ddr_arlen"), rready=bool(v("ddr_rready")),
                awvalid=bool(v("ddr_awvalid")), awid=v("ddr_awid"), awaddr=v("ddr_awaddr"),
                awlen=v("ddr_awlen"), wvalid=bool(v("ddr_wvalid")), wdata=v("ddr_wdata"),
                wstrb=v("ddr_wstrb"), wlast=bool(v("ddr_wlast")), bready=bool(v("ddr_bready")))
            self.ddr_valids += m.arvalid or m.awvalid or m.wvalid
            for ch in ("ar", "aw"):
                if getattr(m, f"{ch}valid"):
                    a = getattr(m, f"{ch}addr")
                    assert a % DDR_BEAT == 0, f"DDR {ch} address {a:#x} not 64-byte aligned"
                    assert a // 4096 == (a + (getattr(m, f'{ch}len') + 1) * DDR_BEAT - 1) // 4096, \
                        f"DDR {ch} burst at {a:#x} crosses 4 KiB"
            await RisingEdge(d.clk_i)
            self.ddr.edge(m)
            self._drive_ddr()

    # -------------------------------------------------------------- host requests
    async def do(self, req):
        op = req[0]
        if op == "rd":
            return await self.ocl.read_dword(req[1])
        if op == "wr":
            await self.ocl.write_dword(req[1], req[2])
            return None
        if op == "mem_wr":
            await self.pcis.write(req[1], bytes(req[2]))
            return None
        if op == "mem_rd":
            return bytes((await self.pcis.read(req[1], req[2])).data)
        if op == "sleep":
            await ClockCycles(self.dut.clk_i, max(1, min(int(req[1] * 1e9 / CLK_NS), 5000)))
            return None
        raise ValueError(op)

    async def run(self, seq):
        try:
            req = next(seq)
            while True:
                req = seq.send(await self.do(req))
        except StopIteration as e:
            return e.value

    def predicted(self, cm, start_cycle: int, probe: bool = False):
        """The ten counters of a run started at ``start_cycle`` (and the registers of the
        port probe of the memory in use)."""
        if self.memory == S.MEM_SRAM:     # exact and the same whenever it starts
            timing = self.spec.sram
        else:
            t = self.timing
            timing = replace(t, refresh_phase=(t.refresh_phase + start_cycle) % t.t_refi)
        sim = predict(cm, self.spec.path(timing, S.PortProbe())).sim
        return (dict(sim.counters), dict(sim.mem.probe.v)) if probe else dict(sim.counters)

    async def select(self, memory: str):
        await self.run(ses.select_mem(memory))
        self.memory = memory

    async def infer_checked(self, cm, xq, label: str, probes: bool = False):
        valids = self.ddr_valids
        res = await self.run(ses.infer(cm, xq))
        golden = Machine(cm.cfg, cm.image_with_input(xq)).run(cm.program, max_insns=10 ** 8)
        assert res["status"] & 0b110 == 0b010, f"STATUS {res['status']:#x}"
        assert np.array_equal(res["y"], cm.read_tensor(golden.dram)), f"{label}: output differs"
        pred, pprobe = self.predicted(cm, self.starts[-1], probe=True)
        meas = {k: res[k] for k in S.COUNTERS}
        assert meas == pred, f"{label}: measured {meas} != predicted {pred}"
        if self.memory == S.MEM_SRAM:
            assert self.ddr_valids == valids, f"{label}: the sh_ddr port saw a VALID"
        if probes:
            p = await self.run(ses.read_probes())
            used, other = ("sram", "ddr") if self.memory == S.MEM_SRAM else ("ddr", "sram")
            assert p[used] == pprobe, f"{label}: {used} probe {p[used]} != model {pprobe}"
            assert not any(p[other].values()), f"{label}: {other} probe counted: {p[other]}"
            assert not p["sram_qfull"]
            res["probe"] = p[used]
        self.dut._log.info("%s (%s): output bit-exact, %d cycles = predicted (all counters), "
                           "started at DDR cycle %d", label, self.memory, meas["cycles"],
                           self.starts[-1])
        return res


@cocotb.test()
async def cl_registers(dut):
    tb = ClTB(dut, 1 << 20)
    await tb.start(ddr_ready_after=300)
    info = await tb.run(ses.probe())
    sp = tb.spec
    assert (info["n"], info["axi_w"], info["pulsar_n"]) == (sp.cfg.n, sp.cfg.axi_w, sp.cfg.n)
    assert info["config_word"] == sp.config_word() and info["sram_bytes"] == sp.sram_space
    assert info["memory"] == S.MEM_DDR4
    assert not info["ddr_ready"] and info["clk_mhz_nominal"] == 250
    assert await tb.run(ses.wait_ddr(interval_s=200e-9))
    clk = await tb.run(ses.measure_clock(interval_s=2e-6))
    assert abs(clk["mhz"] - 250.0) < 1e-9, clk
    await tb.ocl.write_dword(S.CL_SCRATCH, 0x1234_5678)
    assert await tb.ocl.read_dword(S.CL_SCRATCH) == 0x1234_5678
    # PCIS: unaligned, multi-beat, crossing 64-byte beats; read back
    rng = np.random.default_rng(simlib.seed_from_env())
    for _ in range(20):
        addr = int(rng.integers(0, (1 << 20) - 5000))
        n = int(rng.integers(1, 4096))
        data = rng.integers(0, 256, n, dtype=np.uint8).tobytes()
        await tb.run(ses.write_mem(addr, data))
        await tb.run(ses.sync_mem(addr))
        assert bytes(tb.ddr.data[addr:addr + n]) == data, f"PCIS write at {addr:#x}+{n}"
        assert await tb.run(ses.read_mem(addr, n)) == data, f"PCIS read at {addr:#x}+{n}"
    assert await tb.ocl.read_dword(S.CL_PCIS_WR) == 0
    if not sp.sram_aw:
        await tb.ocl.write_dword(S.CL_MEM_SEL, 1)             # no on-chip memory: ignored
        assert await tb.ocl.read_dword(S.CL_MEM_SEL) == 0
        return
    # The on-chip memory through PCIS: its own contents, the DDR4's stay as they are.
    ddr_before = bytes(tb.ddr.data)
    await tb.select(S.MEM_SRAM)
    valids = tb.ddr_valids
    assert (await tb.run(ses.probe()))["memory"] == S.MEM_SRAM
    size = sp.sram_bytes
    image = bytearray(rng.integers(0, 256, size, dtype=np.uint8).tobytes())
    await tb.run(ses.write_mem(0, bytes(image), chunk=4096))
    for _ in range(20):
        addr = int(rng.integers(0, size - 5000))
        n = int(rng.integers(1, 4096))
        data = rng.integers(0, 256, n, dtype=np.uint8).tobytes()
        await tb.run(ses.write_mem(addr, data))
        image[addr:addr + n] = data
        await tb.run(ses.sync_mem(addr))
        assert await tb.run(ses.read_mem(addr, n)) == data, f"on-chip write at {addr:#x}+{n}"
    for addr in (0, size - 8192, int(rng.integers(0, size - 8192))):
        assert await tb.run(ses.read_mem(addr, 8192, chunk=4096)) == bytes(image[addr:addr + 8192])
    assert tb.ddr_valids == valids and bytes(tb.ddr.data) == ddr_before, "DDR4 touched"
    await tb.select(S.MEM_DDR4)
    addr = int(rng.integers(0, (1 << 20) - 5000))
    assert await tb.run(ses.read_mem(addr, 4096)) == ddr_before[addr:addr + 4096]
    assert not (await tb.ocl.read_dword(S.CL_STATUS)) & S.ST_SRAM_QFULL


async def _network(dut, name: str, inputs: int):
    tb = ClTB(dut)
    await tb.start()
    await tb.run(ses.wait_ddr(interval_s=200e-9))
    net = board_network(name, simlib.ROOT)
    cm = compile_for(tb.spec, net)
    await tb.run(ses.load(cm))
    assert await tb.run(ses.loaded(cm)), "load check through PCIS failed"
    rng = np.random.default_rng(simlib.seed_from_env())
    x = net.input
    for k in range(inputs):
        xq = rng.integers(-128, 128, (x.h, x.w, x.c))
        await tb.infer_checked(cm, xq, f"{name} input {k}")


@cocotb.test()
async def cl_selftest(dut):
    await _network(dut, "selftest", 2)


@cocotb.test()
async def cl_mnist(dut):
    if not (simlib.ROOT / "benchmarks" / "models" / "mnist_cnn_int8.onnx").exists():
        dut._log.info("cl_mnist: model not built, skipping (make models)")
        return
    await _network(dut, "mnist", 2)


@cocotb.test()
async def cl_resnet18(dut):
    if os.environ.get("PULSAR_P_RESNET18_F2", "0") == "0":
        dut._log.info("cl_resnet18: opt-in (RESNET18_F2=1)")
        return
    await _network(dut, "resnet18", 1)


@cocotb.test()
async def cl_xsim_trace(dut):
    """The host trace of the HDK XSIM test (fpga/aws_f2/verif, pulsar.f2.xsim), replayed here
    on the RTL: every read, poll and output compare holds and the counters equal the model,
    so a failure under XSIM points at the real sh_ddr, not at the trace."""
    if not (simlib.ROOT / "benchmarks" / "models" / "mnist_cnn_int8.onnx").exists():
        dut._log.info("cl_xsim_trace: model not built, skipping (make models)")
        return
    from pulsar.f2 import xsim
    tb = ClTB(dut)
    await tb.start()
    text, runs = xsim.build(tb.spec, simlib.ROOT)
    got = await tb.run(xsim.replay(text))
    assert len(got) == len(runs)
    for k, (r, c) in enumerate(zip(runs, got)):
        tb.memory = r["memory"]
        assert c == tb.predicted(r["cm"], tb.starts[k]), f"{r['name']}: {c}"
    dut._log.info("cl_xsim_trace: %d operations, runs %s", len(text.splitlines()),
                  [c["cycles"] for c in got])


@cocotb.test()
async def cl_micro(dut):
    """The microbenchmark programs of the DDR4 calibration (pulsar.f2.hw, stage 13), twice
    each: all ten counters equal the cycle model for the refresh phase of each start. So on
    hardware a difference from the model in these programs comes from the real sh_ddr."""
    from pulsar.f2 import hw
    tb = ClTB(dut, 1 << 30)
    await tb.start()
    await tb.run(ses.wait_ddr(interval_s=200e-9))
    progs = hw.micro_programs(tb.spec.cfg)
    res = await tb.run(hw.micro(progs, 2))
    assert len(tb.starts) == 2 * len(progs)
    for i, m in enumerate(progs):
        assert res[m.name]["bad_status"] == 0, m.name
        for r in range(2):
            got = {n: res[m.name]["counters"][n][r] for n in S.COUNTERS}
            want = hw.micro_counters(tb.spec, m, i, tb.timing, tb.starts[2 * i + r])
            assert got == want, f"{m.name} run {r}: measured {got} != predicted {want}"
    dut._log.info("cl_micro: %d programs, cycles %s", len(progs),
                  {m.name: res[m.name]["counters"]["cycles"] for m in progs})


@cocotb.test()
async def cl_sram(dut):
    """SRAM-only mode (stage 14): see the module docstring."""
    tb = ClTB(dut)
    sp = tb.spec
    if not sp.sram_aw:
        dut._log.info("cl_sram: configuration %s has no on-chip memory", sp.name)
        return
    await tb.start()
    await tb.run(ses.wait_ddr(interval_s=200e-9))
    rng = np.random.default_rng(simlib.seed_from_env())
    have_mnist = (simlib.ROOT / "benchmarks" / "models" / "mnist_cnn_int8.onnx").exists()
    cases = [("selftest", "")] + ([("mnist", "")] if have_mnist else [])
    if have_mnist and sp.cfg.w_aff:
        cases.append(("mnist", "AF4"))
    summary = {}
    for name, wf in cases:
        net = network_for(sp, name, wf)
        cm = compile_for(sp, net)
        assert cm.dram.top <= sp.sram_bytes, f"{name} does not fit the on-chip memory"
        # the same program whatever memory it is compiled for
        assert compile_for(sp.on_sram(), net).words == cm.words
        x = net.input
        label = f"{name}{' ' + wf if wf else ''}"
        for memory, runs in ((S.MEM_SRAM, 4), (S.MEM_DDR4, 2)):
            await tb.select(memory)
            await tb.run(ses.load(cm))
            assert await tb.run(ses.loaded(cm)), "load check through PCIS failed"
            seen = []
            for k in range(runs):
                await ClockCycles(dut.clk_i, int(rng.integers(1, 1500)))   # any start time
                xq = rng.integers(-128, 128, (x.h, x.w, x.c))
                res = await tb.infer_checked(cm, xq, f"{label} input {k}", probes=True)
                seen.append({n: res[n] for n in S.COUNTERS})
            if memory == S.MEM_SRAM:
                assert all(s == seen[0] for s in seen), f"{label}: counters differ between runs"
                assert len({s % tb.timing.t_refi for s in tb.starts[-runs:]}) > 1
            summary[f"{label} / {memory}"] = sorted({s["cycles"] for s in seen})
    if sp.sram_aw > S.SRAM_AW:
        # several banks (stage 15): a beat at a random place of every MiB, written and read
        # back through PCIS, then all of them again (no bank answers for another)
        await tb.select(S.MEM_SRAM)
        mib = 1 << 20
        spots = [(b * mib + int(rng.integers(0, mib // 64)) * 64, rng.bytes(192))
                 for b in range(sp.sram_bytes // mib)]
        for a, d in spots:
            await tb.run(ses.write_mem(a, d))
        await tb.run(ses.sync_mem(spots[-1][0]))
        for a, d in spots:
            assert bytes(await tb.run(ses.read_mem(a, len(d)))) == d, f"on-chip memory at 0x{a:x}"
        await tb.select(S.MEM_DDR4)
    dut._log.info("cl_sram: cycles %s", summary)


@cocotb.test()
async def cl_llm(dut):
    """Stage 18 (ADR-0030): a small random language model through the F2 CL with the host
    sequences of pulsar.f2.llm, from the on-chip memory and through the DDR4: every token
    equals the integer reference, all ten counters equal the cycle model, and on the
    on-chip memory they are the same at every position."""
    tb = ClTB(dut)
    sp = tb.spec
    if not sp.cfg.tfm:
        dut._log.info("cl_llm: configuration %s has no transformer unit", sp.name)
        return
    from pulsar.f2 import llm as L
    from pulsar.llm import build as LB
    from pulsar.llm import model as LM
    from pulsar.llm.compile import compile_llm
    small = LM.Config(d=32, layers=2, heads=2, kv_heads=2, ffn=48, vocab=64, rope_theta=100.0, max_seq=16)
    # ADR-0032, option A: layers of several steps, the LOADs of step k + 1 before the compute of step k
    wide = LM.Config(d=128, layers=2, heads=4, kv_heads=4, ffn=192, vocab=64, rope_theta=100.0, max_seq=16)
    await tb.start()
    await tb.run(ses.wait_ddr(interval_s=200e-9))
    cases = [(small, False, 13), (wide, True, 5)]
    if sp.cfg.vec_len > 1024:
        # stage 23: an MLP longer than 1,024 (vectors of 2,048 elements)
        cases.append((LM.Config(d=64, layers=1, heads=2, kv_heads=2, ffn=1104, vocab=64, rope_theta=100.0,
                                max_seq=16), True, 3))
    for mc, early, count in cases:
        model = LM.random_model(mc, seed=5)
        rng = np.random.default_rng(6)
        wins = [rng.integers(0, mc.vocab, 16) for _ in range(12)]
        q = LB.quantize(model, LB.Calib(model, wins, rows=8), wins, "AF4", method="gptq", aff_group=1)
        b = L.bundle_of(compile_llm(q, sp.cfg, 1 << 20, early_load=early))
        prompt = [1, 9, 4]
        want = q.generate(prompt, count)
        seen = {}
        for memory in (S.MEM_SRAM, S.MEM_DDR4):
            await tb.select(memory)
            await tb.run(L.load(b))
            assert await tb.run(L.loaded(b)), "load check through PCIS failed"
            res = await tb.run(L.init(b))
            assert res["status"] & 0b110 == 0b010
            valids = tb.ddr_valids
            out, runs = await tb.run(L.generate(b, prompt, count))
            assert out == want, f"{memory}: {out} != {want}"
            for pos, r in enumerate(runs):
                if memory == S.MEM_SRAM:
                    timing = sp.sram
                else:
                    t = tb.timing
                    timing = replace(t, refresh_phase=(t.refresh_phase + tb.starts[len(tb.starts) - len(runs) + pos])
                                     % t.t_refi)
                pred, _ = L.predicted(sp, b, out[pos], pos, timing)
                meas = {k: r[k] for k in S.COUNTERS}
                assert meas == pred, f"{memory} position {pos}: measured {meas} != predicted {pred}"
            if memory == S.MEM_SRAM:
                assert tb.ddr_valids == valids, "the sh_ddr port saw a VALID in the on-chip mode"
                assert len({r["cycles"] for r in runs}) == 1, "cycles per token differ on the on-chip memory"
            seen[memory] = sorted({r["cycles"] for r in runs})
        dut._log.info("cl_llm%s: %d tokens equal the reference from both memories; cycles per token %s",
                      " (early loads)" if early else "", len(want), seen)


@cocotb.test()
async def cl_llm_bundle(dut):
    """Opt-in (LLM_F2_BUNDLE=<name>, stage 23): a bundle of benchmarks/llm_f2.py through the
    F2 CL from the on-chip memory. The first tokens of its first prompt: every next token
    equals the integer reference and all ten counters equal the bundle's cycle model."""
    name = os.environ.get("PULSAR_P_LLM_BUNDLE", "")
    if not name:
        dut._log.info("cl_llm_bundle: opt-in (LLM_F2_BUNDLE=<bundle>)")
        return
    from pulsar.f2 import llm as L
    tb = ClTB(dut)
    sp = tb.spec
    b = L.Bundle.load(simlib.ROOT / "benchmarks" / "results" / "llm_f2_bundle" / name)
    assert len(b.data) <= sp.sram_bytes, "the image does not fit the on-chip memory"
    pred = b.meta["predicted"][S.MEM_SRAM]["counters"]
    ref = b.meta["prompts"][0]["tokens"]
    count = int(os.environ.get("PULSAR_P_LLM_TOKENS", "3"))
    await tb.start()
    await tb.run(ses.wait_ddr(interval_s=200e-9))
    await tb.select(S.MEM_SRAM)
    await tb.run(L.load(b))
    assert await tb.run(L.loaded(b)), "load check through PCIS failed"
    res = await tb.run(L.init(b))
    assert res["status"] & 0b110 == 0b010
    for pos in range(count):
        r = await tb.run(L.token(b, ref[pos], pos))
        meas = {n: r[n] for n in S.COUNTERS}
        assert r["next"] == ref[pos + 1] or pos + 1 < len(b.meta["prompts"][0]["prompt_tokens"]), \
            f"position {pos}: next token {r['next']} != reference {ref[pos + 1]}"
        assert meas == pred, f"position {pos}: measured {meas} != cycle model {pred}"
        dut._log.info("cl_llm_bundle %s: position %d, next %d, %d cycles = model", name, pos, r["next"], r["cycles"])
    # one position late in the context (its key / value rows of earlier positions are not
    # written: the token is not compared, the counters are)
    r = await tb.run(L.token(b, ref[200], 200))
    assert {n: r[n] for n in S.COUNTERS} == pred, "position 200: counters differ from the cycle model"
    dut._log.info("cl_llm_bundle %s: %d tokens equal the reference, %d cycles per token at every position = model",
                  name, count, pred["cycles"])


def _run(name: str, cases, extra=None):
    sp = S.CONFIGS[name]
    simlib.run("pulsar_cl_core", "test_cl", sp.cl_params(), block="aws_f2_cl",
               filelist=simlib.ROOT / "fpga" / "aws_f2" / "cl_core.f", testcase=cases,
               extra_env={"PULSAR_F2_CONFIG": name, **(extra or {})})


def test_cl_n16():
    _run("n16", ["cl_registers", "cl_selftest", "cl_mnist", "cl_xsim_trace", "cl_micro"])


def test_cl_n16v2():
    """Stage 14: decoder v2 + on-chip memory + port probes; the DDR4 path as before."""
    _run("n16v2", ["cl_registers", "cl_selftest", "cl_mnist", "cl_xsim_trace", "cl_micro",
                   "cl_sram"])


def test_cl_n16v3():
    """Stage 15: the 16 MiB on-chip memory (16 banks, read latency 16); the DDR4 path as before."""
    _run("n16v3", ["cl_registers", "cl_selftest", "cl_xsim_trace", "cl_sram"])


def test_cl_n16t():
    """Stage 18: the transformer unit next to the 16 MiB on-chip memory; a language model."""
    _run("n16t", ["cl_registers", "cl_llm"])


def test_cl_n16w():
    """Stage 22 (ADR-0032): the 512-bit weight path (eight weight rows per cycle) with the
    transformer unit and the 16 MiB on-chip memory; networks and a language model."""
    _run("n16w", ["cl_registers", "cl_selftest", "cl_mnist", "cl_sram", "cl_llm"])


def test_cl_n16x():
    """Stage 23 (ADR-0033): n16w with 28 MiB of on-chip memory in UltraRAM and block RAM
    banks, the key / value memory in block RAM, vectors of 2,048 elements."""
    _run("n16x", ["cl_registers", "cl_selftest", "cl_mnist", "cl_sram", "cl_llm"])


def test_cl_llm_bundle():
    """Opt-in (LLM_F2_BUNDLE=stories42M-n16x [LLM_F2_CONFIG=n16x] [LLM_F2_TOKENS=3]): tokens of
    a real model through the F2 CL against its reference tokens and cycle model."""
    if not os.environ.get("LLM_F2_BUNDLE"):
        pytest.skip("set LLM_F2_BUNDLE=<bundle> to run")
    _run(os.environ.get("LLM_F2_CONFIG", "n16x"), "cl_llm_bundle",
         {"PULSAR_P_LLM_BUNDLE": os.environ["LLM_F2_BUNDLE"], "PULSAR_P_LLM_TOKENS": os.environ.get("LLM_F2_TOKENS", "3")})


def test_cl_n16s():
    """The fallback configuration: on-chip memory and probes without the weight decoder."""
    _run("n16s", ["cl_registers", "cl_sram"])


def test_cl_resnet18():
    """Opt-in (RESNET18_F2=1): the whole ResNet-18 through the F2 CL, N = 16
    (RESNET18_F2_CONFIG picks the configuration, n16 by default)."""
    if os.environ.get("RESNET18_F2", "0") == "0":
        pytest.skip("set RESNET18_F2=1 to run")
    _run(os.environ.get("RESNET18_F2_CONFIG", "n16"), "cl_resnet18", {"PULSAR_P_RESNET18_F2": "1"})


def test_cl_n32():
    """Opt-in (F2_N32=1): the N = 32 configuration (a large Verilator build)."""
    if os.environ.get("F2_N32", "0") == "0":
        pytest.skip("set F2_N32=1 to run")
    _run("n32", ["cl_registers", "cl_selftest", "cl_mnist"])
