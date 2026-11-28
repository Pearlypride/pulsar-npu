# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Phase-B board top (fpga/qmtech_xc7a100t/pulsar_qmtech_ddr3_top.sv) with LiteDRAM and
its DDR3 PHY model (ADR-0018), driven through its UART pins by the host code of
sw/pulsar/board (the same command sequences as on the board).

Large images (ResNet-18: weights, program) are written into the DDR3 model's bank
arrays through a simulation backdoor (stands for `pulsar-board load`); its byte layout
(LiteDRAM ROW_BANK_COL mapping, 128-bit DRAM words) is checked against UART writes and
reads in `link`. Every inference must return the golden output tensor; its cycle count
must equal, in all ten CSR counters, the cycle-exact LiteDRAM model
(pulsar.perf.litedram, ADR-0019) started from the controller state read from the RTL at
the program's first cycle, and must not exceed the guaranteed bound of the calibrated
DDR3 model (pulsar.perf.axi_mem.QMTECH_DDR3).

cocotb tests:
  link         ping, echo, DDR3 init over UART (DFII sequence), backdoor layout, memtest
  inference    BOARD_NET (selftest / mnist / resnet18) at random start offsets: exact
               output, counters = LiteDRAM model, cycles <= bound; AXI statistics
  latency      opt-in: LATENCY_RUNS back-to-back inferences (input by backdoor, start /
               counters over UART) at random offsets to the refresh timer -> the
               measured latency distribution of benchmarks/jitter.py; every run must
               equal the LiteDRAM model
  characterize micro-programs for the DDR3 model calibration (ADR-0018): streaming
               reads, single-beat reads (row hits / same-bank row misses / bank
               rotation), store then load; AXI event traces -> ddr3_characterize.json
"""
from __future__ import annotations

import json
import os

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.queue import Queue
from cocotb.triggers import ClockCycles, FallingEdge, ReadOnly, RisingEdge, Timer, with_timeout

import simlib
from pulsar.board import ddr3
from pulsar.board import protocol as p
from pulsar.board import session as s
from pulsar.compiler.predict import predict
from litedram_state import capture_state

SYS_NS = 10                     # LiteDRAM system clock (100 MHz); PULSAR clock = SYS / 2
OSC_NS = SYS_NS // 2            # sim wrapper input: both clocks derived from it (edges aligned)
P_NS = 2 * SYS_NS
SIM_PARAMS = {"CLK_HZ": 8000000, "BAUD": 1000000, "POR_BITS": 4}   # 8 PULSAR cycles / bit
SIM_UART_DIV = 8
LITEDRAM = simlib.ROOT / "build" / "litedram" / "sim"


class Uart:
    def __init__(self, dut, div):
        self.dut, self.bit = dut, div * P_NS
        self.rx = Queue()
        dut.uart_rx_i.value = 1
        cocotb.start_soon(self._monitor())

    async def _monitor(self):
        tx = self.dut.uart_tx_o
        while True:
            await FallingEdge(tx)
            await Timer(self.bit * 3 // 2, unit="ns")
            v = 0
            for i in range(8):
                v |= int(tx.value) << i
                await Timer(self.bit, unit="ns")
            assert int(tx.value) == 1, "UART stop bit"
            self.rx.put_nowait(v)

    async def send(self, data: bytes):
        pin = self.dut.uart_rx_i
        for b in data:
            for bit in [0] + [(b >> i) & 1 for i in range(8)] + [1]:
                pin.value = bit
                await Timer(self.bit, unit="ns")

    async def do(self, cmd) -> bytes:
        if isinstance(cmd, p.Wait):           # UART latency covers the DFII delays here
            return b""
        await self.send(cmd.tx)
        out = bytearray()
        for _ in range(cmd.rx_len):
            out.append(await with_timeout(self.rx.get(), 2000 * self.bit, "ns"))
        return bytes(out)

    async def execute(self, seq):
        try:
            cmd = next(seq)
            while True:
                cmd = seq.send(await self.do(cmd))
        except StopIteration as stop:
            return stop.value


class Backdoor:
    """Bank arrays of LiteDRAM's SDRAMPHYModel: native 128-bit word A (byte address
    16*A) = column word A[6:0], bank A[9:7], row A[23:10] (ROW_BANK_COL, BL8 x16)."""

    def __init__(self, dut):
        core = dut.u_mem.u_core
        self.banks = [getattr(core, f"mem_{k + 1}") for k in range(8)]

    @staticmethod
    def locate(word: int) -> tuple[int, int]:
        return (word >> 7) & 7, (word >> 10) * 128 + (word & 127)

    def poke(self, addr: int, data: bytes) -> None:
        assert addr % 16 == 0
        data = bytes(data) + bytes(-len(data) % 16)
        for off in range(0, len(data), 16):
            bank, idx = self.locate((addr + off) >> 4)
            self.banks[bank][idx].value = int.from_bytes(data[off:off + 16], "little")
            if off % (1 << 20) == 0:
                self._forget()
        self._forget()

    def _forget(self) -> None:
        """cocotb caches a handle per array element; drop them (ResNet-18: 2.6 M words)."""
        for b in self.banks:
            b._sub_handles.clear()

    def peek(self, addr: int, n: int) -> bytes:
        out = bytearray()
        a0 = addr - addr % 16
        for a in range(a0, addr + n, 16):
            bank, idx = self.locate(a >> 4)
            out += int(self.banks[bank][idx].value).to_bytes(16, "little")
        return bytes(out[addr - a0:addr - a0 + n])


async def start(dut) -> Uart:
    Clock(dut.sys_clk_i, OSC_NS, unit="ns").start()
    dut.key_n_i.value = 1
    dut.uart_rx_i.value = 1
    await ClockCycles(dut.sys_clk_i, 4 * (2 ** SIM_PARAMS["POR_BITS"]) + 128)
    return Uart(dut, SIM_UART_DIV)


def ddr_map() -> ddr3.Ddr3Map:
    return ddr3.Ddr3Map.load(LITEDRAM / "csr.json")


def model():
    spec = s.QMTECH_B
    net = os.environ.get("BOARD_NET", "selftest")
    cm = s.compile_for(spec, s.board_network(net, simlib.ROOT))
    return spec, cm


class AxiStats:
    """AXI timing of PULSAR's master port as served by LiteDRAM (PULSAR cycles):
    AR accepted -> first R beat, gaps between R beats, last W beat -> B."""

    def __init__(self, dut):
        self.dut = dut
        self.rd, self.gap, self.wr = [], [], []
        self.on = False
        cocotb.start_soon(self._run())

    async def _run(self):
        d = self.dut
        clk = d.u_mem.pulsar_clk_o
        cyc, ar_q, last_r, w_q = 0, [], None, []
        v = lambda n: int(getattr(d, n).value)  # noqa: E731
        while True:
            await RisingEdge(clk)
            cyc += 1
            if not self.on:
                continue
            if v("arvalid") and v("arready"):
                ar_q.append(cyc)
            if v("rvalid") and v("rready"):
                if last_r is None:
                    self.rd.append(cyc - ar_q.pop(0))
                else:
                    self.gap.append(cyc - last_r)
                last_r = None if v("rlast") else cyc
            if v("wvalid") and v("wready") and v("wlast"):
                w_q.append(cyc)
            if v("bvalid") and v("bready"):
                self.wr.append(cyc - w_q.pop(0))

    def summary(self) -> dict:
        f = lambda xs: {"n": len(xs), "min": min(xs), "max": max(xs),  # noqa: E731
                        "mean": float(np.mean(xs)),
                        "hist": {int(k): int(c) for k, c in zip(*np.unique(xs, return_counts=True))}} \
            if xs else {"n": 0}
        return {"read_first_beat": f(self.rd), "read_beat_gap": f(self.gap),
                "write_response": f(self.wr)}


class StartCapture:
    """LiteDRAM controller state at the first cycle of every PULSAR run (fetch run_q
    rises): the initial state of the cycle-exact model (pulsar.perf.litedram)."""

    def __init__(self, dut):
        self.dut, self.states = dut, []
        cocotb.start_soon(self._run())

    async def _run(self):
        d = self.dut
        run_q = d.u_pulsar.u_fetch.run_q
        prev = 0
        while True:
            await RisingEdge(d.u_mem.pulsar_clk_o)
            await ReadOnly()
            now = int(run_q.value)
            if now and not prev:
                self.states.append(capture_state(d.u_mem.u_core))
            prev = now


def exact(cm, state, res: dict) -> tuple[dict, list[str]]:
    """Cycle-exact prediction from the captured LiteDRAM state; differences from the
    measured CSR counters."""
    pred = dict(predict(cm, state).sim.counters)
    errs = [f"counter {k}: measured {res[k]}, LiteDRAM model {v}"
            for k, v in pred.items() if res.get(k) != v]
    return pred, errs


@cocotb.test()
async def link(dut):
    uart = await start(dut)
    info = await uart.execute(s.check_link(8))
    assert info["n"] == simlib.param("N", 8)
    m = ddr_map()
    ident = p.u32(await uart.do(p.ext_read(m.ident_addr)))
    assert ident & 0xFF == ord("P"), f"LiteDRAM identifier {ident:#x}"   # "PULSAR LiteDRAM"
    await uart.execute(ddr3.init(m))
    assert await uart.execute(ddr3.rd(m, "sdram_dfii_control")) == ddr3.HARDWARE
    bd = Backdoor(dut)
    rng = np.random.default_rng(simlib.seed_from_env())
    # UART write -> backdoor read (unaligned, crossing a 16-byte word and a bank).
    for base in (0x3F3, 0x7F0 + 3, 0x12345):
        data = rng.integers(0, 256, 29, np.uint8).tobytes()
        await uart.execute(s.write_mem(base, data))
        assert bd.peek(base, len(data)) == data, f"backdoor layout at {base:#x}"
    # Backdoor write -> UART read.
    data = rng.integers(0, 256, 64, np.uint8).tobytes()
    bd.poke(0x40000, data)
    assert await uart.execute(s.read_mem(0x40000 + 5, 40)) == data[5:45]


@cocotb.test()
async def inference(dut):
    uart = await start(dut)
    m = ddr_map()
    await uart.execute(ddr3.init(m))
    spec, cm = model()
    bd = Backdoor(dut)
    bd.poke(0, bytes(cm.dram.data[:cm.dram.top]))          # = pulsar-board load
    stats = AxiStats(dut)
    cap = StartCapture(dut)
    rng = np.random.default_rng(simlib.seed_from_env())
    x = cm.net.input
    runs = []
    bound = s.bound_cycles(spec, cm)
    for k in range(simlib.param("RUNS", 2)):
        xq = rng.integers(-128, 128, (x.h, x.w, x.c))
        exp = s.expected(spec, cm, xq, counters=False)
        # Random start offset relative to the DDR3 refresh timer.
        await ClockCycles(dut.u_mem.pulsar_clk_o, int(rng.integers(0, 2000)))
        stats.on = True
        res = await uart.execute(s.infer(cm, xq))
        stats.on = False
        errs = s.compare(res, exp, counters=False)
        state = cap.states.pop()
        pred, perrs = exact(cm, state, res)
        errs += perrs
        runs.append({"cycles": res["cycles"], "counters": {c: res[c] for c in p.COUNTERS},
                     "model": pred["cycles"], "refresh_count": state.refresh_count})
        dut._log.info("run %d: %d cycles measured, LiteDRAM model %d, ideal %d, bound %d", k,
                      res["cycles"], pred["cycles"], exp["ideal_cycles"], bound)
        out = {"net": os.environ.get("BOARD_NET"), "ideal": exp["ideal_cycles"],
               "bound": bound, "runs": runs, "axi": stats.summary()}
        with open(f"board_ddr3_{os.environ.get('BOARD_NET')}.json", "w") as f:
            json.dump(out, f, indent=1)
        dut._log.info("AXI timing: %s", {k: {kk: vv for kk, vv in v.items() if kk != "hist"}
                                         for k, v in out["axi"].items()})
        assert not errs, "; ".join(errs)
        assert res["cycles"] <= bound, f"measured {res['cycles']} > bound {bound}"


@cocotb.test()
async def latency(dut):
    n = simlib.param("LATENCY_RUNS", 0)
    if n == 0:
        return
    uart = await start(dut)
    await uart.execute(ddr3.init(ddr_map()))
    spec, cm = model()
    bd = Backdoor(dut)
    bd.poke(0, bytes(cm.dram.data[:cm.dram.top]))
    rng = np.random.default_rng(simlib.seed_from_env())
    x, b, y = cm.net.input, cm.x_buf, cm.y_buf
    bb = cm.cfg.beat_bytes
    cap = StartCapture(dut)
    cycles, model_cycles, phases, wrong, inexact = [], [], [], 0, []
    for k in range(n):
        xq = rng.integers(-128, 128, (x.h, x.w, x.c))
        img = cm.image_with_input(xq)
        bd.poke(b.addr, bytes(img[b.addr:b.addr + b.rows() * bb]))
        await ClockCycles(dut.u_mem.pulsar_clk_o, int(rng.integers(0, 1000)))
        res = await uart.execute(s.run_program(cm.prog_addr))
        out = np.zeros(y.addr + y.rows() * bb, np.uint8)
        out[y.addr:] = np.frombuffer(bd.peek(y.addr, y.rows() * bb), np.uint8)
        exp = s.expected(spec, cm, xq, counters=False) if k < 20 else None
        if exp is not None and not np.array_equal(cm.read_tensor(out), exp["y"]):
            wrong += 1
        cycles.append(res["cycles"])
        state = cap.states.pop()
        pred, errs = exact(cm, state, res)
        model_cycles.append(pred["cycles"])
        phases.append(state.refresh_count)
        if errs:
            inexact.append((k, errs))
        if k % 50 == 0:
            dut._log.info("latency run %d: %d cycles, LiteDRAM model %d", k, res["cycles"],
                          pred["cycles"])
    with open(f"latency_{os.environ.get('BOARD_NET')}.json", "w") as f:
        json.dump({"net": os.environ.get("BOARD_NET"), "cycles": cycles,
                   "model_cycles": model_cycles, "refresh_count": phases,
                   "outputs_checked": min(n, 20), "wrong": wrong, "inexact": inexact}, f)
    assert wrong == 0
    assert not inexact, f"{len(inexact)} runs differ from the LiteDRAM model: {inexact[:3]}"


class AxiTrace:
    """Every AXI event of PULSAR's master port, in PULSAR cycles."""

    def __init__(self, dut):
        self.dut, self.on = dut, False
        self.clear()
        cocotb.start_soon(self._run())

    def clear(self):
        self.ar, self.r, self.aw, self.wl, self.b = [], [], [], [], []
        self.stall = {"ar": 0, "aw": 0, "w": 0, "ar_max": 0, "aw_max": 0, "w_max": 0}

    async def _run(self):
        d = self.dut
        v = lambda n: int(getattr(d, n).value)  # noqa: E731
        cyc = 0
        run = {"ar": 0, "aw": 0, "w": 0}
        ar_start = None
        while True:
            await RisingEdge(d.u_mem.pulsar_clk_o)
            cyc += 1
            if not self.on:
                continue
            for ch in ("ar", "aw", "w"):            # valid without ready: back-pressure
                if v(f"{ch}valid") and not v(f"{ch}ready"):
                    run[ch] += 1
                    self.stall[ch] += 1
                    self.stall[f"{ch}_max"] = max(self.stall[f"{ch}_max"], run[ch])
                else:
                    run[ch] = 0
            if v("arvalid") and ar_start is None:
                ar_start = cyc
            if v("arvalid") and v("arready"):
                # Latency counts from the first cycle ARVALID was high (the model
                # accepts AR at once).
                self.ar.append((ar_start, v("araddr"), v("arlen") + 1, v("arid")))
                ar_start = None
            if v("rvalid") and v("rready"):
                self.r.append((cyc, v("rlast"), v("rid")))
            if v("awvalid") and v("awready"):
                self.aw.append((cyc, v("awaddr"), v("awlen") + 1))
            if v("wvalid") and v("wready") and v("wlast"):
                self.wl.append(cyc)
            if v("bvalid") and v("bready"):
                self.b.append(cyc)

    def analyse(self) -> dict:
        """Per DMA read burst (id 0): first-beat latency and beat gaps; write responses."""
        bursts = [a for a in self.ar if a[3] == 0]
        beats = [r for r in self.r if r[2] == 0]
        lat, gaps, k = [], [], 0
        for (t_ar, _a, n, _i) in bursts:
            ts = [beats[k + j][0] for j in range(n)]
            k += n
            lat.append(ts[0] - t_ar)
            gaps += [b - a for a, b in zip(ts, ts[1:])]
        wr = [b - w for w, b in zip(self.wl, self.b)]
        return {"read_latency": lat, "beat_gaps": gaps, "write_response": wr,
                "read_beats": [t for t, _l, _i in beats], "stall": dict(self.stall)}


@cocotb.test()
async def characterize(dut):
    """Calibration micro-programs; not part of the regression (opt-in: CHARACTERIZE=1)."""
    if simlib.param("CHARACTERIZE", 0) == 0:
        return
    from pulsar.isa.encoding import Buf, End, Load, Program, Store, encode
    uart = await start(dut)
    m = ddr_map()
    await uart.execute(ddr3.init(m))
    bd = Backdoor(dut)
    tr = AxiTrace(dut)
    rng = np.random.default_rng(simlib.seed_from_env())
    bd.poke(0x100000, rng.integers(0, 256, 1 << 20, np.uint8).tobytes())
    progs = {
        "stream": [Load(Buf.A, 0, 0x100000, seg_rows=8192)],
        "single_hit": [Load(Buf.A, 0, 0x100000, seg_count=1024, seg_rows=1, dram_stride=16)],
        "single_row_miss": [Load(Buf.A, 0, 0x100000, seg_count=48, seg_rows=1,
                                 dram_stride=16384)],
        "single_bank_rotate": [Load(Buf.A, 0, 0x100000, seg_count=512, seg_rows=1,
                                    dram_stride=2048)],
        "store_load": [Store(0, 0x180000, seg_rows=1024), Load(Buf.A, 0, 0x180000, seg_rows=1024)],
        "store_stream": [Store(0, 0x180000, seg_rows=1024), Store(0, 0x1C0000, seg_rows=1024)],
        "store_single_miss": [Store(0, 0x180000, seg_count=48, seg_rows=1, dram_stride=16384)],
    }
    out = {}
    for name, insns in progs.items():
        res_runs = []
        for rep in range(simlib.param("REPS", 3)):
            prog = Program(insns + [End()])
            bd.poke(0x10000, prog.to_bytes() + bytes(16 * 8))
            await ClockCycles(dut.u_mem.pulsar_clk_o, int(rng.integers(0, 400)))
            tr.clear()
            tr.on = True
            res = await uart.execute(s.run_program(0x10000))
            tr.on = False
            a = tr.analyse()
            a["cycles"] = res["cycles"]
            res_runs.append(a)
            dut._log.info("%s#%d: %d cycles, read latency min/median/max %s, max gap %s, "
                          "write resp %s, stalls %s", name, rep, res["cycles"],
                          (min(a["read_latency"]), int(np.median(a["read_latency"])),
                           max(a["read_latency"])) if a["read_latency"] else None,
                          max(a["beat_gaps"]) if a["beat_gaps"] else None,
                          (min(a["write_response"]), max(a["write_response"]))
                          if a["write_response"] else None, a["stall"])
        out[name] = res_runs
    with open("ddr3_characterize.json", "w") as f:
        json.dump(out, f)


def _filelist(tmp_path):
    """Generated LiteDRAM simulation core + the board filelist."""
    import subprocess
    import sys
    if not (LITEDRAM / "pulsar_litedram_sim.v").exists():
        subprocess.run([sys.executable, str(simlib.ROOT / "fpga/litedram/gen_litedram.py"),
                        "--target", "sim", "--out", str(LITEDRAM)], check=True)
    f = tmp_path / "board_ddr3.f"
    f.write_text(f"{simlib.ROOT / 'fpga/litedram/generated.vlt'}\n"
                 f"{LITEDRAM / 'pulsar_litedram_sim.v'}\n"
                 f"-F {simlib.ROOT / 'fpga/qmtech_xc7a100t/board_ddr3_sim.f'}\n")
    return f


def test_ddr3_characterize(tmp_path):
    """Opt-in (CHARACTERIZE=1): DDR3 model calibration traces (ADR-0018)."""
    pytest.importorskip("litedram")
    if os.environ.get("CHARACTERIZE", "0") == "0":
        pytest.skip("set CHARACTERIZE=1 to run")
    simlib.run("pulsar_qmtech_ddr3_top", "test_board_ddr3",
               {**SIM_PARAMS, **s.top_params(s.QMTECH_B, s.QMTECH_B_DEFAULTS)},
               block="board-ddr3-characterize", filelist=_filelist(tmp_path),
               testcase="characterize",
               extra_env={"PULSAR_P_CHARACTERIZE": "1", "PULSAR_P_REPS": os.environ.get("REPS", "3")})


def test_ddr3_latency(tmp_path):
    """Opt-in (LATENCY_RUNS=<n>, BOARD_NET=mnist): measured latency distribution."""
    pytest.importorskip("litedram")
    n = os.environ.get("LATENCY_RUNS", "0")
    if n == "0":
        pytest.skip("set LATENCY_RUNS to run")
    net = os.environ.get("BOARD_NET", "mnist")
    simlib.run("pulsar_qmtech_ddr3_top", "test_board_ddr3",
               {**SIM_PARAMS, **s.top_params(s.QMTECH_B, s.QMTECH_B_DEFAULTS)},
               block=f"board-ddr3-latency-{net}", filelist=_filelist(tmp_path),
               testcase="latency", extra_env={"BOARD_NET": net, "PULSAR_P_LATENCY_RUNS": n})


@pytest.mark.parametrize("net", ["selftest", "mnist", "resnet18"])
def test_board_ddr3(net, tmp_path):
    pytest.importorskip("litedram")
    models = simlib.ROOT / "benchmarks" / "models"
    if net == "mnist" and not (models / "mnist_cnn_int8.onnx").exists():
        pytest.skip("MNIST model not built (benchmarks/models/mnist_cnn.py)")
    if net == "resnet18" and (os.environ.get("RESNET18_FULL", "0") == "0"
                              or not (models / "resnet18_int8.onnx").exists()):
        pytest.skip("opt-in: RESNET18_FULL=1 and benchmarks/models/resnet18.py")
    runs = {"selftest": "3", "mnist": "2", "resnet18": "1"}[net]
    simlib.run("pulsar_qmtech_ddr3_top", "test_board_ddr3",
               {**SIM_PARAMS, **s.top_params(s.QMTECH_B, s.QMTECH_B_DEFAULTS)},
               block=f"board-ddr3-{net}", filelist=_filelist(tmp_path),
               testcase=["link", "inference"] if net == "selftest" else "inference",
               extra_env={"BOARD_NET": net, "PULSAR_P_RUNS": runs})
