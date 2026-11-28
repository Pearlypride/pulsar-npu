# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Board command sequences and the board configuration (QMTECH XC7A100T, phase A).

A sequence is a generator that yields ``protocol.Cmd`` and receives each reply; the
serial ``Board.execute`` and the cocotb board testbench run the very same sequences.
Expected results come from the golden machine (bit-exact output) and the cycle-exact
model with the board memory's timing (all 10 performance counters).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pulsar.compiler.backend import CompiledModel, compile_network
from pulsar.compiler.ir import Network
from pulsar.compiler.predict import predict
from pulsar.config import PulsarConfig
from pulsar.golden.machine import Machine
from pulsar.perf.axi_mem import QMTECH_DDR3, MemTiming

from . import protocol as p


@dataclass(frozen=True)
class BoardSpec:
    name: str
    cfg: PulsarConfig
    mem_bytes: int
    mem: MemTiming          # timing of the board memory as seen by PULSAR
    align: int = 256        # compiler region alignment (small on-chip memory)
    clock_mhz: float = 50.0  # core clock of the bitstream (PLL_DIV = 20, ADR-0015)


# Phase A (ADR-0015). The memory is block RAM with the timing of
# fpga/common/pulsar_axi_bram.sv (RD_LAT = B_LAT = 2); scratchpads are smaller than in the
# KV260 configuration because block RAM is shared with it; no activation table.
#
# Default bitstream: N = 8, 64-bit memory of 256 KiB (99 DSP48E1), 50 MHz (routed Fmax
# 55-69 MHz depending on the placement, ADR-0015). Must match the defaults of pulsar_qmtech_top.sv.
QMTECH_A = BoardSpec("qmtech_xc7a100t",
                     PulsarConfig(n=8, axi_w=64, wbuf_rows=512, abuf_rows=2048, acc_rows=512,
                                  act_lut=False),
                     32768 * 8, MemTiming(rd_latency=2, b_latency=2))

# Largest array that fits the XC7A100T: N = 12, 128-bit memory of 320 KiB, 4 shared
# requantization lanes (163 DSP48E1). Synthesises and places; open-source routing has
# not converged yet (ADR-0015). `scripts/build_qmtech.sh pulsar $(top_params)`.
QMTECH_A12 = BoardSpec("qmtech_xc7a100t_n12",
                       PulsarConfig(n=12, wbuf_rows=512, abuf_rows=2048, acc_rows=512,
                                    rq_lanes=4, act_lut=False),
                       20480 * 16, MemTiming(rd_latency=2, b_latency=2))

BOARD_SPECS = {8: QMTECH_A, 12: QMTECH_A12}

# Phase B (ADR-0018): the network lives in the 256 MB DDR3 behind LiteDRAM; block RAM
# is free for larger scratchpads. Memory timing = the DDR3 model calibrated in
# simulation (LiteDRAM + PHY model); its bound is the guaranteed latency.
QMTECH_B = BoardSpec("qmtech_xc7a100t_ddr3",
                     PulsarConfig(n=8, axi_w=128, wbuf_rows=1024, abuf_rows=8192, acc_rows=1024,
                                  act_lut=False),
                     256 << 20, QMTECH_DDR3, align=4096)
QMTECH_B_DEFAULTS = QMTECH_B     # = parameter defaults of pulsar_qmtech_ddr3_top.sv


def top_params(spec: BoardSpec, ref_spec: BoardSpec = QMTECH_A) -> dict[str, int]:
    """Board-top parameters that differ from its defaults (ref_spec: QMTECH_A for
    pulsar_qmtech_top, QMTECH_B for pulsar_qmtech_ddr3_top)."""
    def params(sp):
        out = sp.cfg.rtl_params()
        if sp.mem_bytes <= 1 << 20:                         # block-RAM memory (phase A)
            out["MEM_WORDS"] = sp.mem_bytes // sp.cfg.beat_bytes
        return out
    ref, mine = params(ref_spec), params(spec)
    return {k: v for k, v in mine.items() if ref.get(k) != v and k != "DMA_MAX_OUT"}


def compile_for(spec: BoardSpec, net: Network) -> CompiledModel:
    """Compile for the board. The DRAM image is only as large as needed (64 MB first for
    the 256 MB DDR3 of phase B; host and simulation keep several copies of it)."""
    for size in sorted({min(spec.mem_bytes, 64 << 20), spec.mem_bytes}):
        try:
            return compile_network(net, spec.cfg, dram_size=size, align=spec.align)
        except MemoryError:
            if size == spec.mem_bytes:
                raise
    raise AssertionError("unreachable")


def expected(spec: BoardSpec, cm: CompiledModel, xq: np.ndarray, counters: bool = True) -> dict:
    """Golden output tensor and predicted counters for input ``xq``. counters=False
    (DDR3, phase B): only the ideal cycle count (DDR effects removed) is predicted
    exactly; see bound_cycles() for the guaranteed upper bound."""
    mach = Machine(cm.cfg, cm.image_with_input(xq)).run(cm.program, max_insns=10 ** 8)
    if not counters:
        return {"y": cm.read_tensor(mach.dram),
                "ideal_cycles": predict(cm, spec.mem.ideal()).total_cycles}
    pred = predict(cm, spec.mem)
    return {"y": cm.read_tensor(mach.dram), "counters": dict(pred.sim.counters),
            "layer_cycles": pred.layer_cycles}


def bound_cycles(spec: BoardSpec, cm: CompiledModel, exhaustive: bool = False) -> int:
    """Guaranteed latency (cycles) of one inference under the board's memory model."""
    from pulsar.compiler.predict import latency_bound
    return latency_bound(cm, spec.mem, exhaustive=exhaustive).bound.total_cycles


# ------------------------------------------------------------------ sequences
def check_link(n_echo: int = 16):
    """Ping (PULSAR ID) and an echo of ``n_echo`` bytes."""
    info = p.parse_ping((yield p.ping()))
    for b in range(n_echo):
        v = (b * 37 + 11) & 0xFF
        got = yield p.echo(v)
        if got != bytes([v]):
            raise IOError(f"echo: sent {v:#04x}, got {got!r}")
    return info


def write_mem(addr: int, data: bytes, chunk: int = 4096, progress=None):
    for off in range(0, len(data), chunk):
        p.ack((yield p.mem_write(addr + off, data[off:off + chunk])))
        if progress:
            progress(min(off + chunk, len(data)), len(data))


def read_mem(addr: int, n: int, chunk: int = 4096):
    out = b""
    for off in range(0, n, chunk):
        out += yield p.mem_read(addr + off, min(chunk, n - off))
    return out


def constant_regions(cm: CompiledModel) -> list[tuple[int, int]]:
    """(address, length) of memory the program never writes: program, weights,
    parameters (everything below the allocator top except the tensor buffers)."""
    bb = cm.cfg.beat_bytes
    bufs = [cm.x_buf] + [pl.yout for pl in cm.plans]
    written = sorted((b.addr, b.addr + b.rows() * bb) for b in bufs)
    out, pos = [], 0
    for lo, hi in written + [(cm.dram.top, cm.dram.top)]:
        if lo > pos:
            out.append((pos, lo - pos))
        pos = max(pos, hi)
    return out


def load(cm: CompiledModel, progress=None):
    """Program, weights and parameters (everything except the input tensor)."""
    yield from write_mem(0, bytes(cm.dram.data[:cm.dram.top]), progress=progress)


def run_program(prog_addr: int, max_polls: int = 10 ** 7):
    p.ack((yield p.csr_write(p.CSR_STATUS, 0b110)))  # clear DONE / ERROR
    p.ack((yield p.csr_write(p.CSR_PROG, prog_addr)))
    p.ack((yield p.csr_write(p.CSR_CTRL, 1)))
    for _ in range(max_polls):
        st = p.u32((yield p.csr_read(p.CSR_STATUS)))
        if not st & 1:
            break
    else:
        raise TimeoutError("PULSAR still busy")
    res = {"status": st}
    for i, name in enumerate(p.COUNTERS):
        res[name] = p.u32((yield p.csr_read(p.CSR_CNT0 + 4 * i)))
    return res


def infer(cm: CompiledModel, xq: np.ndarray):
    """Write the input, run, read the output; returns counters and the output tensor."""
    b = cm.x_buf
    img = cm.image_with_input(xq)
    n_in = b.rows() * cm.cfg.beat_bytes
    yield from write_mem(b.addr, bytes(img[b.addr:b.addr + n_in]))
    res = yield from run_program(cm.prog_addr)
    y = cm.y_buf
    n_out = y.rows() * cm.cfg.beat_bytes
    raw = yield from read_mem(y.addr, n_out)
    dram = np.zeros(y.addr + n_out, np.uint8)
    dram[y.addr:] = np.frombuffer(raw, np.uint8)
    res["y"] = cm.read_tensor(dram)
    return res


def compare(res: dict, exp: dict, counters: bool = True) -> list[str]:
    """Differences between a board run and the expectation (empty = exact match)."""
    errs = []
    if res["status"] & 0b110 != 0b010:
        errs.append(f"STATUS {res['status']:#x}: DONE not set or ERROR set")
    if not np.array_equal(res["y"], exp["y"]):
        errs.append("output tensor differs from the golden model")
    for k, v in (exp["counters"].items() if counters else ()):
        if res.get(k) != v:
            errs.append(f"counter {k}: measured {res.get(k)}, predicted {v}")
    return errs


def memh(data: np.ndarray, beat_bytes: int, words: int) -> str:
    """$readmemh text (one little-endian ``beat_bytes`` word per line) of ``data``."""
    raw = np.zeros(words * beat_bytes, np.uint8)
    raw[:len(data)] = data[:words * beat_bytes]
    rows = raw.reshape(words, beat_bytes)[:, ::-1]
    return "\n".join(r.tobytes().hex() for r in rows) + "\n"


def board_network(name: str, root) -> Network:
    """'selftest': fixed random 6-layer network; 'mnist': benchmarks/models (if built)."""
    if name == "selftest":
        from pulsar.compiler.testnets import random_net
        return random_net(np.random.default_rng(2026), name="selftest")
    if name in ("mnist", "resnet18"):
        from pulsar.compiler.onnx_frontend import load_qdq
        f = {"mnist": "mnist_cnn_int8.onnx", "resnet18": "resnet18_int8.onnx"}[name]
        return load_qdq(str(root / "benchmarks" / "models" / f), name)
    raise ValueError(name)
