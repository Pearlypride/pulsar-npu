# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Host command sequences for PULSAR on F2.

A sequence is a generator that yields requests and receives each result:

    ("rd", off)            32-bit read of the OCL BAR (AppPF BAR0)      -> int
    ("wr", off, value)     32-bit write of the OCL BAR                  -> None
    ("mem_wr", addr, data) write card DDR4 through PCIS (AppPF BAR4)    -> None
    ("mem_rd", addr, n)    read card DDR4 through PCIS                  -> bytes
    ("sleep", seconds)     let time pass (polling)                      -> None

``run(seq, device)`` executes one on a synchronous device (device.Mmio on an F2 instance,
device.ModelCard); the CL testbench (sim/aws_f2) executes the very same sequences through
its OCL / PCIS bus models.
"""
from __future__ import annotations

import numpy as np

from pulsar.board.session import compare, constant_regions  # noqa: F401  (re-exported)
from pulsar.compiler.backend import CompiledModel

from . import spec as S


def run(seq, dev):
    """Drive a sequence on a device with a ``do(request)`` method."""
    try:
        req = next(seq)
        while True:
            req = seq.send(dev.do(req))
    except StopIteration as e:
        return e.value


def _rd64(lo: int, hi: int):
    v_lo = yield ("rd", lo)          # reading LO latches HI
    v_hi = yield ("rd", hi)
    return (v_hi << 32) | v_lo


def probe():
    """CL magic, configuration, DDR4 state and PULSAR's ID register."""
    magic = yield ("rd", S.CL_MAGIC)
    if magic != S.MAGIC:
        raise IOError(f"OCL BAR0 + 0x1000 reads {magic:#010x}, expected {S.MAGIC:#010x}: "
                      "is the PULSAR AFI loaded?")
    cfg = yield ("rd", S.CL_CONFIG)
    st = yield ("rd", S.CL_STATUS)
    pid = yield ("rd", S.CSR_ID)
    mhz = yield ("rd", S.CL_CLK_MHZ)
    sram = (cfg >> 28) & 0xF
    return {"n": cfg & 0xFF, "axi_w": (cfg >> 8) & 0x7FFF, "tfm": bool(cfg >> 23 & 1), "ddr_ready": bool(st & 1),
            "id": pid, "pulsar_n": pid & 0xFF, "version": (pid >> 8) & 0xFF,
            "clk_mhz_nominal": mhz, "config_word": cfg,
            "w_pack": bool(cfg >> 24 & 1), "w_aff": bool(cfg >> 25 & 1),
            "w_zp": bool(cfg >> 26 & 1), "stage14": bool(cfg >> 27 & 1),
            "sram_bytes": (1 << (sram + 16)) if sram else 0,
            "memory": S.MEM_SRAM if st & S.ST_MEM_SEL else S.MEM_DDR4}


def select_mem(memory: str, polls: int = 100_000):
    """Choose the memory behind PULSAR's path and PCIS: ``ddr4`` or ``sram`` (CL register
    MEM_SEL). The CL switches when it is idle; wait until it has. Each memory keeps its
    own contents: load the network again after switching."""
    want = int(memory == S.MEM_SRAM)
    yield from sync_mem()
    yield ("wr", S.CL_MEM_SEL, want)
    for _ in range(polls):
        v = yield ("rd", S.CL_MEM_SEL)
        if v == want * 3:
            return
        yield ("sleep", 1e-6)
    raise TimeoutError(f"MEM_SEL reads {v:#x}: the CL did not switch to {memory} "
                       "(no on-chip memory in this AFI, or PULSAR busy)")


def read_probe(base: int):
    """The 16 registers of one port probe (S.CL_PROBE_DDR / S.CL_PROBE_SRAM)."""
    out = {}
    for i, name in enumerate(S.PROBE):
        out[name] = yield ("rd", base + 4 * i)
    return out


def read_probes():
    """Both port probes and the start time of the last run on the free-running counter."""
    ddr = yield from read_probe(S.CL_PROBE_DDR)
    sram = yield from read_probe(S.CL_PROBE_SRAM)
    lo = yield ("rd", S.CL_RUN_T_LO)
    hi = yield ("rd", S.CL_RUN_T_HI)
    st = yield ("rd", S.CL_STATUS)
    return {"ddr": ddr, "sram": sram, "run_t": (hi << 32) | lo,
            "sram_qfull": bool(st & S.ST_SRAM_QFULL)}


def wait_ddr(polls: int = 2000, interval_s: float = 1e-3):
    """Wait until the shell has calibrated the DDR4 (sh_cl_ddr_is_ready)."""
    for _ in range(polls):
        st = yield ("rd", S.CL_STATUS)
        if st & 1:
            return True
        yield ("sleep", interval_s)
    raise TimeoutError("DDR4 not calibrated (CL STATUS bit 0 stays 0)")


def measure_clock(interval_s: float = 0.05):
    """CL clock from the host: CL cycle counter against the shell's 4 ns global counter."""
    c0 = yield from _rd64(S.CL_CYCLES_LO, S.CL_CYCLES_HI)
    g0 = yield from _rd64(S.CL_GLOBAL_LO, S.CL_GLOBAL_HI)
    yield ("sleep", interval_s)
    c1 = yield from _rd64(S.CL_CYCLES_LO, S.CL_CYCLES_HI)
    g1 = yield from _rd64(S.CL_GLOBAL_LO, S.CL_GLOBAL_HI)
    dg = g1 - g0
    return {"cycles": c1 - c0, "global_ticks": dg,
            "mhz": (c1 - c0) / (dg * S.GLOBAL_NS * 1e-3) if dg else None}


def write_mem(addr: int, data: bytes, chunk: int = 1 << 20, progress=None):
    for off in range(0, len(data), chunk):
        yield ("mem_wr", addr + off, data[off:off + chunk])
        if progress:
            progress(min(off + chunk, len(data)), len(data))


def read_mem(addr: int, n: int, chunk: int = 1 << 20):
    out = b""
    for off in range(0, n, chunk):
        out += yield ("mem_rd", addr + off, min(chunk, n - off))
    return out


def sync_mem(addr: int = 0, polls: int = 100_000):
    """Make earlier PCIS writes visible to PULSAR: PCIe writes are posted, and the OCL path
    (START) does not wait for the PCIS path. A read of BAR4 cannot pass the writes before it
    on the link, so once it returns they have all entered the CL; then the CL's count of
    PCIS writes in flight (CL register 0x24) must drop to 0."""
    yield ("mem_rd", addr, 64)
    for _ in range(polls):
        if (yield ("rd", S.CL_PCIS_WR)) == 0:
            return
        yield ("sleep", 1e-6)
    raise TimeoutError("PCIS writes still in flight")


def load(cm: CompiledModel, progress=None):
    """The whole DRAM image (program, weights, parameters, buffers) at address 0."""
    yield from write_mem(0, bytes(cm.dram.data[:cm.dram.top]), progress=progress)
    yield from sync_mem()


def loaded(cm: CompiledModel):
    """Is this network in card memory? Program and the first 256 bytes of every constant
    region compared."""
    checks = [(cm.prog_addr, 16 * len(cm.program))]
    checks += [(addr, min(n, 256)) for addr, n in constant_regions(cm)]
    for addr, n in checks:
        got = yield from read_mem(addr, n)
        if got != bytes(cm.dram.data[addr:addr + n]):
            return False
    return True


def run_program(prog_addr: int, poll_s: float = 1e-5, max_polls: int = 10 ** 7):
    yield ("wr", S.CSR_STATUS, 0b110)        # clear DONE / ERROR
    yield ("wr", S.CSR_PROG, prog_addr)
    yield ("wr", S.CSR_CTRL, 0b11)           # START, IRQ enable (MSI-X vector 0)
    for _ in range(max_polls):
        st = yield ("rd", S.CSR_STATUS)
        if not st & 1 and st & 0b110:
            break
        yield ("sleep", poll_s)
    else:
        raise TimeoutError("PULSAR still busy")
    res = {"status": st}
    for i, name in enumerate(S.COUNTERS):
        res[name] = yield ("rd", S.CSR_CNT0 + 4 * i)
    yield ("wr", S.CSR_STATUS, 0b010)        # clear DONE (drops the IRQ line)
    return res


def infer(cm: CompiledModel, xq: np.ndarray):
    """Write the input tensor, run, read the output tensor: counters and ``y``."""
    b = cm.x_buf
    img = cm.image_with_input(xq)
    n_in = b.rows() * cm.cfg.beat_bytes
    yield from write_mem(b.addr, bytes(img[b.addr:b.addr + n_in]))
    yield from sync_mem(b.addr)
    res = yield from run_program(cm.prog_addr)
    y = cm.y_buf
    n_out = y.rows() * cm.cfg.beat_bytes
    raw = yield from read_mem(y.addr, n_out)
    dram = np.zeros(y.addr + n_out, np.uint8)
    dram[y.addr:] = np.frombuffer(raw, np.uint8)
    res["y"] = cm.read_tensor(dram)
    return res
