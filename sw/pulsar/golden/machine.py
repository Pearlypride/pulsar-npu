# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Functional ISA-level golden model of the whole accelerator (``pulsar_top``).

Executes a program in program order (SYNC is a no-op here: a correctly
synchronized program has the same result under the concurrent DMA/compute
execution of the RTL). Every instruction is bit-exact with the hardware:
the final DRAM image of a program run on ``pulsar_top`` must equal
``Machine.dram`` after :meth:`Machine.run`.
"""
from __future__ import annotations

import numpy as np

from ..config import PulsarConfig
from ..isa.encoding import (Act, Buf, Conv, End, Gemm, Instruction, Load, Nop, Pool, Store, Sync,
                            Vec, as_conv)
from .array import tile_matmul, wrap_array
from .. import wfmt
from .postproc import requant
from .tfm import TfmUnit



def fmt_ok(w_fmt: int, cfg) -> bool:
    """ISA w_fmt values a build decodes: 0 always, 1..6 with W_PACK, 7 (affine) with W_AFF."""
    return w_fmt == 0 or (w_fmt <= 6 and cfg.w_pack) or (w_fmt == wfmt.ISA_AFFINE and cfg.w_aff)

class MachineError(RuntimeError):
    pass


class Machine:
    def __init__(self, cfg: PulsarConfig, dram: np.ndarray):
        self.cfg = cfg
        n = cfg.n
        self.dram = np.array(dram, dtype=np.uint8, copy=True)
        self.wbuf = np.zeros((cfg.wbuf_rows, cfg.wrow_bytes), np.int64)
        self.abuf = np.zeros((cfg.abuf_rows, n), np.int64)
        self.pbuf = np.zeros((cfg.pbuf_rows, n), np.int64)  # raw 32-bit lanes (unsigned)
        self.lut = np.zeros(256, np.int64)
        self.acc = np.zeros((cfg.acc_rows, n), np.int64)
        self.obuf = np.zeros((cfg.acc_rows, n), np.int64)
        # Transformer unit (stage 18, ADR-0030); its state survives from run to run.
        self.tfm = TfmUnit(n, vec_len=cfg.vec_len) if cfg.tfm else None
        # Activity counters for the energy estimate (pulsar.perf.energy): scratchpad row
        # accesses by kind, DRAM bytes moved.
        self.stats = {"macs": 0, "rows": 0, "insns": 0, "w_reads": 0, "a_reads": 0,
                      "acc_reads": 0, "acc_writes": 0, "o_writes": 0, "o_reads": 0,
                      "spad_writes": 0, "dram_bytes": 0}

    # ------------------------------------------------------------------ helpers
    def _check(self, cond: bool, msg: str) -> None:
        if not cond:
            raise MachineError(msg)

    def _dma_rows(self, i: Load | Store, row_beats: int):
        """Yield (spad_row, dram_byte_addr) for every scratchpad row of a DMA instruction."""
        bb = self.cfg.beat_bytes
        self._check(i.dram_addr % bb == 0 and i.dram_stride % bb == 0, "DMA address not beat-aligned")
        self._check(i.seg_count >= 1 and i.seg_rows >= 1, "empty DMA")
        base, stride = i.dram_addr, i.dram_stride
        if getattr(i, "idx", 0):                   # indexed LOAD (stage 18): one segment
            self._check(self.tfm is not None and i.seg_count == 1, "indexed LOAD")
            base, stride = (base + self.tfm.index(i.idx) * stride) & 0xFFFFFFFF, 0
        for s in range(i.seg_count):
            for r in range(i.seg_rows):
                yield (i.spad_addr + s * i.seg_rows + r,
                       base + s * stride + r * row_beats * bb)

    def _bytes(self, addr: int, count: int) -> np.ndarray:
        self._check(0 <= addr and addr + count <= len(self.dram), f"DRAM access {addr:#x} out of range")
        return self.dram[addr:addr + count]

    # ------------------------------------------------------------------ instructions
    def load(self, i: Load) -> None:
        n, cfg = self.cfg.n, self.cfg
        beats = i.seg_count * i.seg_rows * (cfg.p_row_beats if i.buf == Buf.P else 1)
        self.stats["spad_writes"] += beats
        self.stats["dram_bytes"] += beats * cfg.beat_bytes
        if i.buf in (Buf.W, Buf.A):
            mem = self.wbuf if i.buf == Buf.W else self.abuf
            for row, addr in self._dma_rows(i, 1):
                self._check(row < len(mem), f"LOAD {i.buf.name} row {row} out of range")
                mem[row] = self._bytes(addr, mem.shape[1]).astype(np.int8)
        elif i.buf == Buf.P:
            for row, addr in self._dma_rows(i, cfg.p_row_beats):
                self._check(row < len(self.pbuf), f"LOAD P row {row} out of range")
                self.pbuf[row] = self._bytes(addr, 4 * n).view("<u4")
        elif i.buf == Buf.L:
            for row, addr in self._dma_rows(i, 1):
                self._check(row < cfg.lut_rows, f"LOAD L row {row} out of range")
                bb = cfg.beat_bytes
                self.lut[row * bb:(row + 1) * bb] = self._bytes(addr, bb).astype(np.int8)
        elif i.buf == Buf.V and self.tfm is not None:
            wpr = n * 8 // 32
            for row, addr in self._dma_rows(i, 1):
                self._check((row + 1) * wpr <= len(self.tfm.vp), f"LOAD V row {row} out of range")
                self.tfm.vp[row * wpr:(row + 1) * wpr] = self._bytes(addr, n).view("<u4")
                if cfg.amax_par != 1:                      # the whole beat, for ARGMAX
                    self.tfm.vw[row] = self._bytes(addr, cfg.beat_bytes).view("<u4")
        else:
            raise MachineError(f"bad buffer {i.buf}")

    def store(self, i: Store) -> None:
        n = self.cfg.n
        self.stats["o_reads"] += i.seg_count * i.seg_rows
        self.stats["dram_bytes"] += i.seg_count * i.seg_rows * self.cfg.beat_bytes
        for row, addr in self._dma_rows(i, 1):
            self._check(row < len(self.obuf), f"STORE row {row} out of range")
            self._bytes(addr, n)[:] = self.obuf[row].astype(np.int8).view(np.uint8)

    def params(self, p_addr: int):
        self._check(p_addr + 3 <= len(self.pbuf), "parameter set out of range")
        rows = self.pbuf[p_addr:p_addr + 3]
        bias = rows[0].astype(np.uint32).astype(np.int32).astype(np.int64)
        mult = rows[1] & ((1 << 24) - 1)
        cfg = rows[2]
        shift = cfg & 0x3F
        zp = ((cfg >> 8) & 0xFF).astype(np.uint8).astype(np.int8).astype(np.int64)
        func = (cfg >> 16) & 0x3
        return bias, mult, shift, zp, func

    def postproc(self, acc_rows: np.ndarray, p_addr: int) -> np.ndarray:
        bias, mult, shift, zp, func = self.params(p_addr)
        return requant(acc_rows, bias, mult, shift, zp, func, self.lut)

    def compute(self, i: Conv | Gemm) -> None:
        c = as_conv(i)
        n = self.cfg.n
        self._check(c.m_x >= 1 and c.m_y >= 1, "empty CONV/GEMM")
        m = c.m_x * c.m_y
        self._check(fmt_ok(c.w_fmt, self.cfg), f"weight format {c.w_fmt} not in this build")
        self._check(c.w_fmt == 0 and c.w_shift == 0 or self.cfg.w_pack,
                    "packed weight format on a configuration without W_PACK")
        fmt, shift, sel = wfmt.from_isa(c.w_fmt, c.w_shift)
        self._check(self.cfg.w_par == 1 or wfmt.bits_of(fmt) in (4, 8),
                    "8- and 4-bit weight formats only on a configuration with w_par > 1")
        rows_w = self.cfg.tile_rows(fmt)
        self._check(c.w_addr + rows_w <= len(self.wbuf), "weight tile out of range")
        self._check(c.acc_addr + m <= len(self.acc), "ACC range out of range")
        rows = [c.a_base + y * c.a_stride_y + x * c.a_stride_x
                for y in range(c.m_y) for x in range(c.m_x)]
        self._check(max(rows) < len(self.abuf), "activation row out of range")
        a = self.abuf[rows]
        if self.cfg.w_pack:
            table = side = None
            if wfmt.loads_side_row(fmt):
                self._check(c.p_addr + 4 <= len(self.pbuf), "codebook / side row out of range")
                row = self.pbuf[c.p_addr + 3]
                if wfmt.is_codebook(fmt):
                    table = wfmt.table_from_row(row)
                else:
                    side = wfmt.side_from_row(row, sel)
            w = wfmt.decode_tile(self.wbuf[c.w_addr:c.w_addr + rows_w].reshape(-1, n), n, fmt, shift, table, side,
                                 self.cfg.w_zp)
        else:
            w = self.wbuf[c.w_addr:c.w_addr + n]
        res = tile_matmul(a, w, 32)
        dst = slice(c.acc_addr, c.acc_addr + m)
        if c.acc:
            res = wrap_array(self.acc[dst] + res, 32)
        if c.act:
            self.obuf[dst] = self.postproc(res, c.p_addr)
        else:
            self.acc[dst] = res
        self.stats["macs"] += m * n * n
        self.stats["rows"] += m
        self.stats["w_reads"] += rows_w
        self.stats["a_reads"] += m
        self.stats["acc_reads"] += m if c.acc else 0
        self.stats["acc_writes" if not c.act else "o_writes"] += m

    def act(self, i: Act) -> None:
        dst = slice(i.acc_addr, i.acc_addr + i.m)
        self._check(i.acc_addr + i.m <= len(self.acc), "ACT range out of range")
        self.obuf[dst] = self.postproc(self.acc[dst], i.p_addr)
        self.stats["acc_reads"] += i.m
        self.stats["o_writes"] += i.m

    def pool(self, i: Pool) -> None:
        """Lane-wise max / sum over a k_y x k_x window of ABUF rows (ADR-0017)."""
        self._check(i.m_x >= 1 and i.m_y >= 1, "empty POOL")
        m = i.m_x * i.m_y
        self._check(i.acc_addr + m <= len(self.acc), "POOL output range out of range")
        base = np.array([i.a_base + y * i.a_stride_y + x * i.a_stride_x
                         for y in range(i.m_y) for x in range(i.m_x)], np.int64)
        taps = np.array([r * i.tap_dy + c for r in range(i.k_y) for c in range(i.k_x)], np.int64)
        rows = (base[:, None] + taps[None, :]) & 0xFFFF     # 16-bit address arithmetic
        self._check(int(rows.max()) < len(self.abuf), "POOL activation row out of range")
        win = self.abuf[rows]                                # [m, taps, N]
        res = win.sum(axis=1) if i.sum else win.max(axis=1)
        dst = slice(i.acc_addr, i.acc_addr + m)
        if i.act:
            self.obuf[dst] = self.postproc(res, i.p_addr)
        else:
            self.acc[dst] = res
        self.stats["a_reads"] += m * len(taps)
        self.stats["acc_writes" if not i.act else "o_writes"] += m

    # ------------------------------------------------------------------ program
    def run(self, program: list[Instruction], max_insns: int = 1_000_000) -> "Machine":
        for k, i in enumerate(program):
            self._check(k < max_insns, "program too long")
            self.stats["insns"] += 1
            if isinstance(i, Load):
                self.load(i)
            elif isinstance(i, Store):
                self.store(i)
            elif isinstance(i, (Conv, Gemm)):
                self.compute(i)
            elif isinstance(i, Act):
                self.act(i)
            elif isinstance(i, Pool):
                self.pool(i)
            elif isinstance(i, Vec):
                self._check(self.tfm is not None, "VEC on a configuration without the transformer unit")
                self.tfm.run(self, i)
            elif isinstance(i, (Sync, Nop)):
                pass
            elif isinstance(i, End):
                return self
            else:
                raise MachineError(f"unknown instruction {i}")
        raise MachineError("program has no END")
