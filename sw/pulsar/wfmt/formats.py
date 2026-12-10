# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Packed weight formats (ADR-0024): bit-exact model of ``rtl/wdec``.

A weight tile is N beats of N weights (beat k = input channel k, lane c = output
channel c). In WBUF / DRAM it is a little-endian bit stream over
``tile_rows(n, bits)`` consecutive rows of N bytes: the code of weight (k, c) sits at
stream bits ``[(k*N + c)*bits +: bits]``. For 8 bits this is the plain INT8 layout.

The decoder turns a code into the INT8 weight the array multiplies with:

  integer formats    w = sign_extend(code) << shift        (modulo 2**8)
  codebook formats   w = table[code]                        (16 INT8 entries per tile
                                                             group, PBUF row p_addr + 3)
  affine formats     w = (code - z[c]) * m[c]               (modulo 2**8; stage 12,
                                                             ADR-0027, builds with W_AFF)

Affine formats (ISA ``w_fmt`` 7): ``code`` is unsigned (4 or 3 bits, ``w_shift[2]``), and
every lane c has a 4-bit multiplier m and a 4-bit zero point z: one byte ``m << 4 | z``.
The bytes come from PBUF row ``p_addr + 3`` like a codebook, loaded before the burst:
lane c's 32-bit word holds four such bytes, ``w_shift[1:0]`` picks one (so one PBUF row
serves four groups of tiles). A build without W_ZP ignores z and uses ``2**(bits-1)``
(a symmetric grid with a per-lane multiplier).
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np


class Fmt(IntEnum):
    INT8 = 0
    INT4 = 1
    INT3 = 2
    INT2 = 3
    CB4 = 4
    CB3 = 5
    CB2 = 6
    AF4 = 7          # affine, 4-bit codes (ISA w_fmt 7, w_shift[2] = 0)
    AF3 = 8          # affine, 3-bit codes (ISA w_fmt 7, w_shift[2] = 1)


BITS = {Fmt.INT8: 8, Fmt.INT4: 4, Fmt.INT3: 3, Fmt.INT2: 2, Fmt.CB4: 4, Fmt.CB3: 3, Fmt.CB2: 2,
        Fmt.AF4: 4, Fmt.AF3: 3}
ISA_AFFINE = 7           # the w_fmt of both affine formats
AFF_GROUPS_PER_ROW = 4   # side bytes per lane in one PBUF row (w_shift[1:0] selects)
CB_ENTRIES = 16          # table entries in hardware (codebooks with fewer use the first ones)
WDEC_LATENCY = 2         # cycles pulsar_wdec adds to the weight path (W_PACK builds)
CB_LOAD_CYCLES = 2       # front states F_CB0 / F_CB1 before the burst of a codebook tile


def bits_of(fmt: int) -> int:
    return BITS[Fmt(fmt)]


def is_codebook(fmt: int) -> bool:
    return Fmt.CB4 <= int(fmt) <= Fmt.CB2


def is_affine(fmt: int) -> bool:
    return int(fmt) in (Fmt.AF4, Fmt.AF3)


def loads_side_row(fmt: int) -> bool:
    """Tiles of this format load PBUF row p_addr + 3 before their burst (2 cycles)."""
    return is_codebook(fmt) or is_affine(fmt)


def isa_fields(fmt: int, shift: int = 0, sel: int = 0) -> tuple[int, int]:
    """(w_fmt, w_shift) of a tile: affine formats share w_fmt 7, the bit width and the
    side-byte select go into w_shift."""
    if is_affine(fmt):
        assert 0 <= sel < AFF_GROUPS_PER_ROW
        return ISA_AFFINE, (4 if int(fmt) == Fmt.AF3 else 0) | sel
    return int(fmt), int(shift)


def from_isa(w_fmt: int, w_shift: int) -> tuple[Fmt, int, int]:
    """ISA (w_fmt, w_shift) -> (format, shift, side-byte select)."""
    if w_fmt == ISA_AFFINE:
        return (Fmt.AF3 if w_shift & 4 else Fmt.AF4), 0, w_shift & 3
    return Fmt(w_fmt), w_shift, 0


def tile_rows(n: int, fmt: int) -> int:
    """WBUF rows (= AXI beats in DRAM) of one packed N x N tile."""
    return -(-n * bits_of(fmt) // 8)


def max_shift(fmt: int) -> int:
    """Largest shift that keeps every code of an integer format inside INT8."""
    return 0 if loads_side_row(fmt) else 8 - bits_of(fmt)


def code_range(fmt: int) -> tuple[int, int]:
    b = bits_of(fmt)
    return (0, (1 << b) - 1) if loads_side_row(fmt) else (-(1 << (b - 1)), (1 << (b - 1)) - 1)


def pack_tile(codes: np.ndarray, fmt: int) -> np.ndarray:
    """[N, N] codes (signed for integer formats, indices for codebooks) ->
    [tile_rows, N] uint8 WBUF rows."""
    codes = np.asarray(codes, np.int64)
    n = codes.shape[0]
    assert codes.shape == (n, n)
    b = bits_of(fmt)
    lo, hi = code_range(fmt)
    assert codes.min() >= lo and codes.max() <= hi, f"code out of range for {Fmt(fmt).name}"
    u = (codes.reshape(-1) & ((1 << b) - 1)).astype(np.uint8)
    bits = ((u[:, None] >> np.arange(b, dtype=np.uint8)) & 1).reshape(-1)
    rows = tile_rows(n, fmt)
    stream = np.zeros(rows * n * 8, np.uint8)
    stream[:bits.size] = bits
    return np.packbits(stream, bitorder="little").reshape(rows, n)


def unpack_tile(rows: np.ndarray, n: int, fmt: int) -> np.ndarray:
    """[tile_rows, N] WBUF rows (any integer dtype, low 8 bits used) -> [N, N] raw codes
    (unsigned, ``bits`` wide) exactly as pulsar_wunpack produces them."""
    b = bits_of(fmt)
    raw = (np.asarray(rows, np.int64) & 0xFF).astype(np.uint8).reshape(-1)
    stream = np.unpackbits(raw, bitorder="little")[:n * n * b].reshape(n * n, b)
    return (stream.astype(np.int64) << np.arange(b)).sum(axis=1).reshape(n, n)


def decode_codes(raw: np.ndarray, fmt: int, shift: int = 0, table=None, side=None,
                 zp: bool = True) -> np.ndarray:
    """Raw unsigned codes -> INT8 weights (pulsar_wcodebook). Affine formats: ``side`` =
    the N lane bytes ``m << 4 | z`` (lanes on the last axis of ``raw``); ``zp`` False = a
    build without W_ZP (z = 2**(bits - 1))."""
    raw = np.asarray(raw, np.int64)
    b = bits_of(fmt)
    if is_affine(fmt):
        sb = np.asarray(side, np.int64) & 0xFF
        m, z = sb >> 4, (sb & 0xF) if zp else np.full_like(sb, 1 << (b - 1))
        return (((raw - z) * m) & 0xFF).astype(np.uint8).astype(np.int8).astype(np.int64)
    if is_codebook(fmt):
        t = np.asarray(table, np.int64).astype(np.int8).astype(np.int64)
        assert t.shape == (CB_ENTRIES,)
        return t[raw & 0xF]
    sext = np.where(raw & (1 << (b - 1)), raw - (1 << b), raw)
    return ((sext << shift) & 0xFF).astype(np.uint8).astype(np.int8).astype(np.int64)


def decode_tile(rows: np.ndarray, n: int, fmt: int, shift: int = 0, table=None, side=None,
                zp: bool = True) -> np.ndarray:
    """Packed WBUF rows -> the [N, N] INT8 tile the array sees."""
    return decode_codes(unpack_tile(rows, n, fmt), fmt, shift, table, side, zp)


def side_row(groups: np.ndarray, n: int) -> np.ndarray:
    """Up to 4 groups of N lane bytes ``m << 4 | z`` ([g, N]) -> one PBUF row (N lanes of
    32 bit; group k in byte k of every lane)."""
    g = np.asarray(groups, np.int64).reshape(-1, n)
    assert 1 <= len(g) <= AFF_GROUPS_PER_ROW and g.min() >= 0 and g.max() <= 0xFF
    raw = np.zeros((n, 4), np.uint8)
    raw[:, :len(g)] = g.T
    return raw.reshape(-1).view("<u4").astype(np.int64)


def side_from_row(row: np.ndarray, sel: int) -> np.ndarray:
    """PBUF row (N raw 32-bit lanes) -> the N lane bytes of group ``sel``."""
    return (np.asarray(row, np.int64) >> (8 * sel)) & 0xFF


def table_row(table: np.ndarray, n: int) -> np.ndarray:
    """16 INT8 entries -> one PBUF row (N lanes of 32 bit, entry e at bits [8e +: 8])."""
    assert n >= 4, "codebooks need N >= 4 (a parameter row of at least 128 bits)"
    raw = np.zeros(4 * n, np.uint8)
    raw[:CB_ENTRIES] = np.asarray(table, np.int64).astype(np.int8).view(np.uint8)
    return raw.view("<u4").astype(np.int64)


def table_from_row(row: np.ndarray) -> np.ndarray:
    """PBUF row (N raw 32-bit lanes) -> the 16 INT8 table entries."""
    raw = np.asarray(row, np.int64).astype(np.uint32).astype("<u4").view(np.uint8)[:CB_ENTRIES]
    return raw.astype(np.int8).astype(np.int64)
