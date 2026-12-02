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


BITS = {Fmt.INT8: 8, Fmt.INT4: 4, Fmt.INT3: 3, Fmt.INT2: 2, Fmt.CB4: 4, Fmt.CB3: 3, Fmt.CB2: 2}
CB_ENTRIES = 16          # table entries in hardware (codebooks with fewer use the first ones)
WDEC_LATENCY = 2         # cycles pulsar_wdec adds to the weight path (W_PACK builds)
CB_LOAD_CYCLES = 2       # front states F_CB0 / F_CB1 before the burst of a codebook tile


def bits_of(fmt: int) -> int:
    return BITS[Fmt(fmt)]


def is_codebook(fmt: int) -> bool:
    return int(fmt) >= Fmt.CB4


def tile_rows(n: int, fmt: int) -> int:
    """WBUF rows (= AXI beats in DRAM) of one packed N x N tile."""
    return -(-n * bits_of(fmt) // 8)


def max_shift(fmt: int) -> int:
    """Largest shift that keeps every code of an integer format inside INT8."""
    return 0 if is_codebook(fmt) else 8 - bits_of(fmt)


def code_range(fmt: int) -> tuple[int, int]:
    b = bits_of(fmt)
    return (0, (1 << b) - 1) if is_codebook(fmt) else (-(1 << (b - 1)), (1 << (b - 1)) - 1)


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


def decode_codes(raw: np.ndarray, fmt: int, shift: int = 0, table=None) -> np.ndarray:
    """Raw unsigned codes -> INT8 weights (pulsar_wcodebook)."""
    raw = np.asarray(raw, np.int64)
    b = bits_of(fmt)
    if is_codebook(fmt):
        t = np.asarray(table, np.int64).astype(np.int8).astype(np.int64)
        assert t.shape == (CB_ENTRIES,)
        return t[raw & 0xF]
    sext = np.where(raw & (1 << (b - 1)), raw - (1 << b), raw)
    return ((sext << shift) & 0xFF).astype(np.uint8).astype(np.int8).astype(np.int64)


def decode_tile(rows: np.ndarray, n: int, fmt: int, shift: int = 0, table=None) -> np.ndarray:
    """Packed WBUF rows -> the [N, N] INT8 tile the array sees."""
    return decode_codes(unpack_tile(rows, n, fmt), fmt, shift, table)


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
