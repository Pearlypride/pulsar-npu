# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Affine weight formats AF4 / AF3 (stage 12, ADR-0027): quantizer, GPTQ and the layout of
the side bytes in PBUF.

A weight of output channel c whose input belongs to tile group g is

    real  = s[c] * w8,     w8 = (code - z[c, g]) * m[c, g]   (INT8, what the array sees)

with ``code`` unsigned (4 or 3 bits), ``m`` an integer 1 .. 15 and ``z`` 0 .. 15 (or fixed
at 2**(bits-1) without a zero point). A group is ``group`` consecutive N x N tiles of the
layer's K loop (input channels, then kernel positions), so with group = 8 and N = 16 one
(m, z) pair serves 128 inputs of one output channel: the grid GPTQ implementations use for
language models, with an integer multiplier instead of a free scale.

``s`` is the per-channel requantization multiplier the hardware has anyway; m and z cost
one byte per lane and group: 8 / (group * N) bits per weight in memory.

Codes are limited per element so that w8 stays inside INT8: the decoder computes modulo
2**8 and the compiler never relies on the wrap.
"""
from __future__ import annotations

import numpy as np

from .formats import AFF_GROUPS_PER_ROW

M_MAX = 15                       # 4-bit multiplier
_DIVISORS = (15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4)


def tile_groups(kh: int, kw: int, ci: int, n: int, group: int) -> np.ndarray:
    """Group index of every input feature in GPTQ order (ky, kx, c): the tile of feature
    (ky, kx, c) is (ky * kw + kx) * ceil(ci / n) + c // n, its group tile // group."""
    cbi = -(-ci // n)
    ky, kx, c = np.meshgrid(np.arange(kh), np.arange(kw), np.arange(ci), indexing="ij")
    return (((ky * kw + kx) * cbi + c // n) // group).reshape(-1)


def n_groups(kh: int, kw: int, ci: int, n: int, group: int) -> int:
    return -(-(kh * kw * (-(-ci // n))) // group)


def code_limits(m: np.ndarray, z: np.ndarray, bits: int):
    """Smallest / largest code with (code - z) * m inside INT8."""
    m = np.maximum(np.asarray(m, np.int64), 1)
    lo = np.maximum(0, z - 128 // m)
    hi = np.minimum((1 << bits) - 1, z + 127 // m)
    return lo, hi


def _group_minmax(w: np.ndarray, grp: np.ndarray, ng: int):
    co = w.shape[0]
    mn, mx = np.zeros((co, ng)), np.zeros((co, ng))
    for g in range(ng):
        sel = grp == g
        if sel.any():
            mn[:, g] = np.minimum(w[:, sel].min(axis=1), 0.0)
            mx[:, g] = np.maximum(w[:, sel].max(axis=1), 0.0)
    return mn, mx


def _mz(delta, mn, s, bits, zp):
    """Integer multiplier and zero point for the group steps ``delta`` under row scale s."""
    m = np.clip(np.rint(delta / s[:, None]), 1, M_MAX).astype(np.int64)
    if zp:
        z = np.clip(np.rint(-mn / (s[:, None] * m)), 0, (1 << bits) - 1).astype(np.int64)
    else:
        z = np.full(m.shape, 1 << (bits - 1), np.int64)
    return m, z


def params(w: np.ndarray, grp: np.ndarray, ng: int, bits: int, zp: bool = True):
    """Rounding-to-nearest parameters of float weights w [co, d]: (s [co], m [co, ng],
    z [co, ng]). The group step comes from the group's min / max (no clipping); the row
    scale s is searched over max_step / k, k = 4 .. 15, for the smallest squared error."""
    w = np.asarray(w, np.float64)
    co = w.shape[0]
    mn, mx = _group_minmax(w, grp, ng)
    half = 1 << (bits - 1)
    if zp:
        delta = (mx - mn) / ((1 << bits) - 1)
    else:
        delta = np.maximum(-mn / half, mx / (half - 1))
    top = np.maximum(delta.max(axis=1), 1e-30)
    best = (np.full(co, np.inf), None)
    for k in _DIVISORS:
        s = top / k
        m, z = _mz(delta, mn, s, bits, zp)
        err = ((rtn(w, grp, s, m, z, bits)[1] - w) ** 2).sum(axis=1)
        better = err < best[0]
        if best[1] is None:
            best = (err, (s, m, z))
        else:
            s0, m0, z0 = best[1]
            best = (np.where(better, err, best[0]),
                    (np.where(better, s, s0), np.where(better[:, None], m, m0),
                     np.where(better[:, None], z, z0)))
    return best[1]


def element_grid(grp, s, m, z, bits):
    """Per-element step, zero point and code limits [co, d]."""
    me, ze = m[:, grp], z[:, grp]
    lo, hi = code_limits(me, ze, bits)
    return s[:, None] * me, ze, lo, hi


def rtn(w, grp, s, m, z, bits):
    """Rounding to nearest: (codes [co, d], dequantized weights [co, d])."""
    step, ze, lo, hi = element_grid(grp, s, m, z, bits)
    codes = np.clip(np.rint(w / step) + ze, lo, hi).astype(np.int64)
    return codes, (codes - ze) * step


def w8_of(codes, grp, m, z):
    return (codes - z[:, grp]) * m[:, grp]


def gptq(w: np.ndarray, h: np.ndarray, grp, s, m, z, bits, *, act_order=True, damp=0.01,
         block=128, refit_scale=True):
    """GPTQ codes on the affine grid (s, m, z fixed) for float weights w [co, d] and the
    input second moments h [d, d]. Returns (codes, w8, s): w8 the INT8 weights, s the row
    scale refitted by least squares on the layer output (w8 fixed)."""
    from .gptq import _inverse_factor, _solve
    w = np.asarray(w, np.float64)
    d = w.shape[1]
    hs = (np.asarray(h, np.float64) + np.asarray(h, np.float64).T) / 2
    dead = np.diag(hs) <= 0
    hs[dead, :] = 0
    hs[:, dead] = 0
    hs[dead, dead] = 1.0
    perm = np.argsort(-np.diag(hs), kind="stable") if act_order else np.arange(d)
    u = _inverse_factor(hs[np.ix_(perm, perm)], damp)
    step, ze, lo, hi = element_grid(grp, s, m, z, bits)
    sp, zp_, lop, hip = step[:, perm], ze[:, perm], lo[:, perm], hi[:, perm]
    q = _solve(w[:, perm], u, lambda i, col: (np.clip(np.rint(col / sp[:, i]) + zp_[:, i],
                                                      lop[:, i], hip[:, i]) - zp_[:, i]) * sp[:, i],
               block)
    inv = np.empty(d, np.int64)
    inv[perm] = np.arange(d)
    q = q[:, inv]
    codes = np.clip(np.rint(q / step) + ze, lo, hi).astype(np.int64)
    w8 = w8_of(codes, grp, m, z).astype(np.float64)
    if refit_scale:
        hw = w8 @ hs
        num, den = (hw * w).sum(axis=1), (hw * w8).sum(axis=1)
        s = np.where((den > 0) & (num > 0), num / np.maximum(den, 1e-300), s)
    return codes, w8.astype(np.int64), s


# ----------------------------------------------------------------------------- PBUF layout
def layout(ntiles: int, group: int):
    """Where the side bytes of a K loop of ``ntiles`` tiles live in its parameter set.

    The set is [P0, P1, P2, S_last, S_0, S_1, ...]: the three requantization rows, then the
    side rows (4 groups each). The decoder reads row p_addr + 3, and only the last tile
    (act = 1) reads P0..P2, so the last side row sits at offset 3 and every other tile
    points p_addr three rows before its side row.

    Returns (side rows R, [(p_addr offset, byte select) per tile], [set offset of side row r]).
    """
    groups = -(-ntiles // group)
    rows = -(-groups // AFF_GROUPS_PER_ROW)
    row_off = [3 if r == rows - 1 else 4 + r for r in range(rows)]
    tiles = []
    for k in range(ntiles):
        g = k // group
        r = g // AFF_GROUPS_PER_ROW
        tiles.append((row_off[r] - 3, g % AFF_GROUPS_PER_ROW))
    return rows, tiles, row_off


def side_bytes(m: np.ndarray, z: np.ndarray) -> np.ndarray:
    return (np.asarray(m, np.int64) << 4) | np.asarray(z, np.int64)


def side_rows(side: np.ndarray, n: int) -> np.ndarray:
    """Side bytes of one output block [N lanes, groups] -> its side rows in set order
    ([R, N] 32-bit lanes; the last row first, as ``layout`` places them)."""
    from .formats import side_row
    groups = side.shape[1]
    rows = [side_row(side[:, r * AFF_GROUPS_PER_ROW:(r + 1) * AFF_GROUPS_PER_ROW].T, n)
            for r in range(-(-groups // AFF_GROUPS_PER_ROW))]
    return np.stack([rows[-1]] + rows[:-1])


def bits_per_weight(bits: int, group: int, n: int) -> float:
    """Stored bits per weight: codes plus one side byte per lane and group."""
    return bits + 8 / (group * n)
