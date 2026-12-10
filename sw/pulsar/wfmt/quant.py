# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Weight quantizers for the packed formats (ADR-0024).

Input: the float weights of a convolution (the INT8 weights of the IR times their
per-channel scale). Output: codes in one of the formats of ``formats.Fmt`` plus what
the decoder needs to turn them back into INT8 weights — a left shift per scale group
(integer formats) or a 16-entry table per group of N output channels (codebooks) — and
a new per-channel scale. The effective INT8 weights are exactly what the hardware
multiplies with, so the rest of the compiler (bias folding, references, the golden
machine) works on them unchanged.

Everything here is deterministic: no random numbers except the fixed-seed subsampling
of very large groups in the codebook training.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .formats import CB_ENTRIES, Fmt, bits_of, code_range, is_codebook, max_shift

TERNARY_SHIFT = 6      # ternary weights decode to {-64, 0, +64}
_CLIP_GRID = np.linspace(0.35, 1.0, 27)


@dataclass
class WeightQuant:
    """Packed weights of one convolution for an N x N array."""
    fmt: Fmt
    n: int
    codes: np.ndarray                 # [kh, kw, cbi*N, cbo*N] signed codes / table indices
    shifts: np.ndarray                # [cbo, kh, kw, cbi] left shift per tile (integer formats)
    tables: np.ndarray | None = None  # [cbo, 16] INT8 (codebooks)
    side: np.ndarray | None = None    # [cbo*N, groups] bytes m << 4 | z (affine formats)
    ternary: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def bits(self) -> int:
        return bits_of(self.fmt)

    @property
    def label(self) -> str:
        return "TERN" if self.ternary else Fmt(self.fmt).name


def _blocks(c: int, n: int) -> int:
    return -(-c // n)


def _pad(w: np.ndarray, n: int) -> np.ndarray:
    kh, kw, ci, co = w.shape
    out = np.zeros((kh, kw, _blocks(ci, n) * n, _blocks(co, n) * n), w.dtype)
    out[:, :, :ci, :co] = w
    return out


def _ls_scale(wf: np.ndarray, w8: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Per-output-channel least-squares scale for fixed integer weights."""
    num = (wf * w8).sum(axis=(0, 1, 2))
    den = (w8 * w8).sum(axis=(0, 1, 2)).astype(np.float64)
    out = np.where((den > 0) & (num > 0), num / np.maximum(den, 1), s)
    return out


def _tile_view(a: np.ndarray, n: int) -> np.ndarray:
    """[kh, kw, cbi*n, cbo*n] -> [cbo, kh, kw, cbi, n, n] (a view; tile = [in, out])."""
    kh, kw, ci, co = a.shape
    t = a.reshape(kh, kw, ci // n, n, co // n, n)
    return t.transpose(4, 0, 1, 2, 3, 5)


def _group_ids(shape, group: str) -> np.ndarray:
    """Scale-group id of every tile [cbo, kh, kw, cbi]: one shift per "tile", per output
    "block" (N output channels) or per "layer"."""
    cbo, kh, kw, cbi = shape
    idx = np.arange(cbo * kh * kw * cbi).reshape(shape)
    if group == "tile":
        return idx
    if group == "block":
        return np.broadcast_to(np.arange(cbo)[:, None, None, None], shape).copy()
    if group == "layer":
        return np.zeros(shape, np.int64)
    raise ValueError(f"scale group {group!r}: tile | block | layer")


def quantize_int(wf: np.ndarray, fmt: Fmt, n: int, scale_group: str = "tile",
                 fallback_scale=None, clip_grid=None):
    """Integer format: w ~= s[c] * (q << shift[group]), q in ``bits`` bits.

    1. per output channel, the clipping range that minimizes the squared error at the
       coarsest shift (search over a fixed grid);
    2. per scale group, the shift that minimizes the error (small-valued groups get a
       finer grid);
    3. least-squares refit of the channel scales, then step 2 once more.
    ``clip_grid``: the clipping fractions tried in step 1 (default: 0.35 .. 1). ``(1.0,)``
    keeps the largest weight of every channel and skips step 3: for language models, where
    clipping the outliers of a row costs more than a coarser grid (stage 11, ADR-0026).
    Returns (WeightQuant, w_eff INT8 [kh, kw, ci, co], scale [co])."""
    b, ms = bits_of(fmt), max_shift(fmt)
    lo, hi = code_range(fmt)
    kh, kw, ci, co = wf.shape
    wf = np.asarray(wf, np.float64)
    amax = np.abs(wf).reshape(-1, co).max(axis=0)
    fb = np.ones(co) if fallback_scale is None else np.asarray(fallback_scale, np.float64)
    full = max(hi, 1) * (1 << ms)                       # largest positive INT8-grid value
    best_err = np.full(co, np.inf)
    s = np.where(amax > 0, amax / full, fb)
    for alpha in (_CLIP_GRID if clip_grid is None else clip_grid):
        cand = np.where(amax > 0, alpha * amax / full, fb)
        q = np.clip(np.rint(wf / (cand * (1 << ms))), lo, hi)
        err = ((q * (cand * (1 << ms)) - wf) ** 2).reshape(-1, co).sum(axis=0)
        better = err < best_err - 1e-18
        s = np.where(better, cand, s)
        best_err = np.where(better, err, best_err)

    wpad = _pad(wf, n)
    cbo, cbi = wpad.shape[3] // n, wpad.shape[2] // n
    gid = _group_ids((cbo, kh, kw, cbi), scale_group)
    shifts = np.zeros((cbo, kh, kw, cbi), np.int64)
    codes = np.zeros(wpad.shape, np.int64)

    def assign(scale):
        spad = np.ones(cbo * n)
        spad[:co] = scale
        v = _tile_view(wpad / spad, n)                  # INT8-grid units, [cbo,kh,kw,cbi,n,n]
        wgt = (spad.reshape(cbo, n) ** 2)[:, None, None, None, None, :]
        errs = np.empty((ms + 1,) + shifts.shape)
        qs = []
        for sh in range(ms + 1):
            q = np.clip(np.rint(v / (1 << sh)), lo, hi)
            qs.append(q)
            errs[sh] = (((q * (1 << sh) - v) ** 2) * wgt).sum(axis=(4, 5))
        tot = np.zeros((ms + 1, int(gid.max()) + 1))
        for sh in range(ms + 1):
            np.add.at(tot[sh], gid.reshape(-1), errs[sh].reshape(-1))
        pick = tot.argmin(axis=0)                       # ties -> the smallest shift
        shifts[:] = pick[gid]
        qsel = np.zeros(v.shape)
        for sh in range(ms + 1):
            qsel = np.where((shifts == sh)[..., None, None], qs[sh], qsel)
        codes[:] = qsel.transpose(1, 2, 3, 4, 0, 5).reshape(wpad.shape)

    def effective():
        sh = np.broadcast_to(shifts[..., None, None], (cbo, kh, kw, cbi, n, n))
        sh = sh.transpose(1, 2, 3, 4, 0, 5).reshape(wpad.shape)
        return codes << sh

    assign(s)
    if clip_grid is None or len(clip_grid) > 1:
        s = _ls_scale(wf, effective()[:, :, :ci, :co].astype(np.float64), s)
        assign(s)
    w8 = effective()
    assert w8.min() >= -128 and w8.max() <= 127
    return (WeightQuant(Fmt(fmt), n, codes, shifts, meta={"scale_group": scale_group}),
            w8[:, :, :ci, :co], s)


def quantize_ternary(wf: np.ndarray, n: int, fallback_scale=None):
    """Ternary weights {-1, 0, +1} (threshold 0.7 * mean |w| per output channel),
    stored as INT2 codes with a fixed shift: no hardware of its own."""
    wf = np.asarray(wf, np.float64)
    kh, kw, ci, co = wf.shape
    a = np.abs(wf).reshape(-1, co)
    thr = 0.7 * a.mean(axis=0)
    t = np.sign(wf) * (np.abs(wf) > thr)
    cnt = (t != 0).reshape(-1, co).sum(axis=0)
    alpha = np.where(cnt > 0, (np.abs(wf) * (t != 0)).reshape(-1, co).sum(axis=0)
                     / np.maximum(cnt, 1), 0.0)
    fb = np.ones(co) if fallback_scale is None else np.asarray(fallback_scale, np.float64)
    s = np.where(alpha > 0, alpha / (1 << TERNARY_SHIFT), fb)
    codes = _pad(t.astype(np.int64), n)
    cbo, cbi = codes.shape[3] // n, codes.shape[2] // n
    shifts = np.full((cbo, kh, kw, cbi), TERNARY_SHIFT, np.int64)
    w8 = (t.astype(np.int64)) << TERNARY_SHIFT
    return WeightQuant(Fmt.INT2, n, codes, shifts, ternary=True), w8, s


def _kmeans_1d(v: np.ndarray, wgt: np.ndarray, k: int, iters: int = 40) -> np.ndarray:
    """Weighted 1-D k-means with one centroid fixed at 0. Deterministic: centroids start
    at weighted quantiles; an empty cluster keeps its centroid. Returns k values, entry 0
    is the fixed zero."""
    free = k - 1
    order = np.argsort(v, kind="stable")
    vs, ws = v[order], wgt[order]
    cw = np.cumsum(ws)
    if cw[-1] <= 0:
        return np.zeros(k)
    qs = (np.arange(free) + 0.5) / free * cw[-1]
    cent = vs[np.minimum(np.searchsorted(cw, qs), len(vs) - 1)].astype(np.float64)
    for _ in range(iters):
        allc = np.concatenate([[0.0], cent])
        lab = np.abs(vs[:, None] - allc[None, :]).argmin(axis=1)
        new = cent.copy()
        for j in range(free):
            m = lab == j + 1
            sw = ws[m].sum()
            if sw > 0:
                new[j] = (vs[m] * ws[m]).sum() / sw
        if np.allclose(new, cent, atol=1e-9):
            break
        cent = new
    return np.concatenate([[0.0], cent])


def quantize_codebook(wf: np.ndarray, fmt: Fmt, n: int, cb_group: int = 1, seed: int = 0,
                      max_points: int = 200_000, fallback_scale=None):
    """Codebook format: w ~= s[c] * table[group][index]. One table of 2**bits INT8 entries
    (entry 0 is 0) per ``cb_group`` blocks of N output channels, trained by k-means on the
    channel-normalized weights. Returns (WeightQuant, w_eff, scale)."""
    k = 1 << bits_of(fmt)
    wf = np.asarray(wf, np.float64)
    kh, kw, ci, co = wf.shape
    amax = np.abs(wf).reshape(-1, co).max(axis=0)
    fb = np.ones(co) if fallback_scale is None else np.asarray(fallback_scale, np.float64)
    s = np.where(amax > 0, amax / 127.0, fb)
    cbo = _blocks(co, n)
    rng = np.random.default_rng(seed)
    tables = np.zeros((cbo, CB_ENTRIES), np.int64)
    idx = np.zeros((kh, kw, ci, co), np.int64)
    w8 = np.zeros((kh, kw, ci, co), np.int64)
    for g0 in range(0, cbo, cb_group):
        c0, c1 = g0 * n, min((g0 + cb_group) * n, co)
        for rnd in range(2):
            v = wf[..., c0:c1] / s[c0:c1]
            wgt = np.broadcast_to(s[c0:c1] ** 2, v.shape)
            vv, ww = v.reshape(-1), wgt.reshape(-1)
            if vv.size > max_points:
                pick = np.sort(rng.choice(vv.size, max_points, replace=False))
                vv, ww = vv[pick], ww[pick]
            cent = np.clip(np.rint(_kmeans_1d(vv, ww, k)), -128, 127).astype(np.int64)
            cent[0] = 0
            lab = np.abs(v[..., None] - cent).argmin(axis=-1)
            eff = cent[lab]
            if rnd == 0:                                 # refit the scales, train once more
                s[c0:c1] = _ls_scale(wf[..., c0:c1], eff.astype(np.float64), s[c0:c1])
        idx[..., c0:c1], w8[..., c0:c1] = lab, eff
        tables[g0:g0 + cb_group, :k] = cent
    wq = WeightQuant(Fmt(fmt), n, _pad(idx, n), np.zeros((cbo, kh, kw, _blocks(ci, n)), np.int64),
                     tables, meta={"cb_group": cb_group, "seed": seed})
    return wq, w8, s


def quantize_affine(wf: np.ndarray, fmt: Fmt, n: int, group: int = 8, zp: bool = True,
                    hess=None, gptq: dict | None = None):
    """Affine format AF4 / AF3 (stage 12, ADR-0027): codes, (m, z) per lane and group of
    ``group`` tiles, rounding or GPTQ (``hess`` given). Returns (WeightQuant, w8, scale)."""
    from . import affine as A
    b = bits_of(fmt)
    kh, kw, ci, co = wf.shape
    cbi, cbo = _blocks(ci, n), _blocks(co, n)
    grp = A.tile_groups(kh, kw, ci, n, group)
    ng = A.n_groups(kh, kw, ci, n, group)
    w2 = np.asarray(wf, np.float64).reshape(-1, co).T                    # [co, d]
    s, m, z = A.params(w2, grp, ng, b, zp)
    info = {}
    if hess is not None:
        o = {"center": True, "act_order": True, "damp": 0.01, "block": 128, "refit_scale": True,
             **(gptq or {})}
        codes, w8, s = A.gptq(w2, hess.matrix(o["center"]), grp, s, m, z, b, act_order=o["act_order"],
                              damp=o["damp"], block=o["block"], refit_scale=o["refit_scale"])
        info["method"] = "gptq"
    else:
        codes, _ = A.rtn(w2, grp, s, m, z, b)
        w8 = A.w8_of(codes, grp, m, z)
    half = 1 << (b - 1)
    mf = np.ones((cbo * n, ng), np.int64)
    zf = np.full((cbo * n, ng), half, np.int64)
    mf[:co], zf[:co] = m, z
    # every position holds its lane's zero point (decodes to 0), then the real codes
    tgrp = (np.arange(kh * kw * cbi).reshape(kh, kw, cbi) // group)            # group of a tile
    full = zf[:, tgrp].transpose(1, 2, 3, 0)                                    # [kh, kw, cbi, co_p]
    cpad = np.repeat(full, n, axis=2)                                           # [kh, kw, cbi*n, co_p]
    cpad[:, :, :ci, :co] = codes.T.reshape(kh, kw, ci, co)
    w8 = np.asarray(w8, np.int64).T.reshape(kh, kw, ci, co)
    assert w8.min() >= -128 and w8.max() <= 127
    s = np.where(np.isfinite(s) & (s > 0), s, 1.0)
    wq = WeightQuant(Fmt(fmt), n, cpad, np.zeros((cbo, kh, kw, cbi), np.int64),
                     side=A.side_bytes(mf, zf), meta={"group": group, "zp": zp, **info})
    return wq, w8, s


def quantize_layer(layer, fmt, n: int, *, scale_group: str = "tile", cb_group: int = 1,
                   seed: int = 0, method: str = "round", hess=None, gptq: dict | None = None,
                   aff_group: int = 8, zp: bool = True, row_clip: bool = True):
    """A copy of a ConvLayer with its weights in format ``fmt`` (a Fmt, or "TERN"):
    effective INT8 weights, new per-channel scales, the bias moved to the new accumulator
    scale, and ``wq`` set. ``Fmt.INT8`` returns the layer unchanged.

    method "round": rounding to nearest (this module). "gptq": the same scales, shifts
    and table size, codes chosen by GPTQ on the layer's calibration Hessian ``hess``
    (``gptq.collect_hessians``; ``gptq``: solver options). ADR-0025.

    Affine formats AF4 / AF3 (stage 12, ADR-0027): ``aff_group`` tiles per (m, z) pair,
    ``zp`` False for a build without zero points. ``row_clip`` False (integer formats):
    every channel keeps its largest weight instead of the clipping search (stage 11)."""
    ternary = isinstance(fmt, str) and fmt.upper() == "TERN"
    if not ternary:
        fmt = Fmt[fmt.upper()] if isinstance(fmt, str) else Fmt(fmt)
        if fmt == Fmt.INT8:
            return layer
    base = layer.meta.get("int8", layer)                 # always start from the INT8 layer
    s0 = np.asarray(base.w_scale, np.float64)
    wf = np.asarray(base.w, np.float64) * s0
    if not ternary and Fmt(fmt) in (Fmt.AF4, Fmt.AF3):
        if method not in ("round", "gptq"):
            raise ValueError(f"method {method!r}: round | gptq")
        if method == "gptq" and hess is None:
            raise ValueError(f"GPTQ needs the calibration Hessian of layer {base.name}")
        wq, w8, s = quantize_affine(wf, fmt, n, aff_group, zp, hess if method == "gptq" else None, gptq)
        bias = np.rint(np.asarray(base.bias, np.float64) * s0 / s)
        bias = np.clip(bias, -(2 ** 31 - 1), 2 ** 31 - 1).astype(np.int64)
        den = float((wf ** 2).sum())
        wq.meta["weight_nmse"] = float(((w8 * s - wf) ** 2).sum() / den) if den else 0.0
        return replace(base, w=w8, w_scale=s, bias=bias, wq=wq, meta={**base.meta, "int8": base})
    if ternary:
        wq, w8, s = quantize_ternary(wf, n, s0)
    elif is_codebook(fmt):
        wq, w8, s = quantize_codebook(wf, fmt, n, cb_group, seed, fallback_scale=s0)
    else:
        wq, w8, s = quantize_int(wf, fmt, n, scale_group, s0, None if row_clip else (1.0,))
    if method == "gptq":
        from .gptq import gptq_weights
        if hess is None:
            raise ValueError(f"GPTQ needs the calibration Hessian of layer {base.name}")
        codes, tables, w8, s_new, info = gptq_weights(wf, hess, wq, s, n,
                                                      **{**({} if row_clip else {"refit_scale": False}),
                                                         **(gptq or {})})
        # a channel whose scale cannot be kept (no weight left) keeps the INT8 scale
        s = np.where(np.isfinite(s_new) & (s_new > 0), s_new, s)
        wq = replace(wq, codes=_pad(codes, n), tables=tables,
                     meta={**wq.meta, "method": "gptq", **info})
        assert w8.min() >= -128 and w8.max() <= 127
    elif method != "round":
        raise ValueError(f"method {method!r}: round | gptq")
    bias = np.rint(np.asarray(base.bias, np.float64) * s0 / s)
    bias = np.clip(bias, -(2 ** 31 - 1), 2 ** 31 - 1).astype(np.int64)   # INT32 accumulator
    den = float((wf ** 2).sum())
    wq.meta["weight_nmse"] = float(((w8 * s - wf) ** 2).sum() / den) if den else 0.0
    return replace(base, w=w8, w_scale=s, bias=bias, wq=wq, meta={**base.meta, "int8": base})


def weight_bytes(layer, n: int, fmt=None, group: int | None = None) -> int:
    """Bytes of packed weight tiles plus codebooks of a ConvLayer for an N x N array: what
    the weights occupy in memory. Tiles are N-padded; a codebook counts as the whole
    parameter row it occupies (4 N bytes per block of N output channels, 16 of them used).
    The group shift costs no memory (3 bits of the tile's instruction, which exists for
    INT8 too) and the per-channel scale is the requantization multiplier INT8 also has."""
    from .formats import is_affine, tile_rows
    group = group or 8
    if fmt is None:
        wq = getattr(layer, "wq", None)
        fmt = wq.fmt if wq is not None else Fmt.INT8
        group = wq.meta.get("group", group) if wq is not None else group
    elif isinstance(fmt, str):
        fmt = Fmt.INT2 if fmt.upper() == "TERN" else Fmt[fmt.upper()]
    kh, kw, ci, co = layer.w.shape
    cbi, cbo = _blocks(ci, n), _blocks(co, n)
    side = 0
    if is_codebook(fmt):
        side = 4 * n * cbo
    elif is_affine(fmt):           # side rows: one PBUF row (4 N bytes) per 4 groups
        from .affine import layout
        side = 4 * n * cbo * layout(kh * kw * cbi, group)[0]
    return cbo * kh * kw * cbi * tile_rows(n, fmt) * n + side
