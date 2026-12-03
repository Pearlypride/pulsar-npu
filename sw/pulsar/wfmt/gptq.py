# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""GPTQ for the packed weight formats (ADR-0025).

Rounding to nearest (``quant``) minimizes the error of every weight on its own. GPTQ
(Frantar et al., 2022) minimizes the error of the layer *output* on calibration data:
the weights of an output channel are quantized one input feature after another, and the
error made on a feature is pushed into the features not yet quantized, weighted by the
inverse of the Hessian H = E[x x^T] of the layer input.

Nothing in the hardware format changes. The per-channel scales, the scale groups and
their shifts and the codebook size are those of ``quant``; GPTQ only picks other codes
(and, for codebooks, retrains the table entries on the same objective). Scales are
refitted by least squares on the layer output afterwards.

Hessians are taken on the activations of the INT8 network (each layer on its own
inputs there), so one set of Hessians serves every format of every layer and the
automatic choice.

Deterministic: no random numbers, a fixed column order, exact integer sums.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace

import numpy as np

from ..compiler.ir import ConvLayer, Network
from ..compiler.reference import layer_reference
from .formats import Fmt, bits_of, code_range, is_codebook

DEFAULTS = {"damp": 0.01, "act_order": True, "center": True, "refit_scale": True,
            "cb_rounds": 2, "block": 128}


# ----------------------------------------------------------------------------- Hessians
@dataclass
class Hessian:
    """Second moments of the input features of one convolution, feature order
    (ky, kx, c) as in ``conv_reference``: sum of x x^T, sum of x, number of samples."""
    xx: np.ndarray
    x: np.ndarray
    count: int

    def matrix(self, center: bool) -> np.ndarray:
        h = self.xx / max(self.count, 1)
        if center:                      # the bias correction takes the mean error anyway
            m = self.x / max(self.count, 1)
            h = h - np.outer(m, m)
        return (h + h.T) / 2


def conv_cols(layer: ConvLayer, x: np.ndarray) -> np.ndarray:
    """Input patches of a convolution: [positions, kh * kw * c_in] float64, zero point
    removed (padding is 0)."""
    s, p, kh, kw = layer.stride, layer.pad, layer.kh, layer.kw
    oh = (layer.x.h + 2 * p - kh) // s + 1
    ow = (layer.x.w + 2 * p - kw) // s + 1
    xp = np.pad(np.asarray(x, np.int64) - layer.x.zero_point, ((p, p), (p, p), (0, 0)))
    cols = np.stack([xp[ky:ky + s * oh:s, kx:kx + s * ow:s, :]
                     for ky in range(kh) for kx in range(kw)], axis=2)
    return cols.reshape(oh * ow, -1).astype(np.float64)


_HJOB: dict = {}


def _hess_chunk(idx: list) -> dict:
    net, xs, names = _HJOB["net"], _HJOB["xs"], _HJOB["names"]
    acc: dict = {}
    for i in idx:
        vals = {net.input.name: np.asarray(xs[i], np.int64)}
        for L in net.layers:
            if isinstance(L, ConvLayer) and L.name in names:
                c = conv_cols(L, vals[L.x.name])
                a = acc.get(L.name)
                if a is None:
                    a = acc[L.name] = [np.zeros((c.shape[1], c.shape[1])), np.zeros(c.shape[1]), 0]
                a[0] += c.T @ c
                a[1] += c.sum(axis=0)
                a[2] += c.shape[0]
            vals[L.y.name] = layer_reference(L, *(vals[t.name] for t in L.inputs))
    return acc


def collect_hessians(net: Network, xs: list, workers: int | None = None,
                     layers: tuple | None = None) -> dict:
    """{layer name: Hessian} of every convolution (or of ``layers``) on the inputs it sees
    in the INT8 network. The sums are sums of integers far below 2**53, exact in float64,
    so the result does not depend on the order or on the number of worker processes."""
    int8 = replace(net, layers=[L.meta.get("int8", L) if isinstance(L, ConvLayer) else L
                                for L in net.layers])
    names = {L.name for L in int8.layers if isinstance(L, ConvLayer)
             and (layers is None or L.name in layers)}
    _HJOB.update(net=int8, xs=xs, names=names)
    workers = workers or int(os.environ.get("PULSAR_WFMT_JOBS", "0")) or os.cpu_count() or 1
    parts = max(1, min(workers, len(xs)))                    # one result per worker
    chunks = [list(range(k, len(xs), parts)) for k in range(parts)]
    out: dict = {}

    def add(part: dict) -> None:
        for name, (xx, x, cnt) in part.items():
            h = out.get(name)
            if h is None:
                out[name] = Hessian(xx, x, cnt)
            else:
                h.xx += xx
                h.x += x
                h.count += cnt

    if workers > 1 and len(chunks) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, len(chunks)),
                                 mp_context=multiprocessing.get_context("fork")) as pool:
            for part in pool.map(_hess_chunk, chunks):
                add(part)
    else:
        for c in chunks:
            add(_hess_chunk(c))
    return out


# ----------------------------------------------------------------------------- the solver
def _inverse_factor(h: np.ndarray, damp: float) -> np.ndarray:
    """Upper U with H^-1 = U^T U for the damped Hessian (the GPTQ factor)."""
    d = h.shape[0]
    mean = float(np.mean(np.diag(h)))
    lam = damp * (mean if mean > 0 else 1.0)
    for _ in range(8):
        try:
            hd = h + lam * np.eye(d)
            np.linalg.cholesky(hd)                           # positive definite?
            inv = np.linalg.inv(hd)
            return np.linalg.cholesky((inv + inv.T) / 2).T
        except np.linalg.LinAlgError:
            lam *= 10
    raise np.linalg.LinAlgError("Hessian cannot be factorized")


def _solve(w: np.ndarray, u: np.ndarray, quant, block: int) -> np.ndarray:
    """w: [rows, d] targets, u: the inverse factor, quant(i, column) -> quantized column.
    Returns the quantized matrix."""
    w = w.copy()
    rows, d = w.shape
    q = np.zeros_like(w)
    for i1 in range(0, d, block):
        i2 = min(i1 + block, d)
        err = np.zeros((rows, i2 - i1))
        for i in range(i1, i2):
            q[:, i] = quant(i, w[:, i])
            e = (w[:, i] - q[:, i]) / u[i, i]
            w[:, i:i2] -= np.outer(e, u[i, i:i2])
            err[:, i - i1] = e
        if i2 < d:
            w[:, i2:] -= err @ u[i1:i2, i2:]
    return q


def _herr(delta: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Output error energy per row: delta H delta^T (diagonal)."""
    return ((delta @ h) * delta).sum(axis=1)


def _refit_table(h, w, lab, s, k: int) -> np.ndarray:
    """Least-squares table entries for fixed indices: minimize the output error of all
    channels of a table group over the k - 1 free entries (entry 0 stays 0)."""
    g, v = np.zeros((k, k)), np.zeros(k)
    hw = w @ h                                              # [rows, d]
    for r in range(w.shape[0]):
        ha = np.zeros((h.shape[0], k))
        for j in range(1, k):
            m = lab[r] == j
            if m.any():
                ha[:, j] = h[:, m].sum(axis=1)
        mr = np.zeros((k, k))
        np.add.at(mr, lab[r], ha)
        g += s[r] ** 2 * mr
        np.add.at(v, lab[r], s[r] * hw[r])
    t = np.zeros(k)
    gf = g[1:, 1:]
    used = np.diag(gf) > 0
    if used.any():
        sol = np.linalg.lstsq(gf[np.ix_(used, used)], v[1:][used], rcond=None)[0]
        t[1:][used] = sol
    return t


def gptq_weights(wf: np.ndarray, hess: Hessian, wq, s: np.ndarray, n: int, **opts):
    """GPTQ codes for a convolution already quantized by ``quant`` (``wq``: its format,
    shifts and tables; ``s``: its per-channel scales).

    wf: [kh, kw, ci, co] float targets. Returns (codes [kh, kw, ci, co], tables or None,
    w8 effective INT8 weights, scales, info)."""
    o = {**DEFAULTS, **opts}
    kh, kw, ci, co = wf.shape
    d = kh * kw * ci
    h = hess.matrix(o["center"])
    assert h.shape == (d, d), (h.shape, d)
    w0 = np.asarray(wf, np.float64).reshape(d, co).T        # [co, d]
    dead = np.diag(h) <= 0                                   # inputs that never move
    hs = h.copy()
    hs[dead, :] = 0
    hs[:, dead] = 0
    hs[dead, dead] = 1.0
    perm = np.argsort(-np.diag(hs), kind="stable") if o["act_order"] else np.arange(d)
    u = _inverse_factor(hs[np.ix_(perm, perm)], o["damp"])
    wp = w0[:, perm]
    s = np.asarray(s, np.float64).copy()
    cb = is_codebook(wq.fmt)
    info: dict = {}

    if not cb:
        lo, hi = (-1, 1) if wq.ternary else code_range(wq.fmt)
        sh = wq.shifts[np.arange(co) // n][:, :, :, np.arange(ci) // n]      # [co, kh, kw, ci]
        mult = (1 << sh).reshape(co, d).astype(np.float64)                   # INT8 units per code
        step = (mult * s[:, None])[:, perm]
        q = _solve(wp, u, lambda i, col: np.clip(np.rint(col / step[:, i]), lo, hi) * step[:, i],
                   o["block"])
        codes = np.rint(q / step).astype(np.int64)
        inv = np.empty(d, np.int64)
        inv[perm] = np.arange(d)
        codes = codes[:, inv]
        w8 = codes * mult.astype(np.int64)
        tables = None
    else:
        k = 1 << bits_of(wq.fmt)
        blk = np.arange(co) // n
        tables = np.asarray(wq.tables, np.int64).copy()
        inv = np.empty(d, np.int64)
        inv[perm] = np.arange(d)

        def assign(tb):
            cand = tb[blk][:, :k].astype(np.float64) * s[:, None]            # [co, k]
            rows = np.arange(co)

            def quant(i, col):
                return cand[rows, np.abs(col[:, None] - cand).argmin(axis=1)]
            q = _solve(wp, u, quant, o["block"])[:, inv]
            lab = np.abs(q[:, :, None] - cand[:, None, :]).argmin(axis=2)   # [co, d]
            return lab, cand[rows[:, None], lab]

        best = None
        for rnd in range(o["cb_rounds"] + 1):
            lab, q = assign(tables)
            e = float(_herr(q - w0, h).sum())
            if best is None or e < best[0]:
                best = (e, lab, tables.copy())
            if rnd == o["cb_rounds"]:
                break
            new = tables.copy()
            groups = wq.meta.get("cb_group", 1)
            for g0 in range(0, int(blk.max()) + 1, groups):
                rows = np.where((blk >= g0) & (blk < g0 + groups))[0]
                t = _refit_table(h, w0[rows], lab[rows], s[rows], k)
                t = np.clip(np.rint(t), -128, 127).astype(np.int64)
                t[0] = 0
                new[g0:g0 + groups, :k] = t
            if np.array_equal(new, tables):
                break
            tables = new
        _, codes, tables = best
        w8 = tables[blk][:, :k][np.arange(co)[:, None], codes]

    w8f = w8.astype(np.float64)
    if o["refit_scale"]:                                     # least squares on the layer output
        num = ((w8f @ h) * w0).sum(axis=1)
        den = ((w8f @ h) * w8f).sum(axis=1)
        s = np.where((den > 0) & (num > 0), num / np.maximum(den, 1e-300), s)
    ref = float(_herr(w0, h).sum())
    info["layer_nmse"] = float(_herr(w8f * s[:, None] - w0, h).sum() / ref) if ref > 0 else 0.0
    shape = (co, kh, kw, ci)
    back = lambda a: a.reshape(shape).transpose(1, 2, 3, 0)  # noqa: E731
    return back(codes), tables, back(w8), s, info


def layer_nmse(wf: np.ndarray, w8: np.ndarray, s: np.ndarray, hess: Hessian,
               center: bool = True) -> float:
    """Output error energy of effective weights against the float targets, relative to
    the output energy, on the calibration Hessian."""
    kh, kw, ci, co = wf.shape
    h = hess.matrix(center)
    w0 = np.asarray(wf, np.float64).reshape(-1, co).T
    q = (np.asarray(w8, np.float64) * np.asarray(s, np.float64)).reshape(-1, co).T
    ref = float(_herr(w0, h).sum())
    return float(_herr(q - w0, h).sum() / ref) if ref > 0 else 0.0
