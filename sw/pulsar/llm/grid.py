# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Weight grids compared on a language model with FLOAT activations (stage 11).

A study, not a hardware format: only the weights are quantized, everything else is the
float model, so a number here is the cost of the weight grid alone. The grids differ in
the scale a group of weights gets on top of the per-row (output channel) scale:

  row         one scale per row, nothing else
  tile-shift  the PULSAR format (ADR-0024): a power-of-two shift per 16 x 16 tile
  tile-shift-max  the same format with the row scale taken from the row's largest weight
              (no clipping); a quantizer choice, not another format
  tile-pow2   a power of two per tile in both directions (a shift that can also coarsen)
  tile-mult   an integer multiplier 1 .. 15 per tile instead of the shift: the decoded
              weight code * m still fits INT8, the decoder needs a 4 x 4 multiplier
  tile-mult-max  the same with the unclipped row scale
  tile-free   an arbitrary multiplier per 16 x 16 tile
  in-shift    per row, a power-of-two shift per group of G consecutive inputs
  in-free     per row, an arbitrary scale per group of G consecutive inputs
  in-asym     per row and group of G inputs: min / max, scale and zero point (the grid
              the GPTQ paper uses for language models, with static groups)

Codes are chosen by rounding or by GPTQ (the solver of ``pulsar.wfmt.gptq``), with or
without ordering the inputs by their Hessian diagonal. ``quantize_float`` walks the model
block by block; every Hessian is taken on the float activations of the model quantized so
far (sequential).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..wfmt.gptq import _inverse_factor, _solve
from .model import LINEARS, Model, _rms, _rope, forward, rope_angles, silu

_CLIP = np.linspace(0.35, 1.0, 27)


@dataclass(frozen=True)
class Grid:
    bits: int = 4
    kind: str = "tile-shift"      # row | tile-shift | tile-shift-max | tile-pow2 | tile-free |
                                  # in-shift | in-free | in-asym
    group: int = 128              # inputs per group (the in-* kinds)
    tile: int = 16                # N of the array (the tile-* kinds)
    gptq: bool = True
    act_order: bool = True
    damp: float = 0.01

    def extra_bits(self) -> float:
        """Side information per weight on top of the codes (the per-row scale is the
        requantization multiplier and is not counted): estimate of the storage."""
        return {"row": 0.0, "tile-shift": 0.0,            # 3 bits in the tile's instruction
                "tile-shift-max": 0.0, "tile-pow2": 4 / self.tile ** 2,
                "tile-mult": 1 / self.tile ** 2, "tile-mult-max": 1 / self.tile ** 2,   # 4 bits, 3 exist
                "tile-free": 8 / self.tile ** 2, "in-shift": 3 / self.group,
                "in-free": 16 / self.group, "in-asym": (16 + self.bits) / self.group}[self.kind]


def _best_step(v: np.ndarray, hi: int, lo: int, axis: int) -> np.ndarray:
    """Step of a symmetric quantizer per slice along ``axis`` minimizing the squared error
    (search over a fixed clipping grid)."""
    amax = np.abs(v).max(axis=axis, keepdims=True)
    best, err = amax / hi, None
    for a in _CLIP:
        s = np.maximum(a * amax / hi, 1e-30)
        e = ((np.clip(np.rint(v / s), lo, hi) * s - v) ** 2).sum(axis=axis, keepdims=True)
        if err is None:
            best, err = s, e
        else:
            better = e < err
            best, err = np.where(better, s, best), np.where(better, e, err)
    return np.maximum(best, 1e-30)


def steps(w: np.ndarray, g: Grid):
    """(step [out, in], zero [out, in], lo, hi) of grid ``g`` for float weights w [out, in]:
    a weight is ``step * (code - zero)`` with lo <= code <= hi."""
    co, ci = w.shape
    hi, lo = (1 << (g.bits - 1)) - 1, -(1 << (g.bits - 1))
    zero = np.zeros((co, ci))
    row = _best_step(w, hi, lo, 1)                               # [co, 1]
    if g.kind in ("tile-shift-max", "tile-mult-max"):
        row = np.maximum(np.abs(w).max(axis=1, keepdims=True) / hi, 1e-30)
    if g.kind == "row":
        return np.broadcast_to(row, w.shape).copy(), zero, lo, hi
    if g.kind.startswith("tile"):
        n = g.tile
        po, pi = -(-co // n) * n, -(-ci // n) * n
        v = np.zeros((po, pi))
        v[:co, :ci] = w / row                                    # in units of the row step
        t = v.reshape(po // n, n, pi // n, n).transpose(0, 2, 1, 3).reshape(po // n, pi // n, n * n)
        if g.kind == "tile-free":
            f = _best_step(t, hi, lo, 2)[..., 0]                 # [bo, bi] multiplier of the tile
        else:                                                    # the best of the shifts 0 .. 8 - bits
            cand = 2.0 ** -np.arange(8 - g.bits + 1)
            if g.kind == "tile-pow2":
                cand = 2.0 ** np.arange(3, -9, -1.0)
            if g.kind.startswith("tile-mult"):                   # code * m, m = 1 .. 2^(8 - bits) - 1
                top = (1 << (8 - g.bits)) - 1
                cand = np.arange(top, 0, -1.0) / top
            e = np.stack([((np.clip(np.rint(t / c), lo, hi) * c - t) ** 2).sum(axis=2) for c in cand])
            f = cand[e.argmin(axis=0)]
        f = np.where(np.abs(t).max(axis=2) > 0, f, 1.0)
        full = np.repeat(np.repeat(f, n, axis=0), n, axis=1)[:co, :ci]
        return row * full, zero, lo, hi
    k = g.group
    step = np.empty((co, ci))
    for a in range(0, ci, k):
        blk = w[:, a:a + k]
        if g.kind == "in-free":
            step[:, a:a + k] = _best_step(blk, hi, lo, 1)
        elif g.kind == "in-shift":
            cand = 2.0 ** -np.arange(8 - g.bits + 1)
            v = blk / row
            e = np.stack([((np.clip(np.rint(v / c), lo, hi) * c - v) ** 2).sum(axis=1) for c in cand])
            step[:, a:a + k] = row * cand[e.argmin(axis=0)][:, None]
        elif g.kind == "in-asym":
            mn, mx = np.minimum(blk.min(axis=1), 0.0), np.maximum(blk.max(axis=1), 0.0)
            s = np.maximum((mx - mn) / ((1 << g.bits) - 1), 1e-30)
            step[:, a:a + k] = s[:, None]
            zero[:, a:a + k] = np.rint(-mn / s)[:, None]
        else:
            raise ValueError(f"grid kind {g.kind!r}")
    if g.kind == "in-asym":
        return step, zero, 0, (1 << g.bits) - 1
    return step, zero, lo, hi


def quantize_weights(w: np.ndarray, g: Grid, h: np.ndarray | None = None) -> np.ndarray:
    """Float weights [out, in] on grid ``g`` (still floats: step * (code - zero)).
    h: the layer's input second-moment matrix [in, in] for GPTQ."""
    step, zero, lo, hi = steps(w, g)
    if not g.gptq or h is None:
        return (np.clip(np.rint(w / step) + zero, lo, hi) - zero) * step
    d = w.shape[1]
    hs = (h + h.T) / 2
    dead = np.diag(hs) <= 0
    hs[dead, :] = 0
    hs[:, dead] = 0
    hs[dead, dead] = 1.0
    perm = np.argsort(-np.diag(hs), kind="stable") if g.act_order else np.arange(d)
    u = _inverse_factor(hs[np.ix_(perm, perm)], g.damp)
    sp, zp = step[:, perm], zero[:, perm]
    q = _solve(w[:, perm], u, lambda i, col: (np.clip(np.rint(col / sp[:, i]) + zp[:, i], lo, hi)
                                              - zp[:, i]) * sp[:, i], 128)
    out = np.empty_like(q)
    out[:, perm] = q
    return out


def _second_moment(xs: list) -> np.ndarray:
    d = xs[0].shape[1]
    h, n = np.zeros((d, d)), 0
    for x in xs:
        h += x.T @ x
        n += len(x)
    return h / max(n, 1)


def quantize_float(m: Model, windows: list, grid, table="same", log=None) -> Model:
    """The model with every linear layer (and the tied table) on a weight grid, float
    arithmetic everywhere. ``grid``: a Grid, or a function name -> Grid. ``table``: "same"
    (the grid of the layers), "float" (not quantized) or a Grid."""
    cfg, w = m.cfg, dict(m.w)
    gf = grid if callable(grid) else (lambda name: grid)
    say = log or (lambda *a: None)
    tg = gf("head") if isinstance(table, str) and table == "same" else table
    if not (isinstance(tg, str) and tg == "float"):
        hf = [forward(m, t, logits=False) for t in windows]      # the float model's final states
        w["emb"] = quantize_weights(m.w["emb"], tg, _second_moment(hf) if tg.gptq else None)
    xs = [w["emb"][t] for t in windows]
    rep = cfg.heads // cfg.kv_heads

    def put(name, inputs):
        g = gf(name)
        w[name] = quantize_weights(m.w[name], g, _second_moment(inputs) if g.gptq else None)

    for i in range(cfg.layers):
        h = [_rms(x, w[f"{i}.norm1"], cfg.eps) for x in xs]
        for k in ("q", "k", "v"):
            put(f"{i}.{k}", h)
        mix = []
        for x in h:
            t = len(x)
            ang = rope_angles(cfg, t)
            q = _rope((x @ w[f"{i}.q"].T).reshape(t, cfg.heads, -1), ang)
            k = np.repeat(_rope((x @ w[f"{i}.k"].T).reshape(t, cfg.kv_heads, -1), ang), rep, axis=1)
            v = np.repeat((x @ w[f"{i}.v"].T).reshape(t, cfg.kv_heads, -1), rep, axis=1)
            s = np.einsum("thd,uhd->htu", q, k) / np.sqrt(cfg.head_dim) + np.triu(np.full((t, t), -np.inf), 1)
            p = np.exp(s - s.max(axis=-1, keepdims=True))
            p /= p.sum(axis=-1, keepdims=True)
            mix.append(np.einsum("htu,uhd->thd", p, v).reshape(t, -1))
        put(f"{i}.o", mix)
        xs = [x + a @ w[f"{i}.o"].T for x, a in zip(xs, mix)]
        h = [_rms(x, w[f"{i}.norm2"], cfg.eps) for x in xs]
        put(f"{i}.gate", h)
        put(f"{i}.up", h)
        mid = [silu(x @ w[f"{i}.gate"].T) * (x @ w[f"{i}.up"].T) for x in h]
        put(f"{i}.down", mid)
        xs = [x + y @ w[f"{i}.down"].T for x, y in zip(xs, mid)]
        say(f"block {i}")
    return replace(m, w=w)


__all__ = ["Grid", "steps", "quantize_weights", "quantize_float", "LINEARS"]
