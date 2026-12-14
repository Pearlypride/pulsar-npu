# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""From a float Llama-family model to the integer reference (``intref.QModel``).

1. ``calibrate``: one float pass over calibration text collects sampled rows of every
   tensor. From them: the exponent of every residual dimension, a per-channel scale of
   every norm output (the norm's multiplier is per channel anyway; the factor is folded
   into the columns of the weights that read it, as in SmoothQuant), one scale per other
   tensor (the clipping that minimizes the squared error).
2. ``quantize``: the tied table first (GPTQ on the float model's final hidden states),
   then block by block in the order q/k/v, o, gate/up, down. In the sequential mode every
   Hessian is taken on the integer model built so far, so a layer sees — and partly
   compensates — the error of everything before it (the GPTQ procedure for deep stacks;
   ADR-0026). The weight formats and the solver are those of ``pulsar.wfmt`` (ADR-0024 /
   0025): a linear layer is a 1 x 1 convolution.

Deterministic: fixed sample positions, no random numbers.
"""
from __future__ import annotations

import numpy as np

from ..wfmt.formats import Fmt
from ..wfmt.gptq import Hessian, gptq_weights
from ..wfmt.quant import quantize_codebook, quantize_int
from . import intref as I
from .model import LINEARS, Model, forward

SMOOTH = {"n1": ("q", "k", "v"), "n2": ("gate", "up")}     # norm output -> the layers that read it


def clip_scale(x: np.ndarray, bits: int) -> float:
    """Step of a symmetric ``bits`` quantizer minimizing the squared error on samples x."""
    x = np.asarray(x, np.float64).ravel()
    top = float(np.abs(x).max())
    if top == 0:
        return 1.0
    hi = (1 << (bits - 1)) - 1
    best = (np.inf, top / hi)
    for c in top * np.geomspace(0.02, 1.0, 48):
        s = c / hi
        e = float(((np.clip(np.rint(x / s), -hi - 1, hi) * s - x) ** 2).sum())
        if e < best[0]:
            best = (e, s)
    return best[1]


class Calib:
    """Sampled rows of every tap of the float model on calibration windows."""

    def __init__(self, m: Model, windows: list, rows: int = 16):
        self.rows: dict = {}
        self.final: list = []
        for w in windows:
            pick = np.linspace(0, len(w) - 1, rows).astype(int)

            def tap(key, val, pick=pick):
                if key == "nf":
                    self.final.append(val.astype(np.float32))     # all rows: the table's Hessian
                if key.endswith((".do", ".dd")):
                    return
                v = val.reshape(val.shape[0], -1)[pick].astype(np.float32)
                self.rows.setdefault(key, []).append(v)
            forward(m, w, taps=tap, logits=False)
        self.rows = {k: np.concatenate(v) for k, v in self.rows.items()}

    def get(self, key: str) -> np.ndarray:
        return self.rows[key].astype(np.float64)

    @classmethod
    def merged(cls, parts: list) -> "Calib":
        """Calibration data of consecutive groups of windows as one (for parallel collection)."""
        c = cls.__new__(cls)
        c.rows = {k: np.concatenate([p.rows[k] for p in parts]) for k in parts[0].rows}
        c.final = [f for p in parts for f in p.final]
        return c


def _signed_fixed(r: np.ndarray):
    r = np.asarray(r, np.float64)
    m, sh = I.fixed(np.maximum(np.abs(r), 1e-30), min_sh=-30)   # added to the norm's 40-bit shift
    dead = np.abs(r) < 1e-30
    return np.where(dead, 0, np.sign(r).astype(np.int64) * m), np.where(dead, 1, sh)


def scales(m: Model, cal: Calib, bits: dict, alpha: float = 0.5, res_margin: float = 2.0,
           per_channel: tuple = ("a", "m")) -> dict:
    """Real scales of every tensor of the integer model."""
    cfg, w = m.cfg, m.w
    hi_res = (1 << (bits["res"] - 1)) - 1
    res = np.stack([np.abs(cal.get(f"{i}.res")).max(axis=0) for i in range(cfg.layers)]
                   + [np.abs(cal.get("res")).max(axis=0)]).max(axis=0)
    ef = np.ceil(np.log2(np.maximum(res, 1e-9) * res_margin / hi_res)).astype(np.int64)
    sc = {"res_e": ef - ef.min(), "res_base": float(2.0 ** ef.min())}   # unit of dim j: base * 2^e[j]

    def smooth(x, readers, b=bits["n"]):                # per-channel scale of a tensor
        amax = np.maximum(np.abs(x).max(axis=0), 1e-9)
        wmax = np.maximum(np.max([np.abs(r).max(axis=0) for r in readers], axis=0), 1e-9)
        s = amax ** alpha / wmax ** (1 - alpha) if alpha > 0 else np.ones_like(amax)
        return s * clip_scale(x / s, b)

    for i in range(cfg.layers):
        for n, readers in SMOOTH.items():
            sc[f"{i}.{n}"] = smooth(cal.get(f"{i}.{n}"), [w[f"{i}.{r}"] for r in readers])
        qk = clip_scale(np.concatenate([cal.get(f"{i}.q").ravel(), cal.get(f"{i}.k").ravel()]), bits["qk"])
        sc[f"{i}.q"] = sc[f"{i}.k"] = qk
        for key in ("v", "g", "u", "sg"):
            sc[f"{i}.{key}"] = clip_scale(cal.get(f"{i}.{key}"), bits[key])
        # inputs of o_proj / down_proj: per channel as well (their requantization multiplier
        # is per channel; the factor goes into the columns of the weights)
        for key, reader in (("a", "o"), ("m", "down")):
            x = cal.get(f"{i}.{key}")
            sc[f"{i}.{key}"] = (smooth(x, [w[f"{i}.{reader}"]], bits[key]) if key in per_channel
                                else np.full(x.shape[1], clip_scale(x, bits[key])))
    sc["nf"] = smooth(cal.get("nf"), [w["emb"]])
    return sc


def _quant_linear(wf: np.ndarray, fmt: str, n: int, hess: Hessian | None, method: str,
                  row_clip: bool = False, aff_group: int = 8, zp: bool = True):
    """Float [out, in] weights -> (w8 [out, in] int8, scale [out], info) in a wfmt format.
    Affine formats AF4 / AF3 (decoder v2, ADR-0027): (m, z) per output channel and group of
    ``aff_group`` tiles of N inputs."""
    co, ci = wf.shape
    if fmt in ("AF4", "AF3"):
        from ..wfmt import affine as A
        b = 4 if fmt == "AF4" else 3
        grp = (np.arange(ci) // n) // aff_group
        ng = int(grp.max()) + 1
        s, m, z = A.params(wf, grp, ng, b, zp)
        if method == "gptq":
            codes, w8, s = A.gptq(wf, hess.matrix(False), grp, s, m, z, b)
        else:
            codes, _ = A.rtn(wf, grp, s, m, z, b)
            w8 = A.w8_of(codes, grp, m, z)
        assert w8.min() >= -128 and w8.max() <= 127
        return np.asarray(w8).astype(np.int8), np.asarray(s, np.float64), \
            {"group": aff_group, "zp": zp, "side_bits": 8 / (aff_group * n),
             # what the hardware stores (pulsar.llm.compile): codes [out, in], (m, z) [out, groups]
             "codes": np.asarray(codes).astype(np.uint8), "m": np.asarray(m).astype(np.uint8),
             "z": np.asarray(z).astype(np.uint8)}
    if fmt == "INT8" and method != "gptq":
        s = np.maximum(np.abs(wf).max(axis=1), 1e-30) / 127.0
        return np.rint(wf / s[:, None]).astype(np.int8), s, {}
    w4 = wf.T[None, None]                                 # [1, 1, in, out]
    f = Fmt[fmt]
    if fmt == "INT8":                                     # GPTQ on the INT8 grid
        from ..wfmt.quant import WeightQuant
        s = np.maximum(np.abs(wf).max(axis=1), 1e-30) / 127.0
        cbo, cbi = -(-co // n), -(-ci // n)
        wq = WeightQuant(f, n, np.zeros((1, 1, cbi * n, cbo * n), np.int64),
                         np.zeros((cbo, 1, 1, cbi), np.int64))
        w8 = np.rint(w4 / s)
    elif f >= Fmt.CB4:
        wq, w8, s = quantize_codebook(w4, f, n, 1, 0, fallback_scale=np.ones(co))
    else:
        wq, w8, s = quantize_int(w4, f, n, "tile", np.ones(co), clip_grid=None if row_clip else (1.0,))
    info = {}
    if method == "gptq":
        _, _, w8, s2, info = gptq_weights(w4, hess, wq, s, n, center=False, refit_scale=row_clip)
        s = np.where(np.isfinite(s2) & (s2 > 0), s2, s)
    return np.asarray(w8)[0, 0].T.astype(np.int8), np.asarray(s, np.float64), info


def _hessian(xs: list) -> Hessian:
    d = xs[0].shape[1]
    xx, sx, cnt = np.zeros((d, d)), np.zeros(d), 0
    for x in xs:
        xf = x.astype(np.float64)
        xx += xf.T @ xf
        sx += xf.sum(axis=0)
        cnt += len(xf)
    return Hessian(xx, sx, cnt)


def quantize(m: Model, cal: Calib, windows: list, formats, *, method: str = "gptq",
             sequential: bool = True, bits: dict | None = None, n: int = 16,
             alpha: float = 0.5, untied_embedding: bool = False, per_channel: tuple = ("a", "m"),
             row_clip: bool = False, aff_group: int = 8, zp: bool = True,
             log=None) -> I.QModel:
    """The integer model. ``formats``: one format name for every weight ("INT8", "INT4",
    "INT3", "CB4", ...) or a dict name -> format ("head" and "<layer>.<q|k|v|o|gate|up|down>";
    missing names are INT8). ``windows``: calibration token windows for the Hessians.
    ``sequential`` False takes every Hessian on the integer model with INT8 weights
    instead (each layer independent of the others, as in stage 10). ``row_clip`` False:
    the scale of a weight row keeps its largest weight (no clipping search, no refit)."""
    cfg, w = m.cfg, m.w
    bits = {**I.BITS, **(bits or {})}
    fm = (lambda k: formats) if isinstance(formats, str) else (lambda k: formats.get(k, "INT8"))
    sc = scales(m, cal, bits, alpha, per_channel=per_channel)
    e = sc["res_e"]
    res_scale = sc["res_base"] * 2.0 ** e                           # [d] real value of one unit
    q = I.QModel(cfg, bits, e, scales=sc)
    say = log or (lambda *a: None)

    def put(name, wf, hess, s_out, how=None):
        """Quantize float weights wf [out, in] (already times the input scale)."""
        w8, s, info = _quant_linear(wf, fm(name), n, hess, how or method, row_clip, aff_group, zp)
        L = I.Linear(w8, s, fmt=fm(name), info=info)
        if s_out is not None:
            L.m, L.sh = I.fixed(s / s_out)
        q.lin[name] = L

    def norm(key, gamma, c):
        q.norm[key] = _signed_fixed(gamma * np.sqrt(cfg.d) / c)

    # The tied table: GPTQ on the float model's final hidden states (its input scale is the
    # final norm's per-channel scale); the embedding reads the same table.
    c_nf = sc["nf"]
    norm("nf", w["norm"], c_nf)
    hf = [np.clip(np.rint(h / c_nf), -128, 127) for h in cal.final]
    put("head", w["emb"] * c_nf[None, :], _hessian(hf) if method == "gptq" else None, None)
    head = q.lin["head"]
    if untied_embedding:                                  # ablation: a separate INT8 table
        s_row = np.maximum(np.abs(w["emb"]).max(axis=1), 1e-30) / 127.0
        q.emb_table = np.rint(w["emb"] / s_row[:, None]).astype(np.int8)
        m_dim, sh_d = I.fixed(1.0 / res_scale)
    else:
        s_row = head.scale
        m_dim, sh_d = I.fixed(1.0 / (c_nf * res_scale))
    m_row, sh_r = I.fixed(s_row)
    lift = int(sh_r.max())                                # one shift per dimension: align the rows
    q.emb = (m_row << (lift - sh_r), m_dim, sh_d + lift)
    assert int(q.emb[0].max()).bit_length() + int(m_dim.max()).bit_length() + 8 < 62
    say("table done")

    def stage(i, names, xs, c_in, s_out, base):
        """Quantize layers ``names`` of block i that all read the integer inputs xs."""
        hess = _hessian(base if base is not None else xs) if method == "gptq" else None
        for k in names:
            put(f"{i}.{k}", w[f"{i}.{k}"] * np.asarray(c_in)[None, :], hess, s_out[k])

    def block(qm, i, xs):
        """Quantize block i of qm on the residual states xs; returns the next states."""
        for key in ("n1", "n2"):
            norm(f"{i}.{key}", w[f"{i}.norm{key[1]}"], sc[f"{i}.{key}"])
        s_qk, s_v, s_a = sc[f"{i}.q"], sc[f"{i}.v"], sc[f"{i}.a"]
        mz, shz = I.fixed(s_qk * s_qk / np.sqrt(cfg.head_dim) / np.log(2.0) * (1 << I.EXP_F))
        ma, sha = I.fixed(s_v / (1 << bits["p"]) / s_a)              # [d]
        q.att[i] = (mz, shz, ma, sha)
        lut, off = I.silu_lut(sc[f"{i}.g"], sc[f"{i}.sg"], bits["g"], bits["sg"])
        mm, shm = I.fixed(sc[f"{i}.sg"] * sc[f"{i}.u"] / sc[f"{i}.m"])
        q.mlp[i] = (lut, off, mm, shm)
        ones = lambda k: np.full(w[f"{i}.{k}"].shape[0], 1.0)       # noqa: E731
        h = [qm.rmsnorm(x, f"{i}.n1") for x in xs]
        stage(i, ("q", "k", "v"), h, sc[f"{i}.n1"],
              {"q": s_qk * ones("q"), "k": s_qk * ones("k"), "v": s_v * ones("v")}, None)
        a = [qm.attention_mix(i, x) for x in h]
        stage(i, ("o",), a, s_a, {"o": res_scale}, None)
        xs = [qm.add(x, y, f"{i}.o") for x, y in zip(xs, a)]
        h = [qm.rmsnorm(x, f"{i}.n2") for x in xs]
        stage(i, ("gate", "up"), h, sc[f"{i}.n2"],
              {"gate": sc[f"{i}.g"] * ones("gate"), "up": sc[f"{i}.u"] * ones("up")}, None)
        mid = [qm.mlp_mid(i, x) for x in h]
        stage(i, ("down",), mid, sc[f"{i}.m"], {"down": res_scale}, None)
        out = [qm.add(x, y, f"{i}.down") for x, y in zip(xs, mid)]
        for k in LINEARS:                                 # the float copies are not needed again
            q.lin[f"{i}.{k}"]._c.clear()
            qm.lin[f"{i}.{k}"]._c.clear()
        return out

    if not sequential and method == "gptq":
        # Local Hessians: build the INT8-weight model first, then re-quantize every layer on
        # the inputs it has there.
        base = quantize(m, cal, windows, "INT8", method="round", bits=bits, n=n, alpha=alpha,
                        untied_embedding=untied_embedding, per_channel=per_channel, row_clip=row_clip,
                        aff_group=aff_group, zp=zp)
        xs = [base.embed(t) for t in windows]
        for i in range(cfg.layers):
            xs = block(base, i, xs)
        return q
    xs = [q.embed(t) for t in windows]
    for i in range(cfg.layers):
        xs = block(q, i, xs)
        say(f"block {i} done")
    return q


__all__ = ["Calib", "quantize", "scales", "clip_scale", "LINEARS"]
