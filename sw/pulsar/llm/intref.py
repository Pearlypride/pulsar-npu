# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Integer reference of a Llama-family decoder (stage 11, ADR-0026): every tensor is
an integer, every operation is defined to the bit, so a hardware implementation can be
checked against it value for value. No hardware exists for it yet.

Number formats (``QModel.bits`` can widen each of them for ablations):

  residual stream   INT16 per dimension, real value = x * 2^e[dim] (a static exponent per
                    dimension; one common scale cannot hold the "massive" dimensions)
  norm output       INT8, one static scale per channel (folded into the next weights)
  q, k, v, mix      INT8, one scale per tensor
  attention probs   unsigned 8 bit (1.0 = 256, saturated to 255)
  gate, up, SiLU, product   INT8, one scale per tensor
  weights           INT8 codes as the PULSAR decoder produces them (packed INT4 / INT3 /
                    codebooks decode to INT8), one scale per output channel
  accumulators      INT32 (products are computed exactly; see ``_mm``)

Requantization everywhere: ``sat((v * M + 2^(sh-1)) >> sh)`` with a 15-bit multiplier M
and a shift per channel (round half up, arithmetic shift).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import Config, rope_angles, silu

EXP_F = 6                                   # fraction bits of the softmax exponent (log2 units)
EXP2 = np.rint(2.0 ** 16 * 2.0 ** (-np.arange(1 << EXP_F) / (1 << EXP_F))).astype(np.int64)
ROPE_Q = 14
BITS = {"res": 16, "n": 8, "qk": 8, "v": 8, "p": 8, "a": 8, "g": 8, "u": 8, "sg": 8, "m": 8}


def fixed(r, bits: int = 15, min_sh: int = -40):
    """Real multipliers -> (M, sh) with r ~= M / 2^sh, 2^(bits-1) <= M < 2^bits."""
    r = np.atleast_1d(np.asarray(r, np.float64))
    assert (r > 0).all() and np.isfinite(r).all()
    sh = (bits - 1) - np.floor(np.log2(r)).astype(np.int64)
    m = np.rint(r * 2.0 ** sh).astype(np.int64)
    over = m >= 1 << bits
    m, sh = np.where(over, m >> 1, m), np.where(over, sh - 1, sh)
    assert (sh >= min_sh).all() and (sh < 62).all()
    return m, sh


def rshift(v: np.ndarray, sh) -> np.ndarray:
    """Rounding arithmetic right shift (round half up). A shift below 1 (it occurs only in
    the wide ablation formats) is a left shift."""
    sh = np.asarray(sh, np.int64)
    if (sh >= 1).all():
        return (v + (np.int64(1) << (sh - 1))) >> sh
    r = (v + (np.int64(1) << np.maximum(sh - 1, 0))) >> np.maximum(sh, 0)
    return np.where(sh >= 1, r, v << np.maximum(-sh, 0))


def sat(v: np.ndarray, bits: int, unsigned: bool = False) -> np.ndarray:
    lo, hi = (0, (1 << bits) - 1) if unsigned else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    return np.clip(v, lo, hi)


def requant(acc: np.ndarray, m, sh, bits: int) -> np.ndarray:
    return sat(rshift(acc * m, sh), bits)


def isqrt(s: np.ndarray) -> np.ndarray:
    """Exact floor square root of non-negative int64 values below 2^62."""
    r = np.sqrt(s.astype(np.float64)).astype(np.int64)
    r = np.where(r * r > s, r - 1, r)
    return np.where((r + 1) * (r + 1) <= s, r + 1, r)


def _mm(x: np.ndarray, lin: "Linear") -> np.ndarray:
    """Exact integer x @ w8.T through BLAS: float32 when every partial sum stays below
    2^24, float64 (below 2^53) otherwise."""
    bound = float(np.abs(x).max(initial=0)) * 128.0 * x.shape[-1]
    assert bound < 2.0 ** 53
    if bound < 2.0 ** 24:
        return (x.astype(np.float32) @ lin.wt32()).astype(np.int64)
    return (x.astype(np.float64) @ lin.wt64()).astype(np.int64)


@dataclass
class Linear:
    w8: np.ndarray                 # [out, in] int8: what the array multiplies with
    scale: np.ndarray              # [out] real value of one accumulator unit (with the input scale)
    m: np.ndarray | None = None    # requantization to the output tensor
    sh: np.ndarray | None = None
    fmt: str = "INT8"
    info: dict = field(default_factory=dict)
    _c: dict = field(default_factory=dict, repr=False)

    def wt32(self):
        if 32 not in self._c:
            self._c[32] = np.ascontiguousarray(self.w8.T, np.float32)
        return self._c[32]

    def wt64(self):
        if 64 not in self._c:
            self._c[64] = np.ascontiguousarray(self.w8.T, np.float64)
        return self._c[64]


@dataclass
class QModel:
    """Everything the integer model consists of. Filled by ``build``."""
    cfg: Config
    bits: dict
    res_e: np.ndarray                              # [d] exponent of every residual dimension
    lin: dict = field(default_factory=dict)        # "3.q" ... and "head" (the tied table)
    norm: dict = field(default_factory=dict)       # "3.n1", "3.n2", "nf" -> (m [d], k)
    att: dict = field(default_factory=dict)        # layer -> (mz, shz, ma, sha)
    mlp: dict = field(default_factory=dict)        # layer -> (lut, lut offset, mm, shm)
    emb: tuple | None = None                       # (m_row [vocab], m_dim [d], sh [d])
    scales: dict = field(default_factory=dict)     # real scales, for the float-side maths only
    emb_table: np.ndarray | None = None            # optional separate INT8 embedding (untied)

    # ------------------------------------------------------------------ operations
    def embed(self, tokens: np.ndarray) -> np.ndarray:
        m_row, m_dim, sh = self.emb
        tab = self.lin["head"].w8 if self.emb_table is None else self.emb_table
        v = tab[tokens].astype(np.int64) * m_row[tokens][:, None] * m_dim[None, :]
        return sat(rshift(v, sh[None, :]), self.bits["res"])

    def rmsnorm(self, x: np.ndarray, key: str) -> np.ndarray:
        """x [t, d] residual integers -> INT8 [t, d]. Per token: align the dimensions to a
        common exponent, 18-bit block normalization, exact integer square root, one
        division, then one multiply-shift per element."""
        m, k = self.norm[key]
        e = self.res_e[None, :]
        mag = np.abs(x) << e                                    # common exponent, <= 2^(bits+E)
        top = mag.max(axis=1)
        msb = np.frexp(top.astype(np.float64))[1].astype(np.int64) - 1     # floor(log2), exact < 2^53
        nsh = (msb - 16)[:, None]                               # the largest element gets bit 16
        v = np.where(nsh >= 0, (x << e) >> np.maximum(nsh, 0), (x << e) << np.maximum(-nsh, 0))
        s = (v * v).sum(axis=1)                                 # < 2^44
        r = isqrt(s << 16)                                      # 2^8 sqrt(s), 2^24 <= r < 2^30
        inv = np.where(r > 0, (np.int64(1) << 48) // np.maximum(r, 1), 0)[:, None]   # 2^40 / sqrt(s)
        y = v * inv * m[None, :]                                # |v| inv <= 2^40, m < 2^15
        return sat(rshift(y, np.int64(40 + k)), self.bits["n"])

    def linear_acc(self, x8: np.ndarray, name: str) -> np.ndarray:
        return _mm(x8, self.lin[name])

    def linear(self, x8: np.ndarray, name: str, bits: int) -> np.ndarray:
        L = self.lin[name]
        return requant(_mm(x8, L), L.m[None, :], L.sh[None, :], bits)

    def rope(self, x: np.ndarray) -> np.ndarray:                # [t, heads, hd] INT8 -> INT8
        t, hd = x.shape[0], x.shape[2]
        ang = rope_angles(self.cfg, t)
        c = np.rint(np.cos(ang) * (1 << ROPE_Q)).astype(np.int64)[:, None, :]
        s = np.rint(np.sin(ang) * (1 << ROPE_Q)).astype(np.int64)[:, None, :]
        a, b = x[..., :hd // 2], x[..., hd // 2:]
        out = np.concatenate([a * c - b * s, b * c + a * s], axis=-1)
        return sat(rshift(out, ROPE_Q), self.bits["qk"])

    def softmax(self, acc: np.ndarray, mz, shz) -> np.ndarray:
        """Causal softmax of integer scores [heads, t, t] -> unsigned probabilities.
        Scores go to log2 units with EXP_F fraction bits; exp is a 64-entry table and a
        shift; the row is normalized with one reciprocal."""
        pb = self.bits["p"]
        t = acc.shape[-1]
        z = rshift(acc * mz, shz)
        allowed = np.tri(t, dtype=bool)[None]
        z = np.where(allowed, z, np.iinfo(np.int64).min // 4)
        d = np.minimum(z.max(axis=-1, keepdims=True) - z, 18 << EXP_F)
        e = np.where(allowed, EXP2[d & ((1 << EXP_F) - 1)] >> (d >> EXP_F), 0)
        rec = (np.int64(1) << 40) // e.sum(axis=-1, keepdims=True)
        return sat(rshift(e * rec, np.int64(40 - pb)), pb, unsigned=True)

    def attention_mix(self, i: int, h8: np.ndarray) -> np.ndarray:
        """Norm output INT8 [t, d] -> the mixed values INT8 [t, d] (input of o_proj)."""
        cfg, b = self.cfg, self.bits
        t = h8.shape[0]
        mz, shz, ma, sha = self.att[i]
        q = self.rope(self.linear(h8, f"{i}.q", b["qk"]).reshape(t, cfg.heads, -1))
        k = self.rope(self.linear(h8, f"{i}.k", b["qk"]).reshape(t, cfg.kv_heads, -1))
        v = self.linear(h8, f"{i}.v", b["v"]).reshape(t, cfg.kv_heads, -1)
        rep = cfg.heads // cfg.kv_heads
        dt = np.float32 if (1 << (2 * b["qk"] - 2)) * cfg.head_dim < 2 ** 24 else np.float64
        qf, kf = q.astype(dt).transpose(1, 0, 2), k.astype(dt).transpose(1, 2, 0)
        acc = (qf @ np.repeat(kf, rep, axis=0)).astype(np.int64)              # [heads, t, t]
        p = self.softmax(acc, mz, shz)
        vf = np.repeat(v.astype(np.float64).transpose(1, 0, 2), rep, axis=0)  # [heads, t, hd]
        mix = (p.astype(np.float64) @ vf).astype(np.int64)                    # exact: < 2^53
        mix = mix.transpose(1, 0, 2).reshape(t, -1)                           # [t, d]
        return requant(mix, ma[None, :], sha[None, :], b["a"])

    def mlp_mid(self, i: int, h8: np.ndarray) -> np.ndarray:
        """Norm output INT8 -> SiLU(gate) * up, INT8 (input of down_proj)."""
        b = self.bits
        lut, off, mm, shm = self.mlp[i]
        g = self.linear(h8, f"{i}.gate", b["g"])
        u = self.linear(h8, f"{i}.up", b["u"])
        return requant(lut[g + off] * u, mm[None, :], shm[None, :], b["m"])

    def add(self, x: np.ndarray, x8: np.ndarray, name: str) -> np.ndarray:
        """Residual update: x + requant(linear(x8)) with saturation."""
        return sat(x + self.linear(x8, name, self.bits["res"]), self.bits["res"])

    # ------------------------------------------------------------------ the network
    def hidden(self, tokens: np.ndarray, layers: int | None = None) -> np.ndarray:
        x = self.embed(tokens)
        for i in range(self.cfg.layers if layers is None else layers):
            x = self.add(x, self.attention_mix(i, self.rmsnorm(x, f"{i}.n1")), f"{i}.o")
            x = self.add(x, self.mlp_mid(i, self.rmsnorm(x, f"{i}.n2")), f"{i}.down")
        return x

    def logits_acc(self, tokens: np.ndarray, rows=None) -> np.ndarray:
        """Integer output of the network: the accumulators of the output table
        [t (or the selected rows), vocab]."""
        h = self.rmsnorm(self.hidden(tokens), "nf")
        return self.linear_acc(h if rows is None else h[rows], "head")

    def logits(self, tokens: np.ndarray, rows=None) -> np.ndarray:
        """Real logits = accumulator x the scale of its table row (float, for measuring)."""
        return self.logits_acc(tokens, rows) * self.lin["head"].scale[None, :]

    def next_token(self, tokens: np.ndarray) -> int:
        """Greedy decoding as the hardware does it: the accumulators of the output table for
        the last position, each times the aligned multiplier of its table row (the same
        integers the embedding uses), first largest wins."""
        acc = self.logits_acc(tokens, rows=[len(tokens) - 1])[0]
        return int(np.argmax(acc * self.emb[0]))

    def generate(self, prompt, count: int) -> list:
        """prompt tokens + ``count`` greedy tokens."""
        out = [int(t) for t in prompt]
        for _ in range(count):
            out.append(self.next_token(np.array(out, np.int64)))
        return out

    def warm(self, on: bool = True) -> None:
        """Create (or drop) the float copies of the weights BLAS multiplies with, so that
        forked worker processes share them."""
        b = self.bits
        wide = {"o": b["a"] > 8, "down": b["m"] > 8}
        for name, L in self.lin.items():
            L._c.clear()
            if on:
                kind = name.split(".")[-1]
                L.wt64() if wide.get(kind, b["n"] > 8) else L.wt32()

    def weight_bits(self) -> float:
        """Average stored bits per weight of the linear layers and the table (affine
        formats: codes plus their side bytes)."""
        from ..wfmt.formats import Fmt, bits_of
        tot = sum(L.w8.size for L in self.lin.values())
        return sum(L.w8.size * (bits_of(Fmt[L.fmt]) + L.info.get("side_bits", 0.0))
                   for L in self.lin.values()) / tot


def silu_lut(s_in: float, s_out: float, bits_in: int, bits_out: int):
    """SiLU as a table over every input code: (table, offset to add to the code)."""
    off = 1 << (bits_in - 1)
    x = (np.arange(1 << bits_in) - off) * s_in
    return sat(np.rint(silu(x) / s_out).astype(np.int64), bits_out), off
