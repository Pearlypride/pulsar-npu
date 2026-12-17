# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Bit-exact model of the transformer unit (rtl/tfm/pulsar_tfm.sv, stage 18, ADR-0030):
the operations of a Llama-family decoder block that are not a weight tile. The arithmetic
is that of the integer reference (pulsar.llm.intref) with every activation INT8 and the
residual stream INT16; tests compare the two token by token.

State that lives in the unit:

  x      residual stream of the current token, d x INT16
  ta, tb two scratch vectors (INT8 elements here)
  q      the rotated query of the current block, d x INT8
  kv     keys and values of every block and position, INT8 (kept between program runs)
  vp     parameter memory, 32-bit words, written by LOAD V
  best   running arg-max of the output table (value, token)
  token, pos   registers written by the host before a run; next: the result

A parameter word is {sh [29:22], e [21:16], m [15:0]}: multiplier (signed where it says
so), residual exponent (NORM), right shift. ``rshift`` rounds half up, as everywhere.

Operations (VEC sub-codes, fields n / src / dst / p / aux / aux2 of the instruction):

  CFG     n = d, src = heads, dst = head_dim, p = context, aux = blocks
  EMB     x[j] = sat16(rshift(T * mrow * m[j], sh[j])), T = lane (token & 15) of ACC row
          src + j (the tied table read through the array with one-hot activations),
          mrow = word p + (token & 3), m / sh = word p + 4 + j
  RQ      y[j] = sat(rshift(acc[j] * m[j], sh[j])), acc[j] = lane j % N of ACC row
          src + j / N; aux: 0 -> ABUF rows from dst (INT8), 1 -> x[j] = sat16(x[j] + sat16(y)),
          2 -> ta, 3 -> tb, 4 -> value row of block aux2 at pos
  NORM    RMSNorm of x -> ABUF rows from dst (INT8); m signed, e, sh per element
  ROPE    rotary positions on ta; word p + i = {sin [31:16], cos [15:0]} (Q14) of pair i;
          aux: 0 -> q, 1 -> key row of block aux2 at pos
  ATTN    block aux2: for every head, scores of q against the keys of every position,
          softmax over positions <= pos (word p: multiplier and shift of the scores),
          mix with the values, requantize (word p + 1 + j) -> ABUF rows from dst
  MLP     y[j] = sat8(rshift(lut[ta[j]] * tb[j] * m[j], sh[j])) -> ABUF rows from dst
          (lut: the activation table, LOAD L, indexed by the byte of ta[j])
  ARGMAX  acc[j] * word[p + j] (unsigned 32) over n elements from ACC row src (with
          amax_par = N: word j % N of the whole beat of V row p / 4 + j / N); a strictly
          larger product replaces the best; aux bit 0 starts a new search; element j is
          token aux2 + j; next = the best token so far
"""
from __future__ import annotations

import numpy as np

from ..isa.encoding import Sub, Vec

EXP_F = 6
EXP2 = np.rint(2.0 ** 16 * 2.0 ** (-np.arange(1 << EXP_F) / (1 << EXP_F))).astype(np.int64)
ROPE_Q = 14
VP_WORDS = 4096
T_LEN = 1024
RQ_ABUF, RQ_XADD, RQ_TA, RQ_TB, RQ_V = range(5)
ROPE_Q_DST, ROPE_K_DST = 0, 1


def rshift(v, sh):
    sh = np.asarray(sh, np.int64)
    assert (sh >= 1).all() and (sh <= 63).all()
    return (v + (np.int64(1) << (sh - 1))) >> sh


def sat(v, bits: int, unsigned: bool = False):
    lo, hi = (0, (1 << bits) - 1) if unsigned else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    return np.clip(v, lo, hi)


def isqrt(s: int) -> int:
    """Floor square root, bit by bit (what the hardware does)."""
    r = 0
    for b in range(30, -1, -1):
        t = r | (1 << b)
        if t * t <= s:
            r = t
    return r


def word(m=0, sh=0, e=0) -> np.ndarray:
    """Parameter words from multiplier (16 bit, two's complement), shift, exponent."""
    m, sh, e = (np.asarray(v, np.int64) for v in (m, sh, e))
    assert ((m >= -(1 << 15)) & (m < (1 << 15))).all() and ((sh >= 0) & (sh < 128)).all()
    assert ((e >= 0) & (e < 64)).all()
    return ((m & 0xFFFF) | (e << 16) | (sh << 22)).astype(np.uint32)


def _m(w, signed=False):
    v = w.astype(np.int64) & 0xFFFF
    return np.where(v >= 1 << 15, v - (1 << 16), v) if signed else v


def _e(w):
    return (w.astype(np.int64) >> 16) & 0x3F


def _sh(w):
    return (w.astype(np.int64) >> 22) & 0x7F


class TfmError(RuntimeError):
    pass


class TfmUnit:
    def __init__(self, n: int = 16, kv_positions: int = 256, kv_blocks: int = 8, kv_d: int = 512,
                 vec_len: int = T_LEN):
        self.n = n
        self.d = self.heads = self.hd = self.ctx = self.blocks = 0
        self.vec_len = vec_len
        self.x = np.zeros(vec_len, np.int64)
        self.ta = np.zeros(vec_len, np.int64)
        self.tb = np.zeros(vec_len, np.int64)
        self.q = np.zeros(vec_len, np.int64)
        self.kv = np.zeros((kv_blocks, kv_positions, 2, kv_d), np.int64)
        self.vp = np.zeros(VP_WORDS, np.uint32)
        self.vw = np.zeros((VP_WORDS // 4, 16), np.uint32)   # whole beats of the V rows (amax_par = N)
        self.best = (0, 0)
        self.token = self.pos = self.next = 0
        self.tap = None          # optional tap(first_token, products) of every ARGMAX (receipts)

    def index(self, idx: int) -> int:
        return (0, self.token >> 4, self.token >> 2, self.pos)[idx]

    def _words(self, p: int, count: int) -> np.ndarray:
        if p + count > VP_WORDS:
            raise TfmError("parameter words out of range")
        return self.vp[p:p + count]

    @staticmethod
    def _acc(m, src: int, count: int) -> np.ndarray:
        rows = -(-count // m.cfg.n)
        if src + rows > len(m.acc):
            raise TfmError("ACC rows out of range")
        return m.acc[src:src + rows].reshape(-1)[:count]

    def _to_abuf(self, m, dst: int, y: np.ndarray) -> None:
        n = self.n
        if len(y) % n or dst + len(y) // n > len(m.abuf):
            raise TfmError("ABUF rows out of range or a partial row")
        m.abuf[dst:dst + len(y) // n] = y.reshape(-1, n)

    # ------------------------------------------------------------------ operations
    def run(self, m, i: Vec) -> None:
        sub = Sub(i.sub)
        if sub == Sub.CFG:
            self.d, self.heads, self.hd, self.ctx, self.blocks = i.n, i.src, i.dst, i.p, i.aux
            if (self.d != self.heads * self.hd or self.d % self.n or self.hd % 2 or self.d > min(self.vec_len, T_LEN)
                    or self.ctx > self.kv.shape[1] or self.blocks > self.kv.shape[0]
                    or self.d > self.kv.shape[3] or self.ctx % self.n):
                raise TfmError("shape not supported by this unit")
            return
        if not self.d:
            raise TfmError("VEC before CFG")
        if not self.pos < self.ctx:
            raise TfmError("position outside the context")
        getattr(self, "_" + sub.name.lower())(m, i)

    def _emb(self, m, i: Vec) -> None:
        d = i.n
        if i.src + d > len(m.acc) or d != self.d:
            raise TfmError("EMB range")
        t = m.acc[i.src:i.src + d, self.token & (self.n - 1)]
        if int(np.abs(t).max()) >= 1 << 15:
            raise TfmError("table value outside 16 bit")
        mrow = int(self._words(i.p, 4)[self.token & 3])
        w = self._words(i.p + 4, d)
        self.x[:d] = sat(rshift(t * mrow * _m(w), _sh(w)), 16)

    def _rq(self, m, i: Vec) -> None:
        acc = self._acc(m, i.src, i.n)
        w = self._words(i.p, i.n)
        y = rshift(acc * _m(w), _sh(w))
        if i.aux == RQ_ABUF:
            self._to_abuf(m, i.dst, sat(y, 8))
        elif i.aux == RQ_XADD:
            self.x[:i.n] = sat(self.x[:i.n] + sat(y, 16), 16)
        elif i.aux == RQ_TA:
            self.ta[:i.n] = sat(y, 8)
        elif i.aux == RQ_TB:
            self.tb[:i.n] = sat(y, 8)
        elif i.aux == RQ_V:
            self.kv[i.aux2, self.pos, 1, :i.n] = sat(y, 8)
        else:
            raise TfmError("RQ destination")

    def _norm(self, m, i: Vec) -> None:
        d = self.d
        w = self._words(i.p, d)
        if int(_e(w).max()) > 15:
            raise TfmError("residual exponent above 15")
        xe = self.x[:d] << _e(w)
        top = int(np.abs(xe).max())
        msb = top.bit_length() - 1                       # -1 for an all-zero vector
        nsh = msb - 16
        v = xe >> nsh if nsh >= 0 else xe << -nsh
        s = int((v * v).sum())
        r = isqrt(s << 16)
        inv = (1 << 48) // r if r else 0
        self._to_abuf(m, i.dst, sat(rshift(v * inv * _m(w, True), _sh(w)), 8))

    def _rope(self, m, i: Vec) -> None:
        d, hd, h2 = self.d, self.hd, self.hd // 2
        w = self._words(i.p, h2).astype(np.int64)
        c = _m(w, True)[None, :]
        s = _m(w >> 16, True)[None, :]
        x = self.ta[:d].reshape(self.heads, hd)
        a, b = x[:, :h2], x[:, h2:]
        out = sat(rshift(np.concatenate([a * c - b * s, b * c + a * s], axis=1), ROPE_Q), 8).reshape(-1)
        if i.aux == ROPE_Q_DST:
            self.q[:d] = out
        elif i.aux == ROPE_K_DST:
            self.kv[i.aux2, self.pos, 0, :d] = out
        else:
            raise TfmError("ROPE destination")

    def _attn(self, m, i: Vec) -> None:
        d, hd, ctx = self.d, self.hd, self.ctx
        w0 = self._words(i.p, 1)
        mz, shz = _m(w0), _sh(w0)
        w = self._words(i.p + 1, d)
        k = self.kv[i.aux2, :ctx, 0, :d].reshape(ctx, self.heads, hd)
        v = self.kv[i.aux2, :ctx, 1, :d].reshape(ctx, self.heads, hd)
        q = self.q[:d].reshape(self.heads, hd)
        allowed = np.arange(ctx) <= self.pos
        mix = np.zeros((self.heads, hd), np.int64)
        for h in range(self.heads):
            z = rshift((k[:, h, :] @ q[h]) * mz, shz)                       # [ctx]
            if int(np.abs(z).max()) >= 1 << 31:
                raise TfmError("score outside 32 bit")
            dd = np.minimum(z[allowed].max() - z, 18 << EXP_F)
            e = np.where(allowed, EXP2[dd & ((1 << EXP_F) - 1)] >> (dd >> EXP_F), 0)
            rec = (1 << 40) // int(e.sum())
            p = sat(rshift(e * rec, 32), 8, unsigned=True)
            mix[h] = p @ v[:, h, :]
        self._to_abuf(m, i.dst, sat(rshift(mix.reshape(-1) * _m(w), _sh(w)), 8))

    def _mlp(self, m, i: Vec) -> None:
        w = self._words(i.p, i.n)
        lut8 = m.lut.astype(np.uint8).astype(np.int8).astype(np.int64)
        g = lut8[self.ta[:i.n] & 0xFF]
        self._to_abuf(m, i.dst, sat(rshift(g * self.tb[:i.n] * _m(w), _sh(w)), 8))

    def _argmax(self, m, i: Vec) -> None:
        if m.cfg.amax_par != 1:                            # N logits per V row: row p / 4 + r
            lanes = m.cfg.amax_par
            if i.n % lanes or i.p % 4 or i.p // 4 + i.n // lanes > len(self.vw):
                raise TfmError("ARGMAX: whole rows of logits and V rows in range")
            words = self.vw[i.p // 4:i.p // 4 + i.n // lanes, :lanes].reshape(-1)
        else:
            words = self._words(i.p, i.n)
        prod = self._acc(m, i.src, i.n) * words.astype(np.int64)
        if self.tap is not None:
            self.tap(i.aux2, prod)
        best = None if i.aux & 1 else self.best
        for j in range(i.n):                               # the first largest wins
            if best is None or int(prod[j]) > best[0]:
                best = (int(prod[j]), i.aux2 + j)
        self.best = best
        self.next = best[1]
