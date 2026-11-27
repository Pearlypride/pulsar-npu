# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Bit-exact model of the post-processing unit (rtl/post/pulsar_postproc.sv, ADR-0008).

Per output channel (lane) c, for an INT32 accumulator value ``acc``:

    s = wrap32(acc + bias[c])
    p = s * mult[c]                                  (mult: unsigned RQ_MULT_W bits)
    r = (p + 2**(shift[c]-1)) >> shift[c]  if shift[c] > 0 else p    (arithmetic shift,
                                                                     round half up)
    y = clamp(r + zp[c], -128, 127)
    func NONE: y        RELU: max(y, zp[c])        LUT: lut[y & 0xFF] (as int8)
"""
from __future__ import annotations

import math

import numpy as np

from ..config import RQ_MULT_W
from .array import wrap_array

FUNC_NONE, FUNC_RELU, FUNC_LUT = 0, 1, 2
SHIFT_MAX = 63


def requant(acc, bias, mult, shift, zp, func, lut=None) -> np.ndarray:
    """Vectorised post-processing; parameters broadcast per lane (last axis)."""
    acc = np.asarray(acc, np.int64)
    s = wrap_array(acc + np.asarray(bias, np.int64), 32)
    mult = np.asarray(mult, np.int64)
    shift = np.asarray(shift, np.int64)
    if np.any((mult < 0) | (mult >= (1 << RQ_MULT_W))) or np.any((shift < 0) | (shift > SHIFT_MAX)):
        raise ValueError("mult/shift out of range")
    p = s.astype(object) * mult.astype(object)  # exact: up to 32 + 24 bits
    sh = np.broadcast_to(shift, p.shape)
    r = np.vectorize(lambda v, k: (v + (1 << (k - 1))) >> k if k > 0 else v, otypes=[object])(p, sh)
    y = np.clip(r + np.asarray(zp, np.int64), -128, 127).astype(np.int64)
    func = np.broadcast_to(np.asarray(func), y.shape)
    zp_b = np.broadcast_to(np.asarray(zp, np.int64), y.shape)
    out = np.where(func == FUNC_RELU, np.maximum(y, zp_b), y)
    if np.any(func == FUNC_LUT):
        if lut is None:
            raise ValueError("LUT activation requested without a LUT")
        lut8 = np.asarray(lut, np.int64).astype(np.uint8).astype(np.int8).astype(np.int64)
        out = np.where(func == FUNC_LUT, lut8[(y & 0xFF)], out)
    return out


def quantize_multiplier(scale: float) -> tuple[int, int]:
    """Real scale -> (mult, shift) with mult in [2**(W-1), 2**W) (W = RQ_MULT_W).

    ``acc * scale ~= (acc * mult) >> shift``. Scales below 2**-40 use shift 63 with a
    denormalized multiplier; scales that would need a negative shift are rejected.
    """
    if not scale > 0:
        raise ValueError("scale must be positive")
    m, e = math.frexp(scale)               # scale = m * 2**e, m in [0.5, 1)
    mult = round(m * (1 << RQ_MULT_W))
    shift = RQ_MULT_W - e
    if mult == 1 << RQ_MULT_W:             # rounding overflow
        mult >>= 1
        shift -= 1
    if shift > SHIFT_MAX:
        # Tiny scales (e.g. dead channels with ~zero weights): keep the largest shift and
        # a denormalized multiplier; |acc * scale| stays far below one LSB anyway.
        mult, shift = round(scale * 2.0 ** SHIFT_MAX), SHIFT_MAX
    if shift < 0:
        raise ValueError(f"scale {scale} >= 2**{RQ_MULT_W - 1} cannot be represented")
    return mult, shift


def gelu_lut(scale_in: float, zp_in: int, scale_out: float, zp_out: int) -> np.ndarray:
    """256-entry INT8 -> INT8 GELU table indexed by the input byte (y & 0xFF)."""
    idx = np.arange(256)
    q = np.where(idx >= 128, idx - 256, idx)
    x = (q - zp_in) * scale_in
    g = 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
    return np.clip(np.round(g / scale_out) + zp_out, -128, 127).astype(np.int64)
