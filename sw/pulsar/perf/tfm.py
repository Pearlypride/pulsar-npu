# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Cycles of a VEC operation of the transformer unit (rtl/tfm/pulsar_tfm.sv): from the
cycle the operation starts to the cycle it reports done. The lengths depend on the
instruction and on the shape registers only, never on data (ADR-0030); the RTL test
sim/tfm/test_tfm.py checks every operation against this formula."""
from __future__ import annotations

from ..isa.encoding import Sub, Vec

SETUP, FLUSH, SQRT, DIV = 6, 24, 31, 49


def _pass(length: int) -> int:
    return 1 + length + FLUSH


def vec_cycles(i: Vec, d: int, heads: int, hd: int, ctx: int, n: int = 16, whatif: dict | None = None) -> int:
    """``whatif`` (ADR-0032, estimates of a unit that does not exist; None = the RTL):
    "argmax_lanes" = logits compared per cycle (1 in the RTL), "kv_wide" = a key / value
    row holds a whole head, so a walk reads one row per position (hd / n rows in the RTL)."""
    whatif = whatif or {}
    sub = Sub(i.sub)
    if sub == Sub.CFG:
        return 1
    if sub == Sub.ARGMAX and whatif.get("argmax_lanes", 1) > 1:
        body = _pass(-(-i.n // whatif["argmax_lanes"]))
    elif sub in (Sub.RQ, Sub.MLP, Sub.ARGMAX):
        body = _pass(i.n)
    elif sub == Sub.EMB:
        body = _pass(d)
    elif sub == Sub.NORM:
        body = 3 * _pass(d) + (1 + SQRT) + (1 + DIV)
    elif sub == Sub.ROPE:
        body = 2 * _pass(d)
    else:                                         # ATTN, per head: scores, exp, 1 / sum,
        hr = 1 if whatif.get("kv_wide") else hd // n   # probabilities, mix, requantize
        body = heads * (2 * _pass(ctx * hr) + 2 * _pass(ctx) + (1 + DIV) + _pass(hd))
    return SETUP + body + 1
