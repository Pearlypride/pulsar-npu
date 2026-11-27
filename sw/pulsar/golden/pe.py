# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Cycle-accurate, bit-exact model of ``rtl/pe/pulsar_pe.sv``.

The PE is a weight-stationary multiply-accumulate cell:

* activations travel west -> east, registered once per PE;
* partial sums travel north -> south: ``psum_o <= psum_i + a_i * w`` (only when
  ``a_valid_i``; otherwise ``psum_i`` passes through), wrapping modulo 2**ACC_W;
* weights are preloaded through a north -> south *shadow* register chain
  (``w_shift_i``) while the *active* weight is in use;
* a ``flip`` token travelling with an activation swaps the shadow weight into
  the active register; the activation carrying the token already uses the new
  weight. See ADR-0003.

Datapath registers have no reset in RTL, so their value is unknown until first
written; the model represents that as ``None`` and comparisons skip it.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def wrap_signed(x: int, bits: int) -> int:
    """Two's-complement wrap of an arbitrary Python int to ``bits`` bits."""
    mask = (1 << bits) - 1
    x &= mask
    return x - (1 << bits) if x >> (bits - 1) else x


def signed_range(bits: int) -> range:
    return range(-(1 << (bits - 1)), 1 << (bits - 1))


def mac(psum: int, a: int, w: int, acc_w: int) -> int:
    """``psum + a*w`` wrapped to ``acc_w`` bits — the PE's arithmetic contract."""
    return wrap_signed(psum + a * w, acc_w)


@dataclass
class PEInputs:
    a_valid: bool = False
    a_flip: bool = False
    a: int = 0
    w_shift: bool = False
    w: int = 0
    psum: int = 0


@dataclass
class PEOutputs:
    a_valid: bool
    a_flip: bool
    a: int | None
    w: int | None
    psum: int | None


@dataclass
class PEModel:
    in_w: int = 8
    acc_w: int = 32
    # Control registers (reset to 0 in RTL).
    a_valid_q: bool = False
    a_flip_q: bool = False
    # Datapath registers (no reset in RTL): None = unknown.
    a_q: int | None = None
    psum_q: int | None = None
    w_shadow_q: int | None = None
    w_active_q: int | None = None
    _rng: range = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.acc_w < 2 * self.in_w:
            raise ValueError("ACC_W must be >= 2*IN_W to hold one full product")
        self._rng = signed_range(self.in_w)

    def outputs(self) -> PEOutputs:
        return PEOutputs(self.a_valid_q, self.a_flip_q, self.a_q, self.w_shadow_q, self.psum_q)

    def step(self, i: PEInputs, rst: bool = False) -> None:
        """Advance one rising clock edge with inputs ``i`` applied.

        ``rst`` models the synchronous reset: control registers clear, while the
        (reset-less) datapath registers keep updating from their inputs.
        """
        if i.a not in self._rng or i.w not in self._rng:
            raise ValueError(f"activation/weight outside INT{self.in_w}: a={i.a} w={i.w}")
        flip = i.a_valid and i.a_flip
        w_eff = self.w_shadow_q if flip else self.w_active_q

        if i.a_valid:
            nxt_psum = None if w_eff is None else mac(i.psum, i.a, w_eff, self.acc_w)
        else:
            nxt_psum = wrap_signed(i.psum, self.acc_w)

        # All registers update simultaneously (non-blocking semantics).
        if flip:
            self.w_active_q = self.w_shadow_q
        if i.w_shift:
            self.w_shadow_q = i.w
        self.a_q = i.a
        self.psum_q = nxt_psum
        self.a_valid_q = i.a_valid and not rst
        self.a_flip_q = flip and not rst
