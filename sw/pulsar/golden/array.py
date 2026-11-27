# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Golden models of ``rtl/array/pulsar_systolic_array.sv``.

Two levels:

* :func:`tile_matmul` — the functional contract: ``A @ W`` in INT64, wrapped to
  ACC_W bits. This is what every array output row is checked against.
* :class:`ArrayModel` — a cycle-accurate, vectorised (NumPy) model of the whole
  array: input skew, N x N PEs (same semantics as :mod:`pulsar.golden.pe`),
  output de-skew. Used for per-cycle comparison with RTL, for utilization
  measurements and for detecting schedule hazards.

Scheduling (ADR-0004): the beats of the weight burst of tile i must all be issued
in cycles ``[t_{i-1}, t_i - 1]`` where ``t_i`` is the cycle the flip row of tile i
enters the array. :func:`build_schedule` produces legal input streams.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from .pe import wrap_signed


def wrap_array(x: np.ndarray, bits: int) -> np.ndarray:
    """Vectorised two's-complement wrap of an int64 array to ``bits`` bits."""
    x = np.asarray(x, dtype=np.int64)
    m = np.int64(1) << bits
    x = x & (m - 1)
    return np.where(x >= (m >> 1), x - m, x)


def tile_matmul(a: np.ndarray, w: np.ndarray, acc_w: int = 32) -> np.ndarray:
    """``a @ w`` with exact integer arithmetic, wrapped to ``acc_w`` bits."""
    return wrap_array(np.asarray(a, np.int64) @ np.asarray(w, np.int64), acc_w)


def latency(n: int) -> int:
    """Cycles from an activation row entering to its result row leaving."""
    return 2 * n - 1


# ---------------------------------------------------------------------------- cycle model
@dataclass
class ArrayInputs:
    w_valid: bool = False
    w_last: bool = False
    w_row: np.ndarray | None = None  # [N] signed
    a_valid: bool = False
    a_flip: bool = False
    a_row: np.ndarray | None = None  # [N] signed


@dataclass
class ArrayOutputs:
    valid: bool
    flip: bool
    row: np.ndarray  # [N] signed (meaningful only when valid)


class _DelayLanes:
    """Bank of independent delay lines; lane l has depth ``depths[l]`` (0 = wire)."""

    def __init__(self, depths: list[int], width_shape: tuple = (), dtype=np.int64):
        self.depths = np.asarray(depths)
        lanes, maxd = len(depths), max(1, max(depths))
        self.buf = np.zeros((lanes, maxd) + width_shape, dtype=dtype)

    def out(self, inp: np.ndarray) -> np.ndarray:
        """Values visible at the lane outputs this cycle (before the clock edge)."""
        idx = np.maximum(self.depths - 1, 0)
        o = self.buf[np.arange(len(self.depths)), idx]
        return np.where((self.depths == 0).reshape((-1,) + (1,) * (o.ndim - 1)), inp, o)

    def clock(self, inp: np.ndarray, rst: bool = False, resettable: bool = False) -> None:
        if rst and resettable:
            self.buf[...] = 0
            return
        self.buf[:, 1:] = self.buf[:, :-1].copy()
        self.buf[:, 0] = inp


class ArrayModel:
    """Cycle-accurate model of pulsar_systolic_array (all registers, all lanes)."""

    def __init__(self, n: int, in_w: int = 8, acc_w: int = 32):
        if acc_w < 2 * in_w:
            raise ValueError("ACC_W must be >= 2*IN_W")
        self.n, self.in_w, self.acc_w = n, in_w, acc_w
        z = lambda dt=np.int64: np.zeros((n, n), dtype=dt)  # noqa: E731
        # PE registers, index [r, c].
        self.a, self.av, self.af = z(), z(bool), z(bool)
        self.w, self.wv, self.wl, self.taken = z(), z(bool), z(bool), z(bool)
        self.shadow, self.active, self.psum = z(), z(), z()
        self.fresh = z(bool)  # hazard bookkeeping: shadow captured but not yet flipped in
        # Edge delay lines.
        idx = list(range(n))
        self.a_skew, self.a_ctl_skew = _DelayLanes(idx), _DelayLanes(idx, (2,), bool)
        self.w_skew, self.w_ctl_skew = _DelayLanes(idx), _DelayLanes(idx, (2,), bool)
        self.deskew = _DelayLanes([n - 1 - c for c in idx])
        self.cycle = 0
        self.hazards: list[tuple[int, str, int, int]] = []  # (cycle, kind, r, c)
        self.macs = 0  # valid multiply-accumulates performed (for utilization)

    # -- observation -----------------------------------------------------------------
    def outputs(self) -> ArrayOutputs:
        row = self.deskew.out(self.psum[self.n - 1, :])
        return ArrayOutputs(bool(self.av[-1, -1]), bool(self.af[-1, -1]), row.copy())

    # -- one clock edge --------------------------------------------------------------
    def step(self, i: ArrayInputs, rst: bool = False) -> None:
        n = self.n
        zero = np.zeros(n, dtype=np.int64)
        a_row = zero if i.a_row is None else np.asarray(i.a_row, np.int64)
        w_row = zero if i.w_row is None else np.asarray(i.w_row, np.int64)
        lo, hi = -(1 << (self.in_w - 1)), (1 << (self.in_w - 1)) - 1
        for v in (a_row, w_row):
            if v.shape != (n,) or v.min() < lo or v.max() > hi:
                raise ValueError(f"input row must be {n} INT{self.in_w} values")

        a_ctl = np.array([[i.a_valid, i.a_flip]] * n, dtype=bool)
        w_ctl = np.array([[i.w_valid, i.w_last]] * n, dtype=bool)
        a_edge, a_ctl_edge = self.a_skew.out(a_row), self.a_ctl_skew.out(a_ctl)
        w_edge, w_ctl_edge = self.w_skew.out(w_row), self.w_ctl_skew.out(w_ctl)

        # PE inputs from neighbours' registers (or the edge lanes).
        a_in = np.concatenate([a_edge[:, None], self.a[:, :-1]], axis=1)
        av_in = np.concatenate([a_ctl_edge[:, None, 0], self.av[:, :-1]], axis=1)
        af_in = np.concatenate([a_ctl_edge[:, None, 1], self.af[:, :-1]], axis=1)
        w_in = np.concatenate([w_edge[None, :], self.w[:-1, :]], axis=0)
        wv_in = np.concatenate([w_ctl_edge[None, :, 0], self.wv[:-1, :]], axis=0)
        wl_in = np.concatenate([w_ctl_edge[None, :, 1], self.wl[:-1, :]], axis=0)
        psum_in = np.concatenate([np.zeros((1, n), np.int64), self.psum[:-1, :]], axis=0)

        flip = av_in & af_in
        take = wv_in & ~self.taken
        w_eff = np.where(flip, self.shadow, self.active)
        prod = np.where(av_in, a_in * w_eff, 0)
        nxt_psum = wrap_array(psum_in + prod, self.acc_w)

        if not rst:
            for kind, mask in (("stale_flip", flip & ~self.fresh),
                               ("overwrite", take & self.fresh & ~flip)):
                for r, c in zip(*np.nonzero(mask)):
                    self.hazards.append((self.cycle, kind, int(r), int(c)))
            self.fresh = np.where(take, True, np.where(flip, False, self.fresh))
            self.macs += int(av_in.sum())

        # Edge lanes see the new inputs at this edge; output de-skew sees bottom psums.
        self.deskew.clock(self.psum[n - 1, :])
        self.a_skew.clock(a_row)
        self.a_ctl_skew.clock(a_ctl, rst, resettable=True)
        self.w_skew.clock(w_row)
        self.w_ctl_skew.clock(w_ctl, rst, resettable=True)

        # PE registers (simultaneous update).
        self.active = np.where(flip, self.shadow, self.active)
        self.shadow = np.where(take, w_in, self.shadow)
        self.a, self.w, self.psum = a_in, w_in, nxt_psum
        if rst:
            for reg in (self.av, self.af, self.wv, self.wl, self.taken):
                reg[...] = False
        else:
            self.av, self.af = av_in.copy(), flip
            self.wv = wv_in & ~take
            self.wl = wv_in & ~take & wl_in
            self.taken = np.where(wv_in & wl_in, False, np.where(take, True, self.taken))
        self.cycle += 1


# ---------------------------------------------------------------------------- schedules
@dataclass
class Tile:
    """One weight tile and the activation rows that use it."""
    w: np.ndarray  # [N, N]  (rows = reduction index k, cols = output channel)
    a: np.ndarray  # [M, N]  (rows = m, cols = k)


@dataclass
class Schedule:
    inputs: list[ArrayInputs]
    expected: list[np.ndarray] = field(default_factory=list)  # one row per valid a_row
    flips: list[bool] = field(default_factory=list)
    a_cycles: list[int] = field(default_factory=list)          # input cycle of each row
    tile_starts: list[int] = field(default_factory=list)       # t_i
    burst_starts: list[int] = field(default_factory=list)      # first beat of burst i


def build_schedule(tiles: list[Tile], n: int, acc_w: int = 32, *,
                   rng: random.Random | None = None, gap_prob: float = 0.0,
                   drain: bool = True) -> Schedule:
    """Legal input stream for ``tiles`` at the minimum tile period, optionally with
    random bubbles (``gap_prob``) inside bursts, activation streams and between them.

    Rules (ADR-0004): every beat of burst i lies in [t_{i-1}, t_i - 1]; the
    activation rows of tile i lie in [t_i, t_{i+1} - 1], the first carries the flip.
    """
    def gap() -> int:
        k = 0
        while rng is not None and rng.random() < gap_prob:
            k += 1
        return k

    beats: dict[int, tuple[bool, np.ndarray]] = {}  # cycle -> (last, row)
    acts: dict[int, tuple[bool, np.ndarray]] = {}   # cycle -> (flip, row)
    sch = Schedule(inputs=[])
    prev_t = 0       # t_{i-1}; the first burst may start at cycle 0
    act_free = 0     # first cycle not used by the previous tile's activation rows
    for tile in tiles:
        w = np.asarray(tile.w, np.int64)
        a = np.asarray(tile.a, np.int64)
        assert w.shape == (n, n) and a.ndim == 2 and a.shape[1] == n and len(a) >= 1
        # Burst: N beats, no earlier than t_{i-1} (and after the previous burst).
        cyc = max(prev_t, max(beats, default=-1) + 1) + gap()
        sch.burst_starts.append(cyc)
        for j in range(n):
            beats[cyc] = (j == n - 1, w[j])
            cyc += 1 + (gap() if j < n - 1 else 0)
        # Flip no earlier than one cycle after the last beat and after previous rows.
        t = max(cyc, act_free) + gap()
        sch.tile_starts.append(t)
        cyc = t
        exp = tile_matmul(a, w, acc_w)
        for m in range(len(a)):
            acts[cyc] = (m == 0, a[m])
            sch.expected.append(exp[m])
            sch.flips.append(m == 0)
            sch.a_cycles.append(cyc)
            cyc += 1 + (gap() if m < len(a) - 1 else 0)
        act_free = cyc
        prev_t = t

    end = max(max(beats, default=0), max(acts, default=0)) + 1
    if drain:
        end += latency(n)
    for c in range(end):
        i = ArrayInputs()
        if c in beats:
            i.w_valid, (i.w_last, i.w_row) = True, beats[c]
        if c in acts:
            i.a_valid, (i.a_flip, i.a_row) = True, acts[c]
        sch.inputs.append(i)
    return sch


def run_schedule(sch: Schedule, n: int, in_w: int = 8, acc_w: int = 32) -> dict:
    """Run a schedule on the cycle model; return outputs, hazards and utilization."""
    m = ArrayModel(n, in_w, acc_w)
    rows, flips, out_cycles = [], [], []
    for inp in sch.inputs:
        m.step(inp)
        o = m.outputs()
        if o.valid:
            rows.append(o.row)
            flips.append(o.flip)
            out_cycles.append(m.cycle - 1)  # cycle index whose edge produced it
    first = min([sch.burst_starts[0]] + sch.a_cycles) if sch.a_cycles else 0
    span = (out_cycles[-1] + 1 - first) if out_cycles else 0
    return {
        "rows": rows, "flips": flips, "out_cycles": out_cycles,
        "hazards": m.hazards, "macs": m.macs, "cycles": span,
        "utilization": m.macs / (n * n * span) if span else 0.0,
    }


def steady_state_utilization(m_rows: int, n: int, scheme: str = "dropoff") -> float:
    """Analytical steady-state utilization for back-to-back tiles of M rows.

    Tile period by preload scheme (see ADR-0004):
      broadcast  (stage 1, global w_shift):         max(M, 3N - 2)
      colskew    (column-skewed shift chain only):  max(M, 2N - 1)
      dropoff    (column-skewed drop-off, current):  max(M, N)
    """
    period = {"broadcast": 3 * n - 2, "colskew": 2 * n - 1, "dropoff": n}[scheme]
    return m_rows / max(m_rows, period)


__all__ = [
    "ArrayInputs", "ArrayModel", "ArrayOutputs", "Schedule", "Tile", "build_schedule",
    "latency", "run_schedule", "steady_state_utilization", "tile_matmul", "wrap_array",
    "wrap_signed",
]
