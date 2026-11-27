# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Self-checks of the array golden model.

* the vectorised ArrayModel equals an independent grid of scalar PEModels;
* legal schedules reproduce NumPy GEMM bit-exactly with latency 2N-1 and no hazards;
* schedules that break the ADR-0004 rules are detected.
"""
import random
from collections import deque

import numpy as np
import pytest

from pulsar.golden.array import (
    ArrayInputs, ArrayModel, Tile, build_schedule, latency, run_schedule,
    steady_state_utilization, tile_matmul,
)
from pulsar.golden.pe import PEInputs, PEModel

INT8 = (-128, 128)


def rand_tile(rng, n, m, corner_prob=0.2):
    def mat(shape):
        x = rng.integers(*INT8, size=shape)
        mask = rng.random(shape) < corner_prob
        return np.where(mask, rng.choice([-128, -127, -1, 0, 1, 126, 127], size=shape), x)
    return Tile(w=mat((n, n)), a=mat((m, n)))


def test_tile_matmul_wraps_like_int32():
    rng = np.random.default_rng(1)
    a = rng.integers(*INT8, size=(5, 300))
    w = rng.integers(*INT8, size=(300, 7))
    exact = a.astype(np.int64) @ w.astype(np.int64)
    np.testing.assert_array_equal(tile_matmul(a, w, 32), exact.astype(np.int32))
    np.testing.assert_array_equal(tile_matmul(a, w, 16), exact.astype(np.int16))


class ScalarArray:
    """Reference built from N*N independent PEModel objects and deque delay lines."""

    def __init__(self, n):
        self.n = n
        self.pe = [[PEModel() for _ in range(n)] for _ in range(n)]
        mk = lambda d, v: deque([v] * d)  # noqa: E731
        self.a_lane = [mk(r, (False, False, 0)) for r in range(n)]
        self.w_lane = [mk(c, (False, False, 0)) for c in range(n)]
        self.out_lane = [mk(n - 1 - c, None) for c in range(n)]

    @staticmethod
    def _pass(lane, v):
        if not lane:
            return v
        lane.append(v)
        return lane.popleft()

    def outputs(self):
        n = self.n
        row = [self.out_lane[c][0] if self.out_lane[c] else self.pe[n - 1][c].psum_q
               for c in range(n)]
        return self.pe[n - 1][n - 1].a_valid_q, self.pe[n - 1][n - 1].a_flip_q, row

    def step(self, i: ArrayInputs):
        n = self.n
        a_row = [0] * n if i.a_row is None else [int(x) for x in i.a_row]
        w_row = [0] * n if i.w_row is None else [int(x) for x in i.w_row]
        west = [self._pass(self.a_lane[r], (i.a_valid, i.a_flip, a_row[r])) for r in range(n)]
        north = [self._pass(self.w_lane[c], (i.w_valid, i.w_last, w_row[c])) for c in range(n)]
        for c in range(n):
            self._pass(self.out_lane[c], self.pe[n - 1][c].psum_q)
        ins = [[None] * n for _ in range(n)]
        for r in range(n):
            for c in range(n):
                left = west[r] if c == 0 else (lambda p: (p.a_valid_q, p.a_flip_q, p.a_q))(
                    self.pe[r][c - 1])
                up = north[c] if r == 0 else (lambda p: (p.w_valid_q, p.w_last_q, p.w_q))(
                    self.pe[r - 1][c])
                psum = 0 if r == 0 else self.pe[r - 1][c].psum_q
                ins[r][c] = PEInputs(a_valid=left[0], a_flip=left[1], a=left[2] or 0,
                                     w_valid=up[0], w_last=up[1], w=up[2] or 0,
                                     psum=psum or 0)
        for r in range(n):
            for c in range(n):
                self.pe[r][c].step(ins[r][c])


@pytest.mark.parametrize("n", [1, 2, 3])
def test_vector_model_matches_scalar_pe_grid(n):
    rng = np.random.default_rng(n)
    vec, ref = ArrayModel(n), ScalarArray(n)
    for cyc in range(400):
        i = ArrayInputs(
            w_valid=rng.random() < 0.3, w_last=rng.random() < 0.3,
            w_row=rng.integers(*INT8, size=n),
            a_valid=rng.random() < 0.7, a_flip=rng.random() < 0.1,
            a_row=rng.integers(*INT8, size=n),
        )
        vec.step(i)
        ref.step(i)
        valid, flip, row = ref.outputs()
        o = vec.outputs()
        assert (o.valid, o.flip) == (valid, flip), f"cycle {cyc}"
        if valid and all(x is not None for x in row):
            assert o.row.tolist() == row, f"cycle {cyc}"


@pytest.mark.parametrize("n", [1, 2, 4, 8, 12, 16])
@pytest.mark.parametrize("m", [1, 4, 16, 64])
def test_back_to_back_schedule_is_exact(n, m):
    rng = np.random.default_rng(100 * n + m)
    tiles = [rand_tile(rng, n, m) for _ in range(6)]
    sch = build_schedule(tiles, n)
    res = run_schedule(sch, n)
    assert res["hazards"] == []
    assert len(res["rows"]) == len(sch.expected)
    for got, exp in zip(res["rows"], sch.expected):
        np.testing.assert_array_equal(got, exp)
    assert res["flips"] == sch.flips
    assert [o - a for o, a in zip(res["out_cycles"], sch.a_cycles)] == \
        [latency(n) - 1] * len(sch.a_cycles)
    # Tile period is exactly max(M, N) after the first tile.
    periods = np.diff(sch.tile_starts)
    assert set(periods.tolist()) == {max(m, n)}


@pytest.mark.parametrize("n", [2, 5])
def test_random_gaps_schedule_is_exact(n):
    rng = np.random.default_rng(7)
    tiles = [rand_tile(rng, n, int(rng.integers(1, 3 * n))) for _ in range(10)]
    sch = build_schedule(tiles, n, rng=random.Random(3), gap_prob=0.3)
    res = run_schedule(sch, n)
    assert res["hazards"] == []
    for got, exp in zip(res["rows"], sch.expected, strict=True):
        np.testing.assert_array_equal(got, exp)


def _shift(sch, n, kind, tile, delta):
    """Move the activation rows (kind='a') or weight beats (kind='w') of ``tile`` by
    ``delta`` cycles; the target cycles must be free of that kind of traffic."""
    inputs = sch.inputs
    if kind == "a":
        lo = sch.tile_starts[tile]
        hi = sch.tile_starts[tile + 1] if tile + 1 < len(sch.tile_starts) else len(inputs)
        idx = [c for c in range(lo, hi) if inputs[c].a_valid]
        keys = ("a_valid", "a_flip", "a_row")
    else:
        idx = [c for c in range(sch.burst_starts[tile], len(inputs)) if inputs[c].w_valid][:n]
        keys = ("w_valid", "w_last", "w_row")
    saved = {c: [getattr(inputs[c], k) for k in keys] for c in idx}
    for c in idx:
        for k, v in zip(keys, (False, False, None)):
            setattr(inputs[c], k, v)
    for c, vals in saved.items():
        assert not getattr(inputs[c + delta], keys[0]), "target cycle is busy"
        for k, v in zip(keys, vals):
            setattr(inputs[c + delta], k, v)


def test_early_flip_is_detected():
    n, m = 4, 2  # M < N: t_1 is bounded by the burst, not by tile 0's rows
    rng = np.random.default_rng(0)
    sch = build_schedule([rand_tile(rng, n, m) for _ in range(2)], n)
    _shift(sch, n, "a", 1, -1)  # tile 1 flips one cycle before its burst has landed
    res = run_schedule(sch, n)
    assert any(h[1] == "stale_flip" for h in res["hazards"])


def test_early_burst_is_detected():
    n, m = 4, 8
    rng = np.random.default_rng(0)
    sch = build_schedule([rand_tile(rng, n, m) for _ in range(3)], n)
    # Burst 2 starts exactly at t_1; one cycle earlier overwrites tile 1's weights
    # before tile 1's flip has reached PE(0, 0).
    assert sch.burst_starts[2] == sch.tile_starts[1]
    _shift(sch, n, "w", 2, -1)
    res = run_schedule(sch, n)
    assert any(h[1] == "overwrite" for h in res["hazards"])


def test_legal_schedule_boundary_has_no_hazard():
    """Control for the two tests above: the unshifted schedules are clean."""
    rng = np.random.default_rng(0)
    for n, m, k in ((4, 2, 2), (4, 8, 3)):
        sch = build_schedule([rand_tile(rng, n, m) for _ in range(k)], n)
        assert run_schedule(sch, n)["hazards"] == []


def test_utilization_formulas():
    n = 16
    assert steady_state_utilization(1, n, "broadcast") == pytest.approx(1 / 46)
    assert steady_state_utilization(1, n, "colskew") == pytest.approx(1 / 31)
    assert steady_state_utilization(1, n, "dropoff") == pytest.approx(1 / 16)
    assert steady_state_utilization(64, n, "dropoff") == 1.0
