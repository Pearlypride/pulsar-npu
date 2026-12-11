# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Calibration of the DDR4 model behind sh_ddr against F2 measurements (ADR-0021 A2-A10).

Input: the JSON files `pulsar-f2 micro / bench / soak` write on an F2 instance
(pulsar.f2.hw). The CL part of the path is exact (lock-step with the RTL), so a difference
between a measured cycle count and the model's is the DDR4 timing.

fit_latency   the parameters that do not depend on the refresh phase (read latency, write
              response, row miss, row size, beat gaps), from the *minimum* cycles of every
              micro program: a run that no refresh touched. Model side: refresh off.
fit_refresh   refresh period and duration, from the mean and the maximum of the short micro
              programs over uniformly distributed phases.
compare       measured distribution of a program or network against the model's over
              sampled phases.

The search is a pattern search over integers (each parameter moved by +-8, 4, 2, 1 while the
total absolute error drops). It reports the residual of every program: a model that cannot
reach zero is a finding, not a fit.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from pulsar.perf.axi_mem import MemTiming
from pulsar.perf.cyclesim import simulate

from . import hw
from . import spec as S

LATENCY_PARAMS = ("rd_latency", "b_latency", "row_miss", "row_bits")
LIMITS = {"rd_latency": (1, 400), "b_latency": (1, 400), "row_miss": (0, 200), "row_bits": (6, 30),
          "rd_gap": (1, 8), "wr_gap": (1, 8), "t_rfc": (1, 1000), "t_refi": (200, 20000)}


def no_refresh(t: MemTiming) -> MemTiming:
    return replace(t, t_refi=0, t_rfc=0, refresh_phase=0)


def with_phase(t: MemTiming, phase: int) -> MemTiming:
    return replace(t, refresh_phase=phase % t.t_refi) if t.t_refi else t


def micro_table(spec: S.F2Spec, data: dict) -> list[tuple]:
    """(Micro, address, measured cycles array) of every program of a `micro` result."""
    by_name = {m.name: m for m in hw.micro_programs(spec.cfg)}
    out = []
    for name, r in data["programs"].items():
        m = by_name[name]
        if [f"{w:032x}" for w in m.words()] != r["words"]:
            raise ValueError(f"micro program {name}: the result was made by another version")
        out.append((m, r["addr"], np.asarray(r["counters"]["cycles"])))
    return out


def cycles(spec: S.F2Spec, m: hw.Micro, addr: int, t: MemTiming) -> int:
    return simulate(m.words(), spec.cfg, spec.path(t), addr).counters["cycles"]


def _search(cost, start: dict, params, steps=(8, 4, 2, 1), pairs=()) -> tuple[dict, float]:
    """Pattern search. ``pairs``: (a, b) moved together in opposite directions (parameters
    whose sum most programs see, such as read latency and row miss)."""
    cur, best = dict(start), cost(start)
    moves = [((p, 1),) for p in params] + [((a, 1), (b, -1)) for a, b in pairs]
    improved = True
    while improved:
        improved = False
        for mv in moves:
            for st in steps:
                moved = True
                while moved:
                    moved = False
                    for d in (st, -st):
                        v = {**cur, **{p: cur[p] + sg * d for p, sg in mv}}
                        if not all(LIMITS[p][0] <= v[p] <= LIMITS[p][1] for p, _ in mv):
                            continue
                        c = cost(v)
                        if c < best:
                            cur, best, moved, improved = v, c, True, True
                            break
    return cur, best


def fit_latency(spec: S.F2Spec, table: list[tuple], start: MemTiming | None = None,
                params=LATENCY_PARAMS) -> dict:
    """Phase-independent parameters from the minima of the micro programs."""
    t0 = no_refresh(start or spec.mem)
    meas = [int(c.min()) for _, _, c in table]

    def model(v: dict) -> list[int]:
        t = replace(t0, **v)
        return [cycles(spec, m, addr, t) for m, addr, _ in table]

    def cost(v: dict) -> float:
        return float(sum(abs(a - b) for a, b in zip(model(v), meas)))

    v0 = {p: getattr(t0, p) for p in params}
    pairs = [(a, "row_miss") for a in ("rd_latency", "b_latency") if a in params and "row_miss" in params]
    v, err = _search(cost, v0, params, pairs=pairs)
    before, after = model(v0), model(v)
    return {"params": v, "start": v0, "abs_error": err, "abs_error_start": cost(v0),
            "programs": [{"name": m.name, "measured_min": a, "model_start": b, "model_fit": c}
                         for (m, _, _), a, b, c in zip(table, meas, before, after)]}


def phase_cycles(spec: S.F2Spec, m: hw.Micro, addr: int, t: MemTiming, step: int = 16) -> np.ndarray:
    """Model cycles over refresh phases 0, step, 2 step, ... (uniform phase)."""
    if not t.t_refi:
        return np.asarray([cycles(spec, m, addr, t)])
    return np.asarray([cycles(spec, m, addr, with_phase(t, p)) for p in range(0, t.t_refi, step)])


def fit_refresh(spec: S.F2Spec, table: list[tuple], timing: MemTiming, step: int = 16,
                max_cycles: int = 400) -> dict:
    """t_rfc and t_refi from the mean and maximum of the short micro programs."""
    short = [(m, a, c) for m, a, c in table if c.min() <= max_cycles]

    def stats(v: dict):
        t = replace(timing, **v)
        return [(float(x.mean()), int(x.max())) for x in
                (phase_cycles(spec, m, a, t, step) for m, a, _ in short)]

    meas = [(float(c.mean()), int(c.max())) for _, _, c in short]

    def cost(v: dict) -> float:
        return float(sum(abs(mm - m0) * 4 + abs(xm - x0) for (mm, xm), (m0, x0) in zip(stats(v), meas)))

    v0 = {"t_rfc": timing.t_rfc, "t_refi": timing.t_refi}
    v, err = _search(cost, v0, ("t_rfc", "t_refi"), steps=(64, 16, 4, 1))
    return {"params": v, "start": v0, "cost": err, "cost_start": cost(v0),
            "programs": [{"name": m.name, "measured_mean": a, "measured_max": b,
                          "model_mean": c, "model_max": d}
                         for (m, _, _), (a, b), (c, d) in zip(short, meas, stats(v))]}


def compare(measured, model: np.ndarray) -> dict:
    """A measured distribution (array, or histogram items) against model cycles over
    sampled phases."""
    sm = hw.summary(measured if not isinstance(measured, np.ndarray) else measured.tolist())
    lo, hi = int(model.min()), int(model.max())
    inside = sum(c for v, c in sm["hist"] if lo <= v <= hi)
    return {"measured": {k: sm[k] for k in ("runs", "min", "max", "mean", "p50", "p99", "p99_9")},
            "model": {"phases": int(model.size), "min": lo, "max": hi, "mean": float(model.mean())},
            "inside_model_range": inside, "inside_share": inside / sm["runs"],
            "min_diff": sm["min"] - lo, "max_diff": sm["max"] - hi}


def network_phases(spec: S.F2Spec, cm, timing: MemTiming, phases: int, workers: int | None = None):
    """Model cycles of a network over ``phases`` evenly spaced refresh phases (processes)."""
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor

    from .cli import _phase_cycles, _phases
    ph = _phases(timing.t_refi, phases) if timing.t_refi else [0]
    jobs = [(spec, cm, with_phase(timing, p)) for p in ph]
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers or min(len(jobs), os.cpu_count() or 1),
                             mp_context=ctx) as pool:
        return np.asarray(list(pool.map(_phase_cycles, jobs)))
