# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Calibration of the DDR4 model behind sh_ddr against F2 measurements (ADR-0021 A2-A10).

Input: the JSON files `pulsar-f2 micro / bench / soak / prefix` write on an F2 instance
(pulsar.f2.hw). The CL part of the path is exact (lock-step with the RTL), so a difference
between a measured cycle count and the model's is the DDR4 timing.

What stage 13 found on the card, and what the functions here do with it:
  * A program repeated on the card does not give one cycle count: the stall (refresh) is
    not synchronised with START, and the clock-domain crossing inside sh_ddr moves a burst
    by a cycle. So the fit uses the *mode* of a short program (the run no stall touched),
    and distributions for everything longer than the stall period.
  * The rows a run leaves open are still open at the next START, so the model side runs a
    program twice and takes the second run (``steady_cycles``).

fit_latency   the parameters that do not depend on the stall phase (read latency, write
              response, row miss, serialisation of misses), from the modes of the short
              micro programs. Model side: stall off.
fit_stall     period and length of the stall from many runs of a one-burst program: a
              command that arrives during the stall waits for its end, so the delay is
              uniform on (0, length] with density 1 / period.
steady_phases model cycles of a program over stall phases (for the long programs).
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
          "rd_gap": (1, 8), "wr_gap": (1, 8), "t_rfc": (1, 1000), "t_refi": (200, 20000),
          "miss_serial": (0, 32), "rd_cmd": (0, 400),
          "wr_full": (0, 64), "wr_part": (0, 64), "wr_cmd": (0, 400), "wq_depth": (0, 64),
          "wr_groups": (1, 16), "wr_gq": (0, 8)}


def no_refresh(t: MemTiming) -> MemTiming:
    return replace(t, t_refi=0, t_rfc=0, refresh_phase=0)


def with_phase(t: MemTiming, phase: int) -> MemTiming:
    return replace(t, refresh_phase=phase % t.t_refi) if t.t_refi else t


def micro_table(spec: S.F2Spec, data: dict) -> list[tuple]:
    """(Micro, address, measured cycles array) of every program of a `micro` result."""
    by_name = {m.name: m for m in hw.micro_programs(spec.cfg) + hw.micro_programs2(spec.cfg)
               + hw.micro_programs3(spec.cfg) + hw.micro_programs4(spec.cfg)
               + hw.micro_programs5(spec.cfg)}
    out = []
    for name, r in data["programs"].items():
        m = by_name[name]
        if [f"{w:032x}" for w in m.words()] != r["words"]:
            raise ValueError(f"micro program {name}: the result was made by another version")
        out.append((m, r["addr"], np.asarray(r["counters"]["cycles"])))
    return out


def cycles(spec: S.F2Spec, m: hw.Micro, addr: int, t: MemTiming) -> int:
    return simulate(m.words(), spec.cfg, spec.path(t), addr).counters["cycles"]


def steady_cycles(spec: S.F2Spec, m: hw.Micro, addr: int, t: MemTiming, first: MemTiming | None = None) -> int:
    """Cycles of a run that starts with the rows its own previous run left open: what a
    program repeated on the card shows (stage 13: the state survives between runs)."""
    r1 = simulate(m.words(), spec.cfg, spec.path(first or t), addr)
    path = spec.path(t)
    path.ddr._open = dict(r1.mem.ddr._open)
    return simulate(m.words(), spec.cfg, path, addr).counters["cycles"]


def mode(c) -> int:
    """The most frequent value: the run no refresh touched, for a program shorter than the
    refresh period (the minimum is a rarer state, e.g. the first run after another)."""
    v, n = np.unique(np.asarray(c), return_counts=True)
    return int(v[n.argmax()])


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
                params=LATENCY_PARAMS, steady: bool = True, stat=mode) -> dict:
    """Phase-independent parameters from the micro programs: the model without refresh
    against ``stat`` of the measured cycles (the mode, or ``min``). ``steady``: the model
    run starts from the rows its previous run left open."""
    t0 = no_refresh(start or spec.mem)
    meas = [int(stat(c)) for _, _, c in table]
    one = steady_cycles if steady else cycles

    def model(v: dict) -> list[int]:
        t = replace(t0, **v)
        return [one(spec, m, addr, t) for m, addr, _ in table]

    def cost(v: dict) -> float:
        return float(sum(abs(a - b) for a, b in zip(model(v), meas)))

    v0 = {p: getattr(t0, p) for p in params}
    pairs = [(a, "row_miss") for a in ("rd_latency", "b_latency") if a in params and "row_miss" in params]
    v, err = _search(cost, v0, params, pairs=pairs)
    before, after = model(v0), model(v)
    return {"params": v, "start": v0, "abs_error": err, "abs_error_start": cost(v0),
            "programs": [{"name": m.name, "measured": a, "model_start": b, "model_fit": c}
                         for (m, _, _), a, b, c in zip(table, meas, before, after)]}


def phase_cycles(spec: S.F2Spec, m: hw.Micro, addr: int, t: MemTiming, step: int = 16) -> np.ndarray:
    """Model cycles over stall phases 0, step, 2 step, ... (uniform phase), rows closed."""
    if not t.t_refi:
        return np.asarray([cycles(spec, m, addr, t)])
    return np.asarray([cycles(spec, m, addr, with_phase(t, p)) for p in range(0, t.t_refi, step)])


def steady_phases(spec: S.F2Spec, m: hw.Micro, addr: int, t: MemTiming, phases: int = 40) -> np.ndarray:
    """Model cycles of a repeated program over ``phases`` evenly spaced stall phases: every
    run starts from the rows a previous run (at another phase) left open."""
    if not t.t_refi:
        return np.asarray([steady_cycles(spec, m, addr, t)])
    out = []
    for p in np.linspace(0, t.t_refi, phases, endpoint=False).astype(int):
        out.append(steady_cycles(spec, m, addr, with_phase(t, int(p)),
                                 first=with_phase(t, int(p) * 7 + 13)))
    return np.asarray(out)


def fit_stall(cycles_, lo: int = 12, margin: int = 8) -> dict:
    """Period and length of the periodic stall from many runs of a program with one burst
    (`end`). delay = cycles - mode; P(delay > x) = (length - x) / period for 0 <= x < length,
    fitted by least squares on lo <= x <= max delay - margin. Needs runs that sample the
    stall phase uniformly (the host loop is not synchronised with the card)."""
    c = np.asarray(cycles_)
    e = c - mode(c)
    hi = int(e.max()) - margin
    if hi - lo < 8:
        raise ValueError("no stall tail in these runs")
    xs = np.arange(lo, hi + 1)
    sf = np.array([(e > x).mean() for x in xs])
    slope, icpt = np.polyfit(xs, sf, 1)
    period, length = -1.0 / slope, -icpt / slope
    resid = sf - (slope * xs + icpt)
    return {"runs": int(c.size), "mode": mode(c), "max_delay": int(e.max()),
            "period": float(period), "length": float(length),
            "late_share": float((e > lo).mean()), "fit_range": [lo, hi],
            "rms_residual": float(np.sqrt((resid ** 2).mean()))}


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
