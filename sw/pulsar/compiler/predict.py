# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Static latency prediction for compiled models (ADR-0011).

Runs the cycle-exact timing model on the compiled program and attributes time to
layers: a layer is finished when the DMA queue retires its last STORE (the write
response has arrived). The RTL testbench measures the same events and must agree to
the cycle.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from ..perf.axi_mem import MemTiming
from ..perf.cyclesim import SimResult, simulate
from .backend import CompiledModel


@dataclass
class Prediction:
    total_cycles: int
    layer_done: list[int]       # busy cycle at which each layer's last STORE retired
    layer_cycles: list[int]     # differences of layer_done (first layer from START)
    sim: SimResult

    def table(self, cm: CompiledModel, clock_mhz: float | None = None) -> str:
        rows = ["| layer | shape | cycles | done at |" + (" µs |" if clock_mhz else ""),
                "|---|---|---|---|" + ("---|" if clock_mhz else "")]
        for p, c, d in zip(cm.plans, self.layer_cycles, self.layer_done):
            L = p.layer
            shape = f"{L.x.h}x{L.x.w}x{L.x.c} -> {L.y.h}x{L.y.w}x{L.y.c}, k{L.kh}s{L.stride}"
            us = f" {c / clock_mhz:.2f} |" if clock_mhz else ""
            rows.append(f"| {L.name} | {shape} | {c} | {d} |{us}")
        return "\n".join(rows)


@dataclass
class LatencyBound:
    """Latency of one inference under a DDR model (ADR-0012)."""
    ideal: Prediction        # DDR effects removed: the best case of this memory
    bound: Prediction        # MemTiming.wcet(): guaranteed upper bound (validated)
    timing: MemTiming

    @property
    def pessimism(self) -> float:
        return self.bound.total_cycles / self.ideal.total_cycles


def _phase_cycles(args) -> int:
    words, cfg, timing, prog_addr = args
    return simulate(words, cfg, timing, prog_addr).counters["cycles"]


def latency_bound(cm: CompiledModel, ddr: MemTiming, exhaustive: bool = False,
                  workers: int | None = None) -> LatencyBound:
    """Ideal prediction and guaranteed bound under a DDR model.

    fast (default): one run with ``ddr.wcet()`` (every burst misses its row and pays a
    full refresh; refresh windows also steal bandwidth).
    exhaustive: the maximum over *every* refresh phase with every burst missing its row
    — the exact worst case of the DDR model (the only free variable is the refresh phase;
    all-miss covers unknown bank state and other bus masters). Costs t_refi runs.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor
    ideal = predict(cm, ddr.ideal())
    if not exhaustive or not ddr.t_refi:
        return LatencyBound(ideal, predict(cm, ddr.wcet()), ddr)
    worst = replace(ddr, all_miss=True)
    jobs = [(cm.words, cm.cfg, replace(worst, refresh_phase=ph), cm.prog_addr)
            for ph in range(ddr.t_refi)]
    import multiprocessing
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count(), mp_context=ctx) as pool:
        cyc = list(pool.map(_phase_cycles, jobs, chunksize=16))
    ph = max(range(len(cyc)), key=cyc.__getitem__)
    bound = predict(cm, replace(worst, refresh_phase=ph))
    bound.worst_phase = ph
    return LatencyBound(ideal, bound, ddr)


def predict(cm: CompiledModel, timing: MemTiming | None = None) -> Prediction:
    sim = simulate(cm.words, cm.cfg, timing or MemTiming(), cm.prog_addr)
    when = {idx: t for t, idx in sim.dma_pops}
    done = [when[p.last_store] for p in cm.plans]
    cycles = [d - prev for d, prev in zip(done, [0] + done[:-1])]
    return Prediction(sim.counters["cycles"], done, cycles, sim)
