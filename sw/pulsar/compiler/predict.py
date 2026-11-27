# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Static latency prediction for compiled models (ADR-0011).

Runs the cycle-exact timing model on the compiled program and attributes time to
layers: a layer is finished when the DMA queue retires its last STORE (the write
response has arrived). The RTL testbench measures the same events and must agree to
the cycle.
"""
from __future__ import annotations

from dataclasses import dataclass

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


def predict(cm: CompiledModel, timing: MemTiming | None = None) -> Prediction:
    sim = simulate(cm.words, cm.cfg, timing or MemTiming(), cm.prog_addr)
    when = {idx: t for t, idx in sim.dma_pops}
    done = [when[p.last_store] for p in cm.plans]
    cycles = [d - prev for d, prev in zip(done, [0] + done[:-1])]
    return Prediction(sim.counters["cycles"], done, cycles, sim)
