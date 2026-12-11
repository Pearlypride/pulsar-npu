#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 11: cycles per generated token for the linear layers of a language model on
today's PULSAR array -> results/llm_cycles.json. A MODEL SIMULATION and an ESTIMATE:

  * what is simulated: every distinct linear-layer shape of the model as a program for
    the existing array (N = 16, W_PACK decoder), one activation row per layer (token-by-
    token generation with a KV cache), with the cycle-exact timing model the RTL is
    verified against (pulsar.perf.cyclesim). The output table is simulated for a slice
    of its rows and scaled;
  * two memories: the F2 DDR4 path as built (pulsar.perf.f2.F2_DDR4) and an on-chip
    memory idealized as "one row per cycle after a 2-cycle latency" (no such memory port
    exists in the RTL: an assumption);
  * what is NOT in the number: norm, softmax, rotary positions, the gated product, the
    attention products (activation x activation), residual adds, embedding lookup. None
    of them has hardware. The number is a floor for the linear layers, not a token time.

  python benchmarks/llm_cycles.py [--model SmolLM2-135M]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from pulsar.compiler.backend import compile_network  # noqa: E402
from pulsar.compiler.ir import ConvLayer, Network, TensorSpec  # noqa: E402
from pulsar.config import PulsarConfig  # noqa: E402
from pulsar.perf.axi_mem import MemTiming  # noqa: E402
from pulsar.perf.cyclesim import simulate  # noqa: E402
# The tables predate the measured DDR4 timing of stage 13: they keep the assumed one.
from pulsar.perf.f2 import F2_DDR4_ASSUMED as F2_DDR4  # noqa: E402
from pulsar.wfmt.quant import quantize_layer  # noqa: E402

CFG = PulsarConfig(w_pack=True)
CLOCK_MHZ = 250.0                                   # clk_main_a0 of the F2 build (ADR-0021)
MEMS = {"F2 DDR4 path (as built)": F2_DDR4,
        "on-chip memory, idealized (assumption)": MemTiming(rd_latency=2, rd_gap=1, wr_gap=1, b_latency=1)}
SHAPES = {"SmolLM2-135M": dict(d=576, kv=192, ffn=1536, vocab=49152, layers=30),
          "SmolLM2-360M": dict(d=960, kv=320, ffn=2560, vocab=49152, layers=32)}
HEAD_SLICE = 2048                                   # rows of the output table that are simulated


def _cycles(job) -> int:
    ci, co, fmt, mem = job
    rng = np.random.default_rng(0)
    x = TensorSpec("x", 1, 1, ci, 0.05, 0)
    y = TensorSpec("y", 1, 1, co, 0.05, 0)
    L = ConvLayer("fc", x, y, rng.integers(-127, 128, (1, 1, ci, co)), np.full(co, 1e-3),
                  np.zeros(co, np.int64))
    if fmt != "INT8":
        L = quantize_layer(L, fmt, CFG.n)
    cm = compile_network(Network("fc", [L]), CFG, dram_size=1 << 26)
    return simulate(cm.words, CFG, MEMS[mem], cm.prog_addr).cycles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SmolLM2-135M", choices=list(SHAPES))
    a = ap.parse_args()
    s = SHAPES[a.model]
    kinds = {"q": (s["d"], s["d"]), "k": (s["d"], s["kv"]), "v": (s["d"], s["kv"]), "o": (s["d"], s["d"]),
             "gate": (s["d"], s["ffn"]), "up": (s["d"], s["ffn"]), "down": (s["ffn"], s["d"]),
             "head": (s["d"], HEAD_SLICE)}
    shapes = sorted(set(kinds.values()))
    fmts = ("INT8", "INT4", "INT3")
    jobs = [(ci, co, f, m) for ci, co in shapes for f in fmts for m in MEMS]
    with ProcessPoolExecutor() as pool:
        cyc = dict(zip(jobs, pool.map(_cycles, jobs)))
    res = {"model": a.model, "n": CFG.n, "clock_mhz": CLOCK_MHZ, "head_rows_simulated": HEAD_SLICE,
           "kind": "model simulation of the linear layers only; estimate", "memories": {}}
    weights = sum(ci * co for k, (ci, co) in kinds.items() if k != "head") * s["layers"] + s["d"] * s["vocab"]
    for m in MEMS:
        res["memories"][m] = {}
        for f in fmts:
            per = {k: cyc[(*kinds[k], f, m)] for k in kinds}
            per["head"] = per["head"] * s["vocab"] / HEAD_SLICE          # scaled (estimate)
            block = sum(v for k, v in per.items() if k != "head")
            total = block * s["layers"] + per["head"]
            res["memories"][m][f] = {"cycles_per_layer_kind": per, "cycles_per_block": block,
                                     "cycles_per_token": total, "cycles_per_weight": total / weights,
                                     "tokens_per_second_one_array": CLOCK_MHZ * 1e6 / total}
            print(f"{m:40s} {f}: {total / 1e6:7.2f} M cycles per token, "
                  f"{CLOCK_MHZ * 1e6 / total:6.1f} tokens/s at {CLOCK_MHZ:.0f} MHz (linear layers only)")
    res["linear_weights"] = weights
    out = ROOT / "benchmarks" / "results" / f"llm_cycles_{a.model}.json"
    out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
