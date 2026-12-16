# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Stage 22 (ADR-0032): what the cycle model gives for the control networks on the F2
configuration n16w (512-bit weight path), next to n16t, from the on-chip memory.

  benchmarks/f2_wide_predict.py     -> benchmarks/results/f2_n16w_predicted.json

**Simulation** (the cycle model of the F2 path, exact for the on-chip memory); the card's
numbers are in the summary of the F2 session.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from pulsar.compiler.predict import predict  # noqa: E402
from pulsar.f2 import spec as S  # noqa: E402
from pulsar.f2.cli import compile_for, network_for  # noqa: E402

NETS = [("selftest", ""), ("mnist", "AF4"), ("resnet18", "AF4")]


def job(a):
    config, name, wf = a
    ddr = S.CONFIGS[config]
    sp = ddr.on_sram()
    cm = compile_for(ddr, network_for(ddr, name, wf))            # the same program for either memory
    fits = cm.dram.top <= sp.sram_bytes
    tens = sum(L.w_bytes for L in cm.plans if hasattr(L, "w_bytes")) or None   # weights; the rest: tensors, parameters
    return {"config": config, "net": name, "wfmt": wf or "INT8", "image_bytes": int(cm.dram.top),
            "weight_bytes": tens, "fits_on_chip_memory": bool(fits), "instructions": len(cm.words),
            "cycles": int(predict(cm, sp.path(sp.mem.ideal())).total_cycles) if fits else None,
            "cycles_ddr4_ideal": int(predict(cm, ddr.path(ddr.mem.ideal())).total_cycles)}


def main() -> None:
    jobs = [(c, n, w) for n, w in NETS for c in ("n16t", "n16w")]
    with ProcessPoolExecutor(len(jobs)) as pool:
        rows = list(pool.map(job, jobs))
    for r in rows:
        print(r, flush=True)
    def cyc(n, c):
        return next(r["cycles"] for r in rows if r["net"] == n and r["config"] == c)
    out = {"kind": "simulation: the cycle model of the F2 path, on-chip memory (exact model, ADR-0028); "
                   "cycles_ddr4_ideal: the DDR4 model without refresh",
           "clock_mhz": S.CONFIGS["n16w"].clock_mhz, "rows": rows,
           "ratio": {f"{n} {w or 'INT8'}": round(cyc(n, "n16t") / cyc(n, "n16w"), 3)
                     for n, w in NETS if cyc(n, "n16w")}}
    (ROOT / "benchmarks" / "results" / "f2_n16w_predicted.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["ratio"])


if __name__ == "__main__":
    main()
