#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage-5 performance / efficiency ESTIMATES for the KV260 configuration -> results/efficiency.md

* cycles: predicted cycle-exact (ideal memory and KV260 DDR model, verified against RTL);
* clock: NOT measured for UltraScale+ (no open-source P&R); results are given for a range
  of assumed clocks, the ECP5 Fmax from nextpnr (real P&R) is quoted for reference;
* energy: activity-based estimate (pulsar.perf.energy, ADR-0014) from exact event counts
  of the golden machine and published per-event energies, dynamic only.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from pulsar.compiler.backend import compile_network  # noqa: E402
from pulsar.compiler.ir import Network  # noqa: E402
from pulsar.compiler.onnx_frontend import extract_conv_layers, load_qdq  # noqa: E402
from pulsar.compiler.predict import predict  # noqa: E402
from pulsar.config import PulsarConfig  # noqa: E402
from pulsar.golden.machine import Machine  # noqa: E402
from pulsar.perf.axi_mem import KV260_DDR  # noqa: E402
from pulsar.perf.energy import CASES, estimate  # noqa: E402

CLOCKS_MHZ = (150, 250, 300)
OUT = ROOT / "benchmarks" / "results"


def workload(name, cm, xq):
    mach = Machine(cm.cfg, cm.image_with_input(xq)).run(cm.program)
    ideal = predict(cm).total_cycles
    ddr = predict(cm, KV260_DDR).total_cycles
    return {"name": name, "macs": cm.stats["macs"], "cycles_ideal": ideal, "cycles_ddr": ddr,
            "stats": mach.stats,
            "energy_uj": {c: estimate(mach.stats, cm.cfg.n, c).total_pj / 1e6 for c in CASES},
            "dram_uj": {c: estimate(mach.stats, cm.cfg.n, c).dram_pj / 1e6 for c in CASES}}


def main() -> None:
    cfg = PulsarConfig()
    rng = np.random.default_rng(0)
    rows = []
    net = load_qdq(str(ROOT / "benchmarks/models/mnist_cnn_int8.onnx"), "mnist")
    img = np.frombuffer(gzip.open(ROOT / "benchmarks/data/mnist/t10k-images-idx3-ubyte.gz").read(),
                        np.uint8, offset=16)[:784].reshape(28, 28, 1)
    rows.append(workload("MNIST-CNN", compile_network(net, cfg, 1 << 21),
                         net.input.quantize(img.astype(np.float32) / 255)))
    tot = {"name": "ResNet-18 convolutions (21 layers, sum)", "macs": 0, "cycles_ideal": 0,
           "cycles_ddr": 0, "energy_uj": {c: 0.0 for c in CASES}, "dram_uj": {c: 0.0 for c in CASES}}
    for L in extract_conv_layers(str(ROOT / "benchmarks/models/resnet18_int8.onnx")):
        cm = compile_network(Network(L.name, [L]), cfg, 1 << 25)
        w = workload(L.name, cm, rng.integers(-128, 128, (L.x.h, L.x.w, L.x.c)))
        for k in ("macs", "cycles_ideal", "cycles_ddr"):
            tot[k] += w[k]
        for c in CASES:
            tot["energy_uj"][c] += w["energy_uj"][c]
            tot["dram_uj"][c] += w["dram_uj"][c]
    rows.append(tot)

    pnr = sorted((ROOT / "build" / "pnr").glob("*/report.json"))
    ecp5 = [json.loads(p.read_text()) for p in pnr]
    peak = {f: 2 * cfg.n ** 2 * f * 1e6 / 1e12 for f in CLOCKS_MHZ}
    lines = ["# Performance and efficiency estimates (stage 5)", "",
             "**All numbers on this page are estimates** except the cycle counts (cycle-exact,",
             "verified against RTL) and the ECP5 Fmax (nextpnr place & route). Method: ADR-0014.", "",
             "## Clock", "",
             "UltraScale+ (KV260) Fmax is **not measured**: there is no open-source P&R for it and",
             f"Vivado is not used yet. Results are given for assumed clocks {', '.join(map(str, CLOCKS_MHZ))} MHz.",
             "Measured reference on ECP5 (nextpnr, out-of-context, -6 speed grade, i9 configuration):", ""]
    for e in ecp5:
        lines.append(f"- {e['device']} {e['params']}: **{e['fmax_mhz']} MHz**")
    lines += ["", "## Peak compute (N = 16)", "",
              "| clock | peak |", "|---|---|"] + [
        f"| {f} MHz (assumed) | {peak[f]:.3f} TOPS (2·N²·f) |" for f in CLOCKS_MHZ]
    lines += ["", "## Workloads (KV260 configuration)", "",
              "| workload | GMAC | cycles (ideal mem) | cycles (DDR model) | effective TOPS @250 MHz (DDR) | energy / inference, µJ (opt – pess) | of it DRAM | TOPS/W (opt – pess) |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        t = r["cycles_ddr"] / 250e6
        tops = 2 * r["macs"] / t / 1e12
        e_o, e_p = r["energy_uj"]["optimistic"], r["energy_uj"]["pessimistic"]
        d_o, d_p = r["dram_uj"]["optimistic"], r["dram_uj"]["pessimistic"]
        lines.append(f"| {r['name']} | {r['macs'] / 1e9:.4f} | {r['cycles_ideal']:,} | {r['cycles_ddr']:,} "
                     f"| {tops:.3f} | {e_o:.1f} – {e_p:.1f} | {100 * d_o / e_o:.0f} – {100 * d_p / e_p:.0f} % "
                     f"| {2 * r['macs'] / (e_o * 1e-6) / 1e12:.2f} – {2 * r['macs'] / (e_p * 1e-6) / 1e12:.2f} |")
    lines += ["", "TOPS/W here = useful operations (2 per MAC) / estimated **dynamic** energy of the",
              "accelerator and its DRAM traffic; it is independent of the clock. Static power, the",
              "processing system and the board are excluded, so it is not comparable to a board-level",
              "watt-meter number until stage 6 measures one."]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "efficiency.md").write_text("\n".join(lines) + "\n")
    (OUT / "efficiency.json").write_text(json.dumps({"rows": rows, "ecp5": ecp5}, indent=2,
                                                    default=int) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
