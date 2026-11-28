#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Latency-jitter benchmark (stage 7): MNIST and ResNet-18, batch 1.

  * ONNX Runtime on this PC's CPU and GPU (CUDA, if available): N runs each, MEASURED
    wall-clock time of session.run (benchmarks/jitter_ort.py, the same INT8 QDQ models
    PULSAR runs).
  * PULSAR on the QMTECH XC7A100T board, phase B (N = 8, 50 MHz, DDR3 via LiteDRAM):
    SIMULATED. (a) the cycle model of PULSAR with the cycle-exact LiteDRAM model
    (pulsar.perf.litedram, ADR-0019; equal to the RTL to the cycle for a known start
    state); the free variable is the refresh-timer phase at the start of an inference
    (782 sys-cycle phases), so N runs = N uniformly random phases over the exact
    phase -> cycles map (MNIST: all 782 phases; ResNet-18: a subset); (b) runs of the
    board-top RTL with LiteDRAM (sim/board_ddr3) where available; (c) the guaranteed
    bound (MemTiming.wcet()).

Absolute latencies are not comparable (a 50 MHz FPGA vs a laptop CPU / GPU); what is
compared is the spread: p50, p99, p99.9, max and the jitter coefficient
J = (p99.9 - p50) / p50. Writes benchmarks/results/jitter.{md,json,png}.

Usage: benchmarks/jitter.py [--runs 10000] [--ort-python PY] [--gpu-python PY]
       [--resnet-phases 12] [--skip-ort]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "benchmarks" / "models"))

OUT = ROOT / "benchmarks" / "results"
WORK = ROOT / "build" / "jitter"
MODELS = {"mnist": ROOT / "benchmarks/models/mnist_cnn_int8.onnx",
          "resnet18": ROOT / "benchmarks/models/resnet18_int8.onnx"}
TITLES = {"mnist": "MNIST CNN", "resnet18": "ResNet-18"}
CLOCK_HZ = 50e6
PULSAR = "PULSAR, QMTECH phase B: N = 8, 50 MHz (simulated, cycle-exact with LiteDRAM)"
KV260_MHZ = 250.0          # assumed clock of the KV260 configuration (ADR-0014), not measured
CPU_TUNED = "CPU tuned (ONNX Runtime, 1 thread, shielded core, measured)"


def stats(x_ms: np.ndarray) -> dict:
    x = np.asarray(x_ms, np.float64)
    p50, p99, p999 = np.percentile(x, [50, 99, 99.9])
    return {"n": int(len(x)), "min": float(x.min()), "p50": float(p50), "p99": float(p99),
            "p99_9": float(p999), "max": float(x.max()), "mean": float(x.mean()),
            "std": float(x.std()), "jitter": float((p999 - p50) / p50),
            "range": float((x.max() - x.min()) / p50)}


# ----------------------------------------------------------------------------- ORT
def ort_inputs(net: str) -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    f = WORK / f"inputs_{net}.npy"
    if not f.exists():
        if net == "mnist":
            raw = gzip.open(ROOT / "benchmarks/data/mnist/t10k-images-idx3-ubyte.gz").read()
            x = np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 1, 28, 28)[:1000]
            np.save(f, x.astype(np.float32) / 255)
        else:
            from resnet18 import synthetic_images
            np.save(f, synthetic_images(32, seed=11))
    return f


def run_ort(net: str, provider: str, python: str, runs: int) -> dict | None:
    out = WORK / f"ort_{net}_{provider}.npy"
    cmd = [python, str(ROOT / "benchmarks/jitter_ort.py"), str(MODELS[net]), str(ort_inputs(net)),
           provider, str(runs), str(out)]
    print("  ", " ".join(cmd[1:3] + cmd[4:6]), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(f"   {provider} failed: {r.stderr.strip()[-300:]}")
        return None
    lat = np.load(out) / 1e6                       # ns -> ms
    return {"ms": lat, "env": json.loads(out.with_suffix(".json").read_text())}


# ----------------------------------------------------------------------------- PULSAR
def pulsar_model(net: str, phases: list[int], workers: int) -> dict:
    """Exact LiteDRAM model over refresh phases + ideal and bound (cached in build/jitter)."""
    cache = WORK / f"pulsar_litedram_{net}_{len(phases)}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from pulsar.board import session as s
    from pulsar.compiler.predict import litedram_phases, predict
    from pulsar.perf.axi_mem import QMTECH_DDR3
    from pulsar.perf.litedram import T_REFI
    cm = s.compile_for(s.QMTECH_B, s.board_network(net, ROOT))
    cyc = litedram_phases(cm, phases, workers=workers)
    res = {"phases": phases, "cycles": cyc, "ideal": predict(cm, QMTECH_DDR3.ideal()).total_cycles,
           "bound": predict(cm, QMTECH_DDR3.wcet()).total_cycles, "t_refi_sys": T_REFI}
    WORK.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(res))
    return res


def kv260_model(net: str, workers: int) -> dict:
    """Absolute latency of the KV260 configuration (N = 16, assumed 250 MHz, DDR4 timing of
    ADR-0012) by the cycle model: ideal memory, the DDR4 model at 4 refresh phases, and
    the guaranteed bound (cached in build/jitter)."""
    cache = WORK / f"pulsar_kv260_{net}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from dataclasses import replace
    from pulsar.board import session as s
    from pulsar.compiler.backend import compile_network
    from pulsar.config import PulsarConfig
    from pulsar.perf.axi_mem import KV260_DDR
    cm = compile_network(s.board_network(net, ROOT), PulsarConfig(), dram_size=1 << 26)
    phases = [int(k * KV260_DDR.t_refi / 4) for k in range(4)]
    jobs = [(cm.words, cm.cfg, KV260_DDR.ideal(), cm.prog_addr), (cm.words, cm.cfg, KV260_DDR.wcet(), cm.prog_addr)]
    jobs += [(cm.words, cm.cfg, replace(KV260_DDR, refresh_phase=ph), cm.prog_addr) for ph in phases]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        cyc = list(pool.map(_kv_cycles, jobs))
    res = {"n": 16, "mhz": KV260_MHZ, "ideal": cyc[0], "bound": cyc[1], "phases": phases, "ddr": cyc[2:]}
    WORK.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(res))
    return res


def _kv_cycles(job) -> int:
    from pulsar.perf.cyclesim import simulate
    words, cfg, timing, prog = job
    return simulate(words, cfg, timing, prog).counters["cycles"]


def pulsar_rtl(net: str) -> tuple[list[int], list[int | None]]:
    """Measured cycles of board-top RTL runs with LiteDRAM (sim/board_ddr3), if any, and
    the exact model's cycles for each run (from the state captured at its start)."""
    cyc, model = [], []
    for f in (ROOT / "build/sim").glob(f"board-ddr3-*{net}*/*/*.json"):
        d = json.loads(f.read_text())
        if f.name.startswith("latency_"):
            cyc += d["cycles"]
            model += d.get("model_cycles", [None] * len(d["cycles"]))
        elif f.name.startswith("board_ddr3_"):
            cyc += [r["cycles"] for r in d["runs"]]
            model += [r.get("model") for r in d["runs"]]
    return cyc, model


# ----------------------------------------------------------------------------- report
def plot(res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"CPU": "#2a78d6", "GPU": "#eb6834", "PULSAR": "#1baf7a"}
    nets = [n for n in res if res[n]]
    fig, axes = plt.subplots(len(nets), 1, figsize=(9, 3.6 * len(nets)), facecolor="#fcfcfb")
    axes = np.atleast_1d(axes)
    for ax, net in zip(axes, nets):
        ax.set_facecolor("#fcfcfb")
        r = res[net]
        hi = max(max(v["norm"].max() for v in r["series"].values()), r["pulsar_bound_norm"]) * 1.02
        bins = np.linspace(0.9, max(hi, 1.5), 240)
        for name, v in r["series"].items():
            ax.hist(np.clip(v["norm"], bins[0], bins[-1]), bins=bins, histtype="step",
                    linewidth=2, color=colors[name.split()[0].rstrip(",")],
                    linestyle="--" if "tuned" in name else "-",
                    label=f"{name}: p50 {v['stats']['p50']:.3g} ms, J = "
                          + (f"{v['stats']['jitter']:.3f}" if v['stats']['jitter'] >= 1e-3
                             else f"{v['stats']['jitter']:.1e}"))
        ax.axvline(r["pulsar_bound_norm"], color=colors["PULSAR"], linestyle="--", linewidth=1.5,
                   label=f"PULSAR (N = 8, 50 MHz) guaranteed bound ({r['pulsar_bound_ms']:.4g} ms)")
        if r.get("rtl_norm") is not None and len(r["rtl_norm"]):
            ax.plot(r["rtl_norm"], np.full(len(r["rtl_norm"]), 0.6), "|", color="#0b0b0b",
                    markersize=10, label=f"PULSAR RTL + LiteDRAM runs ({len(r['rtl_norm'])})")
        ax.set_yscale("log")
        ax.set_xlim(bins[0], bins[-1])
        ax.set_ylim(0.5, None)
        ax.set_xlabel("latency / median of the same platform")
        ax.set_ylabel("runs")
        ax.set_title(f"{TITLES[net]}, batch 1, {r['runs']} runs per platform", loc="left",
                     color="#0b0b0b")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.text(0.01, 0.005, "CPU / GPU: measured on this PC (ONNX Runtime).\n"
             "PULSAR: simulation of the QMTECH phase-B board (N = 8, 50 MHz; cycle-exact model of "
             "PULSAR + LiteDRAM, = RTL to the cycle).\n"
             "KV260 (N = 16, assumed 250 MHz): absolute-latency table in jitter.md. "
             "Absolute times are not comparable; only the spread is.", fontsize=7, color="#52514e")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10000)
    ap.add_argument("--ort-python", default=None, help="python with onnxruntime (CPU)")
    ap.add_argument("--gpu-python", default=None, help="python with onnxruntime-gpu")
    ap.add_argument("--resnet-phases", type=int, default=12)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip-ort", action="store_true", help="reuse build/jitter/ort_*.npy")
    a = ap.parse_args()
    gpu_py = a.gpu_python or str(Path.home() / "tools/ortgpu/bin/python")
    cpu_py = a.ort_python or (gpu_py if Path(gpu_py).exists() else sys.executable)
    rng = np.random.default_rng(2026)
    res, raw = {}, {}
    for net in ("mnist", "resnet18"):
        if not MODELS[net].exists():
            print(f"{net}: model not built, skipped")
            continue
        print(f"== {net}")
        series = {}
        for prov, py in (("cpu", cpu_py), ("gpu", gpu_py)):
            if a.skip_ort and (WORK / f"ort_{net}_{prov}.npy").exists():
                o = {"ms": np.load(WORK / f"ort_{net}_{prov}.npy") / 1e6,
                     "env": json.loads((WORK / f"ort_{net}_{prov}.json").read_text())}
            elif prov == "gpu" and not Path(py).exists():
                o = None
            else:
                o = run_ort(net, prov, py, a.runs)
            if o is not None:
                series[f"{prov.upper()} (ONNX Runtime, measured)"] = {"ms": o["ms"], "env": o["env"]}
        tuned = WORK / f"ort_{net}_cpu_tuned.npy"           # benchmarks/jitter_cpu_tuned.sh
        if tuned.exists():
            series[CPU_TUNED] = {"ms": np.load(tuned) / 1e6,
                                 "env": json.loads(tuned.with_suffix(".json").read_text())}
        t_refi = 782                    # LiteDRAM refresh timer, sys cycles
        phases = list(range(t_refi)) if net == "mnist" else \
            [int(p) for p in np.linspace(0, t_refi, a.resnet_phases, endpoint=False)]
        pm = pulsar_model(net, phases, a.workers)
        draw = np.asarray(pm["cycles"])[rng.integers(0, len(pm["cycles"]), a.runs)]
        series[PULSAR] = {"ms": draw / CLOCK_HZ * 1e3, "env": {}}
        rtl, rtl_model = pulsar_rtl(net)
        out = {"runs": a.runs, "series": {}, "pulsar_model": {k: v for k, v in pm.items()
                                                             if k != "phases"}}
        for name, v in series.items():
            st = stats(v["ms"])
            out["series"][name] = {"stats": st, "norm": v["ms"] / st["p50"], "env": v["env"]}
        p50_pulsar = out["series"][PULSAR]["stats"]["p50"]
        out["pulsar_bound_ms"] = pm["bound"] / CLOCK_HZ * 1e3
        out["pulsar_bound_norm"] = out["pulsar_bound_ms"] / p50_pulsar
        out["pulsar_ideal_ms"] = pm["ideal"] / CLOCK_HZ * 1e3
        out["rtl_cycles"] = rtl
        out["rtl_model_equal"] = [sum(m == c for c, m in zip(rtl, rtl_model) if m is not None),
                                  sum(m is not None for m in rtl_model)]
        out["rtl_norm"] = np.asarray(rtl) / CLOCK_HZ * 1e3 / p50_pulsar if rtl else None
        out["rtl_stats"] = stats(np.asarray(rtl) / CLOCK_HZ * 1e3) if len(rtl) >= 2 else None
        out["kv260"] = kv260_model(net, a.workers)
        res[net] = out
        for name, v in out["series"].items():
            st = v["stats"]
            print(f"   {name:48s} p50 {st['p50']:9.4f} ms  p99 {st['p99']:9.4f}  p99.9 "
                  f"{st['p99_9']:9.4f}  max {st['max']:9.4f}  J {st['jitter']:.4f}")
    OUT.mkdir(parents=True, exist_ok=True)
    plot(res, OUT / "jitter.png")
    js = {net: {"runs": r["runs"], "pulsar_bound_ms": r["pulsar_bound_ms"],
                "pulsar_ideal_ms": r["pulsar_ideal_ms"], "pulsar_model": r["pulsar_model"],
                "rtl_cycles": r["rtl_cycles"], "rtl_stats": r["rtl_stats"],
                "rtl_model_equal": r["rtl_model_equal"], "kv260": r["kv260"],
                "series": {k: {"stats": v["stats"], "env": v["env"]} for k, v in r["series"].items()}}
          for net, r in res.items()}
    (OUT / "jitter.json").write_text(json.dumps(js, indent=1) + "\n")
    write_md(js)


def write_md(js: dict) -> None:
    env = next((v["env"] for r in js.values() for v in r["series"].values() if v["env"]), {})
    genv = next((v["env"] for r in js.values() for k, v in r["series"].items()
                 if k.startswith("GPU") and v["env"]), {})
    L = ["# Latency jitter: PULSAR vs ONNX Runtime on CPU / GPU (stage 7)", "",
         "Generated by `benchmarks/jitter.py`. ![histograms](jitter.png)", "",
         "**Read this first.**", "",
         "* CPU and GPU numbers are **real measurements** on this PC: wall-clock time of "
         "`session.run` with ONNX Runtime, batch 1, the same INT8 QDQ models, inputs cycling "
         "through real data (MNIST test images; synthetic images for ResNet-18), after 200 "
         "warm-up runs.",
         "* PULSAR numbers are **simulation**, not hardware, for **one configuration: the QMTECH "
         "XC7A100T board of phase B (N = 8, 50 MHz, DDR3-800 through LiteDRAM)** — the "
         "histograms, the bound and the RTL runs; the KV260 configuration (N = 16, assumed "
         "250 MHz) has its own absolute-latency table below each network. The "
         "distribution comes from the cycle model of PULSAR with the cycle-exact model of "
         "LiteDRAM (ADR-0019: equal to the board-top RTL to the cycle, all counters, for a "
         "known controller state at the start); its free variable is the DRAM refresh-timer "
         "phase at the start of an inference (782 phases), so each run draws a random phase. "
         "Runs of the board-top RTL with LiteDRAM are listed too. The board has not been "
         "measured yet.",
         "* **Absolute times are not comparable** (a 50 MHz FPGA design vs a laptop CPU / "
         "GPU, different precision paths). Compare the *spread*: p50 / p99 / p99.9 / max "
         "and the jitter coefficient **J = (p99.9 − p50) / p50**; the histogram x-axis is "
         "latency divided by the platform's own median.", ""]
    loads = [f"{TITLES[n]} {k.split(' (')[0]}: {v['env']['loadavg_1min_before_after']}"
             for n, r in js.items() for k, v in r["series"].items()
             if v["env"].get("loadavg_1min_before_after")]
    L += [f"Environment: {env.get('cpu_model', env.get('cpu', '?'))}, {env.get('logical_cpus', '?')} logical CPUs, "
          f"{env.get('os', '?')}, ONNX Runtime {env.get('onnxruntime', '?')} "
          f"(default threading); GPU: {genv.get('gpu', 'not available')}. The laptop runs a "
          "desktop session (no CPU isolation, `powersave` governor with turbo): typical "
          "conditions, not a tuned real-time setup. No other job of this project ran during "
          "the ONNX Runtime runs; other desktop programs did. 1-minute load average before / "
          f"after each run: {'; '.join(loads) or 'not recorded'}.", "",
          "**Two CPU rows.** *CPU* = ONNX Runtime as a user would run it (default threading, "
          "no tuning). *CPU tuned* = the honest best case for this laptop "
          "(`benchmarks/jitter_cpu_tuned.sh`, needs root): one ORT thread, sequential "
          "execution, pinned to one hyper-thread of a P-core whose sibling stays idle, that "
          "core pair removed from every other task of the system (cgroup v2 AllowedCPUs), "
          "cpufreq governor `performance`, nice −10, 1000 warm-up runs. Not done (needs a "
          "reboot / kernel parameters): isolcpus / nohz_full, IRQ affinity, turbo off. "
          "Without a tuned row the script has not been run yet.", ""]
    for net, r in js.items():
        L += [f"## {TITLES[net]}", "",
              "| platform | p50 | p99 | p99.9 | max | J = (p99.9 − p50) / p50 | (max − min) / p50 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for name, v in r["series"].items():
            st = v["stats"]
            f = (lambda x: f"{x:.3f} ms") if st["p50"] >= 0.1 else (lambda x: f"{x * 1e3:.1f} µs")
            g = lambda x: f"{x:.4f}" if x >= 1e-3 or x == 0 else f"{x:.1e}"  # noqa: E731
            L.append(f"| {name} | {f(st['p50'])} | {f(st['p99'])} | {f(st['p99_9'])} | "
                     f"{f(st['max'])} | {g(st['jitter'])} | {g(st['range'])} |")
        pm = r["pulsar_model"]
        L += ["", f"PULSAR, cycles at 50 MHz: ideal (no DDR effects) {pm['ideal']:,}; "
              f"exact model over {len(pm['cycles'])} refresh phases {min(pm['cycles']):,}–"
              f"{max(pm['cycles']):,}; **guaranteed bound {pm['bound']:,}** "
              f"({r['pulsar_bound_ms']:.4f} ms, +{100 * (pm['bound'] / pm['ideal'] - 1):.2f} % "
              "over ideal)."]
        if r["rtl_cycles"]:
            c = r["rtl_cycles"]
            eq, n_m = r["rtl_model_equal"]
            L.append(f"Board-top RTL with LiteDRAM + DDR3 model ({len(c)} runs): {min(c):,}–"
                     f"{max(c):,} cycles, all ≤ bound: {'yes' if max(c) <= pm['bound'] else 'NO'}; "
                     f"equal to the exact model started from the controller state at the run's "
                     f"start: {eq} of {n_m} runs; inside the model's phase set "
                     f"[{min(pm['cycles']):,}, {max(pm['cycles']):,}]: "
                     f"{sum(min(pm['cycles']) <= x <= max(pm['cycles']) for x in c)} of {len(c)}.")
        kv = r["kv260"]
        ms = lambda c: f"{c / kv['mhz'] / 1e3:.3f} ms" if c / kv["mhz"] >= 100 else f"{c / kv['mhz']:.1f} µs"  # noqa: E731
        L += ["", "**Absolute latency of PULSAR in the KV260 configuration** (N = 16, **assumed** "
              f"{kv['mhz']:.0f} MHz — ADR-0014, not measured; DDR4 timing of ADR-0012, also assumed): "
              "predicted by the cycle model, not a measurement. The rows above are the QMTECH "
              "phase-B board (N = 8, 50 MHz); do not compare its absolute times with CPU / GPU.", "",
              "| PULSAR configuration | cycles | latency |", "|---|---:|---:|",
              f"| KV260, DDR4 latency without refresh and row misses (\"ideal\") | {kv['ideal']:,} | {ms(kv['ideal'])} |",
              f"| KV260, DDR4 model, {len(kv['ddr'])} refresh phases | {min(kv['ddr']):,} – {max(kv['ddr']):,} | "
              f"{ms(min(kv['ddr']))} – {ms(max(kv['ddr']))} |",
              f"| KV260, guaranteed bound | {kv['bound']:,} | {ms(kv['bound'])} |",
              f"| QMTECH phase B (N = 8, 50 MHz), exact model | {min(pm['cycles']):,} – {max(pm['cycles']):,} | "
              f"{min(pm['cycles']) / 50e3:.3f} – {max(pm['cycles']) / 50e3:.3f} ms |", ""]
    (OUT / "jitter.md").write_text("\n".join(L) + "\n")
    print("wrote", OUT / "jitter.md")


if __name__ == "__main__":
    main()
