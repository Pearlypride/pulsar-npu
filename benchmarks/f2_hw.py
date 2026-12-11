#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""First numbers from the card (stage 13): PULSAR on AWS F2 (VU47P) against its models.

  benchmarks/f2_hw.py pack build/f2/hw/s1
      the raw results of an F2 session (pulsar-f2 bench / soak / micro / prefix, pulled by
      scripts/f2_run.sh) -> benchmarks/results/f2_hw/s1/*.json.gz (committed: a session
      costs money and cannot be repeated for free)
  benchmarks/f2_hw.py [--workers N] [--nets selftest,mnist,resnet18]
      the analysis -> benchmarks/results/f2_hw.{json,md}. Heavy (cycle model of ResNet-18
      at several stall phases): run it on the cloud worker (make f2-hw).
  benchmarks/f2_hw.py render
      f2_hw.json -> f2_hw.md again (nothing computed)

What it reports, every number with its source:
  measured   counters of the card (AFI agfi-0004fac1139abe576, N = 16, no weight decoder)
  model      the cycle model with the DDR4 timing fitted to those measurements (F2_DDR4)
  assumed    the same model with the timing assumed before the session (F2_DDR4_ASSUMED)
  XSIM       the simulation of the real DDR4 controller of stage 8c (ADR-0021)
The DDR4 fit uses the micro programs only; the networks are never fitted, they show how far
the fitted model is from the card.
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from pulsar.board.session import board_network  # noqa: E402
from pulsar.compiler.predict import predict  # noqa: E402
from pulsar.f2 import calib, cli, hw  # noqa: E402
from pulsar.f2 import spec as S  # noqa: E402
from pulsar.isa.encoding import encode  # noqa: E402
from pulsar.perf.cyclesim import simulate  # noqa: E402
from pulsar.perf.f2 import F2_DDR4, F2_DDR4_ASSUMED  # noqa: E402

OUT = ROOT / "benchmarks" / "results"
DATA = OUT / "f2_hw" / "s1"
SPEC = S.CONFIGS["n16"]
ASSUMED = replace(SPEC, mem=F2_DDR4_ASSUMED)
MEASURED = "measured on AWS F2 (VU47P)"
XSIM = {"selftest": 4410, "mnist": 26829}        # stage 8c, ADR-0021 (real DDR4 controller)
SERIES = {"selftest": ["bench_selftest", "bench_selftest_100k", "bench_selftest_end"],
          "mnist": ["bench_mnist", "bench_mnist_one_input", "soak_mnist", "bench_mnist_end"],
          "resnet18": ["bench_resnet18", "bench_resnet18_1000"]}
EXACT = ("insns", "array_rows", "array_wait_drain")     # counters that do not see the memory
FIT_PARAMS = ("rd_latency", "row_miss", "miss_serial", "b_latency")
SHORT = 440          # cycles: a program this short has runs no stall touches (period 870)
PHASES = 40
Q = (0, 1, 10, 50, 90, 99, 100)


# ------------------------------------------------------------------ raw data
def pack(src: Path) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.json")):
        d = json.loads(f.read_text())
        d.pop("host", None)                       # the instance's private host name
        if d["kind"] == "bench" and d["runs"] > 5000:
            # a long series: every run's cycles, the distinct values of the exact counters
            c = d["counters"]
            d["counters"] = {"cycles": c["cycles"], **{k: sorted(set(c[k])) for k in EXACT}}
            d["packed"] = "counters other than cycles: distinct values of " + ", ".join(EXACT)
        if d["kind"] == "prefix":
            for p in d["prefixes"].values():
                p["counters"] = {k: p["counters"][k] for k in PKEYS}
            d["packed"] = "counters kept: " + ", ".join(PKEYS)
        raw = json.dumps(d, separators=(",", ":")).encode()
        with open(DATA / (f.name + ".gz"), "wb") as out, \
                gzip.GzipFile(fileobj=out, mode="wb", mtime=0, compresslevel=9) as z:
            z.write(raw)
        print(f"{f.name}: {len(raw) >> 10} KiB -> {(DATA / (f.name + '.gz')).stat().st_size >> 10} KiB")
    for f in sorted((src / "logs").glob("*.log")):
        with open(DATA / (f.name + ".gz"), "wb") as out, \
                gzip.GzipFile(fileobj=out, mode="wb", mtime=0, compresslevel=9) as z:
            z.write(f.read_bytes())


def load(name: str) -> dict | None:
    f = DATA / f"{name}.json.gz"
    return json.loads(gzip.decompress(f.read_bytes())) if f.exists() else None


def hist_of(d: dict) -> dict[int, int]:
    """Cycle histogram of a bench (per-run list) or soak (histogram) result."""
    if "hist" in d:
        return {int(v): int(c) for v, c in d["hist"]["cycles"]}
    v, c = np.unique(np.asarray(d["counters"]["cycles"]), return_counts=True)
    return dict(zip(v.tolist(), c.tolist()))


def stats(h: dict[int, int]) -> dict:
    v = np.array(sorted(h))
    c = np.array([h[int(x)] for x in v])
    cum = np.cumsum(c)
    q = {f"p{p}": int(v[min(np.searchsorted(cum, p / 100 * cum[-1]), len(v) - 1)]) for p in Q[1:-1]}
    return {"runs": int(cum[-1]), "min": int(v[0]), "max": int(v[-1]),
            "mean": float((v * c).sum() / cum[-1]), **q}


def share_inside(h: dict[int, int], lo: int, hi: int) -> float:
    n = sum(h.values())
    return sum(c for v, c in h.items() if lo <= v <= hi) / n


# ------------------------------------------------------------------ networks
def network(name: str, workers: int) -> dict:
    cm = cli.compile_for(SPEC, board_network(name, ROOT))
    phases = 32 if name != "resnet18" else 16
    out = {"series": {}, "insns": len(cm.program) - 1}
    total: dict[int, int] = {}
    wrong = bad = 0
    exact = {}
    for s in SERIES[name]:
        d = load(s)
        if d is None:
            continue
        h = hist_of(d)
        w = d["wrong_output"] if isinstance(d["wrong_output"], int) else len(d["wrong_output"])
        b = d["bad_status"] if isinstance(d["bad_status"], int) else len(d["bad_status"])
        out["series"][s] = {"kind": d["kind"], "when_utc": d["when_utc"], "inputs": d["inputs"],
                            "wrong_output": w, "bad_status": b, **stats(h)}
        if d["kind"] == "soak":
            out["series"][s].update(seconds=d["seconds"], memory_checks=d["memory_checks"],
                                    memory_bytes_differ=d["memory_bytes_differ"],
                                    memory_bytes_differ_final_full=d["memory_bytes_differ_final_full"])
        wrong, bad = wrong + w, bad + b
        for v, c in h.items():
            total[v] = total.get(v, 0) + c
        for k in EXACT:
            if "counters" in d and k in d["counters"]:
                exact.setdefault(k, set()).update(d["counters"][k])
    out["measured"] = {"source": MEASURED, "wrong_output": wrong, "bad_status": bad, **stats(total)}
    out["hist"] = [[v, total[v]] for v in sorted(total)]
    sim = predict(cm, SPEC.path(SPEC.mem)).sim.counters
    out["exact_counters"] = {k: {"measured": sorted(exact[k]), "model": sim[k]} for k in exact}
    for label, spec in (("model", SPEC), ("assumed", ASSUMED)):
        b = cli.bounds(spec, cm, phases, workers)
        lo, hi = b["set"]
        med = float(np.median(b["set_cycles"]))
        out[label] = {"ideal": b["ideal"], "set": [lo, hi], "set_median": med, "phases": len(b["phases"]),
                      "bound": b["bound"], "inside_share": share_inside(total, lo, hi),
                      "median_diff": out["measured"]["p50"] - med,
                      "median_diff_pct": 100 * (out["measured"]["p50"] - med) / med,
                      "max_over_set_max": out["measured"]["max"] - hi,
                      "bound_over_measured_max": b["bound"] / out["measured"]["max"],
                      "above_bound": sum(c for v, c in total.items() if v > b["bound"])}
    if name in XSIM:
        out["xsim"] = XSIM[name]
    return out


# ------------------------------------------------------------------ micro programs
_TAB: list[tuple] = []


def _phase_job(job) -> list[int]:
    i, timing = job
    m, addr, _ = _TAB[i]
    return calib.steady_phases(SPEC, m, addr, timing, PHASES).tolist()


def micro(workers: int) -> dict:
    global _TAB
    tab, sets = [], []
    for s, name in enumerate(("micro", "micro2", "micro3"), 1):
        t = calib.micro_table(SPEC, load(name))
        tab += t
        sets += [s] * len(t)
    _TAB = tab
    short = [x for x in tab if calib.mode(x[2]) < SHORT]

    # the fit: micro programs only, from the assumed values
    start = replace(calib.no_refresh(F2_DDR4_ASSUMED), cmd_refresh=True)
    fit = calib.fit_latency(SPEC, short, start, FIT_PARAMS)
    for k in FIT_PARAMS:
        if fit["params"][k] != getattr(F2_DDR4, k):
            raise AssertionError(f"the fit gives {fit['params']}, F2_DDR4 has {k} = {getattr(F2_DDR4, k)}")
    stall = calib.fit_stall(np.asarray(load("micro_tails")["programs"]["end"]["counters"]["cycles"]))
    if abs(stall["period"] - F2_DDR4.t_refi) > 3 or abs(stall["length"] - F2_DDR4.t_rfc) > 1.5:
        raise AssertionError(f"the stall fit gives {stall}, F2_DDR4 has {F2_DDR4.t_refi} / {F2_DDR4.t_rfc}")

    old = calib.no_refresh(F2_DDR4_ASSUMED)
    err_old = [calib.mode(c) - calib.steady_cycles(SPEC, m, a, old) for m, a, c in short]
    err_new = [p["measured"] - p["model_fit"] for p in fit["programs"]]

    # every program with the stall: medians over phases
    ctx = multiprocessing.get_context("fork")
    jobs = [(i, t) for i in range(len(tab)) for t in (F2_DDR4, F2_DDR4_ASSUMED)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        ph = list(pool.map(_phase_job, jobs, chunksize=2))
    progs = []
    for i, (m, _, c) in enumerate(tab):
        new, assumed = np.asarray(ph[2 * i]), np.asarray(ph[2 * i + 1])
        md = calib.mode(c)
        progs.append({"name": m.name, "set": sets[i], "what": m.what, "runs": int(c.size),
                      "measured": {"min": int(c.min()), "mode": md, "mode_share": float((c == md).mean()),
                                   "median": float(np.median(c)), "max": int(c.max())},
                      "model": {"min": int(new.min()), "median": float(np.median(new)), "max": int(new.max())},
                      "assumed": {"min": int(assumed.min()), "median": float(np.median(assumed)),
                                  "max": int(assumed.max())},
                      "short": bool(md < SHORT)})

    def med_err(key: str, which) -> dict:
        e = np.array([100 * (p["measured"]["median"] - p[key]["median"]) / p[key]["median"]
                      for p in progs if which(p)])
        return {"programs": int(e.size), "mean_abs_pct": float(np.abs(e).mean()),
                "max_abs_pct": float(np.abs(e).max()), "mean_pct": float(e.mean())}

    tails = {}
    for name, p in load("micro_tails")["programs"].items():
        c = np.asarray(p["counters"]["cycles"])
        md = calib.mode(c)
        tails[name] = {"runs": int(c.size), "mode": md, "mode_share": float((c == md).mean()),
                       "min": int(c.min()), "max": int(c.max()), "max_over_mode": int(c.max() - md),
                       "within_1_of_mode": float((np.abs(c - md) <= 1).mean())}
    gaps = {name: {g: {"mode": calib.mode(c), "median": float(np.median(c))} for g, c in v.items()}
            for name, v in load("micro_gaps")["gaps"].items()}
    before, after = load("micro")["programs"], load("micro_after")["programs"]
    drift = {n: calib.mode(after[n]["counters"]["cycles"]) - calib.mode(before[n]["counters"]["cycles"])
             for n in before if calib.mode(before[n]["counters"]["cycles"]) < SHORT}
    probes = []
    nostall = calib.no_refresh(F2_DDR4)
    for s, name in ((4, "micro4"), (5, "micro5")):
        for m_, a_, c_ in calib.micro_table(SPEC, load(name)):
            md = calib.mode(c_)
            if md < SHORT:
                mo = calib.steady_cycles(SPEC, m_, a_, nostall)
                probes.append({"name": m_.name, "set": s, "what": m_.what, "runs": int(c_.size),
                               "measured_mode": md, "model": mo, "diff": md - mo})
    pd = np.array([p["diff"] for p in probes])
    return {"probes": {"programs": probes, "count": len(probes),
                       "within_5": float((np.abs(pd) <= 5).mean()),
                       "over_20": int((pd > 20).sum()), "max_diff": int(pd.max())},
            "fit": {"params": fit["params"], "start": fit["start"], "programs": len(short),
                    "abs_error_start": fit["abs_error_start"], "abs_error": fit["abs_error"],
                    "mean_abs_error": float(np.mean(np.abs(err_new))),
                    "max_abs_error": int(np.max(np.abs(err_new))),
                    "within_2": float((np.abs(err_new) <= 2).mean()),
                    "within_5": float((np.abs(err_new) <= 5).mean()),
                    "assumed_mean_abs_error": float(np.mean(np.abs(err_old))),
                    "assumed_max_abs_error": int(np.max(np.abs(err_old))),
                    "residuals": [{"name": p["name"], "measured_mode": p["measured"],
                                   "model": p["model_fit"]} for p in fit["programs"]]},
            "stall": stall, "tails": tails, "gaps": gaps,
            "drift_after_40_min": {"programs": len(drift), "max_abs_mode_change": max(map(abs, drift.values())),
                                   "changed": {k: v for k, v in drift.items() if v}},
            "median_error": {"short_model": med_err("model", lambda p: p["short"]),
                             "short_assumed": med_err("assumed", lambda p: p["short"]),
                             "long_model": med_err("model", lambda p: not p["short"]),
                             "long_assumed": med_err("assumed", lambda p: not p["short"])},
            "programs": progs}


# ------------------------------------------------------------------ prefixes of a network
_CM = None
PKEYS = ("cycles", "dma_busy", "dma_wait_sync", "array_wait_data", "array_starve")


def _prefix_job(job) -> list[float]:
    k, timing = job
    words = [encode(i) for i in hw.prefix_program(_CM, k)]
    rows = []
    for p in np.linspace(0, timing.t_refi, 24, endpoint=False).astype(int):
        first = simulate(words, SPEC.cfg, SPEC.path(calib.with_phase(timing, int(p) * 7 + 13)), hw.PREFIX_PROG)
        path = SPEC.path(calib.with_phase(timing, int(p)))
        path.ddr._open = dict(first.mem.ddr._open)
        c = simulate(words, SPEC.cfg, path, hw.PREFIX_PROG).counters
        rows.append([c[x] for x in PKEYS])
    return np.median(np.asarray(rows), axis=0).tolist()


def prefix(name: str, workers: int) -> dict | None:
    """Where along the program the measured cycles leave the model's: medians of the first
    k instructions (then END) on the card and in the model."""
    global _CM
    d = load(f"prefix_{name}")
    if d is None:
        return None
    _CM = cli.compile_for(SPEC, board_network(name, ROOT))
    ks = sorted(int(k) for k in d["prefixes"])
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        mm = np.asarray(list(pool.map(_prefix_job, [(k, F2_DDR4) for k in ks], chunksize=2)))
    hm = np.asarray([[np.median(d["prefixes"][str(k)]["counters"][x]) for x in PKEYS] for k in ks])
    gap = hm - mm
    prog = list(_CM.program)
    # read_back[j]: instruction j is a LOAD and the transfer before it was a STORE (a layer
    # reads back what the previous one stored)
    read_back, last = [], ""
    for ins in prog:
        nm = type(ins).__name__
        read_back.append(nm == "Load" and last == "Store")
        if nm in ("Load", "Store"):
            last = nm
    rows, by_op = [], {}
    for i, k in enumerate(ks):
        ops = [type(x).__name__ for x in prog[(ks[i - 1] if i else 0):k]]
        step = float(gap[i, 0] - (gap[i - 1, 0] if i else 0.0))
        rows.append({"k": k, "added": ops, "measured_median": float(hm[i, 0]),
                     "model_median": float(mm[i, 0]), "gap": float(gap[i, 0]), "gap_step": step,
                     "gap_counters": dict(zip(PKEYS[1:], gap[i, 1:].tolist()))})
        j0 = ks[i - 1] if i else 0
        kind = ("LOAD after STORE" if any(read_back[j0:k]) else "+".join(sorted(set(ops))) or "END only")
        rows[-1]["kind"] = kind
        o = by_op.setdefault(kind, {"count": 0, "gap": 0.0})
        o["count"] += 1
        o["gap"] += step
    return {"runs_per_prefix": d["runs"], "prefixes": len(ks), "insns": d["insns"],
            "bad_status": sum(p["bad_status"] for p in d["prefixes"].values()),
            "final_gap": float(gap[-1, 0]), "gap_by_instruction": by_op, "rows": rows}


# ------------------------------------------------------------------ report
def fmt(x, nd=0) -> str:
    return f"{x:,.{nd}f}" if isinstance(x, float) else f"{x:,}"


def report(r: dict) -> str:
    s, m = r["session"], r["micro"]
    f = m["fit"]
    L = ["# PULSAR on AWS F2: first numbers from the card (stage 13)", "",
         "Generated by `benchmarks/f2_hw.py` from the raw results in `benchmarks/results/f2_hw/s1/`.",
         f"**Measured on AWS F2 (VU47P)**: {s['instance']}, {s['zone']}, shell {s['shell']}, AFI "
         f"`{s['afi']}` (stage 8c: N = {s['n']}, {s['axi_w']}-bit port, no weight decoder), "
         f"{s['date']}. CL clock {s['clock_mhz']:.4f} MHz against the instance's clock over "
         f"{s['clock_seconds']:.0f} s (nominal 250).", "",
         "Columns: *measured* = counters of the card; *model* = cycle model with the DDR4 timing "
         "fitted to the card in this stage; *assumed* = the same model with the timing assumed "
         "before the session (stages 8 - 12); *XSIM* = simulation of the real DDR4 controller "
         "(stage 8c). Microseconds are cycles at 250 MHz.", "",
         "## 1. Networks", "",
         "| network | runs | wrong outputs | measured cycles min / median / p99 / max | median, µs | "
         "model: set over phases | assumed: set over phases | XSIM |",
         "|---|---|---|---|---|---|---|---|"]
    for name, n in r["networks"].items():
        a = n["measured"]
        L.append(f"| {name} | {fmt(a['runs'])} | {a['wrong_output']} | {fmt(a['min'])} / {fmt(a['p50'])} / "
                 f"{fmt(a['p99'])} / {fmt(a['max'])} | {a['p50'] / 250:,.2f} | "
                 f"{fmt(n['model']['set'][0])} - {fmt(n['model']['set'][1])} | "
                 f"{fmt(n['assumed']['set'][0])} - {fmt(n['assumed']['set'][1])} | "
                 f"{fmt(n['xsim']) if 'xsim' in n else '-'} |")
    L += ["", "Every output was compared with the golden model: all bit-exact. The counters that do "
          "not see the memory are the same in every run and equal to the model:", "",
          "| network | " + " | ".join(EXACT) + " |", "|---|" + "---|" * len(EXACT)]
    for name, n in r["networks"].items():
        cells = []
        for k in EXACT:
            e = n["exact_counters"][k]
            cells.append(f"{fmt(e['model'])} = measured" if e["measured"] == [e["model"]]
                         else f"model {e['model']}, measured {e['measured']}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "How far the models are from the card (the networks were not used in the fit):", "",
          "| network | measured median | model median (diff) | runs inside the model's set | "
          "assumed median (diff) | runs inside the assumed set |", "|---|---|---|---|---|---|"]
    for name, n in r["networks"].items():
        mo, a = n["model"], n["assumed"]
        L.append(f"| {name} | {fmt(n['measured']['p50'])} | {fmt(mo['set_median'])} "
                 f"({mo['median_diff_pct']:+.2f} %) | {100 * mo['inside_share']:.1f} % | "
                 f"{fmt(a['set_median'])} ({a['median_diff_pct']:+.2f} %) | {100 * a['inside_share']:.1f} % |")
    wide = {name: (n["measured"]["max"] - n["measured"]["min"], n["model"]["set"][1] - n["model"]["set"][0])
            for name, n in r["networks"].items()}
    L += ["", "The set is the model at several stall phases, nothing else varied. It is not a pass "
          "criterion on the card: the runs spread over " + ", ".join(
              f"{fmt(a)} cycles ({name}; the set: {fmt(b)})" for name, (a, b) in wide.items())
          + ". The fit was made on micro programs (section 4); it brings the self-test into the set, "
          "and it does not bring MNIST closer than the assumed timing was.",
          "", "## 2. Worst case against the bound", "",
          "| network | measured max | bound, model | bound / measured max | runs above | bound, assumed |",
          "|---|---|---|---|---|---|"]
    for name, n in r["networks"].items():
        mo = n["model"]
        L.append(f"| {name} | {fmt(n['measured']['max'])} | {fmt(mo['bound'])} | "
                 f"{mo['bound_over_measured_max']:.2f} | {mo['above_bound']} | {fmt(n['assumed']['bound'])} |")
    L += ["", "The bound is the cycle model with every burst missing its row and paying a full "
          "stall plus `wc_extra` (ADR-0012, ADR-0021). It is validated by these runs, not proven.", ""]
    soak = r["networks"]["mnist"]["series"].get("soak_mnist")
    if soak:
        L += ["## 3. Stability", "",
              f"MNIST for {soak['seconds'] / 60:.1f} minutes without a pause: {fmt(soak['runs'])} runs over "
              f"{soak['inputs']} test images, {soak['wrong_output']} wrong outputs, {soak['bad_status']} bad "
              f"status words, cycles {fmt(soak['min'])} - {fmt(soak['max'])}. The constant part of the "
              f"memory image (program, weights) was read back {soak['memory_checks']} times: "
              f"{soak['memory_bytes_differ'] + soak['memory_bytes_differ_final_full']} bytes differ.", ""]
    st = m["stall"]
    L += ["## 4. DDR4 timing: assumed and measured", "",
          "| parameter | assumed | measured | how |", "|---|---|---|---|"]
    how = {"rd_latency": "fit, short programs", "b_latency": "fit, short programs",
           "row_miss": "fit, short programs", "miss_serial": "fit, short programs (new in the model)",
           "row_bits": "confirmed by the stride sweep", "banks": "confirmed",
           "t_refi": f"tail of {fmt(st['runs'])} one-burst runs: {st['period']:.1f}",
           "t_rfc": f"same: {st['length']:.1f}", "cmd_refresh": "long LOAD / STORE distributions",
           "rd_cmd": "not measurable from the counters: estimate", "wc_extra": "bound only: kept"}
    for k, why in how.items():
        L.append(f"| `{k}` | {getattr(F2_DDR4_ASSUMED, k)} | {getattr(F2_DDR4, k)} | {why} |")
    e = m["median_error"]
    L += ["", f"Fit: {f['programs']} micro programs shorter than {SHORT} cycles, the most frequent cycle "
          f"count of each (1,000 - 2,000 runs) against the model without the stall. Mean absolute "
          f"error {f['assumed_mean_abs_error']:.1f} cycles with the assumed timing, "
          f"**{f['mean_abs_error']:.1f}** after the fit (max {f['max_abs_error']}; "
          f"{100 * f['within_2']:.0f} % of the programs within 2 cycles, {100 * f['within_5']:.0f} % "
          f"within 5).", "",
          "Medians of all programs with the stall, measured against model (not fitted on medians):", "",
          "| programs | count | model: mean / max abs error | assumed: mean / max abs error |",
          "|---|---|---|---|",
          f"| shorter than {SHORT} cycles | {e['short_model']['programs']} | "
          f"{e['short_model']['mean_abs_pct']:.2f} % / {e['short_model']['max_abs_pct']:.2f} % | "
          f"{e['short_assumed']['mean_abs_pct']:.2f} % / {e['short_assumed']['max_abs_pct']:.2f} % |",
          f"| longer | {e['long_model']['programs']} | "
          f"{e['long_model']['mean_abs_pct']:.2f} % / {e['long_model']['max_abs_pct']:.2f} % | "
          f"{e['long_assumed']['mean_abs_pct']:.2f} % / {e['long_assumed']['max_abs_pct']:.2f} % |", "",
          "## 5. What is not reproducible to the cycle, and why", "",
          "| program | runs | most frequent cycles (share) | within 1 cycle of it | min | max | max - mode |",
          "|---|---|---|---|---|---|---|"]
    for name, t in m["tails"].items():
        L.append(f"| {name} | {fmt(t['runs'])} | {t['mode']} ({100 * t['mode_share']:.1f} %) | "
                 f"{100 * t['within_1_of_mode']:.1f} % | {t['min']} | {t['max']} | {t['max_over_mode']} |")
    d = m["drift_after_40_min"]
    L += ["", "The same program started again gives another count: the stall is not synchronised "
          "with START, and a burst moves by a cycle in the asynchronous crossing between the "
          "250 MHz clock of the CL and the clock of the DDR4 controller. So a hardware run cannot "
          "be predicted to the cycle; the model gives the set of counts over stall phases.", "",
          f"The most frequent count of the {d['programs']} short programs of set 1 after 40 more "
          f"minutes of work: changed by at most {d['max_abs_mode_change']} cycle(s).",
          "Idle time before START (0, 0.1 ms, 1 ms, 10 ms, 100 ms) does not change the most "
          "frequent count: " + "; ".join(
              f"{n} {sorted({g['mode'] for g in v.values()})}" for n, v in m["gaps"].items()) + ".", ""]
    if r.get("prefix"):
        L += ["## 6. Where the networks leave the model", "",
              "The first k instructions of a network (then END) on the card and in the model; "
              "the gap is measured median - model median.", "",
              "| network | prefixes | runs each | gap of the whole program | by last instruction: count, gap it adds |",
              "|---|---|---|---|---|"]
        for name, p in r["prefix"].items():
            ops = "; ".join(f"{o} x{v['count']}: {v['gap']:+.0f}" for o, v in
                            sorted(p["gap_by_instruction"].items(), key=lambda kv: -abs(kv[1]["gap"])))
            L.append(f"| {name} | {p['prefixes']} | {p['runs_per_prefix']} | {p['final_gap']:+.0f} | {ops} |")
        L += ["", "A prefix is run many times in a row with nothing between the runs; in the series of "
              "section 1 the host writes the input through PCIS before every START. The whole program "
              "as a prefix is closer to the model than in those series: " + "; ".join(
                  f"{name} {p['final_gap']:+.0f} against {r['networks'][name]['model']['median_diff']:+.0f}"
                  for name, p in r["prefix"].items() if name in r["networks"]) + " cycles."]
        pr = m["probes"]
        top = sorted(pr["programs"], key=lambda p: -p["diff"])[:12]
        L += ["", "\"LOAD after STORE\": the step adds a LOAD that follows a STORE (a layer reads back what "
              "the previous one stored). Micro programs written after this finding (sets 4 and 5, "
              f"{pr['count']} programs shorter than {SHORT} cycles, not used in the fit): "
              f"{100 * pr['within_5']:.0f} % are within 5 cycles of the model, {pr['over_20']} are more "
              "than 20 cycles above it. The largest:", "",
              "| program | what | measured (mode) | model | difference |", "|---|---|---|---|---|"]
        for p in top:
            L.append(f"| {p['name']} | {p['what']} | {p['measured_mode']} | {p['model']} | {p['diff']:+d} |")
        L += ["", "What the two sets show (observations):", "",
              "- a STORE whose bursts start and end on a 64-byte DDR4 beat, then a LOAD: within 10 "
              "cycles of the model, for 1 to 32 bursts;",
              "- bursts that start 16 bytes into a beat (`un`): the LOAD after them is later by about "
              "6 - 7 cycles per burst, while the STORE alone (`uns`) is on time up to 8 bursts;",
              "- bursts that end inside a beat, 256 bytes apart (`tail2`, `tail3`, `tail6`, `tail7`): "
              "about 16 cycles per burst; with whole beats (`tail8`, `tail12`, `tail16`) nothing;",
              "- not explained: 12 bursts of 160 bytes, 192 bytes apart (`ssld12x10s192`), also end "
              "inside a beat and are on time;",
              "- instructions fetched while a long STORE or LOAD is running (`stnop`, `ldnop`, "
              "`ssnop`) are 20 - 200 cycles late.", "",
              "Hypothesis, not verified: the controller serves reads and writes on one DRAM bus in "
              "turn, and a partly written beat costs it extra time, so a read behind such writes "
              "waits. The model has independent read and write channels. The compiler emits such "
              "STOREs for layer outputs, which is where the networks leave the model. Modelling "
              "this needs no card time: the data is in `s1/micro4`, `s1/micro5`, `s1/prefix_*`.", ""]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="report", choices=["report", "pack", "render"])
    ap.add_argument("src", nargs="?")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--nets", default="selftest,mnist,resnet18")
    args = ap.parse_args()
    if args.cmd == "pack":
        pack(Path(args.src))
        return
    if args.cmd == "render":                      # f2_hw.json -> f2_hw.md, nothing computed
        (OUT / "f2_hw.md").write_text(report(json.loads((OUT / "f2_hw.json").read_text())))
        return
    b = load("bench_mnist")
    session = json.loads((DATA / "session.json").read_text())
    res = {"source": MEASURED, "session": {**session, "afi": b["afi"], "n": b["probe"]["n"],
                                            "axi_w": b["probe"]["axi_w"]},
           "ddr4": {"measured": asdict(F2_DDR4), "assumed": asdict(F2_DDR4_ASSUMED)},
           "micro": micro(args.workers),
           "networks": {n: network(n, args.workers) for n in args.nets.split(",")},
           "prefix": {n: p for n in ("selftest", "mnist") if (p := prefix(n, args.workers))}}
    for n in res["networks"].values():
        if n["model"]["above_bound"] or n["measured"]["wrong_output"]:
            raise AssertionError("a measured run is above the bound or wrong")
    (OUT / "f2_hw.json").write_text(json.dumps(res, indent=1) + "\n")
    (OUT / "f2_hw.md").write_text(report(res))
    print(report(res))


if __name__ == "__main__":
    main()
