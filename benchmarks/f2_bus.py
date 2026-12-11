#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 14, item 1: is the F2 DDR4 a shared command bus? A test on the stage-13 data.

Stage 13 left one effect of the card outside the model: a LOAD after STOREs whose bursts do
not fill whole 64-byte memory words comes late. The hypothesis: reads and writes share one
command path in the order of acceptance, and a partly written word costs that path more
than a full one. ``MemTiming`` has it as four parameters (wr_full, wr_part, wr_cmd,
wq_depth; perf/axi_mem.py). This script fits them and says how much of the effect they
explain. No F2 time: the data are the micro programs of the stage-13 session
(benchmarks/results/f2_hw/s1, sets 4 and 5 were written for this question).

Method, fixed before the fit:
  * measured = the mode of the cycles of a program (the run no stall touched); model = the
    cycle model without the stall, started from the rows the previous run left open.
    Programs longer than one stall period are reported, never fitted or scored.
  * sets 4 and 5 are split by position: every third program is HELD OUT (never seen by the
    fit); the rest, with sets 1 - 3 (what stage 13 fitted the other parameters on), are
    the fit set. Only programs with a STORE can change.
  * baseline = F2_DDR4 as stage 13 left it (writes do not delay reads).
  * verdict on the held-out programs only: "confirmed" needs the summed absolute error at
    most half of the baseline's; otherwise "partly" (better, not by half) or "rejected".
The networks are never fitted: they show whether the fitted bus moves the model towards
the card (measured distributions of stage 13) and give the prediction for the session of
stage 14 (STORE alignment in the compiler, pulsar-f2 --store-align).

  benchmarks/f2_bus.py [--workers N]     -> benchmarks/results/f2_bus.{json,md}
  benchmarks/f2_bus.py render            f2_bus.json -> f2_bus.md (nothing computed)
Heavy (a few thousand passes of the cycle model): the cloud worker, make f2-bus.
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from pulsar.board.session import board_network  # noqa: E402
from pulsar.f2 import calib, cli  # noqa: E402
from pulsar.f2 import spec as S  # noqa: E402
from pulsar.isa.encoding import Store  # noqa: E402
from pulsar.perf.f2 import F2_DDR4, F2_DDR4_BUS  # noqa: E402

OUT = ROOT / "benchmarks" / "results"
DATA = OUT / "f2_hw" / "s1"
SPEC = S.CONFIGS["n16"]                      # the AFI of stage 13
MEASURED = "measured on AWS F2 (VU47P), stage 13"
PARAMS = ("wr_part", "wr_full", "wr_cmd", "wq_depth", "wr_gq")
GROUPS = (4, 1, 2, 8)                        # command machines: 4 = the DDR4 bank groups
STARTS = list(itertools.product((20, 28), (0, 2), (0, 8), (0, 12), (0, 1, 3)))
LONG = F2_DDR4.t_refi - F2_DDR4.t_rfc        # a program this long always meets a stall
NETS = {"selftest": "bench_selftest", "mnist": "bench_mnist"}
PHASES = 32

_TAB: list[tuple] = []                       # (set, Micro, address, measured mode, role)


def load(name: str) -> dict:
    return json.loads(gzip.decompress((DATA / f"{name}.json.gz").read_bytes()))


def table() -> list[tuple]:
    out = []
    for s, name in enumerate(("micro", "micro2", "micro3", "micro4", "micro5"), 1):
        for k, (m, addr, c) in enumerate(calib.micro_table(SPEC, load(name))):
            md = calib.mode(c)
            role = ("long" if md >= LONG else
                    "fixed" if not any(isinstance(i, Store) for i in m.insns) else
                    "holdout" if s >= 4 and k % 3 == 2 else "fit")
            out.append((s, m, addr, md, role))
    return out


def model(i: int, t) -> int:
    _, m, addr, _, _ = _TAB[i]
    return calib.steady_cycles(SPEC, m, addr, t)


def _cost(v: dict, roles=("fit",)) -> float:
    t = replace(calib.no_refresh(F2_DDR4), **v)
    return float(sum(abs(r[3] - model(i, t)) for i, r in enumerate(_TAB) if r[4] in roles))


def _search(job: tuple) -> tuple[dict, float]:
    groups, start = job
    v, err = calib._search(lambda v: _cost({**v, "wr_groups": groups}), dict(zip(PARAMS, start)),
                           PARAMS, steps=(4, 2, 1))
    return {**v, "wr_groups": groups}, err


LAYOUTS = {"": (0, 0), "_beat": (64, 0), "_groups": (64, 4)}     # --store-align


def _net_job(job) -> list[int]:
    name, timing, layout, phases = job
    sb, sg = LAYOUTS[layout]
    sp = replace(SPEC, store_beat=sb, store_groups=sg)
    cm = cli.compile_for(sp, board_network(name, ROOT))
    return calib.network_phases(sp, cm, timing, phases, workers=1).tolist()


def run(workers: int) -> dict:
    global _TAB
    _TAB = table()
    ctx = multiprocessing.get_context("fork")
    jobs = [(g, s) for g in GROUPS for s in STARTS]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=ctx) as pool:
        found = list(pool.map(_search, jobs))
    by_groups = {g: min((f for f in found if f[0]["wr_groups"] == g),
                        key=lambda f: (f[1], tuple(f[0][p] for p in PARAMS))) for g in GROUPS}
    best, err = by_groups[GROUPS[0]]             # the structure is physical, not fitted
    if replace(F2_DDR4, **best) != F2_DDR4_BUS:
        raise AssertionError(f"the fit gives {best}; F2_DDR4_BUS in perf/f2.py says otherwise")
    base = calib.no_refresh(F2_DDR4)
    fitted = replace(base, **best)

    progs = []
    for i, (s, m, addr, md, role) in enumerate(_TAB):
        if role == "fixed":
            continue
        progs.append({"set": s, "name": m.name, "what": m.what, "role": role, "measured": md,
                      "baseline": model(i, base), "bus": model(i, fitted)})
    score = {}
    for role in ("fit", "holdout", "long"):
        p = [x for x in progs if x["role"] == role]
        score[role] = {"programs": len(p),
                       "abs_error_baseline": sum(abs(x["measured"] - x["baseline"]) for x in p),
                       "abs_error_bus": sum(abs(x["measured"] - x["bus"]) for x in p),
                       "max_error_baseline": max(abs(x["measured"] - x["baseline"]) for x in p),
                       "max_error_bus": max(abs(x["measured"] - x["bus"]) for x in p)}
    h = score["holdout"]
    verdict = ("confirmed" if h["abs_error_bus"] <= 0.5 * h["abs_error_baseline"] else
               "partly" if h["abs_error_bus"] < h["abs_error_baseline"] else "rejected")

    # networks: never fitted
    full = replace(F2_DDR4, **best)
    jobs = [(n, t, lay, PHASES) for n in NETS for t in (F2_DDR4, full) for lay in LAYOUTS]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=ctx) as pool:
        res = list(pool.map(_net_job, jobs))
    nets = {}
    for (n, t, lay, _), cyc in zip(jobs, res):
        c = np.asarray(cyc)
        d = nets.setdefault(n, {})
        if "measured" not in d:
            meas = np.asarray(load(NETS[n])["counters"]["cycles"])
            d["measured"] = {"source": MEASURED, "runs": int(meas.size), "min": int(meas.min()),
                             "median": float(np.median(meas)), "max": int(meas.max())}
        key = ("bus" if t is full else "baseline") + lay
        d[key] = {"phases": int(c.size), "min": int(c.min()), "median": float(np.median(c)),
                  "max": int(c.max())}
    groups = [{"wr_groups": g, "params": by_groups[g][0], "fit_abs_error": by_groups[g][1],
               "holdout_abs_error": _cost(by_groups[g][0], ("holdout",))} for g in GROUPS]
    return {"source": MEASURED, "config": SPEC.name, "params": best, "starts": len(STARTS),
            "fit_abs_error": err, "groups": groups,
            "all_fits": [{"params": f[0], "abs_error": f[1]} for f in found],
            "score": score, "verdict": verdict, "programs": progs, "networks": nets}


def report(r: dict) -> str:
    p, sc = r["params"], r["score"]
    out = ["# F2 DDR4: reads behind writes on one command path (stage 14, item 1)", "",
           "Made by `benchmarks/f2_bus.py` (`make f2-bus`); nothing here was run on a card in "
           "stage 14.", "",
           f"* **Measured**: the micro programs of the stage-13 session ({r['source']}), the "
           "mode of the cycles of every program.",
           "* **Model**: the cycle model without the stall. *Baseline* = `F2_DDR4` of stage "
           "13; *bus* = the same with a shared command path, fitted here.",
           f"* Fitted on {sc['fit']['programs']} programs, scored on "
           f"{sc['holdout']['programs']} held-out programs of sets 4 and 5 the fit never saw.",
           "", "## Fitted parameters", "",
           "| parameter | value | meaning |", "|---|---:|---|",
           f"| `wr_groups` | {p['wr_groups']} | command machines, word index modulo this (set, not "
           "fitted: the DDR4 bank groups) |",
           f"| `wr_part` | {p['wr_part']} | cycles a machine is busy with a partly written 64-byte word |",
           f"| `wr_full` | {p['wr_full']} | the same for a fully written word |",
           f"| `wr_gq` | {p['wr_gq']} | words a machine holds besides the one it works on |",
           f"| `wr_cmd` | {p['wr_cmd']} | cycles from a W beat to its command, at the earliest |",
           f"| `wq_depth` | {p['wq_depth']} | W beats that may wait to be taken (0 = no limit) |", "",
           f"{r['starts']} starting points of the search; the best fit set error is "
           f"{r['fit_abs_error']:.0f} cycles.", "",
           "The number of machines is a structure, checked by fitting the others for each:", "",
           "| machines | fit set error | held-out error | `wr_part` | `wr_full` | `wr_gq` | `wr_cmd` | `wq_depth` |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|",
           *[f"| {g['wr_groups']} | {g['fit_abs_error']:,.0f} | {g['holdout_abs_error']:,.0f} | "
             + " | ".join(str(g["params"][k]) for k in ("wr_part", "wr_full", "wr_gq", "wr_cmd", "wq_depth")) + " |"
             for g in r["groups"]], "",
           "## Error of the model, cycles summed over the programs", "",
           "| programs | count | baseline | bus | largest, baseline | largest, bus |",
           "|---|---:|---:|---:|---:|---:|"]
    names = {"fit": "fit set", "holdout": "**held out**", "long": "longer than a stall period (not scored)"}
    for k in ("fit", "holdout", "long"):
        s = sc[k]
        out.append(f"| {names[k]} | {s['programs']} | {s['abs_error_baseline']:,} | {s['abs_error_bus']:,} | "
                   f"{s['max_error_baseline']:,} | {s['max_error_bus']:,} |")
    words = {"confirmed": "**confirmed**: the held-out error is at most half of the baseline's",
             "partly": "**partly confirmed**: the held-out error is lower, but not by half",
             "rejected": "**rejected**: the held-out error is not lower"}
    out += ["", f"Verdict by the rule fixed before the fit: {words[r['verdict']]}.", "",
            "## Networks (never fitted)", "",
            "Model over 32 stall phases against the measured runs of stage 13. The last rows "
            "are **predictions** for the compiler option of stage 14, to be measured on the "
            "card: *beat* = every STORE segment starts on a 64-byte word (`--store-align "
            "beat`); *groups* = also an odd number of words between the lines, so the partly "
            "written last words go to different bank groups (`--store-align groups`).", "",
            "| network | | min | median | max |", "|---|---|---:|---:|---:|"]
    rows = (("measured", "measured"), ("baseline", "model, baseline"), ("bus", "model, bus"),
            ("baseline_beat", "prediction, baseline, beat"), ("bus_beat", "prediction, bus, beat"),
            ("baseline_groups", "prediction, baseline, groups"), ("bus_groups", "prediction, bus, groups"))
    for n, d in r["networks"].items():
        for k, label in rows:
            out.append(f"| {n} | {label} | {d[k]['min']:,} | {d[k]['median']:,.0f} | {d[k]['max']:,} |")
    out += ["", "## Every program a STORE can change", "",
            "| set | program | role | measured | baseline | bus | error, baseline | error, bus |",
            "|---:|---|---|---:|---:|---:|---:|---:|"]
    for x in r["programs"]:
        out.append(f"| {x['set']} | `{x['name']}` | {x['role']} | {x['measured']:,} | {x['baseline']:,} | "
                   f"{x['bus']:,} | {x['measured'] - x['baseline']:+,} | {x['measured'] - x['bus']:+,} |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="report", choices=["report", "render"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    if args.cmd == "report":
        (OUT / "f2_bus.json").write_text(json.dumps(run(args.workers), indent=1) + "\n")
    text = report(json.loads((OUT / "f2_bus.json").read_text()))
    (OUT / "f2_bus.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
