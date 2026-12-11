#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Determinism on hardware (stage 14): the same network, the same bitstream, two memories.

  benchmarks/f2_det.py pack build/f2/hw/s2
      raw results of the F2 session -> benchmarks/results/f2_hw/s2/*.json.gz (committed)
  benchmarks/f2_det.py [--workers N]
      -> benchmarks/results/f2_det.{json,md}, docs/img/f2_determinism.{en,ru}.svg
  benchmarks/f2_det.py render
      f2_det.json -> the .md and the figures again (nothing computed)

Every number has its source: *measured* = counters and port probes of the card (AWS F2,
VU47P; AFI of stage 14 with the on-chip memory, the DDR4 and the weight decoder v2 in one
bitstream, the memory chosen by a register); *model* = the cycle model. For the on-chip
memory the model is exact: one number per program, and the criterion of the stage is that
every measured run equals it. For the DDR4 the model is a set over stall phases (stage 13)
and, with the shared command path of benchmarks/f2_bus.py, a second set.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from pulsar.board.session import board_network  # noqa: E402
from pulsar.compiler.predict import predict  # noqa: E402
from pulsar.f2 import calib, cli  # noqa: E402
from pulsar.f2 import spec as S  # noqa: E402
from pulsar.perf.f2 import F2_DDR4_BUS  # noqa: E402

OUT = ROOT / "benchmarks" / "results"
DATA = OUT / "f2_hw" / "s2"
IMG = ROOT / "docs" / "img"
MEASURED = "measured on AWS F2 (VU47P)"
PHASES = 32
BIN = 10                                    # cycles per bar of the figure
FIGURE = ("sram_mnist", "ddr_mnist")        # the two series of the figure


def pack(src: Path) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.json")):
        d = json.loads(f.read_text())
        if isinstance(d, dict):
            d.pop("host", None)             # the instance's private host name
        raw = json.dumps(d, separators=(",", ":")).encode()
        with open(DATA / (f.name + ".gz"), "wb") as out, \
                gzip.GzipFile(fileobj=out, mode="wb", mtime=0, compresslevel=9) as z:
            z.write(raw)
        print(f"{f.name}: {len(raw) >> 10} KiB -> {(DATA / (f.name + '.gz')).stat().st_size >> 10} KiB")
    for f in sorted((src / "logs").glob("*.log")):
        with open(DATA / (f.name + ".gz"), "wb") as out, \
                gzip.GzipFile(fileobj=out, mode="wb", mtime=0, compresslevel=9) as z:
            z.write(f.read_bytes().replace(str(ROOT).encode(), b"."))   # no home directory of the laptop


def load(name: str) -> dict:
    return json.loads(gzip.decompress((DATA / f"{name}.json.gz").read_bytes()))


def hist_of(d: dict) -> dict[int, int]:
    if "hist" in d:
        return {int(v): int(c) for v, c in d["hist"]["cycles"]}
    v, c = np.unique(np.asarray(d["counters"]["cycles"]), return_counts=True)
    return dict(zip(v.tolist(), c.tolist()))


def _stats(h: dict[int, int]) -> dict:
    v = np.array(sorted(h))
    c = np.array([h[int(x)] for x in v])
    cum = np.cumsum(c)
    med = int(v[min(np.searchsorted(cum, 0.5 * cum[-1]), len(v) - 1)])
    return {"runs": int(cum[-1]), "distinct": int(v.size), "min": int(v[0]), "median": med,
            "max": int(v[-1]), "mode": int(v[c.argmax()]), "mode_share": float(c.max() / cum[-1])}


def _phase(job) -> tuple[int, dict]:
    sp, cm, timing = job
    r = predict(cm, sp.path(timing, probe=S.PortProbe()))
    return r.total_cycles, dict(r.sim.mem.probe.v)


def model_phases(sp, cm, timing, phases: int, workers: int) -> tuple[np.ndarray, dict]:
    """Model cycles and port registers of a network over evenly spaced refresh phases."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(sp, cm, calib.with_phase(timing, p)) for p in cli._phases(timing.t_refi, phases)]
    with ProcessPoolExecutor(max_workers=min(len(jobs), workers),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        res = list(pool.map(_phase, jobs))
    return np.asarray([c for c, _ in res]), {k: float(np.median([v[k] for _, v in res])) for k in S.PROBE}


def series(name: str, workers: int) -> dict:
    d = load(name)
    sp = S.CONFIGS[d["config"]]
    sp = replace(sp, store_beat=d.get("store_beat", 0), store_groups=d.get("store_groups", 0))
    if d.get("memory") == S.MEM_SRAM:
        sp = sp.on_sram()
    wf = d.get("wfmt", "INT8")
    cm = cli.compile_for(sp, cli.network_for(sp, d["net"], "" if wf == "INT8" else wf))
    h = hist_of(d)
    wrong = d["wrong_output"] if isinstance(d["wrong_output"], int) else len(d["wrong_output"])
    bad = d["bad_status"] if isinstance(d["bad_status"], int) else len(d["bad_status"])
    out = {"name": name, "kind": d["kind"], "net": d["net"], "memory": sp.memory, "wfmt": wf,
           "store_beat": sp.store_beat, "store_groups": sp.store_groups, "afi": d.get("afi"),
           "when_utc": d["when_utc"], "wrong_output": wrong, "bad_status": bad,
           "golden_correct": d.get("golden_correct"), "golden_inputs": d.get("golden_inputs"),
           "insns": len(cm.program) - 1, "image_bytes": int(cm.dram.top),
           "measured": {"source": MEASURED, **_stats(h)}, "hist": [[v, h[v]] for v in sorted(h)]}
    if d["kind"] == "soak":
        out["seconds"] = d["seconds"]
        out["memory_checks"] = d.get("memory_checks")
        out["memory_bytes_differ"] = d.get("memory_bytes_differ")
    pr = d.get("probes")
    if sp.memory == S.MEM_SRAM:
        want = predict(cm, sp.path(probe=S.PortProbe()))
        out["model"] = {"cycles": want.total_cycles, "exact": True}
        out["cycle_exact"] = out["measured"]["min"] == out["measured"]["max"] == want.total_cycles
        if "counters" in d:
            out["counters"] = {k: {"measured": sorted(set(v)), "model": want.sim.counters[k]}
                               for k, v in d["counters"].items()}
            out["counters_exact"] = all(c["measured"] == [c["model"]] for c in out["counters"].values())
        if pr:
            out["probes"] = {k: {"measured": sorted(set(pr["sram"][k])), "model": want.sim.mem.probe.v[k]}
                             for k in S.PROBE}
            out["probes_exact"] = all(p["measured"] == [p["model"]] for p in out["probes"].values())
            out["other_port_silent"] = all(set(pr["ddr"][k]) == {0} for k in S.PROBE)
            out["sram_qfull"] = bool(pr["sram_qfull"])
    else:
        sets = {"stage13": sp.mem, "bus": F2_DDR4_BUS}
        out["model"] = {}
        for label, timing in sets.items():
            c, mp = model_phases(sp, cm, timing, 8 if d["net"] == "resnet18" else PHASES, workers)
            lo, hi = int(c.min()), int(c.max())
            out["model"][label] = {"phases": int(c.size), "min": lo, "median": float(np.median(c)), "max": hi,
                                   "probes": mp,
                                   "inside_share": sum(n for v, n in h.items() if lo <= v <= hi) / out["measured"]["runs"]}
        b = cli.bounds(sp, cm, 2, workers)
        out["model"]["ideal"], out["model"]["bound"] = b["ideal"], b["bound"]
        out["above_bound"] = sum(n for v, n in h.items() if v > b["bound"])
        if pr:
            a = {k: np.asarray(pr["ddr"][k]) for k in S.PROBE}
            out["probes"] = {k: {"min": int(v.min()), "median": float(np.median(v)), "max": int(v.max()),
                                 "distinct": int(np.unique(v).size)} for k, v in a.items()}
            out["other_port_silent"] = all(set(pr["sram"][k]) == {0} for k in S.PROBE)
    return out


def run(workers: int) -> dict:
    session = json.loads((DATA / "session.json").read_text())
    names = sorted(f.name[:-8] for f in DATA.glob("*.json.gz"))
    names = [n for n in names if load(n).get("kind") in ("bench", "soak")]
    res = {"source": MEASURED, "session": session,
           "series": {n: series(n, workers) for n in names}}
    sram = [s for s in res["series"].values() if s["memory"] == S.MEM_SRAM]
    res["verdict"] = {
        "sram_series": len(sram), "sram_runs": sum(s["measured"]["runs"] for s in sram),
        "cycle_exact": all(s["cycle_exact"] for s in sram),
        "wrong_outputs": sum(s["wrong_output"] for s in res["series"].values()),
        "counters_exact": all(s.get("counters_exact", True) for s in sram),
        "probes_exact": all(s.get("probes_exact", True) for s in sram)}
    return res


# ------------------------------------------------------------------ report
def _n(x, nd=0) -> str:
    return f"{x:,.{nd}f}"


def report(r: dict) -> str:
    s, v, se = r["session"], r["verdict"], r["series"]
    out = ["# Determinism on hardware: on-chip memory against DDR4 (stage 14)", "",
           "Generated by `benchmarks/f2_det.py` from the raw results in "
           "`benchmarks/results/f2_hw/s2/`.",
           f"**Measured on AWS F2 (VU47P)**: {s['instance']}, {s['zone']}, AFI `{s['afi']}` "
           f"(configuration `{s['config']}`: N = 16, weight decoder v2, 1 MiB of UltraRAM and the "
           f"DDR4 behind one register, port probes), {s['date']}. One bitstream for every row: "
           "the memory is switched by `MEM_SEL`, nothing else changes.", "",
           "## 1. The criterion", "",
           f"On-chip memory: **{_n(v['sram_runs'])} runs in {v['sram_series']} series, "
           + ("every run of a series takes the same number of cycles and it equals the model**"
              if v["cycle_exact"] else "NOT cycle-exact**") + f". Wrong outputs in the session: {v['wrong_outputs']}.", "",
           "| series | memory | weights | runs | wrong | distinct cycle counts | min | median | max | model |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for n, x in se.items():
        m = x["measured"]
        if x["memory"] == S.MEM_SRAM:
            mod = f"{_n(x['model']['cycles'])} exact: " + ("**equal in every run**" if x["cycle_exact"] else "**DIFFERENT**")
        else:
            a = x["model"]["stage13"]
            mod = f"set {_n(a['min'])} - {_n(a['max'])} ({100 * a['inside_share']:.1f} % inside)"
            if "bus" in x["model"]:
                b = x["model"]["bus"]
                mod += f"; with the command path {_n(b['min'])} - {_n(b['max'])} ({100 * b['inside_share']:.1f} %)"
        lay = {(0, 0): "", (64, 0): ", layout beat", (64, 4): ", layout groups"}[(x["store_beat"], x["store_groups"])]
        out.append(f"| `{n}` | {x['memory']}{lay} | {x['wfmt']} | {_n(m['runs'])} | {x['wrong_output']} | "
                   f"{_n(m['distinct'])} | {_n(m['min'])} | {_n(m['median'])} | {_n(m['max'])} | {mod} |")
    dd = [x for x in se.values() if x["memory"] == S.MEM_DDR4]
    out += ["", "Cycles are PULSAR's own counter (START to DONE) at 250 MHz; 1 cycle = 4 ns. \"Set\": the "
            "DDR4 model of stage 13 over stall phases; \"with the command path\": the same with the shared "
            "command path of [f2_bus.md](f2_bus.md), fitted on stage-13 micro programs only. Neither set is "
            "a pass criterion. The guaranteed bound of the DDR4 series (" +
            ", ".join(f"`{x['name']}` {_n(x['model']['bound'])}" for x in dd) +
            f"): {sum(x['above_bound'] for x in dd)} runs above it.", ""]
    ex = [x for x in se.values() if x["memory"] == S.MEM_SRAM and "probes" in x]
    if ex:
        x = ex[0] if "sram_mnist" not in se else se["sram_mnist"]
        out += [f"## 2. On-chip memory: every counter and every port register (`{x['name']}`)", "",
                "| register | measured, every run | model |", "|---|---:|---:|"]
        for k, c in x.get("counters", {}).items():
            out.append(f"| counter `{k}` | {', '.join(_n(a) for a in c['measured'])} | {_n(c['model'])} |")
        for k, c in x["probes"].items():
            out.append(f"| port `{k}` | {', '.join(_n(a) for a in c['measured'])} | {_n(c['model'])} |")
        out += ["", "The DDR4 port during these runs: "
                + ("no request at all (all 16 of its registers read 0 in every run)."
                   if all(y.get("other_port_silent") for y in ex) else "**ACTIVE**") , ""]
    dd = [x for x in se.values() if x["memory"] == S.MEM_DDR4 and "probes" in x]
    if dd:
        x = se.get("ddr_mnist", dd[0])
        ma, mb = x["model"]["stage13"]["probes"], x["model"]["bus"]["probes"]
        out += [f"## 3. DDR4: where the cycles move (`{x['name']}`, the port registers over the runs)", "",
                "| register | min | median | max | distinct values | model of stage 13, median | with the command path, median |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for k, c in x["probes"].items():
            out.append(f"| `{k}` | {_n(c['min'])} | {_n(c['median'])} | {_n(c['max'])} | {_n(c['distinct'])} | "
                       f"{_n(ma[k])} | {_n(mb[k])} |")
        out += ["", "`ar`, `r`, `aw`, `w`, `b`: requests and beats (the same in every run); `t_*`: cycle "
                "of the first / last event; `*_stall`, `r_wait`, `r_gap`, `w_busy`: cycles the port waited. "
                f"Model columns: the median over {x['model']['stage13']['phases']} stall phases. The command-path "
                "model gets the run's length right and puts the wait in the wrong place: it holds the write "
                "beats (`w_stall`), the card lets them in and makes the next reads wait (`r_gap`).", ""]
    lay = [(k, t) for k, t in (("ddr_mnist", "as in stages 8 - 13"), ("ddr_mnist_beat", "`--store-align beat`"),
                               ("ddr_mnist_groups", "`--store-align groups`")) if k in se]
    if len(lay) == 3:
        base = se["ddr_mnist"]["measured"]["median"]
        out += ["## 4. DDR4: the compiler layouts of STORE segments", "",
                "Prediction = the model with the command path (`F2_DDR4_BUS`, fitted on the stage-13 micro "
                "programs only), made before the session; measured = this session, same card, same AFI.", "",
                "| layout | LOAD beats | STORE beats | measured min / median / max | against the default layout | "
                "predicted min / median / max | prediction error at the median |",
                "|---|---:|---:|---|---:|---|---:|"]
        for k, t in lay:
            x = se[k]
            m, b = x["measured"], x["model"]["bus"]
            out.append(f"| {t} | {_n(x['probes']['r']['median'])} | {_n(x['probes']['w']['median'])} | "
                       f"{_n(m['min'])} / {_n(m['median'])} / {_n(m['max'])} | {m['median'] - base:+,} | "
                       f"{_n(b['min'])} / {_n(b['median'])} / {_n(b['max'])} | {b['median'] - m['median']:+,.0f} |")
        out += ["", "`w_stall` (cycles a write beat waited for the controller), median: "
                + ", ".join(f"{t} {_n(se[k]['probes']['w_stall']['median'])}" for k, t in lay) + ".", ""]
    if "minutes" in s:
        out += ["## 5. The session", "",
                f"{s['instance']} in {s['zone']}, {s['minutes']} minutes, ${s['cost_usd']:.2f} "
                f"(${s['usd_per_hour']}/h, with the disk and the address); CL clock measured against the host clock: "
                f"{s['clock_mhz']} MHz; shell {s['shell']}. The instance was terminated after the session.", ""]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ figure
TEXT = {
    "en": {"title": "MNIST on AWS F2: cycles per inference, {n} runs each",
           "ddr": "through DDR4: {d} different cycle counts, {a} - {b}",
           "sram": "SRAM-only (memory on the chip): 1 cycle count, {a} = the model, in every run",
           "x": "cycles from START to DONE (250 MHz)", "y": "runs",
           "foot": "measured on AWS F2 (VU47P), AFI {afi}, one bitstream, memory chosen by a register"},
    "ru": {"title": "MNIST на AWS F2: тактов на один прогон, по {n} прогонов",
           "ddr": "через DDR4: {d} разных значений, {a} - {b}",
           "sram": "SRAM-only (память на кристалле): одно значение, {a} = модель, в каждом прогоне",
           "x": "тактов от START до DONE (250 МГц)", "y": "прогонов",
           "foot": "измерено на AWS F2 (VU47P), AFI {afi}, один битстрим, память выбирается регистром"},
}


def bins(h: list, lo: int, hi: int) -> list[int]:
    out = [0] * ((hi - lo) // BIN)
    for v, c in h:
        out[(v - lo) // BIN] += c
    return out


def figure_range(a: dict, b: dict) -> tuple[int, int]:
    lo = min(a["measured"]["min"], b["measured"]["min"])
    hi = max(a["measured"]["max"], b["measured"]["max"])
    lo = (lo - 6 * BIN) // 100 * 100
    return lo, lo + -(-(hi + 6 * BIN - lo) // 100) * 100


def figure(r: dict, lang: str) -> str:
    sr, dd = (r["series"][k] for k in FIGURE)
    tx = TEXT[lang]
    lo, hi = figure_range(sr, dd)
    W, PH, L, R = 760, 120, 64, 16
    ink, muted, grid, bg = "#1f1d1a", "#6b6660", "#e4e0d8", "#fbfaf7"
    sp = " " if lang == "ru" else ","
    num = lambda v: f"{v:,}".replace(",", sp)          # noqa: E731
    X = lambda v: L + (W - L - R) * (v - lo) / (hi - lo)   # noqa: E731
    g = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} 426" font-family="system-ui, -apple-system, '
         f'Segoe UI, Roboto, sans-serif" role="img" aria-label="{tx["title"].format(n=num(sr["measured"]["runs"]))}">',
         f'<rect width="{W}" height="426" rx="10" fill="{bg}"/>',
         f'<text x="{L}" y="28" font-size="15" font-weight="600" fill="{ink}">'
         f'{tx["title"].format(n=num(sr["measured"]["runs"]))}</text>']
    panels = ((dd, "#3a6cb0", tx["ddr"].format(d=num(dd["measured"]["distinct"]), a=num(dd["measured"]["min"]),
                                                b=num(dd["measured"]["max"])), 72),
              (sr, "#bf5530", tx["sram"].format(a=num(sr["measured"]["min"])), 244))
    for x, color, label, top in panels:
        b = bins(x["hist"], lo, hi)
        m = max(b)
        base = top + PH
        g.append(f'<rect x="{L}" y="{top - 22}" width="10" height="10" rx="2" fill="{color}"/>')
        g.append(f'<text x="{L + 16}" y="{top - 13}" font-size="12.5" fill="{ink}">{label}</text>')
        g.append(f'<text x="{L - 8}" y="{top - 13}" font-size="11" text-anchor="end" fill="{muted}">{tx["y"]}</text>')
        for k in (0, 0.5, 1):
            y = base - PH * k
            g.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="{grid}"/>')
            g.append(f'<text x="{L - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{muted}">{num(round(m * k))}</text>')
        bw = (W - L - R) / len(b)
        for i, c in enumerate(b):
            if c:
                hgt = max(PH * c / m, 1.5)
                g.append(f'<rect x="{L + i * bw + 0.3:.2f}" y="{base - hgt:.2f}" width="{max(bw - 0.6, 1.2):.2f}" '
                         f'height="{hgt:.2f}" rx="1" fill="{color}"/>')
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{base}" y2="{base}" stroke="{muted}"/>')
        for v in range(lo, hi + 1, 100 if hi - lo <= 1200 else 500):
            if (v - lo) % (200 if hi - lo <= 1200 else 500) == 0:
                g.append(f'<text x="{X(v):.1f}" y="{base + 15}" font-size="11" text-anchor="middle" fill="{muted}">{num(v)}</text>')
    g.append(f'<text x="{W - R}" y="398" font-size="11.5" text-anchor="end" fill="{ink}">{tx["x"]}</text>')
    g.append(f'<text x="{L}" y="415" font-size="11" fill="{muted}">{tx["foot"].format(afi=r["session"]["afi"])}</text>')
    g.append("</svg>")
    return "\n".join(g) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="report", choices=["report", "pack", "render"])
    ap.add_argument("src", nargs="?")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    if args.cmd == "pack":
        pack(Path(args.src))
        return
    if args.cmd == "report":
        res = run(args.workers)
        if not res["verdict"]["cycle_exact"] or res["verdict"]["wrong_outputs"]:
            print("NOTE: the on-chip memory is NOT cycle-exact in this session, or an output is wrong")
        (OUT / "f2_det.json").write_text(json.dumps(res, indent=1) + "\n")
    r = json.loads((OUT / "f2_det.json").read_text())
    (OUT / "f2_det.md").write_text(report(r))
    if all(k in r["series"] for k in FIGURE):
        IMG.mkdir(parents=True, exist_ok=True)
        for lang in TEXT:
            (IMG / f"f2_determinism.{lang}.svg").write_text(figure(r, lang))
    print(report(r))


if __name__ == "__main__":
    main()
