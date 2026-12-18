#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 19 (ADR-0031): PULSAR against a GPU — one answer under any load, the spread of the
token time.

  benchmarks/gpu_vs_pulsar.py pack --session NAME
      build/gpu/hw/NAME (pulled by scripts/gpu_run.sh: raw results, logs, evidence, the
      SHA256SUMS made on the instance) -> benchmarks/results/gpu_hw/NAME/: every file kept,
      JSON gzipped (deterministic), the instance's SHA256SUMS checked first and kept as
      SHA256SUMS.instance, a new SHA256SUMS of what is stored
  benchmarks/gpu_vs_pulsar.py report --session NAME
      -> benchmarks/results/gpu_vs_pulsar.{json,md} and gpu_vs_pulsar{,.ru}.svg

GPU numbers: measured on the GPU named in env.json. PULSAR numbers: measured on AWS F2
(VU47P), session s4 (benchmarks/results/f2_llm.json): there the GPU is faster per token, and
the comparison is about predictability, not speed.

  benchmarks/gpu_vs_pulsar.py report --session NAME --pulsar s6b
      stage 22 (ADR-0032): the same GPU data against a later F2 session ->
      gpu_vs_pulsar_s6b.{json,md} and figures, with the speed on stories15M at batch 1 and
      the GPU's total throughput over a batch, both as measured
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
F2 = RES / "f2_llm.json"
MODES = ("fp32", "bf16", "int8")
QS = (50, 99, 99.9)
COLORS = {"sram": "#1baf7a", "ddr4": "#2a78d6", "gpu": "#eb6834", "gpu_load": "#8a5cd0"}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pack(session: str) -> Path:
    src = ROOT / "build" / "gpu" / "hw" / session
    dst = RES / "gpu_hw" / session
    sums = src / "SHA256SUMS"
    assert sums.exists(), f"{sums}: pull the session first (scripts/gpu_run.sh pull)"
    bad = []
    for line in sums.read_text().splitlines():
        h, name = line.split(maxsplit=1)
        if sha256(src / name.lstrip("*")) != h:
            bad.append(name)
    assert not bad, f"files differ from the instance's SHA256SUMS: {bad}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in sorted(src.rglob("*")):
        if not f.is_file() or f.name == "SHA256SUMS":
            continue
        rel = f.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix == ".json" and f.parent == src:
            with open(out.with_name(f.name + ".gz"), "wb") as o:
                with gzip.GzipFile(filename="", mode="wb", fileobj=o, mtime=0) as g:
                    g.write(f.read_bytes())
        else:
            shutil.copy2(f, out)
    shutil.copy2(sums, dst / "SHA256SUMS.instance")
    files = sorted(p for p in dst.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (dst / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(dst)}\n" for p in files))
    print(f"{dst}: {len(files)} files; the instance's SHA256SUMS ({len(sums.read_text().splitlines())} files) match")
    return dst


def _raw(d: Path, name: str):
    for p in (d / f"{name}.json.gz", d / f"{name}.json"):
        if p.exists():
            b = p.read_bytes()
            return json.loads(gzip.decompress(b) if p.suffix == ".gz" else b)
    return None


def pct(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    return {"n": int(x.size), "p50": float(np.percentile(x, 50)), "p99": float(np.percentile(x, 99)),
            "p99_9": float(np.percentile(x, 99.9)), "max": float(x.max()), "min": float(x.min())}


def gpu_groups(runs: list) -> list:
    """Per (batch, load): runs, token and logit matches with batch 1, step times. The batch-1
    group leaves out the reference itself (repeat 0, no load), which equals itself."""
    keys = sorted({(r["batch"], r["load"]) for r in runs}, key=lambda k: (k[1], k[0]))
    out = []
    for b, load in keys:
        g = [r for r in runs if r["batch"] == b and r["load"] == load and not (b == 1 and not load and r["rep"] == 0)]
        if not g:
            continue
        ftd = [r["first_token_diff"] for r in g if r["first_token_diff"] is not None]
        fld = [r["first_logit_diff"] for r in g if r.get("first_logit_diff") is not None]
        ms = np.concatenate([np.asarray(r["step_ms"], float) for r in g])
        # steady: without step 0 of every run and without the first run of the group (warm-up)
        steady = np.concatenate([np.asarray(r["step_ms"][1:], float) for r in g[1:]] or [ms])
        slow0 = [r["step_ms"][0] for r in g]
        out.append({"batch": b, "load": load, "runs": len(g), "prompts": len({r["prompt"] for r in g}),
                    "tokens_equal": sum(r["tokens_equal_ref"] for r in g),
                    "logits_equal": sum(r["logits_equal_ref"] for r in g),
                    "first_token_diff_min": min(ftd) if ftd else None,
                    "first_token_diff_max": max(ftd) if ftd else None,
                    "first_logit_diff_min": min(fld) if fld else None,
                    "max_abs_diff": max(max(r["max_abs_diff"]) for r in g),
                    "step_ms": pct(ms), "step_ms_steady": pct(steady),
                    "step0_ms": {"min": float(min(slow0)), "max": float(max(slow0))},
                    "first_run_step0_ms": float(g[0]["step_ms"][0])})
    return out


def dependence(runs: list) -> dict:
    """What the logits of a prompt depend on: distinct logit-hash sequences per (batch size,
    prompt) over all runs of it (different neighbours, rows, with and without load), and
    whether the background load alone ever changed them."""
    import collections
    by, bl = collections.defaultdict(set), collections.defaultdict(lambda: collections.defaultdict(set))
    for r in runs:
        h = tuple(r["logit_sha256"])
        by[(r["batch"], r["prompt"])].add(h)
        bl[(r["batch"], r["prompt"])][r["load"]].add(h)
    sizes = sorted({b for b, _ in by})
    per = {str(b): max(len(by[(b, k)]) for bb, k in by if bb == b) for b in sizes}
    runs_per = {str(b): sum(1 for r in runs if r["batch"] == b) // len({k for bb, k in by if bb == b}) for b in sizes}
    pairs = [(bk, v) for bk, v in bl.items() if True in v and False in v and len(v[False]) == 1]
    load_alone = any(v[True] != v[False] for _, v in pairs)
    load_scope = sorted({b for (b, _), _ in pairs})       # batch sizes where load could be told apart
    prompts = sorted({k for _, k in by})
    across = max(len(set().union(*[by[(b, k)] for b in sizes])) for k in prompts)
    return {"max_distinct_per_batch_size": per, "runs_per_prompt": runs_per,
            "distinct_across_batch_sizes": across, "batch_sizes": len(sizes),
            "load_alone_changed_logits": load_alone, "load_checked_at_batch": load_scope,
            "neighbours_matter": any(v > 1 for b, v in per.items() if b != "1")}


def pulsar_series(f2: dict) -> dict:
    out = {}
    for key, name in (("sram", "sram_llm_repeat"), ("ddr4", "ddr_llm_repeat")):
        x = f2["series"][name]
        c = np.repeat([h[0] for h in x["hist"]], [h[1] for h in x["hist"]])
        mhz = x["clock_mhz"]
        out[key] = {"series": name, "token_runs": int(c.size), "cycles_distinct": x["cycles"]["distinct"],
                    "cycles_min": int(c.min()), "cycles_max": int(c.max()), "clock_mhz": mhz,
                    "ms": pct(c / (mhz * 1e3)), "wrong": x["wrong"],
                    "hist": x["hist"]}
    return out


def lab_hist(rep: dict, gpu_ms: dict, n: int = 48) -> dict:
    """Counts of the four series on one set of log-spaced ms bins (for the Lab's two charts)."""
    ps = rep["pulsar"]["series"]
    f2 = {k: (np.array([h[0] / (v["clock_mhz"] * 1e3) for h in v["hist"]]), np.array([h[1] for h in v["hist"]]))
          for k, v in ps.items()}
    vals = [x for x, _ in f2.values()] + list(gpu_ms.values())
    lo, hi = min(v.min() for v in vals) / 1.05, max(v.max() for v in vals) * 1.05
    e = np.geomspace(lo, hi, n + 1)
    out = {"edges_ms": [round(float(x), 4) for x in e], "series": {}}
    for k, (x, w) in f2.items():
        out["series"][k] = np.histogram(x, e, weights=w)[0].astype(int).tolist()
    for k, x in gpu_ms.items():
        out["series"]["gpu_" + k] = np.histogram(x, e)[0].astype(int).tolist()
    return out


def figure(rep: dict, gpu_ms: dict, lang: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["svg.fonttype"] = "none"
    T = {"en": {"x": "time per token, ms (log scale, the same for both panels)", "y": "tokens (log scale)",
                "f2": f"PULSAR, {rep.get('model', 'stories15M')} — measured on AWS F2 (VU47P), session {rep['pulsar']['session']}",
                "gpu": f"GPU, {rep.get('model', 'stories15M')} {rep['figure_mode']} — measured on GPU {rep['gpu']['name']}",
                "sram": "on-chip memory", "ddr4": "through the DDR4", "b1": "batch 1", "b1l": "batch 1, another process loading the GPU"},
         "ru": {"x": "время на токен, мс (логарифмическая шкала, одна для обеих панелей)", "y": "токены (лог. шкала)",
                "f2": f"PULSAR, {rep.get('model', 'stories15M')} — измерено на AWS F2 (VU47P), сессия {rep['pulsar']['session']}",
                "gpu": f"GPU, {rep.get('model', 'stories15M')} {rep['figure_mode']} — измерено на GPU {rep['gpu']['name']}",
                "sram": "память на кристалле", "ddr4": "через DDR4", "b1": "батч 1", "b1l": "батч 1, другой процесс грузит GPU"}}[lang]
    ps = rep["pulsar"]["series"]
    f2 = {k: np.repeat([h[0] / (v["clock_mhz"] * 1e3) for h in v["hist"]], [h[1] for h in v["hist"]]) for k, v in ps.items()}
    allv = np.concatenate([*f2.values(), *gpu_ms.values()])
    lo, hi = allv.min() / 1.15, allv.max() * 1.6           # room for the legends
    bins = np.geomspace(lo, hi, 160)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True, sharey=True, facecolor="#fcfcfb")
    ax[0].hist(f2["sram"], bins, color=COLORS["sram"], label=f"{T['sram']} (p50 = max = {ps['sram']['ms']['max']:.3f})")
    ax[0].hist(f2["ddr4"], bins, color=COLORS["ddr4"], alpha=0.85,
               label=f"{T['ddr4']} ({ps['ddr4']['ms']['min']:.3f}–{ps['ddr4']['ms']['max']:.3f})")
    ax[0].set_title(T["f2"], fontsize=10)
    for k, lab, c in (("b1", T["b1"], COLORS["gpu"]), ("b1l", T["b1l"], COLORS["gpu_load"])):
        if k in gpu_ms:
            ax[1].hist(gpu_ms[k], bins, color=c, alpha=0.85 if k == "b1l" else 1.0, label=lab)
    ax[1].set_title(T["gpu"], fontsize=10)
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    ticks = [t for t in (1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 30, 50, 100, 200, 300, 500, 1000) if lo <= t <= hi]
    for a in ax:
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_ylim(0.7, None)
        a.xaxis.set_major_locator(FixedLocator(ticks))
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        a.xaxis.set_minor_locator(NullLocator())
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xlabel(T["x"], fontsize=9)
        a.grid(True, which="major", color="#e6e6e3", linewidth=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.legend(fontsize=8, frameon=False, loc="upper left")
    ax[0].set_ylabel(T["y"], fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def speed(rep: dict, before: dict | None) -> dict:
    """Stage 22: tokens per second on stories15M, as measured. Batch 1 against batch 1; and the
    GPU's total over a batch (batch / p50 of a step), which PULSAR, one sequence at a time,
    does not have."""
    g, ps = rep["gpu"], rep["pulsar"]["series"]["sram"]
    groups = [r for r in g["modes"][rep["figure_mode"]]["groups"] if not r["load"]]
    b1 = next(r for r in groups if r["batch"] == 1)
    ptps = 1e3 / ps["ms"]["p50"]
    gtps = 1e3 / b1["step_ms"]["p50"]
    out = {"model": rep.get("model", "stories15M"), **({"weights_m": rep["weights_m"]} if "weights_m" in rep else {}), "gpu_mode": rep["figure_mode"],
           "pulsar": {"ms_per_token": ps["ms"]["p50"], "tokens_per_s": ptps, "cycles": ps["cycles_min"],
                      "config": rep["pulsar"]["config"], "session": rep["pulsar"]["session"]},
           "gpu_batch1": {"ms_per_token_p50": b1["step_ms"]["p50"], "tokens_per_s": gtps},
           "batch1_pulsar_over_gpu": ptps / gtps,
           "gpu_batches": [{"batch": r["batch"], "step_ms_p50": r["step_ms"]["p50"],
                            "tokens_per_s_total": r["batch"] * 1e3 / r["step_ms"]["p50"],
                            "over_pulsar": r["batch"] * 1e3 / r["step_ms"]["p50"] / ptps} for r in groups]}
    if before:
        out["pulsar_before"] = before
    return out


def speed_lines(sp: dict, gname: str) -> list:
    p, g, top = sp["pulsar"], sp["gpu_batch1"], sp["gpu_batches"][-1]
    r = sp["batch1_pulsar_over_gpu"]
    L = [f"On {sp['model']} at batch 1: PULSAR ({p['config']}, on-chip memory, session {p['session']}) takes "
         f"{p['ms_per_token']:.3f} ms per token, {p['tokens_per_s']:.1f} tokens per second; the GPU {gname} "
         f"({sp['gpu_mode']}, batch 1, p50) takes {g['ms_per_token_p50']:.3f} ms, {g['tokens_per_s']:.1f} tokens per second. "
         + (f"PULSAR is {r:.2f}× faster per token at batch 1." if r >= 1 else f"The GPU is {1 / r:.2f}× faster per token at batch 1."),
         "In batch mode the GPU's total throughput is higher: "
         + "; ".join(f"batch {b['batch']}: {b['tokens_per_s_total']:,.0f} tokens per second in total "
                     f"({b['over_pulsar']:.1f}× PULSAR)" for b in sp["gpu_batches"] if b["batch"] > 1)
         + f". PULSAR runs one sequence at a time. This holds for this model ({sp.get('weights_m', 15)} M weights) and this GPU; nothing here is "
           f"a statement about other models. The largest batch measured is {top['batch']}."]
    if sp.get("pulsar_before"):
        b = sp["pulsar_before"]
        L.append(f"Before stage 22 (session {b['session']}, configuration {b['config']}): {b['ms_per_token']:.3f} ms per token, "
                 f"{b['tokens_per_s']:.1f} tokens per second; the GPU was {g['tokens_per_s'] / b['tokens_per_s']:.2f}× faster at batch 1.")
    return L


def report(session: str, pulsar: str = "s4") -> dict:
    d = RES / "gpu_hw" / session
    env = _raw(d, "env") or {}
    f2 = json.loads((F2 if pulsar == "s4" else RES / f"f2_llm_{pulsar}.json").read_text())
    suffix = "" if pulsar == "s4" else f"_{pulsar}"
    modes, gpu_ms = {}, {}
    for m in MODES:
        r = _raw(d, m)
        if r is None:
            continue
        if "runs" not in r:
            modes[m] = {"dropped": r.get("dropped") or r.get("error")}
            continue
        modes[m] = {"seconds": r["seconds"], "groups": gpu_groups(r["runs"]), "dependence": dependence(r["runs"])}
    fmode = "fp32" if "groups" in modes.get("fp32", {}) else next(m for m in modes if "groups" in modes[m])
    runs = _raw(d, fmode)["runs"]
    warm = {m: _raw(d, m)["runs"][0]["step_ms"][:2] for m in modes if "groups" in modes[m]}
    for k, load in (("b1", False), ("b1l", True)):     # the batch-1 reference run (warm-up) left out, as in the table
        x = [v for r in runs if r["batch"] == 1 and r["load"] == load and (load or r["rep"] > 0) for v in r["step_ms"]]
        if x:
            gpu_ms[k] = np.asarray(x, float)
    sums = {line.split()[1]: line.split()[0] for line in (d / "SHA256SUMS").read_text().splitlines()}
    gpu_name = env.get("gpu") or "?"
    rep = {"stage": 19, "adr": "docs/decisions/0031-pulsar-vs-gpu.md",
           "gpu": {"session": session, "name": gpu_name, "source": f"measured on GPU {gpu_name} (AWS)",
                   "env": {k: v for k, v in env.items() if k != "nvidia_smi"}, "modes": modes,
                   "raw_sha256": sums},
           "pulsar": {"session": pulsar, "config": f2["session"].get("config", "n16t"), "source": f2["source"],
                      "afi": f2["session"]["afi"], "series": pulsar_series(f2),
                      "logits": "bit-exact with the golden machine (simulation, stage 18); receipts in docs/evidence/receipts"},
           "figure_mode": fmode, "warmup_ms": warm, "speed_note": "The GPU is faster per token. This compares predictability, not speed."}
    for lang, suf in (("en", ""), ("ru", ".ru")):
        figure(rep, gpu_ms, lang, RES / f"gpu_vs_pulsar{suffix}{suf}.svg")
    rep["hist"] = lab_hist(rep, gpu_ms)
    if "b1" in gpu_ms and "b1l" in gpu_ms:
        lo = float(gpu_ms["b1"].min())
        rep["load_faster"] = {"mode": fmode, "fastest_without_load_ms": lo,
                              "steps_under_load_faster": int((gpu_ms["b1l"] < lo).sum()), "steps_under_load": int(gpu_ms["b1l"].size),
                              "fastest_under_load_ms": float(gpu_ms["b1l"].min())}
    for s in rep["pulsar"]["series"].values():
        del s["hist"]
    if pulsar == "s4":
        del rep["pulsar"]["config"]                      # the stage-19 report as published
    elif f2["model"] != "stories15M":                    # stage 23: another model, its own GPU session
        rep["stage"], rep["model"] = 23, f2["model"]
        rep["weights_m"] = int(f2["model"].removeprefix("stories").removesuffix("M"))
        rep["adr"] = "docs/decisions/0033-llm-two-fpga.md"
        rep["speed"] = speed(rep, None)
        rep["speed_note"] = " ".join(speed_lines(rep["speed"], gpu_name)[:2])
    else:
        rep["stage"] = 22
        old = json.loads((RES / "gpu_vs_pulsar.json").read_text())["pulsar"]["series"]["sram"]
        rep["speed"] = speed(rep, {"session": "s4", "config": "n16t", "ms_per_token": old["ms"]["p50"],
                                   "tokens_per_s": 1e3 / old["ms"]["p50"], "cycles": old["cycles_min"]})
        rep["speed_note"] = " ".join(speed_lines(rep["speed"], gpu_name)[:2])
    (RES / f"gpu_vs_pulsar{suffix}.json").write_text(json.dumps(rep, indent=1) + "\n")
    (RES / f"gpu_vs_pulsar{suffix}.md").write_text(markdown(rep).replace("gpu_vs_pulsar.svg", f"gpu_vs_pulsar{suffix}.svg"))
    print(f"wrote {RES / f'gpu_vs_pulsar{suffix}.md'}")
    return rep


def _f(x, n=3):
    return "—" if x is None else f"{x:.{n}f}"


def findings(rep: dict) -> list:
    """Plain sentences computed from the numbers (no hand-written result)."""
    g, P = rep["gpu"], rep["pulsar"]["series"]
    out = []
    for m, x in g["modes"].items():
        if "groups" not in x:
            out.append(f"{m}: not run ({str(x['dropped'])[:100]}).")
            continue
        b1 = [r for r in x["groups"] if r["batch"] == 1]
        bn = [r for r in x["groups"] if r["batch"] > 1]
        det = all(r["logits_equal"] == r["runs"] for r in b1)
        t = f"{m}: batch 1 repeated, with and without the background load — " + (
            f"logits bit for bit the same in all {sum(r['runs'] for r in b1)} runs (deterministic). " if det else
            f"logits equal in {sum(r['logits_equal'] for r in b1)} of {sum(r['runs'] for r in b1)} runs. ")
        nl = sum(r["runs"] for r in bn)
        le = sum(r["logits_equal"] for r in bn)
        te = sum(r["tokens_equal"] for r in bn)
        f0 = min((r["first_logit_diff_min"] for r in bn if r["first_logit_diff_min"] is not None), default=None)
        t += (f"Batch 4 / 16 / 64 (with random neighbours, also under load): logits equal to batch 1 in {le} of {nl} runs"
              + (f", the first difference at step {f0}" if f0 is not None else "") + f"; the whole token sequence equal in {te} of {nl}")
        ft = [r["first_token_diff_min"] for r in bn if r["first_token_diff_min"] is not None]
        t += (f", the earliest other token at position {min(ft)}." if ft else ".")
        dp = x["dependence"]
        if dp["neighbours_matter"]:
            t += (" Within one batch size the logits also change from run to run (other neighbours): up to "
                  + ", ".join(f"{v} of {dp['runs_per_prompt'][b]}" for b, v in dp["max_distinct_per_batch_size"].items() if b != "1")
                  + " runs of a prompt differ at batch " + " / ".join(b for b in dp["max_distinct_per_batch_size"] if b != "1") + ".")
        else:
            t += (f" Within one batch size every run of a prompt gives the same logits, whatever the neighbours, the row "
                  f"or the load: the answer is a function of the prompt and the batch size "
                  f"({dp['batch_sizes']} batch sizes, {dp['distinct_across_batch_sizes']} different results per prompt).")
        sc = " / ".join(map(str, dp["load_checked_at_batch"]))
        t += (f" The background load alone changed the logits (batch {sc})." if dp["load_alone_changed_logits"]
              else f" The background load alone never changed the logits, only the time (checked at batch {sc}).")
        out.append(t)
    fp = next((r for r in g["modes"].get(rep["figure_mode"], {}).get("groups", []) if r["batch"] == 1 and not r["load"]), None)
    if rep.get("speed"):
        out += ["Speed. " + x for x in speed_lines(rep["speed"], g["name"])]
    elif fp:
        out.append(f"Speed: the GPU {g['name']} ({rep['figure_mode']}, batch 1) takes {fp['step_ms']['p50']:.3f} ms per token "
                   f"(p50) against {P['sram']['ms']['p50']:.3f} ms for PULSAR from the on-chip memory: the GPU is faster, "
                   f"{P['sram']['ms']['p50'] / fp['step_ms']['p50']:.2f}× per token at batch 1, and serves many sequences at once.")
    lf = rep.get("load_faster")
    if lf and lf["steps_under_load_faster"]:
        out.append(f"Odd but measured: with another process loading the GPU, {lf['steps_under_load_faster']} of "
                   f"{lf['steps_under_load']} batch-1 steps ({lf['mode']}) were faster than the fastest step without load "
                   f"({lf['fastest_under_load_ms']:.3f} against {lf['fastest_without_load_ms']:.3f} ms). The GPU clock was not "
                   f"recorded; a higher clock while the GPU is busy is a hypothesis, not a finding.")
    out.append(f"Spread: PULSAR from the on-chip memory p50 = p99 = p99.9 = max = {P['sram']['ms']['max']:.3f} ms "
               f"({P['sram']['token_runs']} token runs, one cycle count). Through the DDR4 "
               f"{P['ddr4']['ms']['min']:.3f}–{P['ddr4']['ms']['max']:.3f} ms.")
    return out


def markdown(rep: dict) -> str:
    g, p = rep["gpu"], rep["pulsar"]
    L = ["# PULSAR against a GPU: one answer under any load, the spread of token time "
         + ("(stage 19)" if p["session"] == "s4" else
            f"(stage 23: {rep['model']}, GPU session {g['session']}, PULSAR session {p['session']})" if rep.get("model") else
            f"(stage 22: the GPU data of stage 19, PULSAR session {p['session']})"), "",
         f"ADR: `{rep['adr']}`. Generated by `benchmarks/gpu_vs_pulsar.py report --session {g['session']}"
         + ("" if p["session"] == "s4" else f" --pulsar {p['session']}") + "`.", "",
         f"- GPU: **measured on GPU {g['name']}** (AWS, session `{g['session']}`; raw data, logs, evidence and "
         f"hashes in `benchmarks/results/gpu_hw/{g['session']}/`).",
         f"- PULSAR: **{p['source']}**, session {p['session']}, AFI `{p['afi']}`.",
         f"- **{rep['speed_note']}**", "", "## Findings", ""]
    L += [f"- {x}" for x in findings(rep)]
    L += ["", "## One answer under any load (GPU, every run compared with batch 1 of the same prompt)", "",
          "Batch 1 row without load: repeats of batch 1 (the reference run itself left out). *Tokens*: the whole "
          "sequence equals batch 1. *Logits*: SHA-256 of the step's logits (all 32,000, in the mode's own "
          "number format) equals batch 1 at every step. Positions count from the first token of the prompt.", "",
          "| mode | batch | background load | runs | tokens equal | logits equal (bit for bit) | first step with other logits | other token: earliest / latest position | max abs logit difference |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for m, x in g["modes"].items():
        if "groups" not in x:
            L.append(f"| {m} | — | — | — | — | — | — | — | not run: {str(x['dropped'])[:80]} |")
            continue
        for r in x["groups"]:
            ft = "—" if r["first_token_diff_min"] is None else f"{r['first_token_diff_min']} / {r['first_token_diff_max']}"
            L.append(f"| {m} | {r['batch']} | {'yes' if r['load'] else 'no'} | {r['runs']} | {r['tokens_equal']}/{r['runs']} | "
                     f"{r['logits_equal']}/{r['runs']} | {r['first_logit_diff_min'] if r['first_logit_diff_min'] is not None else '—'} | "
                     f"{ft} | {r['max_abs_diff']:.3g} |")
    s = p["series"]
    L += ["", f"PULSAR (measured on AWS F2, session {p['session']}): 8 prompts × 255 tokens, every token equal to the "
          "golden machine; the card returns only the arg-max token, the logits are bit-exact with the "
          "golden machine in simulation" + ("" if rep.get("model") else " (stage 18)") + " and are named in the receipts "
          "(`docs/evidence/receipts/`, 8 of 8 checked in full); there is no batch and no other tenant on the card.", "",
          "## Time per token", "",
          "All steps: every step of every run of the group. Steady: without step 0 of each run and without the "
          "first run of the group (warm-up).", "",
          "| system | conditions | tokens | p50, ms | p99, ms | p99.9, ms | max, ms | steady p99.9 / max, ms | step 0 of a run, ms | source |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for k, lab in (("sram", "on-chip memory"), ("ddr4", "through the DDR4")):
        q = s[k]["ms"]
        L.append(f"| PULSAR {p.get('config', 'n16t')} | {lab} | {q['n']} | {_f(q['p50'])} | {_f(q['p99'])} | {_f(q['p99_9'])} | {_f(q['max'])} | "
                 f"{_f(q['p99_9'])} / {_f(q['max'])} | = | measured on AWS F2 (VU47P) |")
    for m, x in g["modes"].items():
        for r in x.get("groups", []):
            q, st, z = r["step_ms"], r["step_ms_steady"], r["step0_ms"]
            L.append(f"| GPU {m} | batch {r['batch']}{', background load' if r['load'] else ''} | {q['n']} | {_f(q['p50'])} | "
                     f"{_f(q['p99'])} | {_f(q['p99_9'])} | {_f(q['max'])} | {_f(st['p99_9'])} / {_f(st['max'])} | "
                     f"{_f(z['min'], 1)}–{_f(z['max'], 1)} | measured on GPU {g['name']} |")
    w = rep.get("warmup_ms", {})
    L += ["", "![histograms](gpu_vs_pulsar.svg)", "",
          f"PULSAR on-chip: {s['sram']['token_runs']} token runs, {s['sram']['cycles_distinct']} distinct cycle count "
          f"({s['sram']['cycles_min']:,} cycles at {s['sram']['clock_mhz']} MHz nominal). Through the DDR4: "
          f"{s['ddr4']['cycles_distinct']} distinct counts, {s['ddr4']['cycles_min']:,}–{s['ddr4']['cycles_max']:,}.", "",
          "GPU times are CUDA events between consecutive steps (the arg-max of a step included), from a Python "
          "loop without CUDA graphs or torch.compile (ADR-0031). The reference run of each mode (the first run "
          "of the process for that mode) is left out of the table and the figure; its first two steps were "
          + ", ".join(f"{m} {a:.0f} / {b:.0f} ms" for m, (a, b) in w.items()) + " (initialisation).", "",
          "## GPU environment", "", "```", json.dumps(g["env"], indent=1), "```", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("pack", "report"))
    ap.add_argument("--session", required=True)
    ap.add_argument("--pulsar", default="s4", help="the F2 session of the PULSAR numbers: s4 (stage 19, "
                    "gpu_vs_pulsar.*) or a later one (stage 22: s6b -> gpu_vs_pulsar_s6b.*)")
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.session)
    else:
        report(a.session, a.pulsar)


if __name__ == "__main__":
    main()
