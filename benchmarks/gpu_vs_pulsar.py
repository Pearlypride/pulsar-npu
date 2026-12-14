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
(VU47P), session s4 (benchmarks/results/f2_llm.json). The GPU is faster per token; the
comparison is about predictability, not speed.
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
        out.append({"batch": b, "load": load, "runs": len(g), "prompts": len({r["prompt"] for r in g}),
                    "tokens_equal": sum(r["tokens_equal_ref"] for r in g),
                    "logits_equal": sum(r["logits_equal_ref"] for r in g),
                    "first_token_diff_min": min(ftd) if ftd else None,
                    "first_logit_diff_min": min(fld) if fld else None,
                    "max_abs_diff": max(max(r["max_abs_diff"]) for r in g),
                    "step_ms": pct(ms)})
    return out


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
                "f2": f"PULSAR, stories15M — measured on AWS F2 (VU47P), session {rep['pulsar']['session']}",
                "gpu": f"GPU, stories15M {rep['figure_mode']} — measured on GPU {rep['gpu']['name']}",
                "sram": "on-chip memory", "ddr4": "through the DDR4", "b1": "batch 1", "b1l": "batch 1, another process loading the GPU"},
         "ru": {"x": "время на токен, мс (логарифмическая шкала, одна для обеих панелей)", "y": "токены (лог. шкала)",
                "f2": f"PULSAR, stories15M — измерено на AWS F2 (VU47P), сессия {rep['pulsar']['session']}",
                "gpu": f"GPU, stories15M {rep['figure_mode']} — измерено на GPU {rep['gpu']['name']}",
                "sram": "память на кристалле", "ddr4": "через DDR4", "b1": "батч 1", "b1l": "батч 1, другой процесс грузит GPU"}}[lang]
    ps = rep["pulsar"]["series"]
    f2 = {k: np.repeat([h[0] / (v["clock_mhz"] * 1e3) for h in v["hist"]], [h[1] for h in v["hist"]]) for k, v in ps.items()}
    allv = np.concatenate([*f2.values(), *gpu_ms.values()])
    lo, hi = allv.min() / 1.15, allv.max() * 1.15
    bins = np.geomspace(lo, hi, 160)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True, facecolor="#fcfcfb")
    ax[0].hist(f2["sram"], bins, color=COLORS["sram"], label=f"{T['sram']} (p50 = max = {ps['sram']['ms']['max']:.3f})")
    ax[0].hist(f2["ddr4"], bins, color=COLORS["ddr4"], alpha=0.85, label=T["ddr4"])
    ax[0].set_title(T["f2"], fontsize=10)
    for k, lab, c in (("b1", T["b1"], COLORS["gpu"]), ("b1l", T["b1l"], COLORS["gpu_load"])):
        if k in gpu_ms:
            ax[1].hist(gpu_ms[k], bins, color=c, alpha=0.85 if k == "b1l" else 1.0, label=lab)
    ax[1].set_title(T["gpu"], fontsize=10)
    for a in ax:
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel(T["x"], fontsize=9)
        a.grid(True, which="major", color="#e6e6e3", linewidth=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.legend(fontsize=8, frameon=False, loc="upper right")
    ax[0].set_ylabel(T["y"], fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def report(session: str) -> dict:
    d = RES / "gpu_hw" / session
    env = _raw(d, "env") or {}
    f2 = json.loads(F2.read_text())
    modes, gpu_ms = {}, {}
    for m in MODES:
        r = _raw(d, m)
        if r is None:
            continue
        if "runs" not in r:
            modes[m] = {"dropped": r.get("dropped") or r.get("error")}
            continue
        modes[m] = {"seconds": r["seconds"], "groups": gpu_groups(r["runs"])}
    fmode = "fp32" if "groups" in modes.get("fp32", {}) else next(m for m in modes if "groups" in modes[m])
    runs = _raw(d, fmode)["runs"]
    for k, load in (("b1", False), ("b1l", True)):
        x = [v for r in runs if r["batch"] == 1 and r["load"] == load for v in r["step_ms"]]
        if x:
            gpu_ms[k] = np.asarray(x, float)
    sums = {line.split()[1]: line.split()[0] for line in (d / "SHA256SUMS").read_text().splitlines()}
    gpu_name = env.get("gpu") or "?"
    rep = {"stage": 19, "adr": "docs/decisions/0031-pulsar-vs-gpu.md",
           "gpu": {"session": session, "name": gpu_name, "source": f"measured on GPU {gpu_name} (AWS)",
                   "env": {k: v for k, v in env.items() if k != "nvidia_smi"}, "modes": modes,
                   "raw_sha256": sums},
           "pulsar": {"session": "s4", "source": f2["source"],
                      "afi": f2["session"]["afi"], "series": pulsar_series(f2),
                      "logits": "bit-exact with the golden machine (simulation, stage 18); receipts in docs/evidence/receipts"},
           "figure_mode": fmode, "speed_note": "The GPU is faster per token. This compares predictability, not speed."}
    for lang, suf in (("en", ""), ("ru", ".ru")):
        figure(rep, gpu_ms, lang, RES / f"gpu_vs_pulsar{suf}.svg")
    rep["hist"] = lab_hist(rep, gpu_ms)
    for s in rep["pulsar"]["series"].values():
        del s["hist"]
    (RES / "gpu_vs_pulsar.json").write_text(json.dumps(rep, indent=1) + "\n")
    (RES / "gpu_vs_pulsar.md").write_text(markdown(rep))
    print(f"wrote {RES / 'gpu_vs_pulsar.md'}")
    return rep


def _f(x, n=3):
    return "—" if x is None else f"{x:.{n}f}"


def markdown(rep: dict) -> str:
    g, p = rep["gpu"], rep["pulsar"]
    L = ["# PULSAR against a GPU: one answer under any load, the spread of token time (stage 19)", "",
         f"ADR: `{rep['adr']}`. Generated by `benchmarks/gpu_vs_pulsar.py report --session {g['session']}`.", "",
         f"- GPU: **measured on GPU {g['name']}** (AWS, session `{g['session']}`; raw data and hashes in "
         f"`benchmarks/results/gpu_hw/{g['session']}/`).",
         f"- PULSAR: **{p['source']}**, session {p['session']}, AFI `{p['afi']}`.",
         f"- **{rep['speed_note']}**", "",
         "## One answer under any load (GPU, every run compared with batch 1 of the same prompt)", "",
         "Batch 1 row: repeats of batch 1 (the reference run itself left out). *Tokens*: the whole "
         "sequence equals batch 1. *Logits*: SHA-256 of the logits equals batch 1 at every step.", "",
         "| mode | batch | background load | runs | tokens equal | logits equal (bit for bit) | first step with other logits | first other token | max abs logit difference |",
         "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for m, x in g["modes"].items():
        if "groups" not in x:
            L.append(f"| {m} | — | — | — | — | — | — | — | dropped: {str(x['dropped'])[:80]} |")
            continue
        for r in x["groups"]:
            L.append(f"| {m} | {r['batch']} | {'yes' if r['load'] else 'no'} | {r['runs']} | {r['tokens_equal']}/{r['runs']} | "
                     f"{r['logits_equal']}/{r['runs']} | {r['first_logit_diff_min'] if r['first_logit_diff_min'] is not None else '—'} | "
                     f"{r['first_token_diff_min'] if r['first_token_diff_min'] is not None else '—'} | {r['max_abs_diff']:.3g} |")
    s = p["series"]
    L += ["", "PULSAR (measured on AWS F2, session s4): 8 prompts × 255 tokens, every token equal to the "
          "golden machine; the card returns only the arg-max token, the logits are bit-exact with the "
          "golden machine in simulation (stage 18); there is no batch and no other tenant on the card.", "",
          "## Time per token", "",
          "| system | conditions | tokens | p50, ms | p99, ms | p99.9, ms | max, ms | source |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for k, lab in (("sram", "on-chip memory"), ("ddr4", "through the DDR4")):
        q = s[k]["ms"]
        L.append(f"| PULSAR n16t | {lab} | {q['n']} | {_f(q['p50'])} | {_f(q['p99'])} | {_f(q['p99_9'])} | {_f(q['max'])} | measured on AWS F2 (VU47P) |")
    for m, x in g["modes"].items():
        for r in x.get("groups", []):
            q = r["step_ms"]
            L.append(f"| GPU {m} | batch {r['batch']}{', background load' if r['load'] else ''} | {q['n']} | {_f(q['p50'])} | "
                     f"{_f(q['p99'])} | {_f(q['p99_9'])} | {_f(q['max'])} | measured on GPU {g['name']} |")
    L += ["", "![histograms](gpu_vs_pulsar.svg)", "",
          f"PULSAR on-chip: {s['sram']['token_runs']} token runs, {s['sram']['cycles_distinct']} distinct cycle count "
          f"({s['sram']['cycles_min']:,} cycles at {s['sram']['clock_mhz']} MHz nominal). Through the DDR4: "
          f"{s['ddr4']['cycles_distinct']} distinct counts, {s['ddr4']['cycles_min']:,}–{s['ddr4']['cycles_max']:,}.", "",
          "GPU times are CUDA events between consecutive steps (the arg-max of a step included); the "
          "first steps of a run are kept.", "",
          "## GPU environment", "", "```", json.dumps(g["env"], indent=1), "```", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("pack", "report"))
    ap.add_argument("--session", required=True)
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.session)
    else:
        report(a.session)


if __name__ == "__main__":
    main()
