#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""A language model on the chip of AWS F2 (stage 18, ADR-0030): the summary of session s4,
and of the sessions of stage 22 (ADR-0032) with --session.

  benchmarks/f2_llm.py pack build/f2/hw/s4
      raw results of the F2 session -> benchmarks/results/f2_hw/s4/*.json.gz (committed,
      byte for byte: the SHA256SUMS made on the instance describe them after gunzip)
  benchmarks/f2_llm.py
      -> benchmarks/results/f2_llm.{json,md}
  benchmarks/f2_llm.py [pack <dir>] --session s6a
      the same for another session -> benchmarks/results/f2_llm_s6a.{json,md}

Every number has its source: *measured* = the counters of the card (AWS F2, VU47P, AFI of
configuration n16t; n16w in session s6b), one START .. DONE per token; *model* = the cycle model
(pulsar.perf.cyclesim with the transformer unit), computed before the session by
benchmarks/llm_f2.py and stored in the bundle the card's host read; *reference* = the
integer reference of the model in software (pulsar.llm.intref). Nothing is computed here
but counts, minima, maxima and histograms of the measured numbers.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from pulsar.f2 import spec as S  # noqa: E402

OUT = ROOT / "benchmarks" / "results"
SESSION = "s4"
DATA = OUT / "f2_hw" / SESSION
MEASURED = "measured on AWS F2 (VU47P)"
SERIES = ("sram_llm", "sram_llm_repeat", "sram_llm_again", "ddr_llm", "ddr_llm_repeat")
CTL_SERIES = ("sram_ctl_llm", "sram_ctl_llm_repeat")   # stage 23: a second model on the same bitstream
BIN = 200                                   # cycles per bar of the DDR4 histogram


def load(name: str) -> dict:
    return json.loads(gzip.decompress((DATA / f"{name}.json.gz").read_bytes()))


def series(name: str) -> dict:
    d = load(name)
    cyc = np.array([c for r in d["rows"] for c in r["cycles"]], np.int64)
    v, n = np.unique(cyc, return_counts=True)
    mhz = d["meta"]["probe"]["clock_mhz"] if "clock_mhz" in d["meta"]["probe"] else S.CONFIGS[d["meta"]["config"]].clock_mhz
    pred = d["predicted"]["counters"] if d.get("predicted") else None
    out = {"memory": d["meta"]["memory"], "afi": d["meta"]["afi"], "when_utc": d["meta"]["when_utc"],
           "image_sha256": d["image_sha256"], "prompts": len({r["prompt"] for r in d["rows"]}),
           "repeats": 1 + max(r["repeat"] for r in d["rows"]),
           "token_runs": int(cyc.size), "wrong": d["wrong"],
           "tokens_wrong": sum(r["tokens_wrong"] for r in d["rows"]),
           "cycles": {"distinct": int(v.size), "min": int(cyc.min()), "median": int(np.median(cyc)),
                      "max": int(cyc.max()), "mean": float(cyc.mean())},
           "hist": [[int(a), int(b)] for a, b in zip(v, n)],
           "counters": d["counters"], "model_cycles": pred["cycles"] if pred else None,
           "equals_model": bool(d["equals_model"]), "clock_mhz": mhz,
           "ms_per_token": float(cyc.mean()) / mhz / 1e3, "tokens_per_s": mhz * 1e6 / float(cyc.mean()),
           "host_tokens_per_s": d["host_tokens_per_s"], "init_cycles": d["init"]["cycles"]}
    if any("probe_distinct" in r for r in d["rows"]):
        out["other_port_silent"] = all(r["other_port_silent"] for r in d["rows"])
        out["probe"] = d["rows"][0]["probe"]
        out["probe_distinct_max"] = max(r["probe_distinct"] for r in d["rows"])
    return out


def run() -> dict:
    session = json.loads((DATA / "session.json").read_text())
    se = {n: series(n) for n in SERIES if (DATA / f"{n}.json.gz").exists()}
    first = load("sram_llm")
    ddr = load("ddr_llm") if "ddr_llm" in se else None
    texts = []
    for k, r in enumerate(first["rows"]):
        t = {"prompt": r["prompt"], "prompt_tokens": r["prompt_tokens"], "tokens": len(r["tokens"]),
             "tokens_wrong": r["tokens_wrong"], "text": r["text"].replace("<0x0A>", "\n"),
             "sram_cycles": sorted(set(r["cycles"]))}
        if ddr:
            t["ddr_cycles"] = ddr["rows"][k]["cycles"]
            t["ddr_tokens_equal"] = ddr["rows"][k]["tokens"] == r["tokens"]
        texts.append(t)
    sram = [s for s in se.values() if s["memory"] == S.MEM_SRAM]
    dd = [s for s in se.values() if s["memory"] == S.MEM_DDR4]
    control = {}
    for n in ("sram_selftest", "sram_mnist_af4", "sram_resnet18_af4", "ddr_resnet18_af4"):
        if (DATA / f"{n}.json.gz").exists():
            c = load(n)
            cy = sorted(set(np.asarray(c["counters"]["cycles"]).tolist()))
            pc = (c.get("predicted") or {}).get("ideal")
            control[n] = {"runs": c["runs"], "wrong": len(c["wrong_output"]) + len(c["bad_status"]),
                          "cycles": cy if len(cy) <= 4 else None, "distinct": len(cy), "min": cy[0], "max": cy[-1],
                          "model": pc if isinstance(pc, int) else None}
    ctl = {n: series(n) for n in CTL_SERIES if (DATA / f"{n}.json.gz").exists()}
    res = {"source": MEASURED, "stage": session.get("stage", 18), "session": session, "model": first["model"],
           "shape": first["shape"], "info": first["info"], "image_sha256": first["image_sha256"],
           "series": se, "texts": texts, "control": control, "ddr_bin": BIN,
           **({"control_model": {"model": load(CTL_SERIES[0])["model"], "series": ctl,
                                 "token_runs": sum(x["token_runs"] for x in ctl.values()),
                                 "wrong": sum(x["wrong"] for x in ctl.values()),
                                 "cycles": sorted({c for x in ctl.values() for c, _ in x["hist"]}),
                                 "model_cycles": next(iter(ctl.values()))["model_cycles"],
                                 "equals_model": all(x["equals_model"] for x in ctl.values())}} if ctl else {}),
           "verdict": {
               "sram_token_runs": sum(s["token_runs"] for s in sram),
               "sram_wrong": sum(s["wrong"] for s in sram),
               "sram_distinct_cycles": len({c for s in sram for c, _ in s["hist"]}),
               "sram_cycles": sram[0]["cycles"]["min"],
               "model_cycles": sram[0]["model_cycles"],
               "equals_model": all(s["equals_model"] for s in sram),
               "tokens_per_s": sram[0]["tokens_per_s"],
               "ddr_token_runs": sum(s["token_runs"] for s in dd),
               "ddr_wrong": sum(s["wrong"] for s in dd),
               "ddr_distinct_cycles": len({c for s in dd for c, _ in s["hist"]}),
               "ddr_min": min((s["cycles"]["min"] for s in dd), default=None),
               "ddr_max": max((s["cycles"]["max"] for s in dd), default=None)}}
    return res


def _n(x) -> str:
    return f"{x:,}".replace(",", " ")


def report(r: dict) -> str:
    s, v, sh = r["session"], r["verdict"], r["shape"]
    out = [f"# A language model on the chip of AWS F2 (stage {r['stage']})", "",
           "Generated by `benchmarks/f2_llm.py` from the raw results in "
           f"`benchmarks/results/f2_hw/{SESSION}/`.",
           f"**Measured on AWS F2 (VU47P)**: {s['instance']}, {s['zone']}, AFI `{s['afi']}` (configuration "
           f"`{s['config']}`), {s['date']}, clock {s['clock_mhz']:g} MHz. Model `{r['model']}`: d = {sh['d']}, "
           f"{sh['layers']} layers, {sh['heads']} heads, context {sh['ctx']}, vocabulary {_n(sh['vocab'])}; image "
           f"sha256 `{r['image_sha256'][:16]}…`. One START .. DONE per token; the host writes the token and "
           "the position, the card returns the next token.", "",
           *([s["note"], ""] if s.get("note") else []),
           "## 1. The criterion", "",
           f"On-chip memory: **{_n(v['sram_token_runs'])} token runs, {v['sram_wrong']} wrong, "
           f"{v['sram_distinct_cycles']} distinct cycle count(s): {_n(v['sram_cycles'])} cycles per token** "
           f"(cycle model: {_n(v['model_cycles'])}; "
           + ("every run equals the model in all ten counters" if v["equals_model"] else "NOT equal to the model")
           + f"). That is {v['tokens_per_s']:.1f} tokens per second of card time.", ""]
    if v["ddr_token_runs"]:
        out += [f"Through the DDR4, the same bitstream, image and programs: {_n(v['ddr_token_runs'])} token runs, "
                f"{v['ddr_wrong']} wrong, {_n(v['ddr_distinct_cycles'])} distinct cycle counts, "
                f"{_n(v['ddr_min'])} .. {_n(v['ddr_max'])} cycles per token.", ""]
    out += ["| series | memory | prompts × repeats | token runs | wrong | distinct | min | median | max | model | tokens/s |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, x in r["series"].items():
        c = x["cycles"]
        out.append(f"| {n} | {x['memory']} | {x['prompts']} × {x['repeats']} | {_n(x['token_runs'])} | {x['wrong']} | "
                   f"{_n(c['distinct'])} | {_n(c['min'])} | {_n(c['median'])} | {_n(c['max'])} | "
                   f"{_n(x['model_cycles']) if x['model_cycles'] else '-'}"
                   f"{' =' if x['memory'] == S.MEM_SRAM and x['equals_model'] else ''} | {x['tokens_per_s']:.1f} |")
    out += ["", "tokens/s = clock / mean cycles per token (card time between START and DONE; the host's "
            "register traffic between tokens is not in it). For the DDR4 the model column is one number at "
            "refresh phase 0, not a prediction of a run.", "",
            "## 2. Text from the card", "",
            "Greedy continuation (arg-max on the card), every token equal to the integer reference. The "
            "vocabulary's line-feed piece `<0x0A>` is shown as a line break.", ""]
    for t in r["texts"]:
        out += [f"**{t['prompt']}** ({t['tokens']} tokens, {t['tokens_wrong']} differ from the reference)", "",
                "> " + t["text"].replace("\n", "\n> "), ""]
    if r.get("control_model"):
        c = r["control_model"]
        out += [f"## Control: `{c['model']}` on the same bitstream, from the on-chip memory", "",
                f"{_n(c['token_runs'])} token runs, {c['wrong']} wrong, {len(c['cycles'])} distinct cycle count(s): "
                f"{', '.join(_n(x) for x in c['cycles'][:4])} cycles per token (cycle model: {_n(c['model_cycles'])}; "
                + ("every run equals the model in all ten counters" if c["equals_model"] else "NOT equal to the model") + ").", ""]
    if r["control"]:
        out += ["## 3. Control: the networks of stage 15 on this bitstream", "",
                "| series | runs | wrong | distinct cycle counts | cycles | model |", "|---|---:|---:|---:|---:|---:|"]
        for n, c in r["control"].items():
            out.append(f"| {n} | {_n(c['runs'])} | {c['wrong']} | {c['distinct']} | "
                       f"{', '.join(_n(x) for x in c['cycles']) if c['cycles'] else _n(c['min']) + ' .. ' + _n(c['max'])} | "
                       f"{_n(c['model']) if c['model'] else '-'} |")
        if any(n.startswith("ddr_") for n in r["control"]):
            out += ["", "A ddr_ series ran through the DDR4 (the network's image does not fit the on-chip memory of this "
                    "configuration); its model column is the DDR4 model without refresh, not a prediction of a run."]
        out.append("")
    return "\n".join(out)


def main() -> None:
    global SESSION, DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="report", choices=["report", "pack"])
    ap.add_argument("src", nargs="?")
    ap.add_argument("--session", default="s4")
    args = ap.parse_args()
    SESSION, DATA = args.session, OUT / "f2_hw" / args.session
    name = "f2_llm" if SESSION == "s4" else f"f2_llm_{SESSION}"
    if args.cmd == "pack":
        import f2_det
        f2_det.DATA = DATA
        f2_det.pack(Path(args.src))
        return
    r = run()
    (OUT / f"{name}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
    (OUT / f"{name}.md").write_text(report(r))
    print(json.dumps(r["verdict"], indent=1))


if __name__ == "__main__":
    main()
