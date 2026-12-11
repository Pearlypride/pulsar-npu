#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 11: benchmarks/results/llm.md from llm_<model>.json (llm_eval.py),
llm_capacity.json (llm_capacity.py) and llm_cycles_<model>.json (llm_cycles.py).

  python benchmarks/llm_report.py [--model SmolLM2-135M] [--quick]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
KINDS = ("q", "k", "v", "o", "gate", "up", "down")


def _load(name: str):
    f = OUT / name
    return json.loads(f.read_text()) if f.exists() else None


def by_kind(sens: dict) -> dict:
    """Summed NLL increase (nats per token) per layer kind and per third of the depth."""
    kind, third = defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(float))
    layers = 1 + max(int(n.split(".")[0]) for n in sens if n != "head")
    for n, v in sens.items():
        k = "table" if n == "head" else n.split(".")[1]
        for f in ("INT4", "INT3"):
            kind[k][f] += v[f]
            kind[k]["weights"] += v["weights"] / 2
            if n != "head":
                t = min(2, 3 * int(n.split(".")[0]) // layers)
                third[t][f] += v[f]
    return {"kind": {k: dict(v) for k, v in kind.items()}, "third": {k: dict(v) for k, v in third.items()}}


def causes(r: dict, g: dict) -> list:
    """Weights or activations: the 2 x 3 table from the integer rows and the float-activation rows."""
    rows, gr = {x["name"]: x for x in r["rows"]}, {x["name"]: x for x in g["rows"]}
    fp = rows["FP"]
    cell = lambda x: f"{x['test_ppl']:.2f} ({x['test_ppl'] / fp['test_ppl']:.2f}×) / {100 * x['arc_easy']:.1f} %"  # noqa: E731
    w4 = "W4 GPTQ, tile shift (the PULSAR format)"
    L = ["## Weights or activations?", "",
         "Test perplexity (ratio to the float model) / ARC-Easy. Columns: float activations (only the "
         "weights quantized, `benchmarks/llm_grid.py`); the integer reference with the MLP inner path INT16; "
         "the integer reference with every activation INT8.", "",
         "| weights | activations float | INT8, MLP inner path INT16 | all INT8 |", "|---|---:|---:|---:|",
         f"| float | {cell(fp)} | | |",
         f"| INT8 | {cell(gr['W8 rounding, row scale'])} | {cell(rows['W8'])} | {cell(rows['W8, all A8'])} |",
         f"| INT4, GPTQ, stage-9 quantizer | {cell(gr[w4])} | {cell(rows['W4 GPTQ'])} | {cell(rows['W4 GPTQ, all A8'])} |"]
    nc = "W4 GPTQ, row scale without clipping"
    if nc in rows and "W4 GPTQ, tile shift, row scale without clipping" in gr:
        L.append(f"| INT4, GPTQ, row scale without clipping | {cell(gr['W4 GPTQ, tile shift, row scale without clipping'])} | "
                 f"{cell(rows[nc])} | {cell(rows[nc + ', all A8'])} |")
    L += ["", "INT8 weights alone cost almost nothing: the loss of the INT8 rows is the integer activations. "
          "At INT4 the loss is the weights; the integer activations add nothing on top. Both INT4 rows are the "
          "same hardware format (a scale per row, a shift per 16 x 16 tile); they differ in how the compiler "
          "picks the row scale (docs/llm.md).", ""]
    return L


def grids(g: dict) -> list:
    fp = next(x for x in g["rows"] if x["name"] == "FP")
    L = [f"## Weight grids, activations float ({g['model']}, {g['weights'] / 1e6:.1f} M weights)", "",
         "Only the weights are quantized (`pulsar.llm.grid`), so a row is the cost of its weight grid alone. "
         "Every row has a scale per output row; the rows differ in the scale a *group* of weights gets on top "
         "of it. \"Side bits\": storage of the group scales per weight (estimate). GPTQ is sequential.", "",
         "| weights | side bits | perplexity (held-out train) | perplexity (test) | against FP | ARC-Easy |",
         "|---|---:|---:|---:|---:|---:|",
         f"| FP | | {fp['held_ppl']:.2f} | {fp['test_ppl']:.2f} | | {100 * fp['arc_easy']:.1f} % |"]
    for x in g["rows"]:
        if x["name"] != "FP":
            L.append(f"| {x['name']} | {x['extra_bits']:.3f} | {x['held_ppl']:.2f} | {x['test_ppl']:.2f} | "
                     f"{x['test_ppl'] / fp['test_ppl']:.2f}× | {100 * x['arc_easy']:.1f} % |")
    return L + [""]


def v2_section(v: dict) -> list:
    """Stage 12: the decoder-v2 formats on the integer reference (llm_v2.py)."""
    fp = next(x for x in v["rows"] if x["name"] == "FP")
    L = [f"## Decoder v2: affine weights on the integer reference ({v['model']}, {v['weights'] / 1e6:.1f} M weights)",
         "", "Weight = s[c] · (code − z) · m, a 4-bit multiplier m and zero point z per output channel and "
         "group of G tiles of 16 inputs (ADR-0027). Integer reference as above (activations INT8, MLP inner "
         "path INT16, residual INT16 per dimension) unless the row says otherwise; GPTQ sequential; the row "
         "scale is never clipped. Bits per weight include the (m, z) bytes. **Bold**: chosen on the held-out "
         f"*train* windows among the rows with <= {v['max_bits_for_choice']} bits per weight (the test split "
         "took no part).", "",
         "| weights | bits per weight | perplexity (held-out train) | perplexity (test) | against FP | ARC-Easy |",
         "|---|---:|---:|---:|---:|---:|",
         f"| FP | 16 | {fp['held_ppl']:.2f} | {fp['test_ppl']:.2f} | | {100 * fp['arc_easy']:.1f} % |"]
    for x in v["rows"]:
        if x["name"] == "FP":
            continue
        name = f"**{x['name']}**" if x.get("chosen") else x["name"]
        L.append(f"| {name} | {x['weight_bits']:.2f} | {x['held_ppl']:.2f} | {x['test_ppl']:.2f} | "
                 f"{x['test_ppl'] / fp['test_ppl']:.2f}× | {100 * x['arc_easy']:.1f} % |")
    return L + [""]


def report(r: dict, cap: dict | None, cyc: dict | None, grid: dict | None = None,
           grid2: dict | None = None, v2: list | None = None) -> str:
    rows = {x["name"]: x for x in r["rows"]}
    fp = rows["FP"]
    c = r["config"]
    L = ["# A small language model through the PULSAR weight path (stage 11)", "",
         "Generated by `benchmarks/llm_report.py`. **Software only.** \"PULSAR\" rows are the integer "
         "reference `pulsar.llm.intref` (every tensor an integer, every operation defined to the bit); "
         "there is no transformer hardware, and no cycle count below is measured on RTL.", ""]
    if r["quick"]:
        L += ["**QUICK RUN: small sets, a smoke test, not a result.**", ""]
    L += [f"- Model: **{r['model']}** (`{r['hf_repo']}`, Apache-2.0), {r['weights']:,} weights: "
          f"{c['layers']} blocks, width {c['d']}, {c['heads']} heads ({c['kv_heads']} key / value heads), "
          f"MLP {c['ffn']}, vocabulary {c['vocab']:,}, the output table tied to the embedding.",
          f"- Calibration (activation scales, Hessians): WikiText-2 *train*, {r['calibration_windows']} "
          f"windows of {r['window']} tokens. Choices (number formats, layer sensitivities, the automatic mix): "
          f"{r['held_out_windows']} other *train* windows. Neither touches the test data.",
          f"- Perplexity: WikiText-2 *test*, {r['test_windows']} non-overlapping windows of {r['window']} tokens, "
          f"{r['test_tokens_scored']:,} tokens scored (the first token of a window is not). The same protocol "
          "for every row; it is not the sliding-window protocol of other publications, so compare rows, not papers.",
          f"- ARC-Easy: all {r['arc_questions']:,} test questions, the answer with the highest log-likelihood "
          f"after `Question: …\\nAnswer:`; chance is about 25 %, one standard error about "
          f"{r['arc_std_error_pp']:.1f} points. WikiText is the calibration distribution, ARC-Easy is not.",
          "- \"FP\" is the released model in float arithmetic (float64 NumPy; logits equal Hugging Face "
          "transformers' float32 to 2e-4).", ""]
    L += ["## Results", "",
          "| weights | activations | bits per weight | perplexity (test) | against FP | ARC-Easy |",
          "|---|---|---:|---:|---:|---:|",
          f"| FP (float) | float | 16 (released as BF16) | {fp['test_ppl']:.2f} | | {100 * fp['arc_easy']:.1f} % |"]
    for x in r["rows"]:
        if x["name"] == "FP":
            continue
        ab = x["act_bits"]
        act = "INT8" if max(ab[k] for k in ("g", "u", "sg", "m")) == 8 else "INT8, MLP inner path INT16"
        L.append(f"| {x['name']} | {act} | {x['weight_bits']:.2f} | {x['test_ppl']:.2f} | "
                 f"{x['test_ppl'] / fp['test_ppl']:.2f}× | {100 * x['arc_easy']:.1f} % |")
    L += ["", "Rows: W8 / W4 / W3 = every linear layer and the table in INT8 / INT4 / INT3 (the packed formats "
          "of ADR-0024); GPTQ = codes chosen by GPTQ (ADR-0025) with sequential Hessians unless the row says "
          "local; residual stream INT16 with one exponent per dimension in every row. \"Row scale without "
          "clipping\": the same format, the scale of a weight row taken from its largest weight instead of the "
          "stage-9 clipping search (chosen on held-out text, see the weight grids below). Models of this size "
          "(135 M weights) lose more to quantization than larger ones; the 360 M table below shows it.", ""]
    for v in (v2 or []):
        L += v2_section(v)
    if grid:
        L += causes(r, grid) + grids(grid)
    if grid2:
        L += grids(grid2)
    L += ["## Which activations need more than 8 bits", "",
          f"Weights INT8 by rounding, perplexity on the held-out *train* windows (FP there: {r['held_ppl_fp']:.2f}).", "",
          "| activation formats | perplexity (held-out train) | against FP |", "|---|---:|---:|"]
    for k, v in r["ablation_held_ppl"].items():
        L.append(f"| {k} | {v:.2f} | {v / r['held_ppl_fp']:.2f}× |")
    if r.get("diagnostic_held_ppl"):
        L += ["", "## Where the 4-bit weights break", "",
              "Perplexity on the held-out *train* windows; activations INT8 with the MLP inner path INT16 "
              "unless the row says otherwise.", "",
              "| configuration | perplexity (held-out train) | against FP |", "|---|---:|---:|"]
        for k in ("W8", "W4 rounding", "W4 GPTQ, local Hessians", "W4 GPTQ", "W4 GPTQ, 128 calibration windows",
                  "W4 GPTQ, table INT8", "W4 GPTQ, table INT8, 128 calibration windows", "W3 GPTQ"):
            if k in rows and rows[k].get("held_ppl"):
                L.append(f"| {k} | {rows[k]['held_ppl']:.2f} | {rows[k]['held_ppl'] / r['held_ppl_fp']:.2f}× |")
        for k, v in r["diagnostic_held_ppl"].items():
            L.append(f"| {k} | {v:.2f} | {v / r['held_ppl_fp']:.2f}× |")
    if r.get("sensitivity"):
        agg = by_kind(r["sensitivity"])
        L += ["", "## Sensitivity by layer", "",
              f"One layer at a time in INT4 / INT3 (GPTQ, local Hessians), every other layer INT8; the increase "
              f"of the loss in nats per token on {r['sensitivity_windows']} held-out *train* windows, summed over "
              "the layers of a kind. (Sums of single-layer effects; they do not add up to the loss of the "
              "full network.)", "",
              "| layers | weights | INT4 | INT3 |", "|---|---:|---:|---:|"]
        for k in (*KINDS, "table"):
            v = agg["kind"][k]
            L.append(f"| {k} | {int(v['weights']):,} | {v['INT4']:+.4f} | {v['INT3']:+.4f} |")
        L += ["", "| blocks | INT4 | INT3 |", "|---|---:|---:|"]
        for t, name in enumerate(("first third", "middle third", "last third")):
            L.append(f"| {name} | {agg['third'][t]['INT4']:+.4f} | {agg['third'][t]['INT3']:+.4f} |")
        worst = sorted(r["sensitivity"].items(), key=lambda kv: -kv[1]["INT4"])[:8]
        L += ["", "Most sensitive single layers at INT4: "
              + ", ".join(f"`{n}` ({v['INT4']:+.4f})" for n, v in worst) + "."]
        if r.get("auto_formats"):
            w = {n: v["weights"] for n, v in r["sensitivity"].items()}
            tot = sum(w.values())
            parts = []
            for f in ("INT8", "INT4", "INT3"):
                ns = [n for n, x in r["auto_formats"].items() if x == f]
                per = defaultdict(int)
                for n in ns:
                    per["table" if n == "head" else n.split(".")[1]] += 1
                parts.append(f"**{f}** {100 * sum(w[n] for n in ns) / tot:.0f} % of the weights ("
                             + (", ".join(f"{k}: {v}" for k, v in sorted(per.items())) or "none") + ")")
            L += ["", f"Automatic mix (average <= {r['auto_bits']:g} bit, the memory of uniform INT4; layers "
                  "by kind): " + "; ".join(parts) + "."]
    if cap:
        b = cap["bits"]
        mb = lambda x: f"{x / 8e6:.1f} MB"     # noqa: E731
        L += ["", "## What fits into the on-chip memory of an F2 FPGA (estimate)", "",
              "Arithmetic on published numbers (`benchmarks/llm_capacity.py`); nothing was built.", "",
              f"- One VU47P: {cap['device']['RAMB36']:,} block RAMs of 36 Kb and {cap['device']['URAM288']} "
              f"UltraRAMs of 288 Kb = **{mb(b['on_chip_total'])}** ({b['on_chip_total'] / 2 ** 20:.1f} Mibit). "
              "The 16 GB of HBM on the package are DRAM, not SRAM.",
              f"- After the AWS Small Shell (\"88 % usable\", applied flat): {mb(b['after_shell_88pct'])}. "
              f"After PULSAR's own logic as built for F2 (57 block RAMs, 2 UltraRAMs): {mb(b['after_our_logic'])}. "
              f"Stored as 128-bit weight rows in 144-bit memory words: **{mb(b['after_row_packing'])}**.", "",
              "| FPGAs | weights at 4 bit | at 3 bit | at 2 bit |", "|---:|---:|---:|---:|"]
        for n, v in cap["fpgas"].items():
            L.append(f"| {n} | {v['max_weights_4bit'] / 1e6:.0f} M | {v['max_weights_3bit'] / 1e6:.0f} M | "
                     f"{v['max_weights_2bit'] / 1e6:.0f} M |")
        L += ["", "| model (license) | weights | FPGAs at 4 bit | at 3 bit | at 2 bit | bits per weight that fit one FPGA |",
              "|---|---:|---:|---:|---:|---:|"]
        for name, v in cap["models"].items():
            f = v["fpgas_needed"]
            L.append(f"| {name} ({v['license']}) | {v['weights'] / 1e6:.1f} M | {f['4']} | {f['3']} | {f['2']} | "
                     f"{v['bits_per_weight_for_one_fpga']:.2f} |")
        L += ["", "The FPGAs of an f2.48xlarge are not wired to each other; \"8 FPGAs\" means a model split by "
              "layers with the activations carried by the host."]
    if cyc:
        L += ["", "## Cycles per token, linear layers only (model simulation; estimate)", "",
              f"`benchmarks/llm_cycles.py`: every linear layer of {cyc['model']} as a program for today's array "
              f"(N = {cyc['n']}, weight decoder), one activation row per layer (token-by-token generation), in the "
              "cycle-exact timing model. **Not included:** norm, softmax, rotary positions, the gated product, "
              "attention products, adds, the embedding lookup — none has hardware. A floor, not a token time.", "",
              "| memory | weights | cycles per token | cycles per weight | tokens / s, one array at "
              f"{cyc['clock_mhz']:.0f} MHz |", "|---|---|---:|---:|---:|"]
        for m, per in cyc["memories"].items():
            for f, v in per.items():
                L.append(f"| {m} | {f} | {v['cycles_per_token'] / 1e6:.2f} M | {v['cycles_per_weight']:.3f} | "
                         f"{v['tokens_per_second_one_array']:.1f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SmolLM2-135M")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    r = _load(f"llm_{a.model}{'-quick' if a.quick else ''}.json")
    text = report(r, _load("llm_capacity.json"), _load(f"llm_cycles_{a.model}.json"),
                  _load(f"llm_grid_{a.model}.json"), _load("llm_grid_SmolLM2-360M.json"),
                  [x for x in (_load(f"llm_v2_{m}.json") for m in ("SmolLM2-135M", "SmolLM2-360M")) if x])
    (OUT / ("llm_quick.md" if a.quick else "llm.md")).write_text(text)
    print(text[:600])


if __name__ == "__main__":
    main()
