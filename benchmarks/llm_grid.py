#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 11: weights or activations? Which weight grid? -> results/llm_grid_<model>.json.

Only the weights are quantized here; the activations stay FLOAT (pulsar.llm.grid), so
every number is the cost of the weights alone:

  * W8 and W4 with float activations, next to the integer-reference rows of llm_eval.py;
  * the scale of a group of weights: none, a power-of-two shift (the PULSAR format), an
    arbitrary multiplier; per 16 x 16 tile or per row and 128 consecutive inputs (the
    grouping GPTQ implementations use for language models);
  * ordering the inputs by their Hessian diagonal (act-order) on and off;
  * the grid of the GPTQ paper (min / max with a zero point per row and 128 inputs), with
    the table quantized and with the table left in float (what that paper quantizes).

Same data protocol as llm_eval.py: calibration on WikiText-2 train windows, held-out
train windows, then WikiText-2 test and ARC-Easy for every row (nothing is selected).

  python benchmarks/llm_grid.py [--model SmolLM2-135M] [--quick] [--jobs N]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import llm_data as D  # noqa: E402
import llm_eval as E  # noqa: E402
from pulsar.llm import model as M  # noqa: E402
from pulsar.llm.grid import Grid, quantize_float  # noqa: E402

G4 = Grid(bits=4)
MM = "min / max with zero point (the GPTQ paper's grid)"
CONFIGS = {
    "W8 rounding, row scale": (Grid(bits=8, kind="row", gptq=False), "same"),
    "W4 rounding, tile shift": (Grid(kind="tile-shift", gptq=False), "same"),
    "W4 GPTQ, row scale only": (Grid(kind="row"), "same"),
    "W4 GPTQ, tile shift (the PULSAR format)": (G4, "same"),
    "W4 GPTQ, tile shift, no act-order": (Grid(act_order=False), "same"),
    "W4 GPTQ, tile shift, row scale without clipping": (Grid(kind="tile-shift-max"), "same"),
    "W4 GPTQ, tile power of two (both directions)": (Grid(kind="tile-pow2"), "same"),
    "W4 GPTQ, tile integer multiplier 1..15 (weights stay INT8)": (Grid(kind="tile-mult"), "same"),
    "W4 GPTQ, tile integer multiplier 1..15, row scale without clipping": (Grid(kind="tile-mult-max"), "same"),
    "W3 GPTQ, tile integer multiplier 1..31": (Grid(bits=3, kind="tile-mult"), "same"),
    "W4 GPTQ, tile free multiplier": (Grid(kind="tile-free"), "same"),
    "W4 GPTQ, 128 inputs per row, shift": (Grid(kind="in-shift"), "same"),
    "W4 GPTQ, 128 inputs per row, free scale": (Grid(kind="in-free"), "same"),
    "W4 GPTQ, 128 inputs per row, free scale, no act-order": (Grid(kind="in-free", act_order=False), "same"),
    f"W4 GPTQ, 128 inputs per row, {MM}": (Grid(kind="in-asym"), "same"),
    "W4 GPTQ, tile shift, table float": (G4, "float"),
    f"W4 GPTQ, 128 inputs per row, {MM}, table float": (Grid(kind="in-asym"), "float"),
    "W3 GPTQ, tile shift": (Grid(bits=3), "same"),
    f"W3 GPTQ, 128 inputs per row, {MM}": (Grid(bits=3, kind="in-asym"), "same"),
}
SMALL = ("W8 rounding, row scale", "W4 GPTQ, tile shift (the PULSAR format)",
         "W4 GPTQ, tile integer multiplier 1..15 (weights stay INT8)", "W4 GPTQ, tile free multiplier",
         f"W4 GPTQ, 128 inputs per row, {MM}", "W4 GPTQ, tile shift, table float",
         f"W4 GPTQ, 128 inputs per row, {MM}, table float")
_G: dict = {}


def _build(key):
    g, table = _G["configs"][key]
    t0 = time.time()
    q = quantize_float(_G["m"], _G["cal_w"], g, table=table)
    return key, {k: v.astype(np.float32) for k, v in q.w.items()}, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SmolLM2-135M", choices=list(D.MODELS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--subset", action="store_true", help="the six main rows only (larger models)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    t0 = time.time()
    tag = a.model + ("-quick" if a.quick else "")
    cache = ROOT / "build" / "llm" / (tag + "-grid")
    cache.mkdir(parents=True, exist_ok=True)
    m = M.load_hf(D.model_dir(a.model))
    tok = D.tokenizer(a.model)
    train, test = D.wikitext("train", tok), D.wikitext("test", tok)
    n_cal, n_held = (4, 2) if a.quick else (32, 16)
    cal_w = D.windows(train, E.WINDOW, n_cal)
    held = D.windows(train, E.WINDOW, n_held, start=1_500_000)
    test_w = D.windows(test, E.WINDOW, 4 if a.quick else None)
    arc = D.arc_easy(tok, "test", 24 if a.quick else None)
    configs = {k: v for k, v in CONFIGS.items() if not (a.subset or a.quick) or k in SMALL}
    _G.update(m=m, cal_w=cal_w, configs=configs)
    todo = [k for k in configs if not (cache / (E._fname(k) + ".pkl")).exists()]
    mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    per = 3 * m.n_weights() * 8 / 2 ** 30 + 1                   # GB per build process
    if todo:
        with E._pool(max(1, min(a.jobs, len(todo), int(mem_gb * 0.8 // per)))) as pool:
            for fut in as_completed([pool.submit(_build, k) for k in todo]):
                key, w, sec = fut.result()
                (cache / (E._fname(key) + ".pkl")).write_bytes(pickle.dumps(w))
                print(f"built {key} in {sec:.0f} s", flush=True)
    E._G.update(m=m, cache=cache, nets={})
    gold = np.array([x[2] for x in arc])
    ntest = sum(len(w) - 1 for w in test_w)
    rows = []
    for key in ["FP", *configs]:
        if key != "FP":
            w = pickle.loads((cache / (E._fname(key) + ".pkl")).read_bytes())
            E._G["float"] = {key: M.Model(m.cfg, {k: v.astype(np.float64) for k, v in w.items()})}
        hp = E.ppl(E.nll_windows([key], held, a.jobs, "held")[key], held)
        tn = E.nll_windows([key], test_w, a.jobs, "test")[key]
        pred = E.arc_predictions([key], arc, a.jobs)[key]
        row = {"name": key, "held_ppl": hp, "test_ppl": E.ppl(tn, test_w), "arc_easy": float((pred == gold).mean())}
        if key != "FP":
            g, table = configs[key]
            row.update(bits=g.bits, kind=g.kind, gptq=g.gptq, act_order=g.act_order, table=table,
                       extra_bits=g.extra_bits())
        rows.append(row)
        E._G["float"] = {}
        print(f"{key:86s} held {hp:9.3f}  test {row['test_ppl']:9.3f}  ARC-Easy {100 * row['arc_easy']:5.1f} %  "
              f"({time.time() - t0:.0f} s)", flush=True)
    res = {"model": a.model, "hf_repo": D.MODELS[a.model], "weights": m.n_weights(), "quick": a.quick,
           "activations": "float", "window": E.WINDOW, "calibration_windows": len(cal_w),
           "held_out_windows": len(held), "test_windows": len(test_w), "test_tokens_scored": ntest,
           "arc_questions": len(arc), "rows": rows, "seconds": time.time() - t0}
    (E.OUT / f"llm_grid_{tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
