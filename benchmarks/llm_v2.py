#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 12: a small language model with the decoder-v2 weight formats, integer reference
-> results/llm_v2_<model>.json.

Affine formats AF4 / AF3 (ADR-0027): weight = s[c] * (code - z) * m with a 4-bit
multiplier m and a 4-bit zero point z per output channel and group of G tiles of 16 inputs
(G = 1, 2, 8: 16, 32, 128 inputs). Everything else as in stage 11 (llm_eval.py): GPTQ with
sequential Hessians, activations INT8 with the MLP inner path INT16, residual INT16 with an
exponent per dimension; the row scale is never clipped (the stage-11 finding).

Data protocol of stage 11: calibration on WikiText-2 train windows, the held-out train
windows for every comparison, WikiText-2 test and ARC-Easy for every row of the list
(fixed in advance: no row is added or dropped by its test result). "Chosen on held-out":
the configuration with the lowest held-out perplexity at <= 4.5 stored bits per weight,
among the rows with the reference activations (the diagnostic rows change the activations).

  python benchmarks/llm_v2.py [--model SmolLM2-135M] [--quick] [--jobs N]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import llm_data as D  # noqa: E402
import llm_eval as E  # noqa: E402
from pulsar.llm import build as B  # noqa: E402
from pulsar.llm import intref as I  # noqa: E402
from pulsar.llm import model as M  # noqa: E402

G = {"method": "gptq", "bits": E.MLP16}
MAX_BITS = 4.5


def configs(m) -> dict:
    lin = m.linear_names()
    tab8 = lambda f: {n: f for n in lin}                                  # noqa: E731
    return {
        "W8": {"formats": "INT8", "method": "round", "bits": E.MLP16},
        "W4 GPTQ, shift per tile (decoder v1), row scale clipped (stage 9)": {"formats": "INT4", **G,
                                                                              "row_clip": True},
        "W4 GPTQ, shift per tile (decoder v1)": {"formats": "INT4", **G},
        "AF4 GPTQ, G = 8 (128 inputs)": {"formats": "AF4", **G, "aff_group": 8},
        "AF4 GPTQ, G = 2 (32 inputs)": {"formats": "AF4", **G, "aff_group": 2},
        "AF4 GPTQ, G = 1 (16 inputs)": {"formats": "AF4", **G, "aff_group": 1},
        "AF4 GPTQ, G = 8, no zero point": {"formats": "AF4", **G, "aff_group": 8, "zp": False},
        "AF4 GPTQ, G = 1, no zero point": {"formats": "AF4", **G, "aff_group": 1, "zp": False},
        "AF4 GPTQ, G = 8, table INT8": {"formats": tab8("AF4"), **G, "aff_group": 8},
        "AF4 GPTQ, G = 1, table INT8": {"formats": tab8("AF4"), **G, "aff_group": 1},
        "AF4 GPTQ, G = 2, alpha 0.75": {"formats": "AF4", **G, "aff_group": 2, "alpha": 0.75},
        "AF4 GPTQ, G = 2, all activations INT8": {"formats": "AF4", "method": "gptq", "bits": E.A8,
                                                  "aff_group": 2},
        "AF4 GPTQ, G = 1, alpha 0.75": {"formats": "AF4", **G, "aff_group": 1, "alpha": 0.75},
        # where the rest of the distance to the float model is: activations, not weights
        "AF4 GPTQ, G = 1, norm outputs INT16": {"formats": "AF4", "method": "gptq",
                                               "bits": {**E.MLP16, "n": 16}, "aff_group": 1},
        "AF4 GPTQ, G = 1, all activations wide (weights only)": {"formats": "AF4", "method": "gptq",
                                                                  "bits": E.WIDE, "alpha": 0.0,
                                                                  "aff_group": 1},
        "AF3 GPTQ, G = 2 (32 inputs)": {"formats": "AF3", **G, "aff_group": 2},
        "AF3 GPTQ, G = 1 (16 inputs)": {"formats": "AF3", **G, "aff_group": 1},
    }


SUBSET = ("W8", "W4 GPTQ, shift per tile (decoder v1)", "AF4 GPTQ, G = 8 (128 inputs)",
          "AF4 GPTQ, G = 1 (16 inputs)", "AF4 GPTQ, G = 1, table INT8", "AF3 GPTQ, G = 1 (16 inputs)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SmolLM2-135M", choices=list(D.MODELS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--subset", action="store_true", help="six rows (larger models)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    t0 = time.time()
    tag = a.model + ("-quick" if a.quick else "")
    cache = ROOT / "build" / "llm" / (tag + "-v2")
    cache.mkdir(parents=True, exist_ok=True)
    m = M.load_hf(D.model_dir(a.model))
    tok = D.tokenizer(a.model)
    train, test = D.wikitext("train", tok), D.wikitext("test", tok)
    n_cal, n_held = (4, 2) if a.quick else (32, 16)
    cal_w = D.windows(train, E.WINDOW, n_cal)
    held = D.windows(train, E.WINDOW, n_held, start=1_500_000)
    test_w = D.windows(test, E.WINDOW, 4 if a.quick else None)
    arc = D.arc_easy(tok, "test", 24 if a.quick else None)
    f = cache / "calib.pkl"
    if f.exists():
        cal = pickle.loads(f.read_bytes())
    else:
        cal = B.Calib(m, cal_w)
        f.write_bytes(pickle.dumps(cal))
    print(f"{a.model}: {m.n_weights():,} weights, calibration at {time.time() - t0:.0f} s", flush=True)
    cf = configs(m)
    if a.subset or a.quick:
        cf = {k: cf[k] for k in SUBSET}
    E._G.update(m=m, cals={None: (cal, cal_w)}, cache=cache, row_clip_default=False,
                more_cal=lambda n: None)
    nets = E.build_all(cf, cache, a.jobs)
    print(f"networks built at {time.time() - t0:.0f} s", flush=True)
    E._G["nets"] = nets
    hn = E.nll_windows(["FP", *nets], held, a.jobs, "held")
    held_ppl = {k: E.ppl(v, held) for k, v in hn.items()}
    bits = {k: q.weight_bits() for k, q in nets.items()}
    # the choice is among the rows with the reference activations (INT8, MLP inner path INT16):
    # the diagnostic rows change the activation hardware, not the weight format
    ok = {k: v for k, v in held_ppl.items()
          if k != "FP" and bits[k] <= MAX_BITS and cf[k].get("bits") == E.MLP16}
    chosen = min(ok, key=ok.get)
    print(f"held-out: {json.dumps(held_ppl, indent=1)}\nchosen on held-out (<= {MAX_BITS} bit): {chosen}",
          flush=True)
    tn = E.nll_windows(["FP", *nets], test_w, a.jobs, "test")
    pa = E.arc_predictions(["FP", *nets], arc, a.jobs)
    gold = np.array([x[2] for x in arc])
    rows = []
    for k in ["FP", *nets]:
        row = {"name": k, "held_ppl": held_ppl[k], "test_ppl": E.ppl(tn[k], test_w),
               "arc_easy": float((pa[k] == gold).mean()), "test_nll_per_window": tn[k].tolist()}
        if k != "FP":
            kw = cf[k]
            row.update(weight_bits=bits[k], chosen=k == chosen, act_bits={**I.BITS, **kw.get("bits", {})},
                       aff_group=kw.get("aff_group"), zp=kw.get("zp", True), alpha=kw.get("alpha", 0.5))
        rows.append(row)
        print(f"{k:70s} bits {row.get('weight_bits', 16):5.2f}  held {row['held_ppl']:8.3f}  "
              f"test {row['test_ppl']:8.3f}  ARC-Easy {100 * row['arc_easy']:5.1f} %", flush=True)
    res = {"model": a.model, "hf_repo": D.MODELS[a.model], "weights": m.n_weights(), "quick": a.quick,
           "window": E.WINDOW, "calibration_windows": len(cal_w), "held_out_windows": len(held),
           "test_windows": len(test_w), "test_tokens_scored": sum(len(w) - 1 for w in test_w),
           "arc_questions": len(arc), "max_bits_for_choice": MAX_BITS, "chosen": chosen,
           "rows": rows, "seconds": time.time() - t0}
    (E.OUT / f"llm_v2_{tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
