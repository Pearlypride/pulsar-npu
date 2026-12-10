#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 11: a small open language model through the PULSAR weight path, in software
-> results/llm_<model>.json (the report benchmarks/results/llm.md is written by llm_report.py).

Everything "PULSAR" here is the integer reference pulsar.llm.intref (no hardware exists
for a transformer): weights in the packed formats of stages 9 / 10 chosen by GPTQ,
integer activations, integer norm / softmax / SiLU.

Data, none of it shared between the three uses:
  * calibration (activation scales, Hessians): WikiText-2 *train*, the first 32 windows;
  * choices (ablations, layer sensitivities, the automatic mix): WikiText-2 *train*,
    windows taken from token 1,500,000 on;
  * final numbers: WikiText-2 *test* (perplexity over non-overlapping 512-token windows,
    every token but the first of a window is scored) and the ARC-Easy *test* questions
    (the answer whose text has the highest log-likelihood after "Question: ...\\nAnswer:").

  python benchmarks/llm_eval.py [--model SmolLM2-135M] [--quick] [--jobs N]
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker process

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import llm_data as D  # noqa: E402
from pulsar.llm import build as B  # noqa: E402
from pulsar.llm import intref as I  # noqa: E402
from pulsar.llm import model as M  # noqa: E402

OUT = ROOT / "benchmarks" / "results"
WINDOW = 512
A8 = {}                                                   # every activation INT8
MLP16 = {"g": 16, "u": 16, "sg": 16, "m": 16}             # the gated MLP's inner path INT16
WIDE = {**{k: 16 for k in I.BITS}, "res": 32, "p": 16}
AUTO_BITS = 4.0                # budget of the automatic mix: the memory of uniform INT4
_G: dict = {}


def _pool(workers):
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork"))


# ----------------------------------------------------------------------------- building
def _fname(key: str) -> str:
    """File-name part of a network key; an automatic mix adds a hash of its formats."""
    name = key.replace("/", "_").replace(" ", "_")
    kw = _G.get("kw", {}).get(key)
    if kw is not None and key.startswith("auto"):
        import hashlib
        name += "-" + hashlib.md5(json.dumps(kw["formats"], sort_keys=True).encode()).hexdigest()[:8]
    return name


def _calib_job(i):
    return B.Calib(_G["m"], _G["cal_chunks"][i], rows=4)   # as many sampled rows as the 32-window set


def _build_job(key):
    kw = dict(_G["configs"][key])
    kw.setdefault("row_clip", _G.get("row_clip_default", True))   # stage-11 rows: the stage-9 quantizer
    t0 = time.time()
    cal, cal_w = _G["cals"][kw.pop("calib", None)]
    q = B.quantize(_G["m"], cal, cal_w, **kw)
    q.warm(False)
    return key, q, time.time() - t0


def build_all(configs: dict, cache: Path, jobs: int) -> dict:
    """Integer models of the configurations, built in parallel, cached on disk."""
    out, todo = {}, {}
    _G.setdefault("kw", {}).update(configs)
    for key, kw in configs.items():
        f = cache / (_fname(key) + ".pkl")
        if f.exists():
            out[key] = pickle.loads(f.read_bytes())
        else:
            todo[key] = kw
    _G["configs"] = todo
    for n in {kw.get("calib") for kw in todo.values()} - set(_G["cals"]):
        _G["cals"][n] = _G["more_cal"](n)                 # a larger calibration set, on demand
    if todo:
        mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
        with _pool(max(1, min(jobs, len(todo), int(mem_gb // 5)))) as pool:      # ~3 GB per build
            from concurrent.futures import as_completed
            for fut in as_completed([pool.submit(_build_job, k) for k in todo]):
                key, q, sec = fut.result()
                out[key] = q
                (cache / (_fname(key) + ".pkl")).write_bytes(pickle.dumps(q))
                print(f"built {key} in {sec:.0f} s", flush=True)
    return {k: out[k] for k in configs}


# ----------------------------------------------------------------------------- measuring
def _logits(key, tokens, rows=None):
    fm = _G["m"] if key == "FP" else _G.get("float", {}).get(key)   # float models (llm_grid.py)
    if fm is not None:
        lg = M.forward(fm, tokens)
        return lg if rows is None else lg[rows]
    return _G["nets"][key].logits(tokens, rows)


def _nll_job(args):
    key, lo, hi = args
    return [float(M.nll(_logits(key, w)[:-1], w[1:]).sum()) for w in _G["windows"][lo:hi]]


def _per_key(fn, keys: list, n: int, jobs: int, chunk: int, tag: str) -> dict:
    """fn over (key, lo, hi) chunks; one network at a time has its float weights in memory.
    Finished keys are kept in <cache>/evals/ (a spot interruption does not start over)."""
    out = {}
    store = _G["cache"] / "evals"
    store.mkdir(exist_ok=True)
    for k in keys:
        f = store / f"{tag}-{n}-{_fname(k)}.json"
        if f.exists():
            out[k] = np.array(json.loads(f.read_text()))
            continue
        q = _G.get("nets", {}).get(k)
        if q is not None:
            q.warm()
        with _pool(jobs) as pool:
            res = pool.map(fn, [(k, lo, min(lo + chunk, n)) for lo in range(0, n, chunk)])
            out[k] = np.array([v for r in res for v in r])
        if q is not None:
            q.warm(False)
        f.write_text(json.dumps(out[k].tolist()))
    return out


def nll_windows(keys: list, windows: list, jobs: int, tag: str, chunk: int = 2) -> dict:
    """Summed NLL per window for every network key."""
    _G["windows"] = windows
    return _per_key(_nll_job, keys, len(windows), jobs, chunk, tag)


def ppl(nll_sums: np.ndarray, windows: list) -> float:
    return float(np.exp(nll_sums.sum() / sum(len(w) - 1 for w in windows)))


def _arc_job(args):
    key, lo, hi = args
    res = []
    for ctx, conts, _ in _G["arc"][lo:hi]:
        scores = []
        for c in conts:
            toks = np.array(ctx + c, np.int64)
            rows = np.arange(len(ctx) - 1, len(toks) - 1)
            scores.append(-float(M.nll(_logits(key, toks, rows), toks[rows + 1]).sum()))
        res.append(int(np.argmax(scores)))
    return res


def arc_predictions(keys: list, arc: list, jobs: int, chunk: int = 8) -> dict:
    _G["arc"] = arc
    return _per_key(_arc_job, keys, len(arc), jobs, chunk, "arc")


def swap(base: I.QModel, layers: dict) -> I.QModel:
    """base with some linear layers replaced (shallow: everything else is shared)."""
    q = copy.copy(base)
    q.lin = {**base.lin, **layers}
    return q


def auto_mix(sens: dict, budget: float):
    """Formats per layer from the single-layer sensitivities: start from INT8 everywhere and
    take the steps INT8 -> INT4 -> INT3 in the order of loss per bit saved (on the lower
    convex hull of every layer's (bits, loss) points) until the average is <= budget; then
    undo the most costly steps that still fit."""
    opts = (("INT8", 8), ("INT4", 4), ("INT3", 3))
    moves = []
    for n, v in sens.items():
        pts = [(8, 0.0, "INT8"), (4, v["INT4"], "INT4"), (3, v["INT3"], "INT3")]
        hull = [pts[0]]
        for b, loss, f in pts[1:]:
            while len(hull) > 1 and ((loss - hull[-1][1]) / (hull[-1][0] - b)
                                     <= (hull[-1][1] - hull[-2][1]) / (hull[-2][0] - hull[-1][0])):
                hull.pop()
            hull.append((b, loss, f))
        for a_, b_ in zip(hull, hull[1:]):
            moves.append(((b_[1] - a_[1]) / (a_[0] - b_[0]), n, b_[2], (a_[0] - b_[0]) * v["weights"]))
    total = sum(v["weights"] for v in sens.values())
    size = lambda f: sum(dict(opts)[f[k]] * sens[k]["weights"] for k in sens)   # noqa: E731
    fm, done = {n: "INT8" for n in sens}, []
    for _, n, f, gain in sorted(moves, key=lambda t: (t[0], t[1])):
        if size(fm) <= budget * total:
            break
        done.append((n, fm[n]))
        fm[n] = f
    # The last step can be a large layer and land well below the budget: give the spare
    # bits back, undoing earlier steps from the most costly one while the budget holds.
    for n, before in reversed(done[:-1]):
        trial = {**fm, n: before}
        if all(m != n for m, _ in done[done.index((n, before)) + 1:]) and size(trial) <= budget * total:
            fm = trial
    return fm, 8.0 * total - size(fm), 8.0 * total


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SmolLM2-135M", choices=list(D.MODELS))
    ap.add_argument("--quick", action="store_true", help="small sets (smoke test)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--no-sensitivity", action="store_true", help="skip the per-layer table and the automatic mix")
    a = ap.parse_args()
    t0 = time.time()
    tag = a.model + ("-quick" if a.quick else "")
    cache = ROOT / "build" / "llm" / tag
    cache.mkdir(parents=True, exist_ok=True)
    m = M.load_hf(D.model_dir(a.model))
    tok = D.tokenizer(a.model)
    train, test = D.wikitext("train", tok), D.wikitext("test", tok)
    n_cal, n_held, n_sens = (4, 2, 1) if a.quick else (32, 16, 4)
    cal_w = D.windows(train, WINDOW, n_cal)
    held = D.windows(train, WINDOW, n_held, start=1_500_000)
    test_w = D.windows(test, WINDOW, 4 if a.quick else None)
    arc = D.arc_easy(tok, "test", 24 if a.quick else None)
    f = cache / "calib.pkl"
    if f.exists():
        cal = pickle.loads(f.read_bytes())
    else:
        cal = B.Calib(m, cal_w)
        f.write_bytes(pickle.dumps(cal))
    print(f"{a.model}: {m.n_weights():,} weights, calibration at {time.time() - t0:.0f} s", flush=True)
    def more_cal(n):                                      # the first n train windows (they include cal_w)
        ws = D.windows(train, WINDOW, n)
        fc = cache / f"calib{n}.pkl"
        if not fc.exists():
            _G["cal_chunks"] = [ws[i:i + 4] for i in range(0, n, 4)]
            with _pool(min(a.jobs, len(_G["cal_chunks"]))) as pool:
                parts = list(pool.map(_calib_job, range(len(_G["cal_chunks"]))))
            fc.write_bytes(pickle.dumps(B.Calib.merged(parts)))
        return pickle.loads(fc.read_bytes()), ws
    _G.update(m=m, cals={None: (cal, cal_w)}, more_cal=more_cal, cache=cache)

    # 1. Number formats of the activations, weights INT8 by rounding: which tensor needs
    #    more than 8 bits. Measured on held-out training text.
    r8 = {"formats": "INT8", "method": "round"}
    abl = {"A8": {**r8, "bits": A8},
           "A8, one scale for the inputs of o_proj / down_proj": {**r8, "bits": A8, "per_channel": ()},
           "A8, no per-channel scale folding (alpha 0)": {**r8, "bits": A8, "alpha": 0.0},
           "A8, scale folding alpha 0.25": {**r8, "bits": A8, "alpha": 0.25},
           "A8, scale folding alpha 0.75": {**r8, "bits": A8, "alpha": 0.75},
           "A8, MLP product INT16": {**r8, "bits": {"m": 16}},
           "A8, MLP inner path INT16": {**r8, "bits": MLP16},
           "A8 + MLP16, norm outputs INT16": {**r8, "bits": {**MLP16, "n": 16}},
           "A8 + MLP16, q / k / v / mix INT16": {**r8, "bits": {**MLP16, "qk": 16, "v": 16, "a": 16}},
           "A8 + MLP16, probabilities 16 bit": {**r8, "bits": {**MLP16, "p": 16}},
           "A8 + MLP16, residual INT32": {**r8, "bits": {**MLP16, "res": 32}},
           "all wide (16 / 32 bit)": {**r8, "bits": WIDE, "alpha": 0.0}}
    if a.quick:
        abl = {k: abl[k] for k in ("A8", "A8, MLP inner path INT16", "all wide (16 / 32 bit)")}
    # 2. Weights. The main rows use A8 + MLP16; "A8" rows show the strict INT8 variant.
    g = {"method": "gptq", "bits": MLP16}
    rows = {"W8": {"formats": "INT8", "method": "round", "bits": MLP16},
            "W4 rounding": {"formats": "INT4", "method": "round", "bits": MLP16},
            "W4 GPTQ, local Hessians": {"formats": "INT4", **g, "sequential": False},
            "W4 GPTQ": {"formats": "INT4", **g},
            "W4 GPTQ, table INT8": {"formats": {n: "INT4" for n in m.linear_names()}, **g},
            "W4 GPTQ, table INT8, 128 calibration windows": {"formats": {n: "INT4" for n in m.linear_names()},
                                                             **g, "calib": 128},
            "W4 GPTQ, 128 calibration windows": {"formats": "INT4", **g, "calib": 128},
            # the same format, the row scale without clipping (chosen on held-out text, llm_grid.py)
            "W4 GPTQ, row scale without clipping": {"formats": "INT4", **g, "row_clip": False},
            "W4 GPTQ, row scale without clipping, table INT8": {"formats": {n: "INT4" for n in m.linear_names()},
                                                                **g, "row_clip": False},
            "W3 GPTQ, row scale without clipping": {"formats": "INT3", **g, "row_clip": False},
            "W4 GPTQ, row scale without clipping, all A8": {"formats": "INT4", "method": "gptq", "bits": A8,
                                                            "row_clip": False},
            "W3 GPTQ": {"formats": "INT3", **g},
            "W3 GPTQ, local Hessians": {"formats": "INT3", **g, "sequential": False},
            # diagnostics (held-out text only). Where 4 bits break: one group of layers in
            # INT4, the rest INT8; the weights alone (wide activations); other scale choices
            "diag: INT4 only the table": {"formats": {"head": "INT4"}, **g},
            "diag: INT4 only attention (q, k, v, o)": {"formats": {n: "INT4" for n in m.linear_names()
                                                             if n.split(".")[1] in ("q", "k", "v", "o")}, **g},
            "diag: INT4 only MLP (gate, up, down)": {"formats": {n: "INT4" for n in m.linear_names()
                                                           if n.split(".")[1] in ("gate", "up", "down")}, **g},
            "diag: W4 GPTQ, separate INT8 embedding": {"formats": "INT4", **g, "untied_embedding": True},
            "diag: W4 GPTQ, alpha 0": {"formats": "INT4", **g, "alpha": 0.0},
            "diag: W4 GPTQ, alpha 0.25": {"formats": "INT4", **g, "alpha": 0.25},
            "diag: W4 GPTQ, norm outputs INT16, alpha 0": {"formats": "INT4", "method": "gptq",
                                                     "bits": {**MLP16, "n": 16}, "alpha": 0.0},
            "diag: W4 GPTQ, all wide (weights only)": {"formats": "INT4", "method": "gptq", "bits": WIDE, "alpha": 0.0},
            "diag: W3 GPTQ, all wide (weights only)": {"formats": "INT3", "method": "gptq", "bits": WIDE, "alpha": 0.0},
            "diag: W4 rounding, all wide (weights only)": {"formats": "INT4", "method": "round", "bits": WIDE,
                                                     "alpha": 0.0},
            "W8, all A8": {"formats": "INT8", "method": "round", "bits": A8},
            "W4 GPTQ, all A8": {"formats": "INT4", "method": "gptq", "bits": A8}}
    if a.quick:
        rows = {k: rows[k] for k in ("W8", "W4 rounding", "W4 GPTQ, local Hessians", "W4 GPTQ", "W3 GPTQ",
                                      "W3 GPTQ, local Hessians")}
    nets = build_all({**{"abl: " + k: v for k, v in abl.items()}, **rows}, cache, a.jobs)
    print(f"networks built at {time.time() - t0:.0f} s", flush=True)
    _G["nets"] = nets
    hn = nll_windows(["FP", *nets], held, a.jobs, "held")
    held_ppl = {k: ppl(v, held) for k, v in hn.items()}
    print("held-out train perplexity:", json.dumps(held_ppl, indent=1), flush=True)

    # 3. Sensitivity of every layer (held-out training text): the layer alone in INT4 /
    #    INT3 with local GPTQ, everything else INT8. Then the automatic mix (auto_mix) for
    #    the memory of uniform INT4; the mix itself is built with sequential GPTQ.
    sens, auto_formats = {}, None
    if not a.no_sensitivity:
        base, sw = nets["W8"], held[:n_sens]
        cands = {"INT4": nets["W4 GPTQ, local Hessians"], "INT3": nets["W3 GPTQ, local Hessians"]}
        names = list(base.lin)
        _G["nets"] = {**{f"{n}|{f}": swap(base, {n: c.lin[n]}) for n in names for f, c in cands.items()},
                      "W8": base}
        for qq in (base, *cands.values()):              # shared by every variant and every worker
            qq.warm()
        _G["windows"] = sw
        fs = cache / "evals" / f"sens-{len(sw)}.json"
        fs.parent.mkdir(exist_ok=True)
        sn = {k: np.array(v) for k, v in json.loads(fs.read_text()).items()} if fs.exists() else {}
        todo = [(k, 0, len(sw)) for k in _G["nets"] if k not in sn]
        with _pool(a.jobs) as pool:
            for lo in range(0, len(todo), 120):             # saved in parts
                part = todo[lo:lo + 120]
                sn.update({k: np.array(r) for (k, _, _), r in zip(part, pool.map(_nll_job, part))})
                fs.write_text(json.dumps({k: v.tolist() for k, v in sn.items()}))
        for qq in (base, *cands.values()):
            qq.warm(False)
        ntok = sum(len(w) - 1 for w in sw)
        for n in names:
            sens[n] = {"weights": int(base.lin[n].w8.size),
                       **{f: float((sn[f"{n}|{f}"].sum() - sn["W8"].sum()) / ntok) for f in cands}}
        size = {n: sens[n]["weights"] for n in names}
        auto_formats, saved, total = auto_mix(sens, AUTO_BITS)
        key = f"auto (INT8 / INT4 / INT3, <= {AUTO_BITS:g} bit)"
        rows[key] = {"formats": auto_formats, **g}
        nets.update(build_all({key: rows[key]}, cache, a.jobs))
        print(f"sensitivity and automatic mix at {time.time() - t0:.0f} s: "
              + ", ".join(f"{f} {sum(size[n] for n in names if auto_formats[n] == f) / sum(size.values()):.0%}"
                          for f in ("INT8", "INT4", "INT3")), flush=True)

    # 4. Final numbers.
    final = [k for k in nets if not k.startswith(("abl: ", "diag: "))]   # the others: held-out text only
    _G["nets"] = {k: nets[k] for k in final}
    tn = nll_windows(["FP", *final], test_w, a.jobs, "test")
    print(f"test perplexity at {time.time() - t0:.0f} s", flush=True)
    ap_ = arc_predictions(["FP", *final], arc, a.jobs)
    gold = np.array([x[2] for x in arc])
    ntest = sum(len(w) - 1 for w in test_w)
    out_rows = []
    for k in ["FP", *final]:
        q = nets.get(k)
        row = {"name": k, "test_ppl": ppl(tn[k], test_w), "held_ppl": held_ppl.get(k),
               "test_nll_per_window": tn[k].tolist(),
               "arc_easy": float((ap_[k] == gold).mean()), "arc_agree_fp": float((ap_[k] == ap_["FP"]).mean())}
        if q is not None:
            kw = rows[k]
            row.update(weight_bits=q.weight_bits(), method=kw["method"], calibration_windows=kw.get("calib", len(cal_w)),
                       sequential=kw.get("sequential", True) if kw["method"] == "gptq" else None,
                       act_bits={**I.BITS, **kw.get("bits", {})},
                       formats=kw["formats"] if isinstance(kw["formats"], str) else "mixed")
        out_rows.append(row)
        print(f"{k:38s} test ppl {row['test_ppl']:8.3f}  ARC-Easy {100 * row['arc_easy']:5.1f} %", flush=True)
    res = {"model": a.model, "hf_repo": D.MODELS[a.model], "weights": m.n_weights(), "quick": a.quick,
           "config": {"d": m.cfg.d, "layers": m.cfg.layers, "heads": m.cfg.heads, "kv_heads": m.cfg.kv_heads,
                      "ffn": m.cfg.ffn, "vocab": m.cfg.vocab},
           "window": WINDOW, "calibration_windows": len(cal_w), "held_out_windows": len(held),
           "sensitivity_windows": n_sens, "test_windows": len(test_w), "test_tokens_scored": ntest,
           "arc_questions": len(arc), "arc_std_error_pp": 100 * float(np.sqrt(0.25 / max(len(arc), 1))),
           "ablation_held_ppl": {k[5:]: held_ppl[k] for k in held_ppl if k.startswith("abl: ")},
           "diagnostic_held_ppl": {k[6:]: held_ppl[k] for k in held_ppl if k.startswith("diag: ")},
           "ablation_bits": {k: {**I.BITS, **v.get("bits", {})} for k, v in abl.items()},
           "held_ppl_fp": held_ppl["FP"], "rows": out_rows, "sensitivity": sens,
           "auto_formats": auto_formats, "auto_bits": AUTO_BITS, "jobs": a.jobs, "seconds": time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"llm_{tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
