#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 9: weight formats below 8 bits -> benchmarks/results/wfmt.{md,json} (ADR-0024).

For MNIST-CNN and ResNet-18 and for every weight format (INT8, INT4, INT3, INT2, the
codebooks CB4 / CB3 / CB2, ternary) plus the automatic per-layer choice:
  * accuracy — MNIST: measured on the 10 000 test images (program semantics: the NumPy
    network reference the golden machine and the RTL are verified against). ResNet-18:
    there is no ImageNet data here, so what is measured is the agreement with the INT8
    network on synthetic images (top-1 equal, output distortion), NOT ImageNet accuracy;
  * weight memory — bytes of the packed weight tiles (+ codebooks) in the compiled image;
  * latency — cycles predicted statically by the cycle-exact model for the KV260
    configuration (N = 16) with the weight decoder (W_PACK = 1), and the guaranteed bound
    under the KV260 DDR model for MNIST.
The calibration sets (format choice, codebooks need none) are disjoint from the test
sets: MNIST training images; other synthetic images for ResNet-18.

  python benchmarks/wfmt_eval.py [--quick] [--skip-resnet] [--report-only]
`--report-only` rebuilds the .md from wfmt.json and build/syn_wfmt/report.json (the Yosys
estimates, `make synth-wfmt`), which is copied to benchmarks/results/wfmt_synth.json.
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker process

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "benchmarks" / "models"))

from pulsar.compiler.backend import compile_network  # noqa: E402
from pulsar.compiler.onnx_frontend import load_qdq  # noqa: E402
from pulsar.compiler.reference import network_reference  # noqa: E402
from pulsar.config import PulsarConfig  # noqa: E402
from pulsar.golden.machine import Machine  # noqa: E402
from pulsar.isa.encoding import Conv  # noqa: E402
from pulsar.perf.axi_mem import KV260_DDR, MemTiming  # noqa: E402
from pulsar.perf.cyclesim import simulate  # noqa: E402
from pulsar.wfmt.gptq import collect_hessians  # noqa: E402
from pulsar.wfmt.select import (Calibration, apply_formats, bias_correct,  # noqa: E402
                                choose_formats, quantize_all, total_weight_bytes,
                                uniform_formats)

MODELS = ROOT / "benchmarks" / "models"
DATA = ROOT / "benchmarks" / "data" / "mnist"
OUT = ROOT / "benchmarks" / "results"
FORMATS = ["INT4", "INT3", "INT2", "CB4", "CB3", "CB2", "TERN", "AF4", "AF3"]
CLIP_FORMATS = ("INT4", "INT3", "INT2")     # stage 12: row scale clipped or not, chosen on held-out
GPTQ = " + GPTQ"                           # row suffix: codes chosen by GPTQ (ADR-0025)
CFG = PulsarConfig(w_pack=True, w_aff=True, w_zp=True)   # KV260 configuration, decoder v2
CFG_RAW = PulsarConfig()                   # the stage-8 hardware (no decoder)
_G: dict = {}


def _pool(workers: int):
    return ProcessPoolExecutor(max_workers=workers,
                               mp_context=multiprocessing.get_context("fork"))


def _cycles(args) -> int:
    key, cfg, timing = args
    cm = _G["cm"][key]
    return simulate(cm.words, cfg, timing, cm.prog_addr).cycles


def _eval_chunk(args):
    key, lo, hi = args
    net, xs = _G["nets"][key], _G["xs"]
    return [network_reference(net, xs[i]).reshape(-1) for i in range(lo, hi)]


def _outputs(keys: list, n: int, workers: int, chunk: int) -> dict:
    """Network outputs of every variant on the test set: {key: [n, classes]}."""
    jobs = [(k, lo, min(lo + chunk, n)) for k in keys for lo in range(0, n, chunk)]
    with _pool(workers) as pool:
        res = list(pool.map(_eval_chunk, jobs))
    out = {k: [] for k in keys}
    for (k, _, _), r in zip(jobs, res):
        out[k] += r
    return {k: np.stack(v) for k, v in out.items()}


MODES = ("none", "local", "sequential")       # simplest first: ties go to the simpler


def _with_bc(raw, cal, mode: str):
    return raw if mode == "none" else bias_correct(raw, cal.xs, cal.base,
                                                   sequential=mode == "sequential")


def _variants(net, n: int, cal_xs, cal_labels, held_xs, held_labels, auto: dict, workers: int):
    """{label: quantized network} for the uniform formats and the automatic choices, the
    selection objects of the automatic ones, and how the bias-correction variant was
    chosen: with INT4 weights on a held-out set that is neither the calibration nor the
    test set (accuracy with labels, else the output distortion against INT8)."""
    nets = {"INT8": net}
    cal = Calibration(net, cal_xs, cal_labels)
    held = Calibration(net, held_xs, held_labels)
    hess = collect_hessians(net, cal_xs, workers=workers)      # GPTQ: the calibration set
    sels, choice = {}, {}
    for how, sfx, opts in (("rounding", "", {}),
                           ("GPTQ", GPTQ, {"hessians": hess, "method": "gptq"})):
        memo = quantize_all(net, n, FORMATS, workers=workers, **opts)   # every layer / format
        per, scores, clip = {}, {}, {}   # bias correction (and row scale): per format, held-out
        for f in FORMATS:
            raws = {"clip": apply_formats(net, uniform_formats(net, f), n, memo=memo, **opts)}
            if f in CLIP_FORMATS:
                raws["noclip"] = apply_formats(net, uniform_formats(net, f), n, row_clip=False, **opts)
            cand = {(c, m): _with_bc(r, cal, m) for c, r in raws.items() for m in MODES}
            sc = {k: held.score(v) for k, v in cand.items()}
            sv = {k: sc[k].accuracy if held_labels is not None else -sc[k].nmse for k in cand}
            order = list(cand)
            best = max(order, key=lambda k: (sv[k], -order.index(k)))
            clip[f], per[f] = best
            scores[f] = {m: sv[(best[0], m)] for m in MODES}
            scores[f]["row_scale"] = {c: max(sv[(c, m)] for m in MODES) for c in raws}
            nets[f + sfx] = cand[best]
        mode, hs = per["INT4"], scores["INT4"]         # the automatic mixes: the INT4 choice
        table = None
        for label, kw in auto.items():
            sel, qn = choose_formats(net, cal_xs, n, labels=cal_labels, cal=cal, table=table,
                                     memo=memo, workers=workers, bias_correction=mode != "none",
                                     bias_sequential=mode == "sequential", **opts, **kw)
            table = sel.table
            nets[label + sfx], sels[label + sfx] = qn, sel
        choice[how] = {"chosen": mode, "per_format": per, "per_format_scores": scores,
                       "row_scale_per_format": clip,
                       "held_out_images": len(held_xs),
                       "metric": "accuracy" if held_labels is not None else "minus output NMSE",
                       "scores": hs}
    return nets, sels, choice


def _machine_check(nets: dict, xq, cfg) -> None:
    """Golden machine == network reference on one input for every variant."""
    for label, net in nets.items():
        cm = _G["cm"][label]
        mach = Machine(cfg, cm.image_with_input(xq)).run(cm.program, max_insns=10 ** 7)
        assert np.array_equal(cm.read_tensor(mach.dram), network_reference(net, xq)), label


def _rows(nets: dict, sels: dict, outs: dict, labels, cyc: dict, bound: dict | None) -> list:
    ref = outs["INT8"].astype(np.float64)
    rows = []
    for label, net in nets.items():
        o = outs[label].astype(np.float64)
        den = (ref ** 2).sum(axis=1)
        nmse = float(np.mean(((o - ref) ** 2).sum(axis=1) / np.maximum(den, 1e-30)))
        fm = sels[label].formats if label in sels else None
        row = {"format": label, "method": "gptq" if label.endswith(GPTQ) else
               "none" if label == "INT8" else "rounding",
               "weight_bytes": total_weight_bytes(net, CFG.n),
               "agree_int8": float((o.argmax(1) == ref.argmax(1)).mean()), "nmse": nmse,
               "cycles": cyc[label], "layers": fm}
        if labels is not None:
            row["accuracy"] = float((o.argmax(1) == labels).mean())
        if bound is not None:
            row["bound_cycles"] = bound[label]
        if label in sels:
            s = sels[label]
            row["budget"] = {"max_bytes": s.max_bytes, "max_drop": s.max_drop,
                             "meets_bytes": s.meets_bytes, "meets_drop": s.meets_drop,
                             "calibration_loss": s.loss}
        rows.append(row)
    by = {r["format"]: r for r in rows}
    for r in rows:      # GPTQ changes weight values only: bytes, cycles and bound stay
        twin = by.get(r["format"][:-len(GPTQ)]) if r["format"].endswith(GPTQ) else None
        if twin is not None and r["layers"] is None:
            assert all(r.get(k) == twin.get(k) for k in ("weight_bytes", "cycles", "bound_cycles")), \
                r["format"]
    return rows


def run_mnist(n_test: int, n_cal: int, workers: int) -> dict:
    model = MODELS / "mnist_cnn_int8.onnx"
    net = load_qdq(str(model), "mnist_cnn")
    def images(name, count):  # noqa: E306
        raw = np.frombuffer(gzip.open(DATA / f"{name}-images-idx3-ubyte.gz").read(), np.uint8,
                            offset=16).reshape(-1, 28, 28, 1)[:count]
        lab = np.frombuffer(gzip.open(DATA / f"{name}-labels-idx1-ubyte.gz").read(), np.uint8,
                            offset=8)[:count]
        return [net.input.quantize(x.astype(np.float32) / 255.0) for x in raw], lab.astype(int)
    tr_xs, tr_lab = images("train", n_cal + (200 if n_cal < 1000 else 2000))
    cal_xs, cal_lab = tr_xs[:n_cal], tr_lab[:n_cal]
    held_xs, held_lab = tr_xs[n_cal:], tr_lab[n_cal:]         # other training images
    xs, lab = images("t10k", n_test)
    b8 = total_weight_bytes(net, CFG.n)
    auto = {"AUTO (accuracy loss <= 0.5 pp)": {"max_drop": 0.005},
            "AUTO (weights <= 30 % of INT8)": {"max_bytes": int(0.30 * b8)}}
    nets, sels, choice = _variants(net, CFG.n, cal_xs, cal_lab, held_xs, held_lab, auto, workers)
    _G.update(nets=nets, xs=xs, cm={k: compile_network(v, CFG, dram_size=1 << 21)
                                    for k, v in nets.items()})
    _G["cm"]["INT8 (no decoder)"] = compile_network(net, CFG_RAW, dram_size=1 << 21)
    _machine_check(nets, xs[0], CFG)
    outs = _outputs(list(nets), len(xs), workers, 250)
    jobs = [(k, CFG, t) for k in nets for t in (MemTiming(), KV260_DDR.ideal(), KV260_DDR.wcet())]
    jobs += [("INT8 (no decoder)", CFG_RAW, t)
             for t in (MemTiming(), KV260_DDR.ideal(), KV260_DDR.wcet())]
    with _pool(workers) as pool:
        c = list(pool.map(_cycles, jobs))
    cyc = {k: c[3 * i] for i, k in enumerate(nets)}
    ideal = {k: c[3 * i + 1] for i, k in enumerate(nets)}
    bound = {k: c[3 * i + 2] for i, k in enumerate(nets)}
    rows = _rows(nets, sels, outs, lab, cyc, bound)
    for r in rows:
        r["ddr_ideal_cycles"] = ideal[r["format"]]
    raw = c[-3:]
    return {"model": "MNIST-CNN", "test_images": len(xs), "calibration_images": len(cal_xs),
            "calibration": "first MNIST training images", "rows": rows, "bias_choice": choice,
            "int8_no_decoder": {"cycles": raw[0], "ddr_ideal_cycles": raw[1],
                                "bound_cycles": raw[2]},
            "tiles": {k: sum(isinstance(i, Conv) for i in _G["cm"][k].program) for k in nets},
            "reports": {k: s.report() for k, s in sels.items()},
            "configs": {k: s.config() for k, s in sels.items()}}


def run_resnet(n_test: int, n_cal: int, workers: int) -> dict:
    from resnet18 import synthetic_images
    net = load_qdq(str(MODELS / "resnet18_int8.onnx"), "resnet18")
    quant = lambda imgs: [net.input.quantize(x.transpose(1, 2, 0)) for x in imgs]  # noqa: E731
    cal_xs = quant(synthetic_images(n_cal, seed=11))
    held_xs = quant(synthetic_images(max(2, n_cal // 2), seed=13))
    xs = quant(synthetic_images(n_test, seed=7))
    assert not any(np.array_equal(c, x) for c in cal_xs + held_xs for x in xs), \
        "calibration leaks into the test set"
    b8 = total_weight_bytes(net, CFG.n)
    auto = {"AUTO (weights <= 40 % of INT8)": {"max_bytes": int(0.40 * b8)},
            "AUTO (weights <= 30 % of INT8)": {"max_bytes": int(0.30 * b8)}}
    t0 = time.time()
    nets, sels, choice = _variants(net, CFG.n, cal_xs, None, held_xs, None, auto, workers)
    print(f"resnet18: variants ready in {time.time() - t0:.0f} s", flush=True)
    _G.update(nets=nets, xs=xs, cm={k: compile_network(v, CFG, dram_size=1 << 26)
                                    for k, v in nets.items()})
    _G["cm"]["INT8 (no decoder)"] = compile_network(net, CFG_RAW, dram_size=1 << 26)
    outs = _outputs(list(nets), len(xs), workers, 1)
    print(f"resnet18: outputs ready at {time.time() - t0:.0f} s", flush=True)
    jobs = [(k, CFG, MemTiming()) for k in nets] + [("INT8 (no decoder)", CFG_RAW, MemTiming())]
    with _pool(workers) as pool:
        c = list(pool.map(_cycles, jobs))
    cyc = dict(zip(nets, c))
    rows = _rows(nets, sels, outs, None, cyc, None)
    return {"model": "ResNet-18", "test_images": len(xs), "calibration_images": len(cal_xs),
            "calibration": "synthetic images (another seed)", "rows": rows, "bias_choice": choice,
            "int8_no_decoder": {"cycles": c[-1]},
            "tiles": {k: sum(isinstance(i, Conv) for i in _G["cm"][k].program) for k in nets},
            "reports": {k: s.report() for k, s in sels.items()},
            "configs": {k: s.config() for k, s in sels.items()}}


# ----------------------------------------------------------------------------- report
def _synth() -> list:
    src = ROOT / "build" / "syn_wfmt" / "report.json"
    dst = OUT / "wfmt_synth.json"
    if src.exists():
        rep = json.loads(src.read_text())
        rows = []
        for r in rep["results"]:
            p, res = r["params"], r["classes"]
            rows.append({"N": int(p.get("N", 0)), "W_PACK": int(p.get("W_PACK", 0)),
                         "W_AFF": int(p.get("W_AFF", 0)), "W_ZP": int(p.get("W_ZP", 0)),
                         "target": r.get("target"), "LUT": res.get("LUT"), "FF": res.get("FF"),
                         "DSP": res.get("DSP"), "BRAM": res.get("BRAM")})
        rows.sort(key=lambda r: (r["N"], r["W_PACK"], r.get("W_AFF", 0), r.get("W_ZP", 0)))
        dst.write_text(json.dumps(rows, indent=2) + "\n")
    return json.loads(dst.read_text()) if dst.exists() else []


def _rtl_latency() -> list:
    """MNIST RTL latency runs with packed weights (`make latency-wfmt`): summary of
    build/sim/top-latency-wfmt/*/mnist_latency_<fmt>.json, kept in wfmt_rtl.json."""
    dst = OUT / "wfmt_rtl.json"
    by: dict = {}
    files = sorted((ROOT / "build" / "sim").glob("top-latency-wfmt*/*/mnist_latency_*.json"))
    shard = lambda f: "of" in f.parent.parent.name.split("-s")[-1]  # noqa: E731
    sharded = {json.loads(f.read_text())["weights"] for f in files if shard(f)}
    for f in files:
        d = json.loads(f.read_text())                       # shards of a format are merged
        if d["weights"] in sharded and not shard(f):
            continue                    # an older single-simulation run of the same format
        e = by.setdefault(d["weights"], {"cyc": [], "run": {}, "ideal": d["ideal"],
                                         "bound": d["fast_bound"]})
        e["cyc"] += [r["cycles"] for r in d["runs"]]
        e["run"].update({(f.parent.parent.name.split("-s")[-1], r["image"]): r["cycles"]
                         for r in d["runs"]})
    rows = [{"weights": k, "runs": len(e["cyc"]), "min": min(e["cyc"]), "max": max(e["cyc"]),
             "ideal": e["ideal"], "bound": e["bound"], "all_within_bound": max(e["cyc"]) <= e["bound"]}
            for k, e in by.items()]
    for r in rows:      # GPTQ runs: every run has the cycle count of the rounded weights' run
        twin = by.get(r["weights"][:-5]) if r["weights"].endswith("-GPTQ") else None
        if twin is not None:
            mine = by[r["weights"]]["run"]
            r["same_cycles_as_rounding"] = bool(mine) and \
                all(twin["run"].get((s.replace("-GPTQ", ""), i)) == c for (s, i), c in mine.items())
    if rows:
        dst.write_text(json.dumps(rows, indent=2) + "\n")
    return json.loads(dst.read_text()) if dst.exists() else []


def _rtl_gptq() -> list:
    """ResNet-18 layers with GPTQ weights on the RTL (`make rtl-gptq`), kept in
    wfmt_rtl_gptq.json."""
    dst = OUT / "wfmt_rtl_gptq.json"
    src = sorted((ROOT / "build" / "sim").glob("top-resnet-gptq/*/resnet_gptq_layers.json"))
    if src:
        dst.write_text(json.dumps(json.loads(src[-1].read_text()), indent=2) + "\n")
    return json.loads(dst.read_text()) if dst.exists() else []


def _table(res: dict, mnist: bool) -> list:
    b8 = res["rows"][0]["weight_bytes"]
    c8 = res["rows"][0]["cycles"]
    acc_col = "accuracy" in res["rows"][0]
    woof = "accuracy_imagewoof" in res["rows"][0]
    nmse_col = res["rows"][0].get("nmse") is not None
    head = "| weights | " + ("top-1 accuracy | " if acc_col else "") + \
        ("top-1 Imagewoof | " if woof else "") + "top-1 = INT8 | " + \
        ("output NMSE | " if nmse_col else "") + "weight bytes | of INT8 | cycles | vs INT8 |" + \
        (" bound, cycles |" if mnist else "")
    lines = [head, "|---|" + ("---:|" if acc_col else "") + ("---:|" if woof else "") + "---:|"
             + ("---:|" if nmse_col else "")
             + "---:|---:|---:|---:|" + ("---:|" if mnist else "")]
    for r in res["rows"]:
        acc = f"{100 * r['accuracy']:.2f} % | " if acc_col else ""
        if woof:
            acc += f"{100 * r['accuracy_imagewoof']:.2f} % | "
        nm = f"{r['nmse']:.2e} | " if nmse_col else ""
        bnd = f" {r['bound_cycles']:,} |" if mnist else ""
        lines.append(f"| {r['format']} | {acc}{100 * r['agree_int8']:.2f} % | {nm}"
                     f"{r['weight_bytes']:,} | {100 * r['weight_bytes'] / b8:.1f} % | "
                     f"{r['cycles']:,} | {100 * (r['cycles'] / c8 - 1):+.2f} % |{bnd}")
    return lines


def _above_int8() -> list:
    """Stage 11: the check of the GPTQ rows that are above INT8 (gptq_above_int8.py)."""
    f = OUT / "gptq_above_int8.json"
    if not f.exists():
        return []
    r = json.loads(f.read_text())
    L = ["### Why INT4 + GPTQ is above INT8 here, and what it is outside the calibration classes (stage 11)",
         "",
         "Stage 10 left the GPTQ rows that are above INT8 unexplained. Three checks "
         "(`benchmarks/gptq_above_int8.py`, `make gptq-check`), nothing selected, every row printed:",
         "",
         f"- **calibration sets**: the stage-10 sets and three random draws of other training images "
         f"({r['calibration_images']} for the bias correction, {r['hessian_images']} for the Hessians); "
         "the INT8 model stays the same;",
         "- **a paired test**: McNemar's exact test of INT8 against INT4 + GPTQ on the same images "
         "(\"INT8 only\" / \"GPTQ only\": images that only one of the two classifies correctly);",
         "- **an independent sample**: Imagewoof, ten other ImageNet classes (dog breeds), which the "
         "calibration never saw.", ""]
    rng = {}
    for dname, d in r["datasets"].items():
        int8 = next(x for x in d["rows"] if x["network"] == "INT8")["accuracy"]
        L += [f"**{dname}**, {d['images']:,} validation images: fp32 {100 * d['fp32_accuracy']:.2f} %, "
              f"INT8 {100 * int8:.2f} % (one standard error {d['std_error_pp']:.2f} points).", "",
              "| calibration set | bias correction | INT4 + GPTQ | against INT8 | INT8 only | GPTQ only | p (McNemar) |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for x in d["rows"]:
            if x["network"] == "INT8":
                continue
            m = x["mcnemar_vs_int8"]
            delta = 100 * (x["accuracy"] - int8)
            rng.setdefault((dname, x["bias_correction"]), []).append(delta)
            L.append(f"| {x['calibration']} | {x['bias_correction']} | {100 * x['accuracy']:.2f} % | "
                     f"{delta:+.2f} | {m['only_first_right']} | {m['only_second_right']} | {m['p_value']:.2g} |")
        L.append("")
    span = lambda d, m: f"{min(rng[(d, m)]):+.2f} … {max(rng[(d, m)]):+.2f}"   # noqa: E731
    if ("Imagewoof", "local") in rng:
        L += ["What the tables say:", "",
              f"- On Imagenette, GPTQ **without** bias correction is not above INT8 ({span('Imagenette', 'none')} "
              f"points over the four sets). The surplus appears with the bias correction "
              f"(local {span('Imagenette', 'local')}, sequential {span('Imagenette', 'sequential')}), and it is "
              "not noise: it repeats over the calibration sets and the paired test rejects equality for most of them.",
              f"- On Imagewoof every variant is **below** INT8: local {span('Imagewoof', 'local')}, sequential "
              f"{span('Imagewoof', 'sequential')}, none {span('Imagewoof', 'none')} points, all far outside the noise.",
              "- So the surplus is **adaptation to the calibration classes**, not a better network. The bias "
              "correction (and, to a smaller degree, the Hessians) are fitted on images of ten classes; an "
              "ImageNet-pretrained network corrected that way gets better on those ten and worse elsewhere. "
              "The sequential variant, which the held-out Imagenette images preferred for INT4, adapts most "
              "and loses most outside.",
              "- **What this changes in the stage-10 result.** \"Uniform INT4 within 1–2 points of INT8\" holds "
              "on the distribution the compiler was calibrated on. On classes it was not calibrated on, the same "
              f"INT4 + GPTQ network is {span('Imagewoof', 'sequential')} points from INT8 as published (sequential "
              f"correction) and {span('Imagewoof', 'local')} with the local correction. The INT8 model, calibrated "
              "on the same ten classes, shows no such loss (it is above fp32 on both sets).",
              "- **What to do about it**: calibrate on data that covers what the network will see. An ImageNet-wide "
              "number needs a calibration set drawn from all 1000 classes; that was not measured (no ImageNet "
              "data in this project).", ""]
    return L


def _v2_summary(res: dict) -> list:
    """Stage 12: every GPTQ row against INT8 on the calibration classes and on Imagewoof."""
    rows = {r["format"]: r for r in res["rows"]}
    if "accuracy_imagewoof" not in res["rows"][0]:
        return []
    i8 = rows["INT8"]
    b8 = i8["weight_bytes"]
    L = ["### Stage 12: decoder v2 and the classes outside the calibration", "",
         f"Imagewoof ({res['imagewoof_images']:,} validation images of ten other ImageNet classes, never used for "
         f"calibration or any choice): fp32 {100 * res['fp32_accuracy_imagewoof']:.2f} %, PULSAR INT8 "
         f"{100 * i8['accuracy_imagewoof']:.2f} %. Points against INT8 on each set (GPTQ rows; AF = decoder v2, "
         "ADR-0027; G1 = one (m, z) per 16 inputs, otherwise per 128):", "",
         "| weights | of INT8 bytes | Imagenette (calibration classes) | Imagewoof (other classes) |",
         "|---|---:|---:|---:|"]
    for f in ("INT4", "CB4", "AF4", "AF4 G1", "INT3", "CB3", "AF3", "INT2", "CB2"):
        r = rows.get(f + GPTQ)
        if r is None:
            continue
        L.append(f"| {f} + GPTQ | {100 * r['weight_bytes'] / b8:.1f} % | "
                 f"{100 * (r['accuracy'] - i8['accuracy']):+.2f} | {100 * (r['accuracy_imagewoof'] - i8['accuracy_imagewoof']):+.2f} |")
    for k, r in rows.items():
        if k.startswith("AUTO") and k.endswith(GPTQ):
            L.append(f"| {k} | {100 * r['weight_bytes'] / b8:.1f} % | "
                     f"{100 * (r['accuracy'] - i8['accuracy']):+.2f} | {100 * (r['accuracy_imagewoof'] - i8['accuracy_imagewoof']):+.2f} |")
    return L + [""]


def _imagenette(res: dict) -> list:
    chosen, held = res["bias_correction_chosen"], res["held_out_accuracy"]
    rsc = res.get("row_scale_chosen") or {}
    modes = ("none", "local", "sequential")
    bc = ["| weights | method | row scale | none | local | sequential | chosen |",
          "|---|---|---|---:|---:|---:|---|"]
    auto = res.get("bias_correction_auto") or chosen
    for how, per in chosen.items():
        for fmt, m in (per.items() if isinstance(per, dict) else ()):   # else: an older file
            for c in ("clip", "noclip"):
                key = (lambda x: f"{fmt} {how} {x}") if c == "clip" else (lambda x: f"{fmt} {how} noclip {x}")
                if key(modes[0]) not in held:
                    continue
                ch = c == (rsc.get(how, {}).get(fmt, "clip"))
                bc.append(f"| {fmt} | {how} | {'clipped' if c == 'clip' else 'not clipped'}"
                          f"{' (chosen)' if ch else ''} | "
                          + " | ".join(f"{100 * held[key(x)]:.2f} %" for x in modes)
                          + (f" | **{m}** |" if ch else " | |"))
    L = ["## ResNet-18 on Imagenette (real images, measured top-1)", "",
         f"Dataset: **Imagenette**, a freely available 10-class subset of ImageNet. Top-1 is "
         f"measured on its whole validation split, **{res['test_images']:,} images**, over all "
         "1000 ImageNet outputs of the ImageNet-pretrained ResNet-18. It is a real accuracy on "
         "a subset: it is **not** the ImageNet-1k validation accuracy, which will be lower for "
         "every row.", "",
         f"- INT8 model: ONNX Runtime static quantization calibrated on "
         f"{res['onnx_calibration_images']} Imagenette *training* images.",
         f"- Format choice and bias correction: {res['calibration_images']} other *training* "
         "images. The validation split is used for nothing but this table.",
         f"- Context, same images: fp32 (ONNX Runtime) {100 * res['fp32_accuracy']:.2f} %, INT8 "
         f"(ONNX Runtime) {100 * res['ort_int8_accuracy']:.2f} %; PULSAR INT8 gives ONNX Runtime's "
         f"top-1 on {100 * res['pulsar_equals_ort_int8']:.2f} % of the images.",
         "- Rows marked **+ GPTQ**: the same format, scale groups, bytes and cycles as the row "
         "of that format; only the weight codes differ. GPTQ took its Hessians on "
         f"**{res.get('hessian_images', 0)} further training images** (ADR-0025).",
         f"- Bias correction (none / local / sequential) was chosen per method and format on "
         f"**{res['held_out_images']} held-out training images**, not on validation images "
         f"(table below; INT8 there: {100 * held['INT8']:.2f} %). The automatic mixes use the "
         "choice made with INT4: "
         + ", ".join(f"{k}: {v}" for k, v in auto.items()) + ".",
         "- The GPTQ solver settings (damping, column order, centring, scale refit) were "
         "compared once on the same held-out training images; the differences were inside "
         "the noise of 500 images, so the defaults were kept. Stage 9 also measured INT4 / "
         "INT3 without and with sequential bias correction on the validation split "
         "(54.78 % / 0.31 % and 1.10 % / 0.00 %); those rows are not repeated here.",
         "- Development of stage 9 looked at 50 and 197 validation images in a debugging "
         "run; no setting was chosen from it.",
         "- Stage 10 ran this table twice. The first run chose the bias correction once per "
         "method, with INT4 weights (GPTQ: sequential), and applied it to every format; INT3 + "
         "GPTQ then gave 23.39 % on the validation split. That exposed a flaw of the rule, "
         "so the rule became: one choice per method **and format**, still made on the "
         "held-out training images only. The whole table was measured again; the first "
         "run's other rows are not used. No variant was picked by its validation result.",
         "",
         "| baseline (ONNX Runtime, not PULSAR) | top-1 accuracy |", "|---|---:|",
         f"| FP32 | {100 * res['fp32_accuracy']:.2f} % |",
         f"| INT8 QDQ | {100 * res['ort_int8_accuracy']:.2f} % |", "",
         f"Top-1 on the {res['held_out_images']} held-out training images, by bias correction "
         "(this table chose the variant; ties go to the simpler one):", ""] + bc + [""]
    L += _table(res, False)
    L.append("")
    L += _v2_summary(res)
    L += _above_int8()
    for label, text in res["reports"].items():
        L += [f"### {label}", "", text, ""]
    return L


def report(data: dict) -> str:
    L = ["# Weight formats below 8 bits (stages 9 and 10, ADR-0024 / ADR-0025)", "",
         "Generated by `benchmarks/wfmt_eval.py`. KV260 configuration (N = 16) with the weight "
         "decoder (`W_PACK = 1`). Activations are INT8 in every row; only the weights change. "
         "Post-training quantization from the INT8 model, by rounding to nearest (stage 9) or by "
         "GPTQ (stage 10), with bias correction on the calibration set; no retraining. The calibration set never overlaps the test set.", "",
         "How to read the columns:",
         "- **accuracy**, **top-1 = INT8**, **output NMSE** — *measured* in simulation of the "
         "program semantics (the NumPy network reference; the golden machine is checked against "
         "it on one input per row, the RTL is checked against the golden machine by the tests).",
         "- **weight bytes** — *measured*: packed weight tiles plus codebooks in the compiled "
         "image. Tiles are padded to N channels. A codebook counts as the whole parameter row "
         "it occupies (4 N = 64 bytes per block of 16 output channels). The group shift needs "
         "no memory (3 bits of the tile's instruction) and the per-channel scale is the "
         "requantization multiplier that INT8 has as well, so neither adds bytes.",
         "- **cycles** — *predicted* by the cycle-exact model with the default memory timing; "
         "the RTL tests check that model to the cycle on smaller networks.",
         "- **bound** — *predicted*: guaranteed latency bound under the KV260 DDR model "
         "(assumed DDR4 timing, ADR-0012).", ""]
    for key in ("mnist", "resnet18"):
        res = data.get(key)
        if not res:
            continue
        mnist = key == "mnist"
        L += [f"## {res['model']}", ""]
        if mnist:
            L += [f"Accuracy on the {res['test_images']:,} MNIST test images. The automatic "
                  f"choice was calibrated on the first {res['calibration_images']:,} training "
                  "images.", ""]
        else:
            L += [f"**Synthetic images: an additional check, accuracy is not evaluated here** "
                  "(the real top-1 is in the Imagenette section below). The columns compare each "
                  f"variant with the INT8 network on {res['test_images']} synthetic images "
                  f"(calibration: {res['calibration_images']} other synthetic images). They show "
                  "how far the function moved, not what the ImageNet accuracy is.", ""]
        bcs = res.get("bias_choice") or {}
        if "chosen" in bcs:                                  # a stage-9 result file
            bcs = {"rounding": bcs}
        if bcs:
            bc0 = next(iter(bcs.values()))
            L += [f"Bias correction (none / local / sequential) is chosen per method and format "
                  f"on {bc0['held_out_images']} held-out "
                  f"{'training' if mnist else 'synthetic'} images that are in neither the "
                  f"calibration nor the test set ({bc0['metric']}; ties go to the simpler "
                  "variant). The automatic mixes use the choice made with INT4.", "",
                  "Stage 12: for INT4 / INT3 / INT2 the row scale is chosen the same way, clipped "
                  "(the stage-9 search) or not clipped (\"row scale\" column: best score of each).", "",
                  "| weights | method | none | local | sequential | chosen | row scale |",
                  "|---|---|---:|---:|---:|---|---|"]
            for how, bc in bcs.items():
                rs = bc.get("row_scale_per_format") or {}
                for f, m in (bc.get("per_format") or {"INT4": bc["chosen"]}).items():
                    sc = (bc.get("per_format_scores") or {"INT4": bc["scores"]})[f]
                    rcol = ", ".join(f"{c} {v:.4g}" for c, v in (sc.get("row_scale") or {}).items())
                    L.append(f"| {f} | {how} | " + " | ".join(f"{sc[x]:.4g}" for x in MODES)
                             + f" | **{m}** | {('**' + rs[f] + '** (' + rcol + ')') if len(sc.get('row_scale') or {}) > 1 else ''} |")
            L.append("")
        L += ["Rows marked **+ GPTQ** have the same format, scale groups, bytes and cycles as "
              "the row above them; only the weight codes differ (chosen by GPTQ on the "
              "calibration set, ADR-0025). The script checks that bytes, cycles and bound are "
              "equal.", ""]
        L += _table(res, mnist)
        nd = res["int8_no_decoder"]
        c8 = res["rows"][0]["cycles"]
        L += ["", f"INT8 on hardware without the decoder (`W_PACK = 0`, the stage-8 design): "
              f"**{nd['cycles']:,} cycles**; the decoder's fixed 2 cycles cost INT8 "
              f"{c8 - nd['cycles']:,} cycles ({100 * (c8 / nd['cycles'] - 1):.3f} %)."
              + (f" Bound without the decoder: {nd['bound_cycles']:,} cycles; with it "
                 f"{res['rows'][0]['bound_cycles']:,} "
                 f"(+{res['rows'][0]['bound_cycles'] - nd['bound_cycles']:,})." if mnist else ""),
              f"The program has {res['tiles']['INT8']:,} weight tiles. The model and the bound "
              "apply the 2 cycles to every tile's burst, not once per program: a tile pays them "
              "only when its burst, not its activation rows, limits the tile period, so the "
              f"cost lies between 0 and 2 × {res['tiles']['INT8']:,} = "
              f"{2 * res['tiles']['INT8']:,} cycles.", ""]
        for label, text in res["reports"].items():
            L += [f"### {label}", "", text, ""]
    if data.get("imagenette"):
        L += _imagenette(data["imagenette"])
    rtl = data.get("rtl_latency") or []
    if rtl:
        L += ["## MNIST with packed weights on the RTL (measured in RTL simulation)", "",
              "`make latency-wfmt`: MNIST test images back to back on the `W_PACK = 1` RTL "
              "(N = 16) with the KV260 DDR model (assumed DDR4 timing); the images of a format "
              "are split over parallel simulations (16 on the cloud worker), each with its own "
              "sequence of refresh phases. Every run is also "
              "compared with the cycle-exact model for its refresh phase (the test fails on "
              "any difference).", "",
              "Rows `-GPTQ` run the GPTQ weights; the last column says whether every one of "
              "their runs took exactly the cycles of the same run with rounded weights.", "",
              "| weights | RTL runs | cycles, min – max | ideal memory | guaranteed bound | "
              "all runs ≤ bound | cycles = rounding, run by run |", "|---|---:|---:|---:|---:|---|---|"]
        for r in rtl:
            same = r.get("same_cycles_as_rounding")
            L.append(f"| {r['weights']} | {r['runs']} | {r['min']:,} – {r['max']:,} | "
                     f"{r['ideal']:,} | {r['bound']:,} | "
                     f"{'yes' if r['all_within_bound'] else 'NO'} | "
                     f"{'' if same is None else 'yes' if same else 'NO'} |")
        L.append("")
    rg = data.get("rtl_gptq") or []
    if rg:
        L += ["## ResNet-18 layers with GPTQ weights on the RTL (measured in RTL simulation)", "",
              "`make rtl-gptq`: real ResNet-18 convolutions with the GPTQ weights of the "
              "Imagenette run, on the activations of one validation image, on the `W_PACK = 1` "
              "RTL (N = 16) with the KV260 DDR model. The test compares the output with the "
              "reference and every counter with the cycle-exact model, and checks that the "
              "program and its bound are those of the rounded weights.", "",
              "| layer | format | weights changed by GPTQ | cycles (RTL = model) | guaranteed bound |",
              "|---|---|---:|---:|---:|"]
        for r in rg:
            L.append(f"| {r['layer']} | {r['format'].split()[0]} | {r['weights_changed']:,} of "
                     f"{r['weights']:,} | {r['cycles']:,} | {r['bound']:,} |")
        L.append("")
    syn = data.get("synth") or []
    if syn:
        L += ["## Logic cost of the decoder (Yosys estimate)", "",
              "`pulsar_top`, Yosys `synth_xilinx -family xcup`: technology-mapping "
              "**estimates**, no placement, routing or timing. Vivado numbers will differ.", "",
              "Decoder v1: shift / codebook (ADR-0024). v2 adds the affine formats: a 4-bit "
              "multiplier per lane (`W_AFF`), and a zero point per lane (`W_ZP`, ADR-0027). "
              "Differences are against the build without a decoder and against v1.", "",
              "| N | decoder | LUT | FF | DSP | BRAM |", "|---:|---|---:|---:|---:|---:|"]
        base, v1 = {}, {}
        for r in syn:
            name = ("no" if not r["W_PACK"] else "v1" if not r.get("W_AFF") else
                    "v2, multiplier" if not r.get("W_ZP") else "v2, multiplier + zero point")
            if not r["W_PACK"]:
                base[r["N"]] = r
            elif not r.get("W_AFF"):
                v1[r["N"]] = r
            d = ""
            if r["W_PACK"] and r["N"] in base and base[r["N"]]["LUT"]:
                b = base[r["N"]]
                d = f" (+{r['LUT'] - b['LUT']:,} LUT, +{100 * (r['LUT'] / b['LUT'] - 1):.1f} %; " \
                    f"+{r['FF'] - b['FF']:,} FF"
                if r.get("W_AFF") and r["N"] in v1:
                    d += f"; against v1 +{r['LUT'] - v1[r['N']]['LUT']:,} LUT, " \
                         f"+{r['FF'] - v1[r['N']]['FF']:,} FF"
                d += ")"
            L.append(f"| {r['N']} | {name}{d} | {r['LUT']:,} | "
                     f"{r['FF']:,} | {r['DSP']} | {r['BRAM']} |")
        L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sets (smoke test)")
    ap.add_argument("--skip-resnet", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("PULSAR_WFMT_JOBS", "0"))
                    or os.cpu_count() or 1)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    js = OUT / "wfmt.json"
    data = json.loads(js.read_text()) if js.exists() else {}
    if not a.report_only:
        data["config"] = {"N": CFG.n, "axi_w": CFG.axi_w, "w_pack": True}
        data["quick"] = a.quick
        t0 = time.time()
        data["mnist"] = run_mnist(500 if a.quick else 10_000, 200 if a.quick else 1000, a.jobs)
        print(f"mnist done in {time.time() - t0:.0f} s", flush=True)
        if not a.skip_resnet and (MODELS / "resnet18_int8.onnx").exists():
            data["resnet18"] = run_resnet(2 if a.quick else 16, 1 if a.quick else 8, a.jobs)
            print(f"resnet18 done at {time.time() - t0:.0f} s", flush=True)
    im = OUT / "wfmt_imagenette.json"
    if im.exists():
        data["imagenette"] = json.loads(im.read_text())
    data["synth"] = _synth()
    data["rtl_latency"] = _rtl_latency()
    data["rtl_gptq"] = _rtl_gptq()
    js.write_text(json.dumps(data, indent=2) + "\n")
    (OUT / "wfmt.md").write_text(report(data) + "\n")
    print(report(data))


if __name__ == "__main__":
    main()
