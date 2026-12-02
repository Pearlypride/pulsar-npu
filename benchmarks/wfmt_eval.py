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
from pulsar.wfmt.select import (Calibration, apply_formats, bias_correct,  # noqa: E402
                                choose_formats, total_weight_bytes, uniform_formats)

MODELS = ROOT / "benchmarks" / "models"
DATA = ROOT / "benchmarks" / "data" / "mnist"
OUT = ROOT / "benchmarks" / "results"
FORMATS = ["INT4", "INT3", "INT2", "CB4", "CB3", "CB2", "TERN"]
CFG = PulsarConfig(w_pack=True)            # KV260 configuration with the weight decoder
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
    raw4 = apply_formats(net, uniform_formats(net, "INT4"), n)
    hs = {}
    for m in MODES:
        sc = held.score(_with_bc(raw4, cal, m))
        hs[m] = sc.accuracy if held_labels is not None else -sc.nmse
    mode = max(MODES, key=lambda m: (hs[m], -MODES.index(m)))
    for f in FORMATS:
        nets[f] = _with_bc(apply_formats(net, uniform_formats(net, f), n), cal, mode)
    sels, table = {}, None
    for label, kw in auto.items():
        sel, qn = choose_formats(net, cal_xs, n, labels=cal_labels, cal=cal, table=table,
                                 workers=workers, bias_correction=mode != "none",
                                 bias_sequential=mode == "sequential", **kw)
        table = sel.table
        nets[label], sels[label] = qn, sel
    choice = {"chosen": mode, "held_out_images": len(held_xs),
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
        row = {"format": label, "weight_bytes": total_weight_bytes(net, CFG.n),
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
                         "target": r.get("target"), "LUT": res.get("LUT"), "FF": res.get("FF"),
                         "DSP": res.get("DSP"), "BRAM": res.get("BRAM")})
        rows.sort(key=lambda r: (r["N"], r["W_PACK"]))
        dst.write_text(json.dumps(rows, indent=2) + "\n")
    return json.loads(dst.read_text()) if dst.exists() else []


def _rtl_latency() -> list:
    """MNIST RTL latency runs with packed weights (`make latency-wfmt`): summary of
    build/sim/top-latency-wfmt/*/mnist_latency_<fmt>.json, kept in wfmt_rtl.json."""
    dst = OUT / "wfmt_rtl.json"
    by: dict = {}
    for f in sorted((ROOT / "build" / "sim").glob("top-latency-wfmt*/*/mnist_latency_*.json")):
        d = json.loads(f.read_text())                       # shards of a format are merged
        e = by.setdefault(d["weights"], {"cyc": [], "ideal": d["ideal"], "bound": d["fast_bound"]})
        e["cyc"] += [r["cycles"] for r in d["runs"]]
    rows = [{"weights": k, "runs": len(e["cyc"]), "min": min(e["cyc"]), "max": max(e["cyc"]),
             "ideal": e["ideal"], "bound": e["bound"], "all_within_bound": max(e["cyc"]) <= e["bound"]}
            for k, e in by.items()]
    if rows:
        dst.write_text(json.dumps(rows, indent=2) + "\n")
    return json.loads(dst.read_text()) if dst.exists() else []


def _table(res: dict, mnist: bool) -> list:
    b8 = res["rows"][0]["weight_bytes"]
    c8 = res["rows"][0]["cycles"]
    acc_col = "accuracy" in res["rows"][0]
    nmse_col = res["rows"][0].get("nmse") is not None
    head = "| weights | " + ("top-1 accuracy | " if acc_col else "") + "top-1 = INT8 | " + \
        ("output NMSE | " if nmse_col else "") + "weight bytes | of INT8 | cycles | vs INT8 |" + \
        (" bound, cycles |" if mnist else "")
    lines = [head, "|---|" + ("---:|" if acc_col else "") + "---:|" + ("---:|" if nmse_col else "")
             + "---:|---:|---:|---:|" + ("---:|" if mnist else "")]
    for r in res["rows"]:
        acc = f"{100 * r['accuracy']:.2f} % | " if acc_col else ""
        nm = f"{r['nmse']:.2e} | " if nmse_col else ""
        bnd = f" {r['bound_cycles']:,} |" if mnist else ""
        lines.append(f"| {r['format']} | {acc}{100 * r['agree_int8']:.2f} % | {nm}"
                     f"{r['weight_bytes']:,} | {100 * r['weight_bytes'] / b8:.1f} % | "
                     f"{r['cycles']:,} | {100 * (r['cycles'] / c8 - 1):+.2f} % |{bnd}")
    return lines


def _imagenette(res: dict) -> list:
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
         "- Rows marked *no bias correction* are the same weights with the biases left as "
         "they were; *sequential* corrects each layer on the quantized network's own "
         "activations; unmarked packed rows use the local correction (each layer on the INT8 "
         "network's activations).",
         f"- The variant used by the automatic rows was chosen on **{res['held_out_images']} "
         "held-out training images** with INT4 weights, not on validation images: top-1 there "
         + ", ".join(f"{k} {100 * v:.2f} %" for k, v in res["held_out_accuracy"].items())
         + f" -> **{res['bias_correction_chosen']}**.",
         "- An exploratory debugging run during development looked at 50 and 197 validation "
         "images; no setting was chosen from it.", "",
         "| baseline (ONNX Runtime, not PULSAR) | top-1 accuracy |", "|---|---:|",
         f"| FP32 | {100 * res['fp32_accuracy']:.2f} % |",
         f"| INT8 QDQ | {100 * res['ort_int8_accuracy']:.2f} % |", ""]
    L += _table(res, False)
    L.append("")
    for label, text in res["reports"].items():
        L += [f"### {label}", "", text, ""]
    return L


def report(data: dict) -> str:
    L = ["# Weight formats below 8 bits (stage 9, ADR-0024)", "",
         "Generated by `benchmarks/wfmt_eval.py`. KV260 configuration (N = 16) with the weight "
         "decoder (`W_PACK = 1`). Activations are INT8 in every row; only the weights change. "
         "Post-training quantization from the INT8 model with bias correction on the "
         "calibration set; no retraining. The calibration set never overlaps the test set.", "",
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
        bc = res.get("bias_choice")
        if bc:
            L += [f"Bias correction of the packed rows: **{bc['chosen']}**, chosen with INT4 "
                  f"weights on {bc['held_out_images']} held-out "
                  f"{'training' if mnist else 'synthetic'} images that are in neither the "
                  f"calibration nor the test set ({bc['metric']}: "
                  + ", ".join(f"{k} {v:.4g}" for k, v in bc["scores"].items()) + ").", ""]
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
              "(N = 16) with the KV260 DDR model (assumed DDR4 timing). Every run is also "
              "compared with the cycle-exact model for its refresh phase (the test fails on "
              "any difference).", "",
              "| weights | RTL runs | cycles, min – max | ideal memory | guaranteed bound | "
              "all runs ≤ bound |", "|---|---:|---:|---:|---:|---|"]
        for r in rtl:
            L.append(f"| {r['weights']} | {r['runs']} | {r['min']:,} – {r['max']:,} | "
                     f"{r['ideal']:,} | {r['bound']:,} | "
                     f"{'yes' if r['all_within_bound'] else 'NO'} |")
        L.append("")
    syn = data.get("synth") or []
    if syn:
        L += ["## Logic cost of the decoder (Yosys estimate)", "",
              "`pulsar_top`, Yosys `synth_xilinx -family xcup`: technology-mapping "
              "**estimates**, no placement, routing or timing. Vivado numbers will differ.", "",
              "| N | decoder | LUT | FF | DSP | BRAM |", "|---:|---|---:|---:|---:|---:|"]
        base = {}
        for r in syn:
            if not r["W_PACK"]:
                base[r["N"]] = r
            d = ""
            if r["W_PACK"] and r["N"] in base and base[r["N"]]["LUT"]:
                b = base[r["N"]]
                d = f" (+{r['LUT'] - b['LUT']:,} LUT, +{100 * (r['LUT'] / b['LUT'] - 1):.1f} %; " \
                    f"+{r['FF'] - b['FF']:,} FF)"
            L.append(f"| {r['N']} | {'yes' if r['W_PACK'] else 'no'}{d} | {r['LUT']:,} | "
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
    js.write_text(json.dumps(data, indent=2) + "\n")
    (OUT / "wfmt.md").write_text(report(data) + "\n")
    print(report(data))


if __name__ == "__main__":
    main()
