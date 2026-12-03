#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 11: why is INT4 + GPTQ above INT8 on Imagenette? -> results/gptq_above_int8.json.

Stage 10 measured ResNet-18 with INT4 + GPTQ weights 1.7 points above the INT8 network on
the Imagenette validation split and did not explain it. Three checks:

  1. Calibration sets. The stage-10 sets and three random draws of the training images
     (seeds 1..3): bias-correction images and Hessian images change, the INT8 model and
     the validation split do not.
  2. A paired test. McNemar's exact test of INT8 against INT4 + GPTQ on the same images.
  3. An independent sample. Imagewoof: ten other ImageNet classes (dog breeds), none of
     them seen by the calibration. If the gain is real for the network it holds there; if
     the calibration on ten classes moved the network towards those classes it does not.

Every INT4 + GPTQ network is built in the three bias-correction variants. Nothing is
selected here: all rows are printed, "sequential" is the variant stage 10 had chosen on
held-out training images.

  python benchmarks/gptq_above_int8.py [--quick] [--jobs N]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import imagenette  # noqa: E402
import wfmt_imagenette as W  # noqa: E402
from pulsar.compiler.onnx_frontend import load_qdq  # noqa: E402
from pulsar.wfmt.gptq import collect_hessians  # noqa: E402
from pulsar.wfmt.select import Calibration, apply_formats, uniform_formats  # noqa: E402

WOOF_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-320.tgz"
WOOF_DIR = imagenette.DIR.parent / "imagewoof2-320"
# WordNet id -> ImageNet-1k class index (Imagewoof, fast.ai)
WOOF = {"n02086240": 155, "n02087394": 159, "n02088364": 162, "n02089973": 167,
        "n02093754": 182, "n02096294": 193, "n02099601": 207, "n02105641": 229,
        "n02111889": 258, "n02115641": 273}
_G = W._G


def woof_val() -> list:
    if not (WOOF_DIR / "val").is_dir():
        tgz = WOOF_DIR.parent / "imagewoof2-320.tgz"
        print(f"downloading {WOOF_URL}", flush=True)
        urllib.request.urlretrieve(WOOF_URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(WOOF_DIR.parent, filter="data")
        tgz.unlink()
    out = []
    for wnid, idx in sorted(WOOF.items()):
        out += [(f, idx) for f in sorted((WOOF_DIR / "val" / wnid).glob("*.JPEG"))]
    return out


def mcnemar(a_ok: np.ndarray, b_ok: np.ndarray) -> dict:
    """Exact two-sided McNemar test of two classifiers on the same images."""
    only_a, only_b = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"only_first_right": only_a, "only_second_right": only_b, "p_value": p}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    t0 = time.time()
    imagenette.ensure()
    n_onnx, n_cal, n_held, n_hess = (4, 2, 3, 2) if a.quick else (30, 10, 50, 50)
    model = W.INT8.with_name("resnet18_imagenette_quick_int8.onnx") if a.quick else W.INT8
    if not model.exists():
        W.INT8 = model
        W.build_int8(imagenette.per_class("train", 0, n_onnx))
    net = load_qdq(str(model), "resnet18")
    quant = lambda fs: [net.input.quantize(imagenette.load(f).transpose(1, 2, 0))  # noqa: E731
                        for f, _ in fs]

    # Calibration sets: "stage 10" = the published ones; seeds 1..3 = random draws from the
    # training images that stage 10 did not use for anything.
    first = n_onnx + n_cal + n_held
    sets = {"stage 10": (imagenette.per_class("train", n_onnx, n_cal),
                         imagenette.per_class("train", first, n_hess))}
    for seed in (1,) if a.quick else (1, 2, 3):
        rng = np.random.default_rng(seed)
        cal_f, hess_f = [], []
        for wnid, idx in sorted(imagenette.CLASSES.items()):
            fs = sorted((imagenette.DIR / "train" / wnid).glob("*.JPEG"))
            fs = fs[first + n_hess:]          # not used by stage 10 for anything
            pick = rng.permutation(len(fs))[:n_cal + n_hess]
            cal_f += [(fs[j], idx) for j in pick[:n_cal]]
            hess_f += [(fs[j], idx) for j in pick[n_cal:]]
        sets[f"seed {seed}"] = (cal_f, hess_f)
    # One set at a time: Hessians (their workers hold a full set each, so the number of
    # workers follows the memory), the three networks, then the Hessians are dropped.
    mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    built = []
    for name, (cal_f, hess_f) in sets.items():
        cal = Calibration(net, quant(cal_f), [lab for _, lab in cal_f])
        hess = collect_hessians(net, quant(hess_f), workers=max(1, min(a.jobs, int(mem_gb // 6))))
        raw = apply_formats(net, uniform_formats(net, "INT4"), W.CFG.n, hessians=hess, method="gptq")
        del hess
        built.append([W._with_bc(raw, cal, m) for m in W.MODES])
        print(f"{name}: networks built at {time.time() - t0:.0f} s", flush=True)
    _G.update(net=net)
    nets = {"INT8": net}
    for name, b in zip(sets, built):
        nets.update({f"{name} | {m}": q for m, q in zip(W.MODES, b)})

    data = {"Imagenette": imagenette.files("val"), "Imagewoof": woof_val()}
    if a.quick:
        data = {k: v[::80] for k, v in data.items()}
    _G["nets"] = nets
    in_ten = np.array(sorted(imagenette.CLASSES.values()))
    res = {"model": "ResNet-18, ImageNet-pretrained; INT8 by ONNX Runtime, calibrated on Imagenette "
           "training images", "format": "INT4 + GPTQ, uniform", "quick": a.quick,
           "calibration_images": n_cal * 10, "hessian_images": n_hess * 10, "datasets": {}}
    for dname, files in data.items():
        _G["val"] = files
        lab = np.array([c for _, c in files])
        fp32 = W._map_chunks(W._ort_chunk, [W.FP32], len(files), a.jobs)[W.FP32]
        pred = W._map_chunks(W._eval_chunk, list(nets), len(files), a.jobs, chunk=5)
        ok8 = pred["INT8"] == lab
        rows = []
        for key, p in pred.items():
            ok = p == lab
            row = {"network": key, "accuracy": float(ok.mean()),
                   "predicts_calibration_class": float(np.isin(p, in_ten).mean())}
            if key != "INT8":
                row["mcnemar_vs_int8"] = mcnemar(ok8, ok)
                row["calibration"], row["bias_correction"] = key.split(" | ")
            rows.append(row)
        res["datasets"][dname] = {
            "images": len(files), "fp32_accuracy": float((fp32 == lab).mean()),
            "fp32_predicts_calibration_class": float(np.isin(fp32, in_ten).mean()),
            "std_error_pp": 100 * float(np.sqrt(ok8.mean() * (1 - ok8.mean()) / len(files))),
            "rows": rows}
        assert a.quick or (fp32 == lab).mean() > 0.5, f"{dname}: labels do not match the model"
        print(f"{dname}: {len(files)} images, fp32 {100 * (fp32 == lab).mean():.2f} % "
              f"({time.time() - t0:.0f} s)")
        for r in rows:
            m = r.get("mcnemar_vs_int8")
            print(f"  {r['network']:26s} {100 * r['accuracy']:6.2f} %  in the ten calibration classes "
                  f"{100 * r['predicts_calibration_class']:5.1f} %" +
                  (f"  INT8-only {m['only_first_right']:3d}, GPTQ-only {m['only_second_right']:3d}, "
                   f"p = {m['p_value']:.2g}" if m else ""), flush=True)
    res["seconds"] = time.time() - t0
    out = W.OUT / ("gptq_above_int8_quick.json" if a.quick else "gptq_above_int8.json")
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
