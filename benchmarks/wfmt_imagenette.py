#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stages 9 and 10: ResNet-18 with packed weights on real images -> results/wfmt_imagenette.json.

Dataset: Imagenette (benchmarks/imagenette.py), a 10-class subset of ImageNet.
  * The INT8 QDQ model is rebuilt with real calibration: ONNX Runtime static
    quantization of the ImageNet-pretrained ResNet-18 on Imagenette *training* images
    (benchmarks/models/resnet18_imagenette_int8.onnx).
  * Format choice and bias correction are calibrated on other *training* images.
  * The bias-correction variant (none / local / sequential) is chosen on a third,
    held-out part of the *training* split, never on validation images.
  * Top-1 is measured on the whole *validation* split (3 925 images), which is used for
    nothing but the final numbers.
  * GPTQ (stage 10, ADR-0025) takes its Hessians on a fourth part of the *training*
    split.
  * Stage 12: the integer formats are built with the row scale clipped (the stage-9
    search) and without clipping, and the choice between the two is made per method and
    format on the same held-out training images as the bias correction. The decoder-v2
    formats AF4 / AF3 (ADR-0027; (m, z) per channel and group of tiles) are added. Every
    row is also measured on Imagewoof (ten other ImageNet classes, never calibrated on).
Rows: fp32 and INT8 as the baseline, then every format with rounding (stage 9) and with
GPTQ, and the automatic choices with both. PULSAR numbers are the program semantics (the NumPy network
reference the golden machine and the RTL are verified against); fp32 and the ONNX
Runtime INT8 model are measured for context.

  python benchmarks/wfmt_imagenette.py [--quick] [--jobs N]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("PULSAR_WFMT_TRACE", "1")      # step timings of the format choice on stderr
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker process

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import imagenette  # noqa: E402
from pulsar.compiler.backend import compile_network  # noqa: E402
from pulsar.compiler.onnx_frontend import load_qdq  # noqa: E402
from pulsar.compiler.reference import network_reference  # noqa: E402
from pulsar.config import PulsarConfig  # noqa: E402
from pulsar.golden.machine import Machine  # noqa: E402
from pulsar.perf.axi_mem import MemTiming  # noqa: E402
from pulsar.perf.cyclesim import simulate  # noqa: E402
from pulsar.wfmt.gptq import collect_hessians  # noqa: E402
from pulsar.wfmt.select import (Calibration, apply_formats, bias_correct,  # noqa: E402
                                choose_formats, total_weight_bytes, uniform_formats)

MODELS = ROOT / "benchmarks" / "models"
OUT = ROOT / "benchmarks" / "results"
PRE = MODELS / "resnet18_pre.onnx"
FP32 = MODELS / "resnet18_fp32.onnx"
INT8 = Path(os.environ.get("PULSAR_IMAGENETTE_MODEL", MODELS / "resnet18_imagenette_int8.onnx"))
CFG = PulsarConfig(w_pack=True, w_aff=True, w_zp=True)      # decoder v2 (ADR-0027)
GPTQ = " + GPTQ"                                  # row suffix: codes chosen by GPTQ
SAMPLE = ROOT / "build" / "wfmt_gptq_sample.pkl"  # layers for the RTL check (make rtl-gptq)
MODES = ("none", "local", "sequential")           # simplest first: ties go to the simpler
CLIPS = ("clip", "noclip")                        # row scale: stage-9 clipping first (ties)
AFF = {"AF4": ("AF4", 8), "AF3": ("AF3", 8), "AF4 G1": ("AF4", 1)}   # label -> (format, group)
_G: dict = {}


def build_int8(calib: list) -> None:
    """ONNX Runtime static INT8 QDQ quantization calibrated on real training images."""
    import onnx
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)

    class Calib(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            f = next(self.it, None)
            return None if f is None else {"x": imagenette.load(f[0])[None]}

    quantize_static(str(PRE), str(INT8), Calib(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8,
                    extra_options={"WeightSymmetric": True, "ActivationSymmetric": False})
    onnx.checker.check_model(onnx.load(str(INT8)))


def _ort_chunk(args):
    model, lo, hi = args
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
    return [int(sess.run(None, {"x": imagenette.load(f)[None]})[0].argmax())
            for f, _ in _G["val"][lo:hi]]


def _woof_chunk(args):
    return _eval_chunk(args, "woof")


def _eval_chunk(args, files="val"):
    key, lo, hi = args
    net = _G["nets"][key]
    out = []
    for f, _ in _G[files][lo:hi]:
        xq = net.input.quantize(imagenette.load(f).transpose(1, 2, 0))
        out.append(int(network_reference(net, xq).argmax()))
    return out


def _held_chunk(args):
    return _eval_chunk(args, "held")


def _with_bc(raw, cal, mode: str):
    return raw if mode == "none" else bias_correct(raw, cal.xs, cal.base,
                                                   sequential=mode == "sequential")


def _cycles(key) -> int:
    cm = compile_network(_G["nets"][key], CFG, dram_size=1 << 26)
    return simulate(cm.words, CFG, MemTiming(), cm.prog_addr).cycles


def _pool(workers):
    return ProcessPoolExecutor(max_workers=workers,
                               mp_context=multiprocessing.get_context("fork"))


def _map_chunks(fn, keys, n, workers, chunk=25):
    jobs = [(k, lo, min(lo + chunk, n)) for k in keys for lo in range(0, n, chunk)]
    with _pool(workers) as pool:
        res = list(pool.map(fn, jobs))
    out = {k: [] for k in keys}
    for (k, _, _), r in zip(jobs, res):
        out[k] += r
    return {k: np.array(v) for k, v in out.items()}


def variants(fmt: str) -> list:
    """(row-scale mode, bias mode) pairs of a format: both row-scale modes for the integer
    formats, the codebook and affine quantizers have no clipping search."""
    clips = CLIPS if fmt in ("INT4", "INT3", "INT2") else ("clip",)
    return [(c, m) for c in clips for m in MODES]


def _cached_preds(d: Path, fn, nets: dict, n: int, jobs: int) -> dict:
    """Predictions of every network, one file per network (checkpointed)."""
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for k in nets:
        f = d / (k.replace("/", "_").replace(" ", "_") + ".npy")
        if f.exists():
            out[k] = np.load(f)
        else:
            out[k] = _map_chunks(fn, [k], n, jobs, chunk=5)[k]
            np.save(f, out[k])
    return out


def _build(args):
    """One uniform format with one method, in every row-scale and bias-correction variant."""
    fmt, how = args
    opts = {"hessians": _G["hess"], "method": "gptq"} if how == "GPTQ" else {}
    real, group = AFF.get(fmt, (fmt, 8))
    out = []
    for clip in dict.fromkeys(c for c, _ in variants(fmt)):
        raw = apply_formats(_G["net"], uniform_formats(_G["net"], real), CFG.n, aff_group=group,
                            row_clip=clip == "clip", **opts)
        out += [_with_bc(raw, _G["cal"], m) for m in MODES]
    return out


def _rtl_sample(net, nets: dict, xq) -> None:
    """Real layers with GPTQ weights and the activations of one validation image, for the
    RTL test resnet_gptq_layers (sim/top/test_top.py)."""
    import pickle
    from pulsar.wfmt.select import forward
    outs = forward(net, xq)
    val = {net.input.name: np.asarray(xq, np.int64),
           **{L.y.name: o for L, o in zip(net.layers, outs)}}
    wanted = [("layer1.0/conv1", "INT4"), ("layer2.0/downsample", "CB4"),
              ("layer3.1/conv2", "INT3"), ("layer4.0/conv1", "INT4"), ("/fc/", "INT2"),
              ("layer2.1/conv1", "AF4"), ("layer3.0/conv1", "AF3")]          # decoder v2
    sample = []
    for part, fmt in wanted:
        if fmt + GPTQ not in nets:
            continue
        k = next(i for i, L in enumerate(net.layers) if part in L.name)
        sample.append({"label": f"{fmt} {net.layers[k].name}", "gptq": nets[fmt + GPTQ].layers[k],
                       "rounded": nets[fmt].layers[k], "x": val[net.layers[k].x.name]})
    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    with open(SAMPLE, "wb") as f:
        pickle.dump(sample, f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sets (smoke test)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    t0 = time.time()
    imagenette.ensure()
    n_onnx, n_cal, n_held, n_hess = (4, 2, 3, 2) if a.quick else (30, 10, 50, 50)  # per class
    onnx_cal = imagenette.per_class("train", 0, n_onnx)     # ONNX Runtime calibration
    cal_files = imagenette.per_class("train", n_onnx, n_cal)  # format choice + bias correction
    held = imagenette.per_class("train", n_onnx + n_cal, n_held)   # choice of the variant
    hess_files = imagenette.per_class("train", n_onnx + n_cal + n_held, n_hess)   # GPTQ
    val = imagenette.files("val")
    if a.quick:
        val = val[::80]
    sets = [{f for f, _ in s} for s in (onnx_cal, cal_files, held, hess_files, val)]
    assert all(not (sets[i] & sets[j]) for i in range(5) for j in range(i)), "sets overlap"
    global INT8
    if a.quick:
        INT8 = INT8.with_name("resnet18_imagenette_quick_int8.onnx")
    if not INT8.exists() or a.quick:
        build_int8(onnx_cal)
        print(f"INT8 model built at {time.time() - t0:.0f} s", flush=True)
    labels = np.array([lab for _, lab in val])
    _G["val"] = val
    ort = _map_chunks(_ort_chunk, [FP32, INT8], len(val), a.jobs)
    print(f"ONNX Runtime done at {time.time() - t0:.0f} s", flush=True)

    net = load_qdq(str(INT8), "resnet18")
    n = CFG.n
    quant = lambda fs: [net.input.quantize(imagenette.load(f).transpose(1, 2, 0))  # noqa: E731
                        for f, _ in fs]
    cal_xs = quant(cal_files)
    cal_lab = [lab for _, lab in cal_files]
    cal = Calibration(net, cal_xs, cal_lab)
    b8 = total_weight_bytes(net, n)
    # Checkpoints on the data volume (a spot interruption does not lose hours of work):
    # the networks after every choice, then the predictions of every network.
    ck = Path(os.environ.get("PULSAR_WFMT_CACHE", ROOT / "build" / "wfmt_cache")) / ("quick" if a.quick else "full")
    ck.mkdir(parents=True, exist_ok=True)
    hows = ("rounding", "GPTQ")
    sfx = {"rounding": "", "GPTQ": GPTQ}
    formats = ("INT4", "INT3", "AF4") if a.quick else ("INT4", "INT3", "INT2", "CB4", "CB3", "CB2",
                                                         "AF4", "AF3", "AF4 G1")
    fa = ck / "networks.pkl"
    resumed = fa.exists()
    if fa.exists():
        st = pickle.loads(fa.read_bytes())
        nets, sels, chosen, clip_chosen, mode, held_acc, t_hess = (
            st[k] for k in ("nets", "sels", "chosen", "clip_chosen", "mode", "held_acc", "t_hess"))
        print(f"networks from the checkpoint {fa} ({time.time() - t0:.0f} s)", flush=True)
    else:
        th = time.time()
        hess = collect_hessians(net, quant(hess_files), workers=a.jobs)
        t_hess = time.time() - th
        print(f"Hessians of {len(hess)} layers on {len(hess_files)} images in {t_hess:.0f} s",
              flush=True)
        _G.update(net=net, cal=cal, hess=hess, held=held)

        # Bias-correction variant per method and format: chosen on held-out TRAINING images.
        # (Sequential correction helps some formats and collapses others, so one choice made
        # with INT4 does not carry over to INT3.) The automatic mixes use the INT4 choice.
        jobs = [(f, h) for f in formats for h in hows]
        tb = time.time()
        bdir = ck / "built"                          # one checkpoint per format and method
        bdir.mkdir(exist_ok=True)
        bf = lambda j: bdir / f"{j[0].replace(' ', '_')}-{j[1]}.pkl"   # noqa: E731
        todo = [j for j in jobs if not bf(j).exists()]
        if todo:
            from concurrent.futures import as_completed
            with _pool(min(a.jobs, len(todo))) as pool:
                futs = {pool.submit(_build, j): j for j in todo}
                for fut in as_completed(futs):
                    bf(futs[fut]).write_bytes(pickle.dumps(fut.result()))
        built = [pickle.loads(bf(j).read_bytes()) for j in jobs]
        vname = lambda f, h, c, m: f"{f} {h} {m}" if c == "clip" else f"{f} {h} {c} {m}"   # noqa: E731
        cand = {vname(f, h, c, m): b[i] for (f, h), b in zip(jobs, built)
                for i, (c, m) in enumerate(variants(f))}
        print(f"uniform variants built in {time.time() - tb:.0f} s", flush=True)
        _G["nets"] = {**cand, "INT8": net}
        hp = _cached_preds(ck / "pred_held", _held_chunk, _G["nets"], len(held), a.jobs)
        hlab = np.array([lab for _, lab in held])
        held_acc = {k: float((v == hlab).mean()) for k, v in hp.items()}
        pick = {h: {f: max(variants(f), key=lambda v: (held_acc[vname(f, h, *v)], -variants(f).index(v)))
                    for f in formats} for h in hows}
        chosen = {h: {f: pick[h][f][1] for f in formats} for h in hows}
        clip_chosen = {h: {f: pick[h][f][0] for f in formats} for h in hows}
        mode = {h: chosen[h]["INT4"] for h in hows}
        print(f"held-out train top-1 {held_acc} -> row scale: {clip_chosen}, bias correction: {chosen} "
              f"({time.time() - t0:.0f} s)", flush=True)
        nets = {"INT8": net, **{f + sfx[h]: cand[vname(f, h, *pick[h][f])]
                                for f in formats for h in hows}}
        del cand
        autos = {"AUTO (accuracy loss <= 1.0 pp)": {"max_drop": 0.01},
                 "AUTO (weights <= 60 % of INT8)": {"max_bytes": int(0.60 * b8)},
                 "AUTO (weights <= 40 % of INT8)": {"max_bytes": int(0.40 * b8)}}
        sels = {}
        for h in hows:
            fh = ck / f"autos-{h}.pkl"                       # one checkpoint per method
            if fh.exists():
                part = pickle.loads(fh.read_bytes())
                nets.update(part["nets"])
                sels.update(part["sels"])
                continue
            opts = {"hessians": hess, "method": "gptq"} if h == "GPTQ" else {}
            table, memo = None, {}
            for label, kw in autos.items():
                sel, qn = choose_formats(net, cal_xs, n, labels=cal_lab, cal=cal, table=table,
                                         memo=memo,
                                         workers=a.jobs, bias_correction=mode[h] != "none",
                                         bias_sequential=mode[h] == "sequential", **opts, **kw)
                table = sel.table
                nets[label + sfx[h]], sels[label + sfx[h]] = qn, sel
            keys = [label + sfx[h] for label in autos]
            fh.write_bytes(pickle.dumps({"nets": {k: nets[k] for k in keys}, "sels": {k: sels[k] for k in keys}}))
            print(f"automatic choice ({h}) at {time.time() - t0:.0f} s", flush=True)
        _G["nets"] = nets
        fa.write_bytes(pickle.dumps({"nets": nets, "sels": sels, "chosen": chosen,
                                     "clip_chosen": clip_chosen, "mode": mode, "held_acc": held_acc,
                                     "t_hess": t_hess}))
    _G["nets"] = nets

    # Golden machine == reference on one validation image for three variants.
    xq0 = net.input.quantize(imagenette.load(val[0][0]).transpose(1, 2, 0))
    for key in ("INT4", "INT4" + GPTQ, next(k for k in sels if k.endswith(GPTQ))):
        cm = compile_network(nets[key], CFG, dram_size=1 << 26)
        mach = Machine(CFG, cm.image_with_input(xq0)).run(cm.program, max_insns=10 ** 7)
        assert np.array_equal(cm.read_tensor(mach.dram), network_reference(nets[key], xq0)), key
    _rtl_sample(net, nets, xq0)
    pred = _cached_preds(ck / "pred_val", _eval_chunk, nets, len(val), a.jobs)
    print(f"top-1 done at {time.time() - t0:.0f} s", flush=True)
    from gptq_above_int8 import woof_val                 # Imagewoof: classes never calibrated on
    woof = woof_val()
    if a.quick:
        woof = woof[::80]
    _G["woof"] = woof
    wlab = np.array([lab for _, lab in woof])
    wpred = _cached_preds(ck / "pred_woof", _woof_chunk, nets, len(woof), a.jobs)
    _G["val"] = woof
    wort = _map_chunks(_ort_chunk, [FP32, INT8], len(woof), a.jobs)
    _G["val"] = val
    print(f"Imagewoof top-1 done at {time.time() - t0:.0f} s", flush=True)
    with _pool(min(a.jobs, len(nets))) as pool:
        cyc = dict(zip(nets, pool.map(_cycles, list(nets))))
    rows = []
    for key, qn in nets.items():
        how = "none" if key == "INT8" else "gptq" if key.endswith(GPTQ) else "rounding"
        row = {"format": key, "method": how,
               "bias_correction": "none" if key == "INT8" else
               mode["GPTQ" if how == "gptq" else "rounding"] if key in sels else
               chosen["GPTQ" if how == "gptq" else "rounding"][key.replace(GPTQ, "")],
               "uniform": None if key in sels else key.replace(GPTQ, ""),
               "row_scale": None if key in ("INT8",) or key in sels else
               clip_chosen["GPTQ" if how == "gptq" else "rounding"][key.replace(GPTQ, "")],
               "accuracy": float((pred[key] == labels).mean()),
               "accuracy_imagewoof": float((wpred[key] == wlab).mean()),
               "agree_int8": float((pred[key] == pred["INT8"]).mean()), "nmse": None,
               "weight_bytes": total_weight_bytes(qn, n), "cycles": cyc[key],
               "layers": sels[key].formats if key in sels else None}
        if key in sels:
            s = sels[key]
            row["budget"] = {"max_bytes": s.max_bytes, "max_drop": s.max_drop,
                             "meets_bytes": s.meets_bytes, "meets_drop": s.meets_drop,
                             "calibration_loss": s.loss}
        rows.append(row)
    by = {r["format"]: r for r in rows}
    for f in formats:   # GPTQ changes weight values only: bytes and cycles stay
        assert all(by[f][k] == by[f + GPTQ][k] for k in ("weight_bytes", "cycles")), f
    res = {"model": "ResNet-18 on Imagenette", "dataset": "Imagenette (10-class subset of "
           "ImageNet), validation split", "test_images": len(val),
           "calibration_images": len(cal_files), "onnx_calibration_images": len(onnx_cal),
           "calibration": "Imagenette training images", "quick": a.quick,
           "held_out_images": len(held), "held_out_accuracy": held_acc,
           "bias_correction_chosen": chosen, "bias_correction_auto": mode, "hessian_images": len(hess_files),
           "row_scale_chosen": clip_chosen, "imagewoof_images": len(woof),
           "fp32_accuracy_imagewoof": float((wort[FP32] == wlab).mean()),
           "ort_int8_accuracy_imagewoof": float((wort[INT8] == wlab).mean()),
           "hessian_seconds": t_hess, "jobs": a.jobs, "seconds": time.time() - t0,
           "resumed_from_checkpoint": resumed,
           "fp32_accuracy": float((ort[FP32] == labels).mean()),
           "ort_int8_accuracy": float((ort[INT8] == labels).mean()),
           "pulsar_equals_ort_int8": float((pred["INT8"] == ort[INT8]).mean()),
           "rows": rows, "reports": {k: s.report() for k, s in sels.items()},
           "configs": {k: s.config() for k, s in sels.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("wfmt_imagenette_quick.json" if a.quick else "wfmt_imagenette.json")).write_text(json.dumps(res, indent=2) + "\n")
    for r in rows:
        print(f"{r['format']:45s} top-1 {100 * r['accuracy']:6.2f} %  Imagewoof {100 * r['accuracy_imagewoof']:6.2f} %  "
              f"bytes {100 * r['weight_bytes'] / b8:5.1f} %  cycles {r['cycles']:,}")
    print(f"fp32 {100 * res['fp32_accuracy']:.2f} %, ORT INT8 {100 * res['ort_int8_accuracy']:.2f} %; "
          f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
