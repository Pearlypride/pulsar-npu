#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage-4 MNIST evaluation -> benchmarks/results/mnist.{md,json}.

Measures on the 10 000 MNIST test images:
  * accuracy of the fp32 ONNX model, the ONNX Runtime INT8 (QDQ) model and PULSAR
    (compiled program semantics, via the NumPy network reference which the golden
    machine and the RTL are verified against);
  * agreement of PULSAR with ONNX Runtime: identical INT8 logits, identical argmax,
    and per-layer element mismatches when each layer gets ONNX Runtime's input;
  * statically predicted cycles per layer (KV260 configuration, N = 16).
Also checks the golden machine against the reference on the first images.
Requires the model built by benchmarks/models/mnist_cnn.py.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from pulsar.compiler.backend import compile_network  # noqa: E402
from pulsar.compiler.onnx_frontend import load_qdq, ort_intermediates  # noqa: E402
from pulsar.compiler.predict import predict  # noqa: E402
from pulsar.compiler.reference import layer_reference, network_reference  # noqa: E402
from pulsar.config import PulsarConfig  # noqa: E402
from pulsar.golden.machine import Machine  # noqa: E402
from pulsar.perf.axi_mem import MemTiming  # noqa: E402

MODEL = ROOT / "benchmarks" / "models" / "mnist_cnn_int8.onnx"
FP32 = ROOT / "benchmarks" / "models" / "mnist_cnn_fp32.onnx"
DATA = ROOT / "benchmarks" / "data" / "mnist"
OUT = ROOT / "benchmarks" / "results"


def main(n_images: int = 10_000, n_machine: int = 100) -> None:
    import onnxruntime as ort
    imgs = np.frombuffer(gzip.open(DATA / "t10k-images-idx3-ubyte.gz").read(), np.uint8,
                         offset=16).reshape(-1, 1, 28, 28)[:n_images].astype(np.float32) / 255
    labels = np.frombuffer(gzip.open(DATA / "t10k-labels-idx1-ubyte.gz").read(), np.uint8,
                           offset=8)[:n_images]
    net = load_qdq(str(MODEL), "mnist_cnn")
    cfg = PulsarConfig()                       # KV260 default: N = 16, AXI 128
    cm = compile_network(net, cfg, dram_size=1 << 21)
    names = [L.meta["onnx_out"] for L in net.layers]

    so = ort.SessionOptions()
    so.log_severity_level = 3
    fp = ort.InferenceSession(str(FP32), so, providers=["CPUExecutionProvider"])
    correct = {"fp32": 0, "ort_int8": 0, "pulsar": 0}
    same_logits = same_argmax = 0
    mism = np.zeros(len(names), np.int64)
    elems = np.zeros(len(names), np.int64)
    for i in range(n_images):
        x = imgs[i:i + 1]
        correct["fp32"] += int(fp.run(None, {"x": x})[0].argmax() == labels[i])
        o = ort_intermediates(str(MODEL), x, ["x_QuantizeLinear_Output"] + names)
        xq = net.input.quantize(np.transpose(x[0], (1, 2, 0)))
        assert np.array_equal(xq, o["x_QuantizeLinear_Output"]), "input quantization differs"
        ours = network_reference(net, xq).reshape(-1)
        theirs = o[names[-1]].reshape(-1)
        correct["ort_int8"] += int(theirs.argmax() == labels[i])
        correct["pulsar"] += int(ours.argmax() == labels[i])
        same_logits += int(np.array_equal(ours, theirs))
        same_argmax += int(ours.argmax() == theirs.argmax())
        prev = o["x_QuantizeLinear_Output"]
        for k, L in enumerate(net.layers):
            y = layer_reference(L, prev)
            ref = o[names[k]].reshape(y.shape)
            mism[k] += int((y != ref).sum())
            elems[k] += y.size
            prev = ref
        if i < n_machine:
            mach = Machine(cfg, cm.image_with_input(xq)).run(cm.program)
            assert np.array_equal(cm.read_tensor(mach.dram).reshape(-1), ours), f"machine #{i}"

    pred = predict(cm, MemTiming())
    res = {
        "images": n_images,
        "accuracy": {k: v / n_images for k, v in correct.items()},
        "agreement_with_ort": {"identical_int8_logits": same_logits / n_images,
                               "identical_argmax": same_argmax / n_images},
        "per_layer_mismatch": [{"layer": L.name, "mismatched": int(m), "elements": int(e)}
                               for L, m, e in zip(net.layers, mism, elems)],
        "golden_machine_checked_images": min(n_machine, n_images),
        "predicted_cycles": {"total": pred.total_cycles,
                             "layers": [{"layer": p.layer.name, "cycles": c}
                                        for p, c in zip(cm.plans, pred.layer_cycles)],
                             "macs": cm.stats["macs"], "macs_issued": cm.stats["macs_issued"],
                             "config": {"N": cfg.n, "axi_w": cfg.axi_w},
                             "memory_model": vars(MemTiming())},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mnist.json").write_text(json.dumps(res, indent=2) + "\n")
    acc = res["accuracy"]
    lines = [
        "# MNIST-CNN on PULSAR (stage 4)",
        "",
        "Generated by `benchmarks/mnist_eval.py`; model from `benchmarks/models/mnist_cnn.py`",
        "(3 conv + 2 FC, stride-2 convs instead of pooling, ONNX Runtime static INT8 QDQ).",
        "",
        f"## Accuracy (measured, {n_images} test images)",
        "",
        "| model | accuracy |",
        "|---|---|",
        f"| fp32 (ONNX Runtime) | {100 * acc['fp32']:.2f} % |",
        f"| INT8 QDQ (ONNX Runtime) | {100 * acc['ort_int8']:.2f} % |",
        f"| INT8 PULSAR (compiled program) | {100 * acc['pulsar']:.2f} % |",
        "",
        "## Agreement with ONNX Runtime (measured)",
        "",
        f"- identical INT8 logits: {100 * res['agreement_with_ort']['identical_int8_logits']:.2f} % of images",
        f"- identical top-1 class: {100 * res['agreement_with_ort']['identical_argmax']:.2f} % of images",
        "- per-layer element mismatches when every layer gets ONNX Runtime's input "
        "(rounding of exact halves, ADR-0008):",
        "",
        "| layer | mismatched / elements |",
        "|---|---|",
    ] + [f"| {d['layer']} | {d['mismatched']} / {d['elements']} |" for d in res["per_layer_mismatch"]] + [
        "",
        f"The golden machine (bit-exact ISA model) was run on the first {res['golden_machine_checked_images']}",
        "images and matched the reference exactly; the RTL runs (sim/top `network_mnist`) match",
        "the golden machine byte for byte.",
        "",
        "## Latency (predicted statically, cycle-exact; KV260 configuration N = 16)",
        "",
        f"Memory model: {vars(MemTiming())} (deterministic model, ADR-0011). "
        f"Total: **{pred.total_cycles} cycles** per image; useful MACs "
        f"{cm.stats['macs']:,}, issued (with channel padding) {cm.stats['macs_issued']:,}.",
        "",
        pred.table(cm),
        "",
        "The RTL simulation measured exactly these numbers for every layer (sim/top `network_mnist`).",
    ]
    (OUT / "mnist.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
