#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Latency of ONNX Runtime inference, batch 1, measured on this PC (used by jitter.py).

Standalone on purpose (needs only onnxruntime + numpy), so it can run in an environment
with onnxruntime-gpu: `python jitter_ort.py MODEL.onnx INPUTS.npy PROVIDER N OUT.npy
[WARMUP]`. PROVIDER: cpu (ORT default threading), cpu1 (one intra-op / inter-op thread,
sequential execution: the tuned run of jitter_cpu_tuned.sh), gpu (CUDA).
Every run: host input -> session.run -> host output, wall-clock time with
time.perf_counter_ns() around session.run (input copy to the device and output copy
back included for the GPU). Inputs cycle through INPUTS (real data). Warm-up runs are
not recorded. Writes the N latencies (ns) and a JSON sidecar with the environment.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time

import numpy as np
import onnxruntime as ort


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main(model: str, inputs: str, provider: str, n: int, out: str, warmup: int = 200) -> None:
    if provider == "gpu" and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()        # CUDA / cuDNN from the nvidia-* pip wheels
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if provider == "cpu1":
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    prov = {"cpu": ["CPUExecutionProvider"], "cpu1": ["CPUExecutionProvider"],
            "gpu": [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]}[provider]
    sess = ort.InferenceSession(model, so, providers=prov)
    used = sess.get_providers()
    if provider == "gpu" and "CUDAExecutionProvider" not in used:
        raise SystemExit("CUDA execution provider not available")
    xs = np.load(inputs)
    name = sess.get_inputs()[0].name
    feeds = [{name: xs[i:i + 1]} for i in range(len(xs))]
    for i in range(warmup):
        sess.run(None, feeds[i % len(feeds)])
    lat = np.empty(n, np.int64)
    load0 = os.getloadavg()
    for i in range(n):
        f = feeds[i % len(feeds)]
        t0 = time.perf_counter_ns()
        sess.run(None, f)
        lat[i] = time.perf_counter_ns() - t0
    np.save(out, lat)
    env = {"onnxruntime": ort.__version__, "providers": used, "python": platform.python_version(),
           "cpu": platform.processor() or platform.machine(), "os": platform.platform(),
           "intra_op_threads": so.intra_op_num_threads, "n": n, "warmup": warmup,
           "logical_cpus": os.cpu_count(), "cpu_model": _cpu_model(),
           "loadavg_1min_before_after": [round(load0[0], 2), round(os.getloadavg()[0], 2)],
           "affinity": sorted(os.sched_getaffinity(0))}
    if os.environ.get("JITTER_TUNING"):           # set by jitter_cpu_tuned.sh
        env["tuning"] = json.loads(os.environ["JITTER_TUNING"])
    if provider == "gpu":
        try:
            import subprocess
            env["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                                         "--format=csv,noheader"], capture_output=True,
                                        text=True).stdout.strip()
        except OSError:
            pass
    with open(out.replace(".npy", ".json"), "w") as fh:
        json.dump(env, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5],
         *([int(sys.argv[6])] if len(sys.argv) > 6 else []))
