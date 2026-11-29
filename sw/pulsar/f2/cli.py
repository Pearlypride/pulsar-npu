# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""pulsar-f2 — PULSAR on an AWS EC2 F2 instance (docs/f2-bringup.md, ADR-0021).

  pulsar-f2 afi-load agfi-0123...        load the AFI on --slot (AWS FPGA tools, root)
  pulsar-f2 afi-describe                 state of the slot
  pulsar-f2 probe                        CL magic / configuration, DDR4 calibrated, PULSAR
                                         ID, CL clock measured against the shell counter
  pulsar-f2 bounds mnist|resnet18        prediction only (no card): ideal, the set over
                                         refresh phases, guaranteed bound
  pulsar-f2 run mnist --image 7          load (if needed), infer, check:
  pulsar-f2 run resnet18 --image synthetic:0
        output == golden model (bit-exact), cycles inside the predicted set (DDR4 model of
        ADR-0021 over sampled refresh phases: 32 for MNIST-size programs, 4 for ResNet-18;
        --phases N for more, all 1950 for the complete set) and <= the guaranteed bound.
        Exit code 0 = all three, 1 = wrong output or above the bound, 2 = outside the set
        (the DDR4 model needs calibration: report the numbers).

Options: --config n16|n32 (must match the AFI; probe tells), --slot, --model (run against
the Python model of the card instead of an F2: no AWS needed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from pulsar.board.cli import _image
from pulsar.board.session import board_network
from pulsar.compiler.backend import compile_network

from . import session as ses
from . import spec as S

ROOT = Path(__file__).resolve().parents[3]


def compile_for(spec: S.F2Spec, net):
    return compile_network(net, spec.cfg, dram_size=min(spec.dram_bytes, 1 << 26),
                           align=spec.align)


def _phases(t_refi: int, k: int) -> list[int]:
    return sorted({(i * t_refi) // k for i in range(k)})


def _phase_cycles(job) -> int:
    from pulsar.compiler.predict import predict
    spec, cm, timing = job
    return predict(cm, spec.path(timing)).total_cycles


def bounds(spec: S.F2Spec, cm, phases: int | None = None, workers: int | None = None,
           cached_only: bool = False) -> dict | None:
    """Ideal cycles, cycles over ``phases`` refresh phases (from an idle card), and the
    guaranteed bound, under the spec's DDR4 model; cached in build/f2_bounds.
    ``cached_only``: return None instead of computing (the Lab's showcase)."""
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor
    from pulsar.compiler.predict import predict
    m = spec.mem
    if phases is None:
        phases = 32 if len(cm.words) < 20_000 else 4
    key = hashlib.sha256(cm.program.to_bytes() + repr((m, spec.cfg, phases)).encode()
                         ).hexdigest()[:16]
    f = ROOT / "build" / "f2_bounds" / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    if cached_only:
        return None
    ph = _phases(m.t_refi, phases) if m.t_refi else [0]
    jobs = [(spec, cm, replace(m, refresh_phase=p)) for p in ph]
    jobs += [(spec, cm, m.ideal()), (spec, cm, m.wcet())]
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers or min(len(jobs), os.cpu_count() or 1),
                             mp_context=ctx) as pool:
        cyc = list(pool.map(_phase_cycles, jobs))
    d = {"phases": ph, "t_refi": m.t_refi, "set_cycles": cyc[:len(ph)], "set": [min(cyc[:len(ph)]), max(cyc[:len(ph)])],
         "ideal": cyc[-2], "bound": cyc[-1], "clock_mhz": spec.clock_mhz,
         "layers_ideal": predict(cm, spec.path(m.ideal())).layer_cycles}
    if d["bound"] < d["set"][1]:
        raise AssertionError("bound below a phase of the model: the bound timing is wrong")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d))
    return d


def report(res: dict, exp_y, b: dict) -> int:
    c, mhz = res["cycles"], b["clock_mhz"]
    lo, hi = b["set"]
    inside = lo <= c <= hi
    ok_bound = c <= b["bound"]
    ok_y = np.array_equal(res["y"], exp_y)
    st_ok = res["status"] & 0b110 == 0b010
    print(f"output: {'bit-exact with the golden model' if ok_y else 'DIFFERS from the golden model'}")
    print(f"cycles: measured {c:,} = {c / mhz:.2f} us at {mhz:g} MHz")
    between = b["ideal"] <= c <= b["bound"]
    print(f"  predicted set ({len(b['phases'])} of {b.get('t_refi', '?')} refresh phases sampled): "
          f"{lo:,} .. {hi:,} -> " + ("INSIDE THE SET" if inside else
          "OUTSIDE THE SAMPLED SET" + (" (between ideal and bound: an unsampled phase, or the "
                                       "DDR4 model needs calibration, ADR-0021)" if between else
                                       " (DDR4 model: calibrate, ADR-0021)")))
    print(f"  guaranteed bound {b['bound']:,} ({b['bound'] / mhz:.2f} us) -> "
          + ("within" if ok_bound else "ABOVE THE BOUND"))
    print(f"  ideal (DDR4 latency only) {b['ideal']:,}")
    if not st_ok:
        print(f"  STATUS {res['status']:#x}: DONE not set or ERROR set")
    if not (ok_y and ok_bound and st_ok):
        return 1
    return 0 if inside else 2


def _input(net_name: str, net, image: str):
    if net_name == "mnist":
        img, label = _image(image)
        return net.input.quantize(img.reshape(28, 28, 1).astype(np.float32) / 255.0), label
    if net_name == "resnet18":
        if image.startswith("synthetic:"):
            sys.path.insert(0, str(ROOT / "benchmarks" / "models"))
            from resnet18 import synthetic_images
            k = int(image.split(":")[1])
            xf = synthetic_images(k + 1, seed=7)[k]
        else:
            xf = np.load(image).reshape(3, 224, 224)
        return net.input.quantize(np.transpose(xf, (1, 2, 0))), None
    rng = np.random.default_rng(int(image) if image.isdigit() else 0)
    x = net.input
    return rng.integers(-128, 128, (x.h, x.w, x.c)), None


def _progress(done, total):
    print(f"\r  {done >> 10}/{total >> 10} KiB", end="", file=sys.stderr, flush=True)
    if done == total:
        print(file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pulsar-f2", description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="n16", choices=sorted(S.CONFIGS))
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--model", action="store_true", help="Python model of the card, no F2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("afi-load")
    a.add_argument("agfi")
    sub.add_parser("afi-describe")
    sub.add_parser("probe")
    b = sub.add_parser("bounds")
    b.add_argument("net", choices=["mnist", "resnet18", "selftest"])
    b.add_argument("--phases", type=int, default=None)
    r = sub.add_parser("run")
    r.add_argument("net", choices=["mnist", "resnet18", "selftest"])
    r.add_argument("--image", default="0", help="MNIST index / .pgm / .npy, synthetic:K")
    r.add_argument("--reload", action="store_true")
    r.add_argument("--phases", type=int, default=None)
    args = ap.parse_args(argv)
    spec = S.CONFIGS[args.config]

    if args.cmd in ("afi-load", "afi-describe"):
        from .device import afi_describe, afi_load
        print(afi_load(args.slot, args.agfi) if args.cmd == "afi-load" else afi_describe(args.slot))
        return 0
    if args.cmd == "bounds":
        cm = compile_for(spec, board_network(args.net, ROOT))
        d = bounds(spec, cm, args.phases)
        mhz = spec.clock_mhz
        print(f"{args.net} on F2 {spec.name} (N = {spec.cfg.n}, {mhz:g} MHz), DDR4 model of ADR-0021:")
        print(f"  ideal {d['ideal']:,} cycles ({d['ideal'] / mhz:.2f} us)")
        print(f"  set over {len(d['phases'])} refresh phases {d['set'][0]:,} .. {d['set'][1]:,} "
              f"({d['set'][0] / mhz:.2f} .. {d['set'][1] / mhz:.2f} us)")
        print(f"  guaranteed bound {d['bound']:,} ({d['bound'] / mhz:.2f} us)")
        return 0

    net = board_network(args.net, ROOT) if args.cmd == "run" else None
    cm = compile_for(spec, net) if net is not None else None
    if args.model:
        from .device import ModelCard
        dev = ModelCard(spec, cm)
    else:
        from .device import Mmio
        dev = Mmio(args.slot, window=spec.dram_bytes)
    info = ses.run(ses.probe(), dev)
    print(f"PULSAR AFI: N = {info['n']}, AXI {info['axi_w']} bit, ID {info['id']:#010x}, "
          f"DDR4 {'ready' if info['ddr_ready'] else 'NOT calibrated yet'}")
    if (info["n"], info["axi_w"]) != (spec.cfg.n, spec.cfg.axi_w):
        raise SystemExit(f"the AFI is N = {info['n']} / {info['axi_w']} bit; pass the matching "
                         f"--config ({', '.join(f'{k}: N = {v.cfg.n}' for k, v in S.CONFIGS.items())})")
    ses.run(ses.wait_ddr(), dev)
    if args.cmd == "probe":
        clk = ses.run(ses.measure_clock(), dev)
        print(f"CL clock: {clk['mhz']:.3f} MHz measured ({clk['cycles']} cycles in "
              f"{clk['global_ticks']} shell ticks of 4 ns), nominal {info['clk_mhz_nominal']} MHz")
        return 0
    # run
    if args.reload or not ses.run(ses.loaded(cm), dev):
        t0 = time.monotonic()
        print(f"loading {cm.dram.top >> 10} KiB through PCIS (BAR4)")
        ses.run(ses.load(cm, progress=_progress), dev)
        print(f"  done in {time.monotonic() - t0:.2f} s")
    xq, label = _input(args.net, net, args.image)
    from pulsar.golden.machine import Machine
    exp_y = cm.read_tensor(Machine(cm.cfg, cm.image_with_input(xq)).run(
        cm.program, max_insns=10 ** 8).dram)
    res = ses.run(ses.infer(cm, xq), dev)
    logits = res["y"].reshape(-1)
    print(f"class: {int(logits.argmax())}" + (f" (label {label})" if label is not None else "")
          + f"; golden model: {int(exp_y.reshape(-1).argmax())}")
    print("predicting the set and the bound (cycle model of the F2 path)...", flush=True)
    return report(res, exp_y, bounds(spec, cm, args.phases))


if __name__ == "__main__":
    sys.exit(main())
