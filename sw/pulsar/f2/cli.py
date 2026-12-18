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

  pulsar-f2 bench mnist --runs 1000 --out f.json   every run checked against the golden
        model, all ten hardware counters of every run recorded (pulsar.f2.hw)
  pulsar-f2 soak mnist --minutes 30 --out f.json   the same for a given time; constant
        memory read back and compared every minute
  pulsar-f2 micro --runs 2000 --out f.json         microbenchmark programs for the DDR4
        calibration (ADR-0021 A2-A8)

Options: --config n16|n32|n16v2 (must match the AFI; probe tells), --slot, --model (run
against the Python model of the card instead of an F2: no AWS needed).
Stage 14 (configuration n16v2, ADR-0028): --mem sram runs from the CL's on-chip memory
instead of the DDR4 (one cycle count per program, equal to the model: the set is a single
value); --wfmt AF4 packs the weights (decoder v2); bench --probes records the port probes
of every run (what crossed the sh_ddr port and the on-chip memory's port, and when).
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
                           align=spec.align, store_beat=spec.store_beat,
                           store_groups=spec.store_groups)


def network_for(spec: S.F2Spec, name: str, wfmt: str = ""):
    """The network ``name``; ``wfmt``: every convolution's weights in that packed format
    (rounded to it; AF4 / AF3 with a multiplier per lane and tile, ADR-0027)."""
    net = board_network(name, ROOT)
    if wfmt and wfmt != "INT8":
        from pulsar.wfmt.select import apply_formats, uniform_formats
        if not spec.cfg.w_pack:
            raise SystemExit(f"configuration {spec.name} has no weight decoder (--wfmt {wfmt})")
        opts = {"aff_group": 1, "zp": spec.cfg.w_zp} if wfmt.startswith("AF") else {}
        net = apply_formats(net, uniform_formats(net, wfmt), spec.cfg.n, **opts)
    return net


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


def _inputs(net_name: str, net, count: int, first: int = 0) -> tuple[list, list]:
    """``count`` inputs of a network: MNIST test images first .. , synthetic ResNet-18
    images, seeded random tensors for the self-test."""
    xs, labels = [], []
    for k in range(first, first + count):
        img = f"synthetic:{k}" if net_name == "resnet18" else str(k)
        xq, label = _input(net_name, net, img)
        xs.append(xq)
        labels.append(label)
    return xs, labels


def clock_by_host(dev, seconds: float = 2.0) -> dict:
    """CL clock against the host's monotonic clock: the 64-bit CL cycle counter read twice,
    each read bracketed by the host clock (the bracket bounds the error)."""
    def stamp():
        t0 = time.monotonic_ns()
        c = ses.run(ses._rd64(S.CL_CYCLES_LO, S.CL_CYCLES_HI), dev)
        t1 = time.monotonic_ns()
        return c, (t0 + t1) / 2e9, (t1 - t0) / 1e3
    c0, t0, j0 = stamp()
    time.sleep(seconds)
    c1, t1, j1 = stamp()
    return {"cycles": c1 - c0, "seconds": t1 - t0, "mhz": (c1 - c0) / (t1 - t0) / 1e6,
            "read_us": max(j0, j1)}


def _meta(args, spec, info: dict, clk: dict | None) -> dict:
    import datetime
    import socket
    return {"when_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "device": "model" if args.model else "AWS F2 (VU47P)", "host": socket.gethostname(),
            "config": spec.name, "afi": getattr(args, "afi", None), "probe": info, "clock": clk,
            "memory": spec.memory, "wfmt": args.wfmt or "INT8", "store_beat": spec.store_beat, "store_groups": spec.store_groups,
            "ddr4_model": {k: getattr(spec.mem, k) for k in
                           ("rd_latency", "rd_gap", "wr_gap", "b_latency", "row_miss", "row_bits",
                            "banks", "t_refi", "t_rfc", "wc_extra", "cmd_refresh", "rd_cmd",
                            "miss_serial")}}


def _write(path: str, d: dict) -> None:
    f = Path(path)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d))
    print(f"wrote {f}")


def llm_cmd(args, spec, dev, info, b) -> int:
    """Greedy text from the card for the bundle's prompts; every token against the integer
    reference, every token's counters against the cycle model (on-chip memory: equal)."""
    from . import llm as L
    clk = ses.run(ses.measure_clock(), dev)
    if clk["mhz"] is None and not args.model:
        clk = {**clk, "by_host": clock_by_host(dev, 1.0)}
    meta = _meta(args, spec, info, clk)
    mhz = spec.clock_mhz
    if args.reload or not ses.run(L.loaded(b), dev):
        t0 = time.monotonic()
        print(f"loading {len(b.data) / 2 ** 20:.2f} MiB through PCIS (BAR4)")
        ses.run(L.load(b, progress=_progress), dev)
        print(f"  done in {time.monotonic() - t0:.2f} s")
        assert ses.run(L.loaded(b), dev), "the image read back differs"
    r0 = ses.run(L.init(b), dev)
    assert _status(r0), f"init program: STATUS {r0['status']:#x}"
    pred = (b.meta.get("predicted") or {}).get(spec.memory)
    on_chip = spec.memory == S.MEM_SRAM
    prompts = b.meta["prompts"][:args.prompts or None]
    rows, all_runs, wrong, t_host = [], [], 0, 0.0
    for rep in range(args.repeat):
        for k, p in enumerate(prompts):
            ref, n0 = p["tokens"], len(p["prompt_tokens"])
            count = min(args.tokens or len(ref) - n0, len(ref) - n0)
            t0 = time.monotonic()
            out, runs = ses.run(L.generate(b, p["prompt_tokens"], count, probes=args.probes), dev)
            dt = time.monotonic() - t0
            t_host += dt
            bad = sum(a != r for a, r in zip(out, ref))
            wrong += bad + sum(not _status(r) for r in runs)
            all_runs += runs
            row = {"repeat": rep, "prompt": p["text"], "prompt_tokens": n0, "tokens": out,
                   "tokens_wrong": bad, "text": L.text_of(b, out),
                   "cycles": [r["cycles"] for r in runs], "host_seconds": dt,
                   "counters": {n: sorted({r[n] for r in runs}) for n in S.COUNTERS}}
            if args.probes:
                used, other = ("sram", "ddr") if on_chip else ("ddr", "sram")
                row["probe_distinct"] = len({json.dumps(r["probes"][used], sort_keys=True) for r in runs})
                row["other_port_silent"] = not any(any(r["probes"][other].values()) for r in runs)
                row["probe"] = runs[-1]["probes"][used]
            rows.append(row)
            if rep == 0:
                print(f"\n[{k}] {len(out) - n0} new tokens, {bad} differ from the reference, cycles "
                      f"{min(row['cycles']):,} .. {max(row['cycles']):,}:\n{row['text']}")
    s = L.summary(all_runs, mhz)
    counters = {n: sorted({r[n] for r in all_runs}) for n in S.COUNTERS}
    exact = pred is not None and all(counters[n] == [pred["counters"][n]] for n in S.COUNTERS)
    print(f"\n{s['tokens']:,} token runs, {wrong} wrong; cycles per token {s['cycles_min']:,} .. "
          f"{s['cycles_max']:,} ({s['cycles_distinct']} distinct values), {s['ms_per_token']:.3f} ms, "
          f"{s['tokens_per_s']:.1f} tokens/s at {mhz:g} MHz; host loop {len(all_runs) / t_host:.1f} tokens/s")
    if pred is not None:
        print(f"cycle model: {pred['counters']['cycles']:,} cycles per token; "
              + ("every run equals it in all ten counters" if exact else "runs differ from it"))
    if on_chip:
        print("on-chip memory: " + ("one number for every token and position"
                                    if s["cycles_distinct"] == 1 else "cycles DIFFER between tokens"))
    _write(args.out, {"meta": meta, "kind": "llm", "model": b.meta.get("model"), "image_sha256": b.sha256,
                      "shape": b.shape, "info": b.meta.get("info"), "init": {n: r0[n] for n in S.COUNTERS},
                      "summary": s, "counters": counters, "predicted": pred, "equals_model": exact,
                      "wrong": wrong, "host_tokens_per_s": len(all_runs) / t_host, "rows": rows})
    if wrong or (on_chip and (s["cycles_distinct"] != 1 or (pred is not None and not exact))):
        return 1
    return 0


def _instance_id() -> str | None:
    """The EC2 instance id from the instance's own metadata service (IMDSv2), or None."""
    import urllib.request
    try:
        t = urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/api/token", method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=2).read().decode()
        return urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/instance-id",
            headers={"X-aws-ec2-metadata-token": t}), timeout=2).read().decode()
    except OSError:
        return None


def _piece(b, tok: int) -> str:
    """The text of one token as a terminal shows it (sentencepiece: ▁ is a space, <0xNN> a byte)."""
    v = (b.meta.get("vocab") or [])
    if tok <= 2 or tok >= len(v):
        return ""
    x = v[tok]
    if len(x) == 6 and x.startswith("<0x") and x.endswith(">"):
        return chr(int(x[3:5], 16))
    return x.replace("\u2581", " ")


def demo_cmd(args, spec, dev, info, b) -> int:
    """Stage 20: text streamed to the terminal token by token as the card returns it, and the
    raw events of every token run (host time, token, its text, all counters of the card)."""
    from . import llm as L
    clk = ses.run(ses.measure_clock(), dev)
    if clk["mhz"] is None and not args.model:
        clk = {**clk, "by_host": clock_by_host(dev, 1.0)}
    meta = {**_meta(args, spec, info, clk), "instance_id": None if args.model else _instance_id()}
    mhz = spec.clock_mhz
    if args.reload or not ses.run(L.loaded(b), dev):
        ses.run(L.load(b), dev)
        assert ses.run(L.loaded(b), dev), "the image read back differs"
    r0 = ses.run(L.init(b), dev)
    assert _status(r0), f"init program: STATUS {r0['status']:#x}"
    mem = "on-chip memory (UltraRAM)" if spec.memory == S.MEM_SRAM else "DDR4"
    print(f"PULSAR {spec.name} on AWS F2 | AFI {args.afi or '?'} | {mem} | instance {meta['instance_id'] or '-'}")
    ks = [int(k) for k in args.prompts.split(",")]
    out_rows, wrong = [], 0
    for k in ks:
        p = b.meta["prompts"][k]
        ref, prompt = p["tokens"], [int(t) for t in p["prompt_tokens"]]
        count = min(args.tokens or len(ref) - len(prompt), len(ref) - len(prompt))
        print(f"\n> {p['text']}", flush=True)
        sys.stdout.write(L.text_of(b, prompt))
        sys.stdout.flush()
        seq, events = list(prompt), []
        t_start = time.monotonic_ns()
        for pos in range(len(prompt) + count - 1):
            res = ses.run(L.token(b, seq[pos], pos), dev)
            t = time.monotonic_ns()
            gen = pos + 1 >= len(seq)
            if gen:
                seq.append(int(res["next"]))
                sys.stdout.write(_piece(b, seq[-1]))
                sys.stdout.flush()
            events.append({"pos": pos, "input": int(seq[pos]), "next": int(res["next"]), "generated": gen,
                           "piece": _piece(b, int(res["next"])) if gen else None,
                           "t_ns": t - t_start, "status": int(res["status"]),
                           **{n: int(res[n]) for n in S.COUNTERS}})
        cyc = [e["cycles"] for e in events]
        bad = sum(a != r for a, r in zip(seq, ref)) + sum(not _status(e) for e in events)
        wrong += bad
        print(f"\n[{len(events)} token runs | cycles per token {min(cyc):,} .. {max(cyc):,} "
              f"({len(set(cyc))} distinct) | {min(cyc) / (mhz * 1e3):.3f} .. {max(cyc) / (mhz * 1e3):.3f} ms at "
              f"{mhz:g} MHz | {bad} differ from the reference]", flush=True)
        out_rows.append({"repeat": 0, "index": k, "prompt": p["text"], "prompt_tokens": len(prompt), "tokens": seq,
                         "tokens_wrong": bad, "text": L.text_of(b, seq), "cycles": cyc,
                         "host_seconds": events[-1]["t_ns"] / 1e9, "events": events})
    _write(args.out, {"meta": meta, "kind": "llm-demo", "model": b.meta.get("model"), "image_sha256": b.sha256,
                      "shape": b.shape, "init": {n: r0[n] for n in S.COUNTERS}, "wrong": wrong, "rows": out_rows})
    return 1 if wrong else 0


def _status(res: dict) -> bool:
    return res["status"] & 0b110 == 0b010


def measure(args, spec, dev, info) -> int:
    """bench / soak / micro on a device."""
    from . import hw
    clk = ses.run(ses.measure_clock(), dev)
    if clk["mhz"] is None and not args.model:
        clk = {**clk, "by_host": clock_by_host(dev, 1.0)}
    meta = _meta(args, spec, info, clk)
    mhz = spec.clock_mhz
    if args.cmd in ("micro", "prefix") and spec.memory == S.MEM_SRAM:
        raise SystemExit("micro / prefix programs live above the on-chip memory: DDR4 only")
    if args.cmd == "micro":
        progs = {1: hw.micro_programs, 2: hw.micro_programs2, 3: hw.micro_programs3,
                 4: hw.micro_programs4, 5: hw.micro_programs5}[args.set](spec.cfg)
        if args.only:
            progs = [m for m in progs if m.name in args.only.split(",")]

        def prog(i, n, name, lo, hi):
            print(f"  [{i}/{n}] {name}: cycles {lo:,} .. {hi:,}", flush=True)
        t0 = time.monotonic()
        res = ses.run(hw.micro(progs, args.runs, prog, cycles_only=args.cycles_only), dev)
        inter = ses.run(hw.micro_interleaved(progs, args.rounds), dev) if args.rounds else {}
        gaps = {}
        if args.gaps:
            gaps = ses.run(hw.micro_gaps(progs, [float(g) for g in args.gaps.split(",")],
                                         args.gap_runs), dev)
        _write(args.out, {"kind": "micro", **meta, "set": args.set, "runs": args.runs,
                          "programs": res, "interleaved": inter, "gaps": gaps,
                          "wall_s": time.monotonic() - t0})
        return 1 if any(r["bad_status"] for r in res.values()) else 0

    net = network_for(spec, args.net, args.wfmt)
    cm = compile_for(spec, net)
    if args.reload or not ses.run(ses.loaded(cm), dev):
        t0 = time.monotonic()
        print(f"loading {cm.dram.top >> 10} KiB through PCIS (BAR4)", flush=True)
        ses.run(ses.load(cm, progress=_progress), dev)
        print(f"  done in {time.monotonic() - t0:.2f} s")
    if args.cmd == "prefix":
        xs, _ = _inputs(args.net, net, 1)
        ks = sorted({*range(0, len(cm.program), args.step), len(cm.program) - 1})

        def prog(i, n, name, lo, hi):
            print(f"  [{i}/{n}] {name}: cycles {lo:,} .. {hi:,}", flush=True)
        t0 = time.monotonic()
        res = ses.run(hw.prefixes(cm, hw.input_blob(cm, xs[0]), ks, args.runs, prog), dev)
        _write(args.out, {"kind": "prefix", **meta, "net": args.net, "runs": args.runs,
                          "insns": len(cm.program), "addr": hw.PREFIX_PROG, "prefixes": res,
                          "wall_s": time.monotonic() - t0})
        return 1 if any(r["bad_status"] for r in res.values()) else 0
    n_in = min(args.inputs, args.runs) if args.cmd == "bench" else args.inputs
    xs, labels = _inputs(args.net, net, n_in)
    print(f"golden model on {len(xs)} inputs...", flush=True)
    ys = hw.golden_outputs(cm, xs)
    b = bounds(spec, cm, args.phases)
    pred = {k: b[k] for k in ("ideal", "set", "bound", "phases", "t_refi")}
    t0 = time.monotonic()
    if args.cmd == "bench":
        res = ses.run(hw.bench(cm, xs, ys, args.runs, probes=args.probes), dev)
        cyc = res["counters"]["cycles"]
        bad = len(res["wrong_output"]) + len(res["bad_status"])
        above = sum(c > b["bound"] for c in cyc)
    else:
        def prog(t, runs, errors, lo, hi):
            print(f"  {t / 60:5.1f} min: {runs:,} runs, {errors} errors, cycles {lo:,} .. {hi:,}",
                  flush=True)
        res = ses.run(hw.soak(cm, xs, ys, args.minutes * 60.0, b["bound"], progress=prog), dev)
        cyc = res["hist"]["cycles"]
        bad = (res["wrong_output"] + res["bad_status"] + res["memory_bytes_differ"]
               + res["memory_bytes_differ_final_full"])
        above = res["above_bound"]
    wall = time.monotonic() - t0
    sm = hw.summary(cyc)
    correct = None
    if labels[0] is not None:
        correct = sum(int(y.reshape(-1).argmax()) == lb for y, lb in zip(ys, labels))
    _write(args.out, {"kind": args.cmd, **meta, "net": args.net, "predicted": pred,
                      "golden_correct": correct, "golden_inputs": len(xs), "wall_s": wall,
                      "cycles": {k: v for k, v in sm.items() if k != "hist"},
                      "above_bound": above, **res})
    inside = sum(c for v, c in sm["hist"] if b["set"][0] <= v <= b["set"][1])
    print(f"{args.net}: {sm['runs']:,} runs in {wall:.1f} s; outputs "
          + ("all bit-exact with the golden model" if not bad else f"ERRORS: {bad}"))
    print(f"  cycles min {sm['min']:,} / median {sm['p50']:,.0f} / max {sm['max']:,} "
          f"({sm['max'] / mhz:.2f} us at {mhz:g} MHz)")
    print(f"  predicted set {b['set'][0]:,} .. {b['set'][1]:,}: {inside:,} runs inside; "
          f"ideal {b['ideal']:,}; bound {b['bound']:,}: {above} runs above")
    if spec.memory == S.MEM_SRAM:
        # the model of the on-chip memory is exact: one value, and every run must be it
        exact = sm["min"] == sm["max"] == b["ideal"] == b["bound"]
        print(f"  on-chip memory: model {b['ideal']:,} cycles -> "
              + ("EVERY RUN EQUAL TO THE MODEL" if exact else
                 f"NOT CYCLE-EXACT ({len(sm['hist'])} distinct values)"))
        return 1 if (bad or above or not exact) else 0
    return 1 if (bad or above) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pulsar-f2", description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="n16", choices=sorted(S.CONFIGS))
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--model", action="store_true", help="Python model of the card, no F2")
    ap.add_argument("--mem", default=S.MEM_DDR4, choices=[S.MEM_DDR4, S.MEM_SRAM],
                    help="memory behind PULSAR: the DDR4 or the CL's on-chip memory (n16v2)")
    ap.add_argument("--wfmt", default="", help="packed weight format of every layer, e.g. AF4")
    ap.add_argument("--store-align", choices=["beat", "groups"], default=None,
                    help="compile with every STORE segment starting on a 64-byte memory word "
                         "(beat); groups: and the line pitch an odd number of words, so the "
                         "last words of the segments fall into different DDR4 bank groups")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("afi-load")
    a.add_argument("agfi")
    sub.add_parser("afi-describe")
    pr = sub.add_parser("probe")
    pr.add_argument("--seconds", type=float, default=2.0, help="clock measurement interval")
    b = sub.add_parser("bounds")
    b.add_argument("net", choices=["mnist", "resnet18", "selftest"])
    b.add_argument("--phases", type=int, default=None)
    r = sub.add_parser("run")
    r.add_argument("net", choices=["mnist", "resnet18", "selftest"])
    r.add_argument("--image", default="0", help="MNIST index / .pgm / .npy, synthetic:K")
    r.add_argument("--reload", action="store_true")
    r.add_argument("--phases", type=int, default=None)
    for name in ("bench", "soak"):
        m = sub.add_parser(name)
        m.add_argument("net", choices=["mnist", "resnet18", "selftest"])
        m.add_argument("--inputs", type=int, default=1000, help="distinct inputs cycled over")
        m.add_argument("--reload", action="store_true")
        m.add_argument("--phases", type=int, default=None)
        m.add_argument("--out", required=True)
        m.add_argument("--afi", default=None, help="AGFI id, recorded in the result")
        if name == "bench":
            m.add_argument("--runs", type=int, default=1000)
            m.add_argument("--probes", action="store_true",
                           help="record the port probes of every run (stage-14 AFI)")
        else:
            m.add_argument("--minutes", type=float, default=30.0)
    m = sub.add_parser("prefix")
    m.add_argument("net", choices=["mnist", "resnet18", "selftest"])
    m.add_argument("--runs", type=int, default=300)
    m.add_argument("--step", type=int, default=1, help="every step-th prefix length")
    m.add_argument("--reload", action="store_true")
    m.add_argument("--out", required=True)
    m.add_argument("--afi", default=None)
    m = sub.add_parser("micro")
    m.add_argument("--runs", type=int, default=2000)
    m.add_argument("--rounds", type=int, default=200, help="interleaved rounds (0: none)")
    m.add_argument("--only", default="", help="comma-separated program names")
    m.add_argument("--set", type=int, default=1, choices=[1, 2, 3, 4, 5], help="program set")
    m.add_argument("--cycles-only", action="store_true", help="keep only the cycle counter")
    m.add_argument("--gaps", default="", help="idle seconds before START, comma-separated")
    m.add_argument("--gap-runs", type=int, default=200)
    m.add_argument("--out", required=True)
    m.add_argument("--afi", default=None)
    m = sub.add_parser("demo", help="text streamed token by token with raw events (stage 20, configuration n16t)")
    m.add_argument("--bundle", default="build/llm_f2/stories15M")
    m.add_argument("--prompts", default="0", help="prompt indices of the bundle, comma separated")
    m.add_argument("--tokens", type=int, default=0, help="new tokens per prompt (0: as many as the reference has)")
    m.add_argument("--reload", action="store_true")
    m.add_argument("--out", required=True)
    m.add_argument("--afi", default=None)
    m = sub.add_parser("llm", help="a language model token by token (stage 18, configuration n16t)")
    m.add_argument("--bundle", default="build/llm_f2/stories15M", help="directory made by benchmarks/llm_f2.py")
    m.add_argument("--prompts", type=int, default=0, help="first K prompts of the bundle (0: all)")
    m.add_argument("--tokens", type=int, default=0, help="new tokens per prompt (0: as many as the reference has)")
    m.add_argument("--repeat", type=int, default=1, help="run the whole set this many times")
    m.add_argument("--probes", action="store_true", help="read the port probes after every token")
    m.add_argument("--reload", action="store_true")
    m.add_argument("--out", required=True)
    m.add_argument("--afi", default=None)
    args = ap.parse_args(argv)
    spec = S.CONFIGS[args.config]
    if args.mem == S.MEM_SRAM:
        spec = spec.on_sram()
    if args.store_align:
        spec = replace(spec, store_beat=64, store_groups=4 if args.store_align == "groups" else 0)

    if args.cmd in ("afi-load", "afi-describe"):
        from .device import afi_describe, afi_load
        print(afi_load(args.slot, args.agfi) if args.cmd == "afi-load" else afi_describe(args.slot))
        return 0
    if args.cmd == "bounds":
        cm = compile_for(spec, network_for(spec, args.net, args.wfmt))
        d = bounds(spec, cm, args.phases)
        mhz = spec.clock_mhz
        print(f"{args.net} on F2 {spec.name} (N = {spec.cfg.n}, {mhz:g} MHz), "
              + ("on-chip memory (exact model, ADR-0028):" if spec.memory == S.MEM_SRAM
                 else "DDR4 model of ADR-0021:"))
        print(f"  ideal {d['ideal']:,} cycles ({d['ideal'] / mhz:.2f} us)")
        print(f"  set over {len(d['phases'])} refresh phases {d['set'][0]:,} .. {d['set'][1]:,} "
              f"({d['set'][0] / mhz:.2f} .. {d['set'][1] / mhz:.2f} us)")
        print(f"  guaranteed bound {d['bound']:,} ({d['bound'] / mhz:.2f} us)")
        return 0

    net = network_for(spec, args.net, args.wfmt) if args.cmd == "run" else None
    cm = compile_for(spec, net) if net is not None else None
    bundle = None
    if args.cmd in ("llm", "demo"):
        from .llm import Bundle
        bundle = Bundle.load(args.bundle)
        if len(bundle.data) > spec.dram_bytes:
            raise SystemExit("the image does not fit this memory")
    if args.model:
        from .device import ModelCard
        if args.cmd in ("bench", "soak"):
            cm = compile_for(spec, network_for(spec, args.net, args.wfmt))
        dev = ModelCard(spec, cm, mem_bytes=1 << (25 if bundle else 30), phase_from_time=args.cmd != "run",
                        llm=bundle)
    else:
        from .device import Mmio
        dev = Mmio(args.slot, window=spec.dram_bytes)
    info = ses.run(ses.probe(), dev)
    print(f"PULSAR AFI: N = {info['n']}, AXI {info['axi_w']} bit, ID {info['id']:#010x}, "
          f"DDR4 {'ready' if info['ddr_ready'] else 'NOT calibrated yet'}")
    c = spec.cfg
    if ((info["n"], info["axi_w"], info["w_pack"], info["w_aff"], info["w_zp"], info["sram_bytes"], info["tfm"])
            != (c.n, c.axi_w, c.w_pack, c.w_aff, c.w_zp, spec.sram_space, c.tfm)):
        raise SystemExit(f"the AFI is N = {info['n']} / {info['axi_w']} bit, decoder "
                         f"{info['w_pack']:d}{info['w_aff']:d}{info['w_zp']:d}, transformer unit "
                         f"{info['tfm']:d}, on-chip memory "
                         f"{info['sram_bytes'] >> 10} KiB; pass the matching --config "
                         f"({', '.join(sorted(S.CONFIGS))})")
    ses.run(ses.wait_ddr(), dev)
    if spec.sram_aw:
        ses.run(ses.select_mem(spec.memory), dev)
        print(f"memory: {'on-chip (UltraRAM)' if spec.memory == S.MEM_SRAM else 'DDR4'}")
    if args.cmd == "probe":
        clk = ses.run(ses.measure_clock(), dev)
        if clk["mhz"] is not None:
            print(f"CL clock: {clk['mhz']:.3f} MHz measured ({clk['cycles']} cycles in "
                  f"{clk['global_ticks']} shell ticks of 4 ns), nominal {info['clk_mhz_nominal']} MHz")
        else:
            # Stage 13: on the F2 shell sh_cl_glcount0 reads 0, so the reference is the
            # instance's own clock (two register reads bracketed by clock_gettime).
            h = clock_by_host(dev, args.seconds)
            print(f"CL clock: {h['mhz']:.4f} MHz measured against the host clock "
                  f"({h['cycles']:,} cycles in {h['seconds']:.6f} s, read jitter <= "
                  f"{h['read_us']:.1f} us); the shell's 4 ns counter does not run; nominal "
                  f"{info['clk_mhz_nominal']} MHz")
        return 0
    if args.cmd in ("bench", "soak", "micro", "prefix"):
        return measure(args, spec, dev, info)
    if args.cmd == "llm":
        return llm_cmd(args, spec, dev, info, bundle)
    if args.cmd == "demo":
        return demo_cmd(args, spec, dev, info, bundle)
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
