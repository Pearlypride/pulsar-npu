# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""pulsar-board — talk to PULSAR on an FPGA board over UART (fpga/common/pulsar_loader.sv).

  pulsar-board rawecho                   bring-up bitstream (qmtech_blink_top): plain
                                         byte echo, no PULSAR protocol
  pulsar-board ping                      PULSAR ID over UART
  pulsar-board echo [--count 256]        UART loop test through the loader
  pulsar-board selftest                  random 6-layer network: output and all 10
                                         counters vs golden model / cycle prediction
  pulsar-board load mnist                program + weights into board memory
  pulsar-board run mnist --image 7       classify MNIST test image 7 (or a .npy / .pgm
                                         28x28 file); prints class and exact cycles

Phase B (DDR3 bitstream pulsar_qmtech_ddr3_top, ADR-0018): add --ddr3 CSR_JSON (the
csr.json written next to the LiteDRAM core of that bitstream, e.g.
build/fpga/ddr3-litedram-SSTL15/csr.json):
  pulsar-board --ddr3 J ddr3-init        DDR3 init + read leveling (after every power-up)
  pulsar-board --ddr3 J selftest         output exact, cycles <= guaranteed bound
  pulsar-board --ddr3 J run resnet18 --image synthetic:0   (or a [3,224,224] .npy)

Common options: --port (default /dev/ttyACM0), --baud (115200, must match the bitstream),
--clock-mhz (core clock of the bitstream, for microseconds).
"""
from __future__ import annotations

import argparse
import gzip
import sys
import time
from pathlib import Path

import numpy as np

from . import protocol as p
from . import session as s

ROOT = Path(__file__).resolve().parents[3]
MNIST_IMAGES = ROOT / "benchmarks" / "data" / "mnist" / "t10k-images-idx3-ubyte.gz"
MNIST_LABELS = ROOT / "benchmarks" / "data" / "mnist" / "t10k-labels-idx1-ubyte.gz"


def _progress(done, total):
    print(f"\r  {done}/{total} bytes ({100 * done // total} %)", end="", file=sys.stderr,
          flush=True)
    if done == total:
        print(file=sys.stderr)


def _image(arg: str) -> tuple[np.ndarray, int | None]:
    """MNIST test-set index or a 28x28 .npy / binary .pgm file -> (uint8 28x28, label)."""
    if arg.isdigit():
        k = int(arg)
        imgs = np.frombuffer(gzip.open(MNIST_IMAGES).read(), np.uint8, offset=16)
        labels = np.frombuffer(gzip.open(MNIST_LABELS).read(), np.uint8, offset=8)
        return imgs.reshape(-1, 28, 28)[k], int(labels[k])
    path = Path(arg)
    if path.suffix == ".npy":
        img = np.load(path)
    else:  # binary PGM (P5)
        raw = path.read_bytes()
        parts = raw.split(maxsplit=4)
        if parts[0] != b"P5":
            raise SystemExit("image: expected an MNIST index, .npy or binary .pgm (P5)")
        w, h = int(parts[1]), int(parts[2])
        img = np.frombuffer(parts[4][:w * h], np.uint8).reshape(h, w)
    img = np.asarray(img)
    if img.shape != (28, 28):
        raise SystemExit(f"image must be 28x28, got {img.shape}")
    return img.astype(np.uint8), None


def _loaded(board: p.Board, cm) -> bool:
    """Is this network already in board memory? Compares the whole program and the
    first 256 bytes of every other constant region (weights, parameters)."""
    checks = [(cm.prog_addr, 16 * len(cm.program))]
    checks += [(addr, min(n, 256)) for addr, n in s.constant_regions(cm)]
    for addr, n in checks:
        if board.execute(s.read_mem(addr, n)) != bytes(cm.dram.data[addr:addr + n]):
            return False
    return True


def _load(board, cm, force=False):
    if not force and _loaded(board, cm):
        print("network already in board memory (program and weight samples verified), "
              "not reloading")
        return
    t0 = time.monotonic()
    print(f"loading {cm.dram.top} bytes (program at 0x{cm.prog_addr:x})")
    board.execute(s.load(cm, progress=_progress))
    print(f"  done in {time.monotonic() - t0:.1f} s")


def _bounds(spec, cm) -> dict:
    """Ideal and guaranteed cycles under the DDR3 model, cached (the cycle model of
    ResNet-18 takes minutes)."""
    import hashlib
    import json
    key = hashlib.sha256(cm.program.to_bytes() + repr(spec.mem).encode()).hexdigest()[:16]
    f = ROOT / "build" / "board_bounds" / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    from pulsar.compiler.predict import litedram_phases, predict
    print("predicting ideal cycles and the guaranteed bound (cycle model)...", flush=True)
    d = {"ideal": predict(cm, spec.mem.ideal()).total_cycles,
         "bound": s.bound_cycles(spec, cm)}
    if d["ideal"] <= 200_000:
        # The exact LiteDRAM model over every refresh phase (ADR-0019): the set of cycle
        # counts the board can show; minutes for MNIST, hours for ResNet-18 (skipped).
        print("predicting the exact set over all 782 refresh phases (LiteDRAM model)...",
              flush=True)
        cyc = litedram_phases(cm)
        d["set"] = [min(cyc), max(cyc)]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d))
    return d


def _report_ddr3(res, exp, b, clock_mhz):
    c = res["cycles"]
    ok = c <= b["bound"]
    print(f"cycles: measured {c}, ideal {b['ideal']}, guaranteed bound {b['bound']} "
          f"({'WITHIN BOUND' if ok else 'ABOVE BOUND'}); {c / clock_mhz:.1f} us at "
          f"{clock_mhz:g} MHz")
    if "set" in b:
        lo, hi = b["set"]
        print(f"exact LiteDRAM model over all refresh phases: {lo}..{hi} "
              f"({'INSIDE THE SET' if lo <= c <= hi else 'OUTSIDE THE SET: please report'})")
    errs = s.compare(res, exp, counters=False) + ([] if ok else ["cycles above the bound"])
    for e in errs:
        print("  MISMATCH:", e)
    return errs


def _report(res, exp, clock_mhz):
    c, pc = res["cycles"], exp["counters"]["cycles"]
    print(f"cycles: measured {c}, predicted {pc} "
          f"({'EXACT' if c == pc else f'DIFF {c - pc:+d}'}); "
          f"{c / clock_mhz:.1f} us at {clock_mhz:g} MHz")
    errs = s.compare(res, exp)
    for e in errs:
        print("  MISMATCH:", e)
    return errs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pulsar-board", description=__doc__.splitlines()[0])
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--ddr3", metavar="CSR_JSON", default=None,
                    help="phase-B DDR3 bitstream: csr.json of its LiteDRAM core")
    ap.add_argument("--clock-mhz", type=float, default=None,
                    help="core clock of the bitstream (default: the board spec's)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rawecho")
    sub.add_parser("ddr3-init")
    sub.add_parser("ping")
    e = sub.add_parser("echo")
    e.add_argument("--count", type=int, default=256)
    t = sub.add_parser("selftest")
    t.add_argument("--inputs", type=int, default=3)
    ld = sub.add_parser("load")
    ld.add_argument("net", choices=["mnist", "selftest", "resnet18"])
    r = sub.add_parser("run")
    r.add_argument("net", choices=["mnist", "resnet18"])
    r.add_argument("--image", required=True, help="MNIST test index, or .npy / .pgm file")
    r.add_argument("--reload", action="store_true", help="load the network even if present")
    args = ap.parse_args(argv)

    board = p.Board(args.port, args.baud)
    try:
        spec = s.QMTECH_A
        if args.cmd != "rawecho":
            n = p.parse_ping(board.do(p.ping()))["n"]
            if n not in s.BOARD_SPECS:
                raise SystemExit(f"board reports N = {n}: no board spec for it")
            spec = s.BOARD_SPECS[n]
            if args.ddr3:
                if n != s.QMTECH_B.cfg.n:
                    raise SystemExit(f"--ddr3: board reports N = {n}, phase B is N = 8")
                spec = s.QMTECH_B
        if args.cmd in ("ddr3-init",) and not args.ddr3:
            raise SystemExit("ddr3-init needs --ddr3 CSR_JSON")
        if args.clock_mhz is None:
            args.clock_mhz = spec.clock_mhz
        if args.cmd == "rawecho":
            data = bytes(range(256))
            board.ser.write(data)
            got = board.ser.read(len(data))
            ok = got == data
            print(f"raw echo: sent {len(data)} bytes, got {len(got)}, "
                  + ("OK" if ok else f"MISMATCH (first bytes {got[:8].hex()})"))
            return 0 if ok else 1
        if args.cmd == "ping":
            info = p.parse_ping(board.do(p.ping()))
            print(f"PULSAR found: ID 0x{info['id']:08x}, version {info['version']}, "
                  f"N = {info['n']}")
        elif args.cmd == "ddr3-init":
            from . import ddr3
            res = board.execute(ddr3.init(ddr3.Ddr3Map.load(args.ddr3)))
            print("DDR3 ready (hardware control)" + (f"; leveling {res}" if res else ""))
        elif args.cmd == "echo":
            board.execute(s.check_link(args.count))
            print(f"echo OK ({args.count} bytes)")
        elif args.cmd == "selftest":
            info = board.execute(s.check_link(16))
            print(f"link OK, PULSAR N = {info['n']}")
            cm = s.compile_for(spec, s.board_network("selftest", ROOT))
            _load(board, cm)
            rng = np.random.default_rng(1)
            bad = 0
            for k in range(args.inputs):
                x = cm.net.input
                xq = rng.integers(-128, 128, (x.h, x.w, x.c))
                res = board.execute(s.infer(cm, xq))
                print(f"input {k}:", end=" ")
                if args.ddr3:
                    bad += bool(_report_ddr3(res, s.expected(spec, cm, xq, counters=False),
                                             _bounds(spec, cm), args.clock_mhz))
                else:
                    bad += bool(_report(res, s.expected(spec, cm, xq), args.clock_mhz))
            print("SELFTEST PASSED" if not bad else f"SELFTEST FAILED ({bad} inputs)")
            return 1 if bad else 0
        elif args.cmd == "load":
            _load(board, s.compile_for(spec, s.board_network(args.net, ROOT)), force=True)
        elif args.cmd == "run":
            if args.net == "resnet18" and not args.ddr3:
                raise SystemExit("ResNet-18 needs the DDR3 bitstream (--ddr3)")
            net = s.board_network(args.net, ROOT)
            cm = s.compile_for(spec, net)
            _load(board, cm, force=args.reload)
            if args.net == "mnist":
                img, label = _image(args.image)
                xq = net.input.quantize(img.reshape(28, 28, 1).astype(np.float32) / 255.0)
            else:
                label = None
                if args.image.startswith("synthetic:"):
                    sys.path.insert(0, str(ROOT / "benchmarks" / "models"))
                    from resnet18 import synthetic_images
                    k = int(args.image.split(":")[1])
                    xf = synthetic_images(k + 1, seed=7)[k]
                else:
                    xf = np.load(args.image).reshape(3, 224, 224)
                xq = net.input.quantize(np.transpose(xf, (1, 2, 0)))
            res = board.execute(s.infer(cm, xq))
            exp = s.expected(spec, cm, xq, counters=not args.ddr3)
            logits = res["y"].reshape(-1)
            print(f"class: {int(logits.argmax())}" + (f" (label {label})" if label is not None else "")
                  + f"; golden model: {int(exp['y'].reshape(-1).argmax())}")
            if logits.size <= 16:
                print("logits (int8):", " ".join(str(int(v)) for v in logits))
            if args.ddr3:
                return 1 if _report_ddr3(res, exp, _bounds(spec, cm), args.clock_mhz) else 0
            return 1 if _report(res, exp, args.clock_mhz) else 0
    finally:
        board.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
