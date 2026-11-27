#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Place & route pulsar_top on a Lattice ECP5 with nextpnr (out-of-context: the block
without IO buffers, as it would sit inside an SoC) and report the achieved Fmax.

This is a real P&R timing result for ECP5 (nextpnr timing model), unlike the Yosys
mapping estimates of run_yosys.py. Usage:
  syn/run_nextpnr.py --device 45k --param N=8 --param AXI_DATA_W=64 --param RQ_LANES=1 ...
Writes build/pnr/<tag>/{pulsar.json, nextpnr.log, report.json}.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "syn"))
from run_yosys import read_filelist  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="45k")
    ap.add_argument("--top", default="pulsar_top")
    ap.add_argument("--param", action="append", default=[])
    ap.add_argument("--freq", type=float, default=100.0, help="target MHz")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--router", default="router2", choices=["router1", "router2"])
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "pnr")
    args = ap.parse_args()
    params = dict(p.split("=", 1) for p in args.param)
    tag = args.device + "_" + "_".join(f"{k}{v}" for k, v in params.items())
    out = (args.out / tag).resolve()
    out.mkdir(parents=True, exist_ok=True)
    files, incdirs = read_filelist(ROOT / "rtl" / "pulsar.f")
    chp = " ".join(f"-chparam {k} {v}" for k, v in params.items())
    ys = (f"read_verilog -sv -defer {' '.join(str(f) for f in files)}; "
          f"hierarchy -check -top {args.top} {chp}; synth_ecp5 -json {out / 'pulsar.json'}")
    subprocess.run(["yosys", "-q", "-p", ys], check=True, stdout=open(out / "yosys.log", "w"),
                   stderr=subprocess.STDOUT)
    log = out / "nextpnr.log"
    rc = subprocess.run(["nextpnr-ecp5", f"--{args.device}", "--json", str(out / "pulsar.json"),
                         "--out-of-context", "--freq", str(args.freq), "--seed", str(args.seed),
                         "--router", args.router,
                         "--timing-allow-fail"], stdout=open(log, "w"),
                        stderr=subprocess.STDOUT).returncode
    text = log.read_text()
    fmax = [float(m) for m in re.findall(r"Max frequency for clock[^:]*: ([0-9.]+) MHz", text)]
    util = dict(re.findall(r"Info:\s+(\w+):\s+(\d+/\s*\d+)", text))
    res = {"device": f"LFE5U-{args.device[:-1]}F", "params": params, "rc": rc,
           "fmax_mhz": fmax[-1] if fmax else None,  # last report = after routing
           "utilisation": util}
    (out / "report.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
