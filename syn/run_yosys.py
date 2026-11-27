#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Run Yosys synthesis for several FPGA families and emit a resource report.

Numbers produced here are *Yosys technology-mapping estimates*: no placement,
no routing, no timing. They are used to track resource trends per commit and
to compare architecture variants, not as a substitute for Vivado / Radiant.

Outputs (under --out):
  <target>/synth.ys   generated script      <target>/yosys.log  full log
  <target>/stat.json  `stat -json` output   report.json / report.md  summary
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

# Synthesis command per target. Top is fixed by an explicit `hierarchy -top`
# beforehand, so the synth passes find it via auto-top (keeps -chparam working).
TARGETS: dict[str, str] = {
    "generic": "synth -flatten",
    "xilinx": "synth_xilinx -family xc7 -flatten",  # 7-series (Artix/Zynq)
    "ecp5": "synth_ecp5",  # Lattice ECP5
    "nexus": "synth_nexus",  # Lattice Nexus (CrossLink-NX, CertusPro-NX)
    "ice40": "synth_ice40 -dsp",  # Lattice iCE40 UltraPlus
}

# Cell-type -> resource class. Anything unmatched is reported as "other".
RESOURCE_CLASSES: dict[str, str] = {
    "LUT": r"^(LUT[1-6]|SB_LUT4|LUT4|WIDEFN9)$",
    "FF": r"^(\$_S?DFF\w*|\$_ALDFF\w*|\$_DLATCH\w*|FD[A-Z0-9]*|TRELLIS_FF|SB_DFF\w*)$",
    "DSP": r"^(DSP48E[12]|MULT18X18D|ALU54B|SB_MAC16|MULT9X9|MULT18X18|MULT18X36|"
    r"MULTPREADD\w+|MULTADDSUB\w+|\$mul|\$__MUL\w*)$",
    "BRAM": r"^(RAMB(18|36)E[12]|DP16KD|PDPW16KD|SB_RAM40_4K|SB_SPRAM256KA|"
    r"DP16K|PDP16K|SP16K|PDPSC16K|LRAM)$",
    "LUTRAM": r"^(RAM\d+[XM]\w*|TRELLIS_DPR16X4|DPR16X4)$",
    "CARRY": r"^(CARRY[48]|CCU2C|CCU2|SB_CARRY)$",
    # Pads / clock buffers inserted on the top-level ports (absent once embedded).
    "IO": r"^(IBUF|OBUF|IOBUF|OBUFT|BUFG\w*|IB|OB|BB|SB_IO|TRELLIS_IO|VHI|VLO)$",
}
_CLASS_RE = {k: re.compile(v) for k, v in RESOURCE_CLASSES.items()}
COLUMNS = [*RESOURCE_CLASSES, "other", "total"]


def read_filelist(path: Path) -> tuple[list[Path], list[Path]]:
    """Parse a simple .f filelist: one source per line, +incdir+<dir>, // comments."""
    files: list[Path] = []
    incdirs: list[Path] = []
    base = path.parent
    for raw in path.read_text().splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith("+incdir+"):
            incdirs += [(base / d).resolve() for d in line[len("+incdir+"):].split("+") if d]
        else:
            files.append((base / line).resolve())
    return files, incdirs


def make_script(files, incdirs, top, params, synth_cmd, out_dir: Path) -> str:
    inc = " ".join(f"-I{shlex.quote(str(d))}" for d in incdirs)
    srcs = " ".join(shlex.quote(str(f)) for f in files)
    chparams = " ".join(f"-chparam {k} {v}" for k, v in params.items())
    return "\n".join([
        f"read_verilog -sv -defer {inc} {srcs}",
        f"hierarchy -check -top {top} {chparams}",
        synth_cmd,
        f"tee -q -o {shlex.quote(str(out_dir / 'stat.json'))} stat -json",
        f"tee -q -o {shlex.quote(str(out_dir / 'stat.txt'))} stat",
        "",
    ])


def classify(cells_by_type: dict[str, int]) -> dict[str, int]:
    res = {c: 0 for c in COLUMNS}
    for cell, n in cells_by_type.items():
        for cls, rx in _CLASS_RE.items():
            if rx.match(cell):
                res[cls] += n
                break
        else:
            res["other"] += n
        res["total"] += n
    return res


def top_stats(stat: dict) -> dict[str, int]:
    """Whole-design cell counts from `stat -json` (newer Yosys: 'design' key)."""
    if "design" in stat:
        return stat["design"].get("num_cells_by_type", {})
    merged: dict[str, int] = {}
    for mod in stat.get("modules", {}).values():
        for cell, n in mod.get("num_cells_by_type", {}).items():
            merged[cell] = merged.get(cell, 0) + n
    return merged


def to_markdown(top: str, params: dict[str, str], rows: dict[str, dict]) -> str:
    p = ", ".join(f"{k}={v}" for k, v in params.items()) or "defaults"
    lines = [
        f"## Yosys resource estimate: `{top}` ({p})",
        "",
        "> Technology-mapping estimate only (no P&R, no timing). Not a vendor-tool result.",
        "",
        "| target | " + " | ".join(COLUMNS) + " |",
        "|---" * (len(COLUMNS) + 1) + "|",
    ]
    for tgt, r in rows.items():
        if "error" in r:
            lines.append(f"| {tgt} | " + " | ".join(["-"] * (len(COLUMNS) - 1)) + " | FAILED |")
        else:
            lines.append(f"| {tgt} | " + " | ".join(str(r[c]) for c in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("targets", nargs="*", default=["generic"],
                    help=f"any of: {', '.join(TARGETS)} (default: generic)")
    ap.add_argument("--filelist", type=Path, required=True)
    ap.add_argument("--top", required=True)
    ap.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--out", type=Path, default=Path("build/syn"))
    ap.add_argument("--yosys", default="yosys")
    args = ap.parse_args()
    unknown = [t for t in args.targets if t not in TARGETS]
    if unknown:
        ap.error(f"unknown target(s) {unknown}; valid: {list(TARGETS)}")

    files, incdirs = read_filelist(args.filelist)
    if not files:
        print(f"synth: {args.filelist} lists no sources yet - skipping")
        return 0
    params = dict(p.split("=", 1) for p in args.param)

    rows: dict[str, dict] = {}
    for tgt in args.targets:
        out_dir = (args.out / tgt).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        script = out_dir / "synth.ys"
        script.write_text(make_script(files, incdirs, args.top, params, TARGETS[tgt], out_dir))
        print(f"synth: {tgt:8s} -> {out_dir}", flush=True)
        with open(out_dir / "yosys.log", "w") as log:
            rc = subprocess.run([args.yosys, "-q", "-s", str(script)],
                                stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            print(f"synth: {tgt} FAILED (see {out_dir / 'yosys.log'})", file=sys.stderr)
            rows[tgt] = {"error": rc}
            continue
        rows[tgt] = classify(top_stats(json.loads((out_dir / "stat.json").read_text())))

    args.out.mkdir(parents=True, exist_ok=True)
    report = {"top": args.top, "params": params, "targets": rows}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    md = to_markdown(args.top, params, rows)
    (args.out / "report.md").write_text(md)
    print(md)
    return 1 if any("error" in r for r in rows.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
