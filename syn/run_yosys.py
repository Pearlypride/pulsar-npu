#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Run Yosys synthesis for several FPGA families and emit a resource / board-fit report.

Numbers produced here are *Yosys technology-mapping estimates*: no placement,
no routing, no timing. They are used to track resource trends per commit, to
compare architecture variants and to check whether a configuration can fit a
candidate board at all; they are not a substitute for Vivado / Radiant.

Parameters may be swept: ``--param N=8,12,16`` synthesizes every value
(cartesian product over all swept parameters); ``--param N/AXI_DATA_W=4/32,8/64``
sweeps linked parameters together.

Outputs (under --out):
  <params>/<target>/{synth.ys,yosys.log,stat.json,stat.txt}
  report.json / report.md   resource table + board-fit table (syn/boards.json)
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Synthesis command per target. Top is fixed by an explicit `hierarchy -top`
# beforehand, so the synth passes find it via auto-top (keeps -chparam working).
# -noiopad: we synthesize blocks that will be embedded, so no pads on their ports.
TARGETS: dict[str, str] = {
    "generic": "synth -flatten",
    "xilinx": "synth_xilinx -family xc7 -flatten -noiopad",   # 7-series (Artix-7, Zynq-7000)
    "xcup": "synth_xilinx -family xcup -flatten -noiopad",    # UltraScale+ (Kria K26)
    "ecp5": "synth_ecp5",                                      # Lattice ECP5
    "nexus": "synth_nexus",                                    # Lattice CrossLink-NX/CertusPro-NX
    "ice40": "synth_ice40 -dsp",                               # Lattice iCE40 UltraPlus
}

# Cell-type -> resource class. Anything unmatched is reported as "other".
RESOURCE_CLASSES: dict[str, str] = {
    "LUT": r"^(LUT[1-6]|SB_LUT4|LUT4|WIDEFN9)$",
    "FF": r"^(\$_S?DFF\w*|\$_ALDFF\w*|\$_DLATCH\w*|FD[A-Z0-9]*|TRELLIS_FF|SB_DFF\w*)$",
    "DSP": r"^(DSP48E[12]|MULT18X18D|ALU54B|SB_MAC16|MULT9X9|MULT18X18|MULT18X36|"
    r"MULTPREADD\w+|MULTADDSUB\w+|\$mul|\$__MUL\w*)$",
    "BRAM": r"^(RAMB(18|36)E[12]|DP16KD|PDPW16KD|SB_RAM40_4K|SB_SPRAM256KA|"
    r"DP16K|PDP16K|SP16K|PDPSC16K|LRAM|URAM288\w*)$",
    # LUTs used as memory or shift registers (Xilinx SRL*, distributed RAM).
    "LUTRAM": r"^(RAM\d+[XM]\w*|TRELLIS_DPR16X4|DPR16X4|SRL16E|SRLC16E|SRLC32E)$",
    "CARRY": r"^(CARRY[48]|CCU2C|CCU2|SB_CARRY)$",
    # Pads / clock buffers / constants on top-level ports (absent once embedded).
    "IO": r"^(IBUF|OBUF|IOBUF|OBUFT|BUFG\w*|IB|OB|BB|SB_IO|TRELLIS_IO|VHI|VLO)$",
}
_CLASS_RE = {k: re.compile(v) for k, v in RESOURCE_CLASSES.items()}
COLUMNS = [*RESOURCE_CLASSES, "other", "total"]


def read_filelist(path: Path) -> tuple[list[Path], list[Path]]:
    """Parse a simple .f filelist: one source per line, +incdir+<dir>, // comments,
    -F <file> (nested filelist, relative to this one)."""
    files: list[Path] = []
    incdirs: list[Path] = []
    base = path.parent
    for raw in path.read_text().splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith(("-F ", "-f ")):
            f, i = read_filelist((base / line[3:].strip()).resolve())
            files += f
            incdirs += i
        elif line.startswith("+incdir+"):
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


# Bookkeeping cells that are not hardware (hierarchy info kept after flatten).
IGNORED_CELLS = {"$scopeinfo"}


def classify(cells_by_type: dict[str, int]) -> dict[str, int]:
    res = {c: 0 for c in COLUMNS}
    for cell, n in cells_by_type.items():
        if cell in IGNORED_CELLS:
            continue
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


# ------------------------------------------------------------------------------ board fit
def board_usage(target: str, cells: dict[str, int], cls: dict[str, int]) -> dict[str, int]:
    """Map cells to the capacity units of syn/boards.json for one target family."""
    get = lambda *names: sum(cells.get(n, 0) for n in names)  # noqa: E731
    if target in ("xilinx", "xcup"):
        lutram = (get("SRL16E", "SRLC16E", "SRLC32E", "RAM32X1S", "RAM64X1S", "INV")
                  + 2 * get("RAM32X1D", "RAM64X1D") + 4 * get("RAM32M", "RAM64M", "RAM128X1D")
                  + 8 * get("RAM32M16", "RAM64M8", "RAM256X1S"))
        return {
            "LUT": cls["LUT"] + lutram,  # LUT-equivalents of LUTRAM/SRL (+INV, conservative)
            "FF": cls["FF"],
            "DSP": get("DSP48E1", "DSP48E2"),
            "BRAM18": get("RAMB18E1", "RAMB18E2") + 2 * get("RAMB36E1", "RAMB36E2"),
        }
    if target == "ecp5":
        return {
            "LUT": cls["LUT"] + 2 * get("CCU2C") + 2 * get("TRELLIS_DPR16X4"),  # CCU2C = 2 LUT4
            "FF": get("TRELLIS_FF"),
            "DSP": get("MULT18X18D"),
            "BRAM18": get("DP16KD", "PDPW16KD"),
        }
    raise ValueError(f"no board-fit mapping for target {target}")


def board_fit(board: dict, usage: dict[str, int]) -> dict:
    util = {k: usage[k] / board[k] for k in ("LUT", "FF", "DSP", "BRAM18")}
    worst = max(util, key=util.get)
    return {"fits": all(u <= 1.0 for u in util.values()), "binding": worst,
            "utilization": util, "usage": usage}


def fit_cell(f: dict) -> str:
    k, u = f["binding"], f["utilization"][f["binding"]]
    if f["fits"]:
        return f"yes ({k} {100 * u:.0f}%)"
    return f"**NO** ({k} {f['usage'][k]}/{round(f['usage'][k] / u)} = {100 * u:.0f}%)"


# ------------------------------------------------------------------------------ reporting
def ptag(params: dict[str, str]) -> str:
    return "_".join(f"{k}{v}" for k, v in params.items()) or "default"


def pstr(params: dict[str, str]) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items()) or "defaults"


def to_markdown(top: str, results: list[dict], boards: dict) -> str:
    lines = [
        f"## Yosys resource estimate: `{top}`",
        "",
        "> Technology-mapping estimate only (no P&R, no timing). Not a vendor-tool result.",
        "",
        "| params | target | " + " | ".join(COLUMNS) + " |",
        "|---" * (len(COLUMNS) + 2) + "|",
    ]
    for r in results:
        if "error" in r:
            cells = ["-"] * (len(COLUMNS) - 1) + ["FAILED"]
        else:
            cells = [str(r["classes"][c]) for c in COLUMNS]
        lines.append(f"| {pstr(r['params'])} | {r['target']} | " + " | ".join(cells) + " |")

    fit_rows = [r for r in results if r.get("fit")]
    if fit_rows:
        names = [b for b in boards if not b.startswith("_")]
        lines += [
            "",
            "### Does it fit? (binding resource and its utilization)",
            "",
            "| params | " + " | ".join(f"{boards[b]['name']} ({boards[b]['device']})"
                                      for b in names) + " |",
            "|---" * (len(names) + 1) + "|",
        ]
        for p in dict.fromkeys(pstr(r["params"]) for r in fit_rows):
            row = []
            for b in names:
                hit = [r["fit"][b] for r in fit_rows if pstr(r["params"]) == p and b in r["fit"]]
                row.append(fit_cell(hit[0]) if hit else "n/a")
            lines.append(f"| {p} | " + " | ".join(row) + " |")
        lines += [
            "",
            "LUT includes the LUT-equivalents of LUTRAM/SRL (Xilinx: RAM32M = 4 LUTs) and 2 LUT4 "
            "per CCU2C carry cell (ECP5). BRAM in 18 Kb units. "
            "Capacities and sources: `syn/boards.json`. Yosys maps every multiplier to a "
            "DSP block; a design over the DSP budget would need LUT multipliers.",
        ]
    return "\n".join(lines) + "\n"


def run_one(yosys: str, files, incdirs, top, params, tgt, out_root: Path) -> dict:
    out_dir = (out_root / ptag(params) / tgt).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    script = out_dir / "synth.ys"
    script.write_text(make_script(files, incdirs, top, params, TARGETS[tgt], out_dir))
    with open(out_dir / "yosys.log", "w") as log:
        rc = subprocess.run([yosys, "-q", "-s", str(script)],
                            stdout=log, stderr=subprocess.STDOUT).returncode
    res = {"params": params, "target": tgt}
    if rc != 0:
        print(f"synth: {pstr(params)} {tgt} FAILED (see {out_dir / 'yosys.log'})",
              file=sys.stderr)
        res["error"] = rc
        return res
    cells = top_stats(json.loads((out_dir / "stat.json").read_text()))
    res["cells"], res["classes"] = cells, classify(cells)
    print(f"synth: {pstr(params):<14} {tgt:8s} done", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("targets", nargs="*", default=["generic"],
                    help=f"any of: {', '.join(TARGETS)} (default: generic)")
    ap.add_argument("--filelist", type=Path, required=True)
    ap.add_argument("--top", required=True)
    ap.add_argument("--param", action="append", default=[],
                    metavar="NAME=V1[,V2...] | A/B=a1/b1[,a2/b2...]")
    ap.add_argument("--out", type=Path, default=Path("build/syn"))
    ap.add_argument("--yosys", default="yosys")
    ap.add_argument("--boards", type=Path, default=HERE / "boards.json")
    ap.add_argument("--jobs", type=int, default=2, help="parallel Yosys runs")
    args = ap.parse_args()
    unknown = [t for t in args.targets if t not in TARGETS]
    if unknown:
        ap.error(f"unknown target(s) {unknown}; valid: {list(TARGETS)}")

    files, incdirs = read_filelist(args.filelist)
    if not files:
        print(f"synth: {args.filelist} lists no sources yet - skipping")
        return 0
    # NAME=V1,V2 sweeps one parameter; A/B=a1/b1,a2/b2 sweeps linked parameters together.
    groups = []
    for spec in args.param:
        names, values = spec.split("=", 1)
        keys = names.split("/")
        groups.append([dict(zip(keys, v.split("/"))) for v in values.split(",")])
    combos = [{k: v for d in combo for k, v in d.items()}
              for combo in itertools.product(*groups)] or [{}]
    boards = json.loads(args.boards.read_text())

    jobs = [(p, t) for p in combos for t in args.targets]
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(
            lambda pt: run_one(args.yosys, files, incdirs, args.top, pt[0], pt[1], args.out),
            jobs))

    for r in results:
        if "error" in r:
            continue
        r["fit"] = {}
        for bid, b in boards.items():
            if not bid.startswith("_") and b["target"] == r["target"]:
                r["fit"][bid] = board_fit(b, board_usage(r["target"], r["cells"], r["classes"]))

    args.out.mkdir(parents=True, exist_ok=True)
    report = {"top": args.top, "results": results,
              "boards": {k: v for k, v in boards.items() if not k.startswith("_")}}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    md = to_markdown(args.top, results, boards)
    (args.out / "report.md").write_text(md)
    print(md)
    return 1 if any("error" in r for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
