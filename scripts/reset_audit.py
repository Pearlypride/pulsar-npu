# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Reset audit (stage 8c, ADR-0022): list every flip-flop that the module's reset does
not reach, and compare the list with the reviewed allowlist (rtl/reset_audit.allow).

Yosys elaborates each top, turns processes into flip-flops and folds synchronous resets
into the cells ($sdff*, $adff*); a flop counts as reset when its reset input is the
module's reset port (rst_i / rst / rst_n_i), directly or through an OR / NOT. Everything
else ($dff, $dffe, or a flop "reset" by some other clear signal) is listed with the
module and the register name, plus every memory array (never reset by design).

The allowlist holds one line per register, `module.register  reason`, written after a
review of why its power-up value cannot change a result (a valid bit gates it, it is
written before it is read, ...). A new unreset register, or a stale allowlist line,
fails the check, so it is reviewed before it is merged.

  python scripts/reset_audit.py            # check against the allowlist (CI)
  python scripts/reset_audit.py --list     # print the current inventory
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "syn"))
from run_yosys import read_filelist  # noqa: E402

ALLOW = ROOT / "rtl" / "reset_audit.allow"
RESET_PORTS = {"rst_i", "rst", "rst_n_i", "rst_ni", "mem_rst", "locked"}

# (filelist, top, parameters): the core at several shapes (generate blocks differ), the
# F2 Custom Logic and the QMTECH board top (simulation clock model in place of the MMCM).
TOPS = [
    ("rtl/pulsar.f", "pulsar_top", {"N": 4, "AXI_DATA_W": 32}),
    ("rtl/pulsar.f", "pulsar_top", {"N": 8, "AXI_DATA_W": 256}),
    ("rtl/pulsar.f", "pulsar_top", {"N": 8, "AXI_DATA_W": 64, "RQ_LANES": 1}),
    ("rtl/pulsar.f", "pulsar_top", {"N": 8, "AXI_DATA_W": 64, "W_PACK": 1}),
    ("rtl/pulsar.f", "pulsar_top", {"N": 8, "AXI_DATA_W": 64, "W_PACK": 1, "W_AFF": 1, "W_ZP": 1}),
    # the transformer unit (stage 18, ADR-0030)
    ("rtl/pulsar.f", "pulsar_top", {"N": 16, "AXI_DATA_W": 128, "W_PACK": 1, "W_AFF": 1, "W_ZP": 1,
                                    "TFM": 1, "KV_ROWS": 256}),
    # eight weight rows per beat (stage 22, ADR-0032)
    ("rtl/pulsar.f", "pulsar_top", {"N": 16, "AXI_DATA_W": 512, "WBUF_ROWS": 256, "W_PACK": 1, "W_AFF": 1,
                                    "W_ZP": 1, "W_PAR": 8, "TFM": 1, "KV_ROWS": 256, "AMAX_PAR": 16}),
    ("fpga/aws_f2/cl_core.f", "pulsar_cl_core", {}),
    ("fpga/qmtech_xc7a100t/board_sim.f", "pulsar_qmtech_top", {}),
]

FF_RESET_PORT = {"$sdff": "SRST", "$sdffe": "SRST", "$sdffce": "SRST", "$adff": "ARST",
                 "$adffe": "ARST", "$aldff": "AD", "$dffsr": "CLR", "$dffsre": "CLR"}
FF_PLAIN = {"$dff", "$dffe"}
PASS_THROUGH = {"$or", "$logic_or", "$reduce_or", "$not", "$logic_not", "$reduce_bool"}


def base_module(name: str) -> str:
    """Module type of a netlist module: yosys-slang names each instance
    `<type>$<top>.<instance path>`."""
    return name.lstrip("\\").split("$", 1)[0]


def run_yosys(filelist: str, top: str, params: dict[str, int]) -> dict:
    files, incdirs = read_filelist(ROOT / filelist)
    inc = " ".join(f"-I {shlex.quote(str(d))}" for d in incdirs)
    srcs = " ".join(shlex.quote(str(f)) for f in files)
    chp = " ".join(f"-G {k}={v}" for k, v in params.items())
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "net.json"
        # yosys-slang (bundled with the OSS CAD Suite) parses the full SystemVerilog the F2
        # wrapper uses; the hierarchy is kept, so registers are named per module.
        script = (f"read_slang {inc} {srcs} --top {top} {chp} --keep-hierarchy; hierarchy -top {top}; "
                  f"proc; opt_clean; memory_collect; "
                  f"opt_clean; opt_dff; opt_clean; write_json {out}")
        subprocess.run(["yosys", "-m", "slang", "-q", "-p", script], check=True,
                       stdout=subprocess.DEVNULL)
        return json.loads(out.read_text())


def audit_module(mod: dict) -> set[str]:
    names: dict[int, str] = {}
    for name, net in sorted(mod["netnames"].items(), key=lambda kv: kv[1].get("hide_name", 0)):
        for b in net["bits"]:
            if isinstance(b, int):
                names.setdefault(b, name)
    driver: dict[int, dict] = {}
    for cell in mod["cells"].values():
        for port, d in cell.get("port_directions", {}).items():
            if d == "output":
                for b in cell["connections"][port]:
                    if isinstance(b, int):
                        driver[b] = cell
    reset_bits = {b for n in RESET_PORTS if n in mod["netnames"]
                  for b in mod["netnames"][n]["bits"] if isinstance(b, int)}

    def is_reset(bit, depth=0) -> bool:
        if bit in reset_bits:
            return True
        cell = driver.get(bit)
        if cell is None or depth > 4 or cell["type"] not in PASS_THROUGH:
            return False
        ins = [b for p, d in cell["port_directions"].items() if d == "input"
               for b in cell["connections"][p] if isinstance(b, int)]
        return any(is_reset(b, depth + 1) for b in ins)

    found: set[str] = set()
    for cell in mod["cells"].values():
        t = cell["type"]
        if t.startswith("$mem"):
            found.add(cell["parameters"]["MEMID"].lstrip("\\") + "[]")
        elif t in FF_PLAIN or (t in FF_RESET_PORT and not any(
                is_reset(b) for b in cell["connections"][FF_RESET_PORT[t]])):
            q = {names.get(b, "?") for b in cell["connections"]["Q"] if isinstance(b, int)}
            found |= {re.sub(r"\[\d+\]", "[*]", n.lstrip("\\")) for n in q}
    return {n for n in found if not n.startswith("$")}


def inventory() -> dict[str, set[str]]:
    regs: dict[str, set[str]] = {}
    for filelist, top, params in TOPS:
        for name, mod in run_yosys(filelist, top, params)["modules"].items():
            regs.setdefault(base_module(name), set()).update(audit_module(mod))
    return {m: r for m, r in regs.items() if r}


def read_allow() -> dict[str, str]:
    allow: dict[str, str] = {}
    for line in ALLOW.read_text().splitlines():
        line = line.split("#", 1)[0].rstrip()
        if line.strip():
            key, _, why = line.strip().partition(" ")
            allow[key] = why.strip()
    return allow


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the inventory and exit")
    args = ap.parse_args()
    inv = inventory()
    keys = {f"{m}.{r}" for m, regs in inv.items() for r in regs}
    if args.list:
        for k in sorted(keys):
            print(k)
        return 0
    allow = read_allow()
    new = sorted(keys - allow.keys())
    stale = sorted(allow.keys() - keys)
    unexplained = sorted(k for k in keys & allow.keys() if not allow[k])
    for k in new:
        print(f"reset-audit: {k}: flop/memory without reset, not reviewed "
              f"(add it to {ALLOW.relative_to(ROOT)} with the reason, or reset it)")
    for k in stale:
        print(f"reset-audit: {k}: in the allowlist but no longer present (remove the line)")
    for k in unexplained:
        print(f"reset-audit: {k}: allowlist line without a reason")
    if new or stale or unexplained:
        return 1
    print(f"reset-audit: {len(keys)} unreset registers/memories in "
          f"{len(inv)} modules, all reviewed ({ALLOW.relative_to(ROOT)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
