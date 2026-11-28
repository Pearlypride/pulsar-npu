# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Parsers for the files the Lab tab reads (pulsar.lab): nextpnr / Yosys logs and
reports, FASM placement, JUnit XML, pipeline status files. Pure functions over text, so
they work on a log that is still being written (a partial log gives a partial result)."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# ---------------------------------------------------------------- nextpnr
_HEAP = re.compile(r"at iteration #(\d+), type ALL: wirelen solved = (\d+), spread = (\d+), "
                   r"legal = (\d+)")
_SA = re.compile(r"at iteration #(\d+): temp = ([\d.]+), timing cost = (\d+), wirelen = (\d+)")
_ROUTER = re.compile(r"iter=(\d+) wires=(\d+) overused=(\d+) overuse=(\d+)")
_FMAX = re.compile(r"Max frequency for clock\s+'([^']+)':\s+([\d.]+) MHz \((PASS|FAIL) at "
                   r"([\d.]+) MHz\)")
_UTIL = re.compile(r"^Info:\s+(\S+):\s+(\d+)/\s*(\d+)\s+(\d+)%\s*$")
_SLACK = re.compile(r"^Info:\s+\[\s*(-?\d+),\s*(-?\d+)\)\s+\|([*+]*)\s*$")
_STAGES = [("pack", "Packing"), ("place", "Running HeAP placer"),
           ("place", "HeAP Placer Time"), ("refine", "Running simulated annealing"),
           ("route", "Running router2"), ("route", "Routing globals"),
           ("route", "Running main router loop"), ("routed", "Routing complete"),
           ("done", "Program finished normally")]


def clean(text: str) -> str:
    return _ANSI.sub("", text)


def parse_nextpnr(text: str) -> dict:
    """Progress and results of a nextpnr(-himbaechel / -xilinx) log, complete or not."""
    text = clean(text)
    stage, at = "start", -1
    for name, marker in _STAGES:
        i = text.rfind(marker)
        if i > at:
            stage, at = name, i
    if "ERROR:" in text:
        stage = "error"
    routed_at = text.find("Routing complete")
    fmax_pre, fmax_post = [], []
    for mo in _FMAX.finditer(text):
        d = {"clock": mo.group(1), "mhz": float(mo.group(2)), "pass": mo.group(3) == "PASS",
             "target": float(mo.group(4))}
        lst = fmax_post if 0 <= routed_at < mo.start() else fmax_pre
        lst[:] = [x for x in lst if x["clock"] != d["clock"]] + [d]     # last report wins
    util = {}
    slack, crit, in_crit = [], [], False
    for line in text.splitlines():
        mo = _UTIL.match(line)
        if mo and mo.group(1) not in util:
            util[mo.group(1)] = [int(mo.group(2)), int(mo.group(3))]
        if "Slack histogram" in line:
            slack = []                      # keep the last histogram (after routing)
        mo = _SLACK.match(line)
        if mo:
            slack.append([int(mo.group(1)), int(mo.group(2)), len(mo.group(3))])
        if "Critical path report for clock" in line:
            in_crit, crit = True, [line.removeprefix("Info: ").strip()]
        elif in_crit:
            if not line.strip() or line.strip() == "Info:":
                in_crit = False
            elif len(crit) < 60:
                crit.append(line.removeprefix("Info: ").rstrip())
    errors = [ln.strip() for ln in text.splitlines() if ln.startswith("ERROR")][:5]
    return {
        "stage": stage,
        "heap": [[int(a), int(b), int(c), int(d)] for a, b, c, d in _HEAP.findall(text)],
        "sa": [[int(a), float(b), int(c), int(d)] for a, b, c, d in _SA.findall(text)],
        "router": [[int(a), int(b), int(c), int(d)] for a, b, c, d in _ROUTER.findall(text)],
        "fmax_pre": fmax_pre, "fmax_post": fmax_post,
        "utilization": {k: v for k, v in util.items() if v[0] and not k.startswith("PSEUDO")},
        "slack_hist": slack, "critical_path": crit,
        "warnings": text.count("Warning:"), "errors": errors,
    }


def parse_report(data: dict) -> dict:
    """nextpnr --report JSON: Fmax per clock and the first critical path."""
    fmax = {k: {"achieved": v.get("achieved"), "constraint": v.get("constraint")}
            for k, v in (data.get("fmax") or {}).items()}
    paths = []
    for p in (data.get("critical_paths") or [])[:3]:
        steps = p.get("path") or []
        paths.append({"from": p.get("from"), "to": p.get("to"),
                      "delay_ns": round(sum(s.get("delay", 0) for s in steps), 3),
                      "steps": [{"type": s.get("type"), "net": s.get("net"),
                                 "delay": s.get("delay"),
                                 "from": (s.get("from") or {}).get("cell"),
                                 "to": (s.get("to") or {}).get("cell")} for s in steps[:40]]})
    util = {k: [v.get("used"), v.get("available")]
            for k, v in (data.get("utilization") or {}).items() if v.get("used")}
    return {"fmax": fmax, "critical_paths": paths, "utilization": util}


# ---------------------------------------------------------------- Yosys
_COUNT = re.compile(r"^\s+(\d+)\s+(\S+)\s*$")


def parse_yosys_stat(text: str) -> dict:
    """`stat` output (stat.txt): cells of the last (top) module, total and per type."""
    text = clean(text)
    blocks = re.split(r"^=== (.+) ===$", text, flags=re.M)
    if len(blocks) < 3:
        return {"top": None, "cells": None, "by_type": {}}
    top, body = blocks[-2], blocks[-1]
    total, cells = None, {}
    for line in body.splitlines():
        mo = _COUNT.match(line)
        if not mo:
            continue
        n, what = int(mo.group(1)), mo.group(2)
        if what == "cells":
            total = n
        elif total is not None and not what.startswith("$") and what != "submodules":
            cells[what] = n
    return {"top": top, "cells": total,
            "by_type": dict(sorted(cells.items(), key=lambda kv: -kv[1])[:24])}


def parse_yosys_log(text: str) -> dict:
    text = clean(text)
    return {"warnings": len(re.findall(r"^Warning:", text, re.M)),
            "errors": [ln for ln in text.splitlines() if ln.startswith("ERROR")][:5],
            "done": "End of script" in text or "write_json" in text}


# ---------------------------------------------------------------- FASM -> die map
_TILE = re.compile(r"^([A-Z0-9_]+?)_X(\d+)Y(\d+)\.")


def tile_class(prefix: str) -> str | None:
    if prefix.startswith("CLB"):
        return "logic"
    if prefix.startswith("DSP"):
        return "dsp"
    if prefix.startswith("BRAM"):
        return "bram"
    if prefix.startswith("INT"):
        return "route"
    if prefix.startswith(("LIOB", "RIOB", "LIOI", "RIOI", "IOB", "IOI")):
        return "io"
    return None


# PULSAR blocks (the Chip 3D tab's) by RTL instance name (pulsar_top, pulsar_compute,
# board tops); the first matching token wins.
BLOCK_TOKENS = [("array", ("u_array",)), ("postproc", ("u_post",)), ("acc", ("u_acc",)),
                ("wbuf", ("u_wbuf",)), ("abuf", ("u_abuf",)), ("pbuf", ("u_pbuf",)),
                ("obuf", ("u_obuf",)), ("dma", ("u_dma", "u_dmaq", "u_rd_arb", "u_wb_bridge")),
                ("control", ("u_fetch", "u_csr", "u_sem", "u_cmpq", "u_compute", "u_tags")),
                ("memory", ("u_mem", "u_core")), ("io", ("u_loader", "u_uart", "u_rx", "u_tx"))]
_BLOCK_RE = [(b, re.compile(r"(?:^|[.\\\\/$])(" + "|".join(t) + r")(?:[.\\[\\\\]|$)")) for b, t in BLOCK_TOKENS]
# Fallback: the RTL source file of a placed cell (attribute "src").
SRC_BLOCK = [("rtl/array/", "array"), ("rtl/pe/", "array"), ("rtl/post/", "postproc"),
             ("rtl/dma/", "dma"), ("rtl/ctrl/", "control"), ("fpga/common/pulsar_uart", "io"),
             ("fpga/common/pulsar_loader", "io"), ("fpga/common/pulsar_axi_bram", "memory"),
             ("litedram", "memory")]


def block_of(name: str, src: str = "") -> str | None:
    for b, rx in _BLOCK_RE:
        if rx.search(name):
            return b
    for frag, b in SRC_BLOCK:
        if frag in src:
            return b
    return None


def parse_fasm(lines) -> dict:
    """Used tiles of a routed design by class (logic / dsp / bram / io: enabled feature
    lines; route: programmed interconnect PIPs) on the device's tile grid, and the
    routing tiles of each PULSAR block (from the "# routing for net" comments; nets
    renamed by synthesis stay unattributed)."""
    counts: dict[str, Counter] = defaultdict(Counter)
    blocks: dict[str, Counter] = defaultdict(Counter)
    cur = None
    for line in lines:
        if line.startswith("# routing for net "):
            cur = block_of(line[18:])
            continue
        mo = _TILE.match(line)
        if not mo:
            continue
        cls = tile_class(mo.group(1))
        if cls:
            xy = (int(mo.group(2)), int(mo.group(3)))
            counts[cls][xy] += 1
            if cls == "route" and cur:
                blocks[cur][xy] += 1
    out = {cls: [[x, y, n] for (x, y), n in sorted(c.items())] for cls, c in counts.items()}
    out["blocks"] = {b: [[x, y, n] for (x, y), n in sorted(c.items())] for b, c in blocks.items()}
    out["blocks_kind"] = "routing of named nets"
    xs = [x for c in counts.values() for x, _ in c]
    ys = [y for c in counts.values() for _, y in c]
    out["extent"] = [max(xs, default=0), max(ys, default=0)]
    return out


_BEL = re.compile(r"X(\d+)Y(\d+)/")


def parse_placed_json(data: dict) -> dict:
    """Cell locations of a nextpnr --write JSON (attribute NEXTPNR_BEL "X..Y../site.bel")
    by class: the placement snapshot written before routing (scripts/build_qmtech.sh
    SNAPSHOTS=1). Site-grid coordinates."""
    counts: dict[str, Counter] = defaultdict(Counter)
    blocks: dict[str, Counter] = defaultdict(Counter)
    for mod in (data.get("modules") or {}).values():
        for cname, cell in (mod.get("cells") or {}).items():
            bel = (cell.get("attributes") or {}).get("NEXTPNR_BEL")
            if not bel:
                continue
            mo = _BEL.match(bel)
            if not mo:
                continue
            t = cell.get("type", "")
            cls = ("dsp" if "DSP" in t else "bram" if "RAMB" in t else
                   "io" if ("IOB" in t or "PAD" in t or "SERDES" in t or "IDELAY" in t) else "logic")
            xy = (int(mo.group(1)), int(mo.group(2)))
            counts[cls][xy] += 1
            blk = block_of(cname, (cell.get("attributes") or {}).get("src", ""))
            if blk:
                blocks[blk][xy] += 1
    out = {cls: [[x, y, n] for (x, y), n in sorted(c.items())] for cls, c in counts.items()}
    out["blocks"] = {b: [[x, y, n] for (x, y), n in sorted(c.items())] for b, c in blocks.items()}
    out["blocks_kind"] = "placed cells"
    xs = [x for c in counts.values() for x, _ in c]
    ys = [y for c in counts.values() for _, y in c]
    out["extent"] = [max(xs, default=0), max(ys, default=0)]
    return out


# ---------------------------------------------------------------- JUnit
def parse_junit(text: str) -> dict:
    """Totals and failing cases of a JUnit XML (pytest --junitxml / cocotb results.xml)."""
    root = ET.fromstring(text)
    tot = Counter()
    fails = []
    for case in root.iter("testcase"):
        tot["tests"] += 1
        tot["time"] += float(case.get("time") or 0)
        name = f"{case.get('classname', '')}::{case.get('name', '')}".strip(":")
        for tag, key in (("failure", "failed"), ("error", "errors"), ("skipped", "skipped")):
            el = case.find(tag)
            if el is not None:
                tot[key] += 1
                if key != "skipped" and len(fails) < 20:
                    msg = (el.get("message") or el.text or "").strip().splitlines()
                    fails.append({"name": name, "kind": key, "message": msg[0][:300] if msg else ""})
                break
    passed = tot["tests"] - tot["failed"] - tot["errors"] - tot["skipped"]
    return {"tests": tot["tests"], "passed": passed, "failed": tot["failed"],
            "errors": tot["errors"], "skipped": tot["skipped"], "time": round(tot["time"], 1),
            "failures": fails}


# ---------------------------------------------------------------- make ci log
_MAKE_FAIL = re.compile(r"make(?:\[\d+\])?: \*\*\* \[[^\]]*?:\s*\d+:\s*([^\]]+)\]")


def parse_ci_log(text: str) -> dict:
    """Local `make ci` log: failed step (make's '*** [Makefile:N: target]'), pytest
    summary lines."""
    text = clean(text)
    fail = _MAKE_FAIL.findall(text)
    summaries = re.findall(r"^=+ (.*(?:passed|failed|error).*?) =+$", text, re.M)
    return {"failed_step": fail[-1] if fail else None, "pytest": summaries[-4:]}
