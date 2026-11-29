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
# board tops, the F2 CL); the first matching token wins. Hierarchy separators: '.' (Yosys,
# nextpnr), '/' (Vivado), '\\' (escaped names).
BLOCK_TOKENS = [("array", ("u_array",)), ("postproc", ("u_post",)), ("acc", ("u_acc",)),
                ("wbuf", ("u_wbuf",)), ("abuf", ("u_abuf",)), ("pbuf", ("u_pbuf",)),
                ("obuf", ("u_obuf",)), ("dma", ("u_dma", "u_dmaq", "u_rd_arb", "u_wb_bridge")),
                ("control", ("u_fetch", "u_csr", "u_sem", "u_cmpq", "u_compute", "u_tags")),
                ("memory", ("u_mem", "u_core", "u_path", "u_upsizer", "u_mux", "SH_DDR")), ("io", ("u_loader", "u_uart", "u_rx", "u_tx"))]
_BLOCK_RE = [(b, re.compile(r"(?:^|[.\\\\/$])(" + "|".join(t) + r")(?:[./\\[\\\\]|$)")) for b, t in BLOCK_TOKENS]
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


# ---------------------------------------------------------------- Vivado (AWS F2 HDK)
# The HDK build (aws_build_dcp_from_cl.py, scripts/f2_build.sh) logs Vivado's own lines and
# its "AWS FPGA: (hh:mm:ss) - <message>" progress lines.
_V_CMD = re.compile(r"^Command: (\w+)")
_V_DONE = re.compile(r"^(\w+) completed successfully")
_V_TIME = re.compile(r"^(\w+): Time \(s\): cpu = ([\d:]+) ; elapsed = ([\d:]+) \. "
                     r"Memory \(MB\): peak = ([\d.]+)")
_V_AWS = re.compile(r"^AWS FPGA: \((\d\d:\d\d:\d\d)\) - (.*)$")
_V_TS = re.compile(r"(Estimated|Intermediate|Post Routing|Post Placement|Post Physical "
                   r"Optimization|Initial)[\w ]*Timing Summary\s*\|?\s*WNS=\s*(-?\d+(?:\.\d+)?)"
                   r"(?:\s*\|\s*TNS=\s*(-?\d+(?:\.\d+)?))?(?:\s*\|\s*WHS=\s*(-?\d+(?:\.\d+)?))?"
                   r"(?:\s*\|\s*THS=\s*(-?\d+(?:\.\d+)?))?")
_V_OVL = re.compile(r"Number of Nodes with overlaps = (\d+)")
VIVADO_STAGES = {"synth_design": "синтез", "opt_design": "оптимизация", "place_design": "размещение",
                 "phys_opt_design": "физ. оптимизация", "route_design": "трассировка",
                 "write_checkpoint": "чекпоинт", "report_timing_summary": "отчёт по таймингу",
                 "write_bitstream": "битстрим"}


def _hms(s: str) -> int:
    parts = [int(x) for x in s.split(":")]
    out = 0
    for p in parts:
        out = out * 60 + p
    return out


def parse_vivado_log(text: str) -> dict:
    """Stages (Vivado commands with elapsed time and peak memory), the running one, WNS /
    TNS / WHS / THS as the placer and router report them, routing overlaps per iteration,
    AWS progress messages, errors and critical warnings. Works on a partial log."""
    text = clean(text)
    stages, timing, overlaps, aws, errors = [], [], [], [], []
    crit = warn = 0
    open_cmd = None
    for line in text.splitlines():
        m = _V_CMD.match(line)
        if m:
            open_cmd = {"cmd": m.group(1), "label": VIVADO_STAGES.get(m.group(1), m.group(1)),
                        "done": False, "elapsed_s": None, "peak_mb": None}
            stages.append(open_cmd)
            continue
        m = _V_TIME.match(line)
        if m:
            for st in reversed(stages):
                if st["cmd"] == m.group(1) and st["elapsed_s"] is None:
                    st["elapsed_s"], st["peak_mb"], st["done"] = _hms(m.group(3)), float(m.group(4)), True
                    break
            continue
        m = _V_DONE.match(line)
        if m:
            for st in reversed(stages):
                if st["cmd"] == m.group(1):
                    st["done"] = True
                    break
            continue
        m = _V_AWS.match(line)
        if m:
            aws.append([m.group(1), m.group(2).strip()])
            continue
        m = _V_TS.search(line)
        if m:
            f = [float(x) if x is not None else None for x in m.groups()[1:]]
            timing.append({"phase": m.group(1), "wns": f[0], "tns": f[1], "whs": f[2], "ths": f[3],
                           "stage": stages[-1]["cmd"] if stages else None})
            continue
        m = _V_OVL.search(line)
        if m:
            overlaps.append(int(m.group(1)))
            continue
        if line.startswith("ERROR:"):
            errors.append(line.strip()[:300])
        elif line.startswith("CRITICAL WARNING:"):
            crit += 1
        elif line.startswith("WARNING:"):
            warn += 1
    running = next((s for s in reversed(stages) if not s["done"]), None)
    final = next((t for t in reversed(timing) if t["phase"] == "Post Routing"), None)
    return {"stages": stages, "running": running["cmd"] if running else None,
            "timing": timing, "final_timing": final, "route_overlaps": overlaps,
            "aws": aws[-30:], "errors": errors[-20:], "critical_warnings": crit,
            "warnings": warn, "done": "Finished building" in text or "DCP generated" in text
            or any("Build complete" in a[1] for a in aws)}


_V_UROW = re.compile(r"^\|\s*([A-Za-z][\w /()-]*?)\s*\|\s*(\d+(?:\.\d+)?)\s*\|(.*)$")


def parse_vivado_utilization(text: str) -> dict:
    """report_utilization: {site type: (used, available)} for the rows that matter."""
    keep = ("CLB LUTs", "CLB Registers", "CARRY8", "Block RAM Tile", "URAM", "DSPs", "BUFGCE",
            "LUT as Logic", "LUT as Memory", "CLB")
    out = {}
    for line in clean(text).splitlines():
        m = _V_UROW.match(line)
        if not m or m.group(1) not in keep or m.group(1) in out:
            continue
        cols = [c.strip() for c in m.group(3).split("|") if c.strip()]
        nums = [float(c) for c in cols if re.fullmatch(r"\d+(?:\.\d+)?", c)]
        if len(nums) >= 2:          # ... | Available | Util% |
            used = float(m.group(2))
            avail = nums[-2]
            out[m.group(1)] = (int(used) if used.is_integer() else used, int(avail))
    return out


def parse_vivado_timing(text: str) -> dict:
    """report_timing_summary: design WNS / TNS / WHS / THS and the worst setup path."""
    text = clean(text)
    out: dict = {}
    m = re.search(r"WNS\(ns\)\s+TNS\(ns\).*?\n\s*-+.*?\n\s*([-\d.]+)\s+([-\d.]+)\s+\d+\s+\d+\s+"
                  r"([-\d.]+)\s+([-\d.]+)", text, re.S)
    if m:
        out.update(wns=float(m.group(1)), tns=float(m.group(2)), whs=float(m.group(3)),
                   ths=float(m.group(4)))
    p = re.search(r"Slack \((MET|VIOLATED)\)\s*:\s*([-\d.]+)ns.*?Source:\s+(\S+).*?"
                  r"Destination:\s+(\S+).*?Data Path Delay:\s+([\d.]+)ns\s+\(logic ([\d.]+)ns.*?"
                  r"route ([\d.]+)ns.*?Logic Levels:\s+(\d+)", text, re.S)
    if p:
        out["critical_path"] = {"met": p.group(1) == "MET", "slack_ns": float(p.group(2)),
                                "from": p.group(3), "to": p.group(4),
                                "delay_ns": float(p.group(5)), "logic_ns": float(p.group(6)),
                                "route_ns": float(p.group(7)), "levels": int(p.group(8)),
                                "from_block": block_of(p.group(3)), "to_block": block_of(p.group(4))}
    return out


# ---------------------------------------------------------------- XSIM (HDK test bench)
_X_MARK = re.compile(r"\[\s*([\d.]+)\s*(?:ps)?\]\s*PULSAR_MARK\s*(.*)")
_X_COUNTER = re.compile(r"PULSAR_COUNTER (\d+) (\d+) ([0-9a-fA-F]+)")
_X_ERRS = re.compile(r"Detected\s+(\d+) errors")


def parse_xsim_log(text: str) -> dict:
    """scripts/f2_xsim.sh: phase (IP compile, xvlog, xelab, run), the trace markers with
    simulated time, cycles per PULSAR run, errors. Works on a partial log."""
    text = clean(text)
    phase, marks, errors, runs = "старт", [], [], {}
    key = "start"                   # language-neutral phase id (the client translates it)
    for line in text.splitlines():
        if "compile_cl_ips" in line:
            phase, key = "компиляция IP оболочки", "ip"
        elif line.startswith("cd ") and " xvlog " in line:
            phase, key = "xvlog (разбор исходников)", "xvlog"
        elif line.startswith("cd ") and " xelab " in line:
            phase, key = "xelab (элаборация)", "xelab"
        elif line.startswith("cd ") and " xsim " in line:
            phase, key = "симуляция", "sim"
        m = _X_MARK.search(line)
        if m:
            marks.append({"t_us": float(m.group(1)) / 1e6, "text": m.group(2).strip()})
            continue
        m = _X_COUNTER.search(line)
        if m and int(m.group(2)) == 0:
            runs[int(m.group(1))] = int(m.group(3), 16)
            continue
        if re.match(r"^(ERROR|FATAL|Fatal)\b|\*\*\*ERROR\*\*\*", line):
            errors.append(line.strip()[:300])
    e = _X_ERRS.findall(text)
    result = ("PASS" if "*** TEST PASSED ***" in text else
              "FAIL" if "*** TEST FAILED ***" in text else None)
    return {"phase": "готово" if result else phase, "phase_key": "done" if result else key, "marks": marks[-40:],
            "cycles": [runs[k] for k in sorted(runs)], "errors": errors[-20:],
            "tb_errors": int(e[-1]) if e else None, "result": result}
