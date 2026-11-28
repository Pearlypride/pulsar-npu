# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Stage 7c, "Virtual bench": instruments over real data.

  oscilloscope     signals of a VCD written by an RTL simulation (simlib.run(waves=True);
                   the bench test: sim/top/test_top.py::test_bench_waves, N = 4 gemm_layers)
  logic analyzer   AXI4 transactions decoded from the same VCD at the rising clock edge:
                   AR / R (with first-beat latency and beats) and AW / W / B
  frequency meter  clock period measured in the VCD (simulation time) and the Fmax of
                   the FPGA builds (nextpnr reports)
  test runner      whitelisted tests started from the page (pytest in the background,
                   log + JUnit -> the Lab's PASS / FAIL indicators)
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from bisect import bisect_left
from pathlib import Path

_cache: dict = {}


def parse_vcd(path: Path) -> dict:
    """{signals: {name: {id, width}}, changes: {id: [(t, value)]}, timescale_ps, end}."""
    st = path.stat()
    hit = _cache.get(str(path))
    if hit and hit[0] == (st.st_mtime, st.st_size):
        return hit[1]
    sigs, scope, changes = {}, [], {}
    ts_ps, t, end = 1, 0, 0
    units = {"s": 10 ** 12, "ms": 10 ** 9, "us": 10 ** 6, "ns": 10 ** 3, "ps": 1, "fs": 1e-3}
    with open(path, errors="replace") as f:
        header = True
        for line in f:
            if header:
                tok = line.split()
                if not tok:
                    continue
                if tok[0] == "$timescale":
                    rest = " ".join(tok[1:]) if len(tok) > 1 else next(f).strip()
                    mo = re.match(r"(\d+)\s*(\w+)", rest)
                    if mo:
                        ts_ps = int(mo.group(1)) * units.get(mo.group(2), 1)
                elif tok[0] == "$scope":
                    scope.append(tok[2])
                elif tok[0] == "$upscope":
                    scope.pop()
                elif tok[0] == "$var":
                    width, code, name = int(tok[2]), tok[3], tok[4]
                    full = ".".join(scope[1:] + [name])          # drop the testbench root
                    sigs.setdefault(full, {"id": code, "width": width})
                    changes.setdefault(code, [])
                elif tok[0] == "$enddefinitions":
                    header = False
                continue
            c = line[:1]
            if c == "#":
                t = int(line[1:])
                end = t
            elif c in "01xzXZ":
                code = line[1:].strip()
                if code in changes:
                    changes[code].append((t, line[0]))
            elif c in "bBrR":
                val, code = line[1:].split()
                if code in changes:
                    changes[code].append((t, val))
    res = {"signals": sigs, "changes": changes, "timescale_ps": ts_ps, "end": end}
    _cache[str(path)] = ((st.st_mtime, st.st_size), res)
    return res


def _value(ch: list, t: int):
    i = bisect_left(ch, (t + 1,)) - 1
    return ch[i][1] if i >= 0 else "x"


def _int(v: str) -> int:
    try:
        return int(v, 2)
    except ValueError:
        return 0


def find(sigs: dict, *names: str) -> str | None:
    """Shortest full name ending with one of names (first match wins)."""
    for n in names:
        hits = sorted((k for k in sigs if k == n or k.endswith("." + n)), key=len)
        if hits:
            return hits[0]
    return None


def clock(v: dict) -> dict:
    clk = find(v["signals"], "clk_i", "clk")
    ch = v["changes"][v["signals"][clk]["id"]] if clk else []
    rises = [t for t, x in ch if x == "1"]
    if len(rises) < 3:
        return {"name": clk}
    per = (rises[-1] - rises[0]) / (len(rises) - 1)
    return {"name": clk, "period": per, "period_ps": per * v["timescale_ps"],
            "mhz": 1e6 / (per * v["timescale_ps"]), "rises": rises}


def waves(v: dict, names: list[str], t0: int | None = None, t1: int | None = None) -> dict:
    t0 = 0 if t0 is None else t0
    t1 = v["end"] if t1 is None else t1
    out = {}
    for n in names:
        s = v["signals"].get(n)
        if not s:
            continue
        ch = v["changes"][s["id"]]
        i, j = bisect_left(ch, (t0,)), bisect_left(ch, (t1 + 1,))
        seg = ch[max(0, i - 1):j][:20000]
        out[n] = {"width": s["width"], "changes": [[t, x if s["width"] == 1 else
                                                    (hex(_int(x)) if set(x) <= {"0", "1"} else x)]
                                                   for t, x in seg]}
    return {"t0": t0, "t1": t1, "signals": out, "timescale_ps": v["timescale_ps"]}


def axi(v: dict, prefix: str = "m_axi_") -> dict:
    """AXI4 transactions sampled at every rising clock edge."""
    sigs = v["signals"]
    clk = clock(v)
    get = {}
    for k in ("arvalid", "arready", "araddr", "arlen", "arid", "rvalid", "rready", "rlast", "rid",
              "awvalid", "awready", "awaddr", "awlen", "wvalid", "wready", "wlast", "bvalid", "bready"):
        n = find(sigs, prefix + k)
        get[k] = v["changes"][sigs[n]["id"]] if n else None
    ev, out_r, rd, wr = [], {0: [], 1: []}, [], []
    aw_q, w_beats = [], 0
    for cyc, t in enumerate(clk.get("rises", [])):
        s = {k: _int(_value(c, t - 1)) if c is not None else 0 for k, c in get.items()}   # before the edge
        if s["arvalid"] and s["arready"]:
            tr = {"kind": "read", "t": t, "cycle": cyc, "addr": s["araddr"], "beats": s["arlen"] + 1,
                  "id": s["arid"], "first": None, "last": None}
            rd.append(tr)
            out_r[s["arid"] & 1].append(tr)
        if s["rvalid"] and s["rready"]:
            q = out_r[s["rid"] & 1]
            if q:
                tr = q[0]
                if tr["first"] is None:
                    tr["first"] = cyc
                if s["rlast"]:
                    tr["last"] = cyc
                    q.pop(0)
        if s["awvalid"] and s["awready"]:
            tr = {"kind": "write", "t": t, "cycle": cyc, "addr": s["awaddr"], "beats": s["awlen"] + 1,
                  "first": None, "last": None, "resp": None}
            wr.append(tr)
            aw_q.append(tr)
        if s["wvalid"] and s["wready"]:
            pend = [x for x in wr if x["last"] is None]
            if pend:
                if pend[0]["first"] is None:
                    pend[0]["first"] = cyc
                if s["wlast"]:
                    pend[0]["last"] = cyc
        if s["bvalid"] and s["bready"]:
            pend = [x for x in wr if x["resp"] is None and x["last"] is not None]
            if pend:
                pend[0]["resp"] = cyc
    for tr in rd:
        tr["latency"] = tr["first"] - tr["cycle"] if tr["first"] is not None else None
    for tr in wr:
        tr["latency"] = tr["resp"] - tr["cycle"] if tr["resp"] is not None else None
    ev = sorted(rd + wr, key=lambda x: x["cycle"])
    return {"transactions": ev[:5000], "reads": len(rd), "writes": len(wr),
            "clock": {k: clk.get(k) for k in ("name", "mhz", "period_ps")}}


# ---------------------------------------------------------------- test runner
TESTS = {
    "bench": ("RTL N=4 gemm_layers + VCD (стенд)", ["sim/top/test_top.py::test_bench_waves"],
              {"PULSAR_BENCH": "1"}),
    "chipsim": ("события визуализатора = счётчики модели", ["sw/tests/test_chipsim.py"], {}),
    "lab": ("Лаборатория: разборы, хук, сервер", ["sw/tests/test_lab.py"], {}),
    "litedram": ("модель LiteDRAM: быстрые проверки", ["sw/tests/test_litedram_model.py"], {}),
    "litedram_rtl": ("LiteDRAM: сверка с RTL каждый такт (20k)",
                     ["sim/board_ddr3/test_litedram_model.py"], {}),
}


class Runner:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.jobs: dict[str, dict] = {}

    def start(self, key: str) -> dict:
        if key not in TESTS:
            return {"error": "unknown test"}
        j = self.jobs.get(key)
        if j and j["proc"].poll() is None:
            return {"error": "already running"}
        label, args, env = TESTS[key]
        out = self.root / "build" / "bench"
        out.mkdir(parents=True, exist_ok=True)
        log, junit = out / f"{key}.log", out / f"{key}.junit.xml"
        py = self.root / ".venv" / "bin" / "python"
        e = {**os.environ, **env,
             "PATH": f"{self.root / '.venv' / 'bin'}:{Path.home() / 'tools' / 'oss-cad-suite' / 'bin'}:{os.environ.get('PATH', '')}"}
        proc = subprocess.Popen([str(py if py.exists() else "python3"), "-m", "pytest", "-q", *args,
                                 f"--junitxml={junit}", "-p", "no:cacheprovider"],
                                cwd=self.root, env=e, stdout=open(log, "w"), stderr=subprocess.STDOUT)
        self.jobs[key] = {"proc": proc, "t0": time.time(), "log": str(log.relative_to(self.root))}
        return {"started": key, "log": self.jobs[key]["log"]}

    def status(self) -> dict:
        out = {}
        for key, (label, _a, _e) in TESTS.items():
            j = self.jobs.get(key)
            junit = self.root / "build" / "bench" / f"{key}.junit.xml"
            st = {"label": label, "running": bool(j and j["proc"].poll() is None),
                  "log": f"build/bench/{key}.log"}
            if j and j["proc"].poll() is not None:
                st["exit"] = j["proc"].returncode
            if junit.exists():
                from .parsers import parse_junit
                try:
                    r = parse_junit(junit.read_text())
                    st.update({"passed": r["passed"], "failed": r["failed"] + r["errors"],
                               "skipped": r["skipped"], "time": r["time"], "mtime": junit.stat().st_mtime})
                except Exception:      # being written
                    pass
            out[key] = st
        return out


def latest_vcd(root: Path) -> Path | None:
    vs = sorted(Path(root).glob("build/sim/*/*/dump.vcd"), key=lambda p: p.stat().st_mtime)
    return vs[-1] if vs else None
