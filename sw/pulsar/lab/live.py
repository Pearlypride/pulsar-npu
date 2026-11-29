# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Chip 3D "Live" mode: the development itself, on the 3D chip, from files on disk only.

  edits     .lab/claude_actions.jsonl (the Claude Code PostToolUse hook: tool + path, never
            contents) -> an event per Edit / Write of a file that maps to chip blocks
            (FILE_BLOCKS); a new RTL source is a "grow" event. Line counts are measured:
            git diff --numstat against HEAD, compared with the previous value for that
            file (only for edits seen while the Lab runs; older ones carry no count)
  tests     cocotb results (build/sim/*/*/*.xml) and pytest's build/junit.xml -> an event
            per result file: passed / failed, and the blocks of the passing and failing
            test cases (from the test file of each case, else from its name)
  synthesis on a change of rtl/**/*.sv: Yosys, coarse generic synthesis (word-level
            cells: "synth -flatten -run begin:fine", seconds) of PULSAR with the LIVE_SYNTH
            parameters; per block: cells, their size in bits (memories: depth x width),
            multiply(-accumulate) cells (what an FPGA maps to DSPs), blocks from each
            cell's source file. One run at a time, niced, debounced, cached by the hash
            of the sources.
Every event is appended to .lab/live_events.jsonl, so the whole session can be replayed
(the timeline of the Live mode).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .parsers import block_of

# (path prefix, blocks of the 3D model); the first match wins
FILE_BLOCKS: list[tuple[str, tuple[str, ...]]] = [
    ("rtl/pe/", ("array",)), ("rtl/array/", ("array",)), ("rtl/post/", ("postproc",)),
    ("rtl/dma/", ("dma",)), ("rtl/ctrl/pulsar_compute", ("acc",)), ("rtl/ctrl/", ("control",)),
    ("rtl/common/pulsar_sram", ("wbuf", "abuf", "obuf", "pbuf")), ("rtl/common/", ("control",)),
    ("rtl/top/", ("control",)),
    ("fpga/aws_f2/", ("memory",)), ("fpga/litedram/", ("memory",)), ("fpga/sim/", ("memory",)),
    ("fpga/xilinx/", ("memory",)), ("fpga/common/pulsar_axi_bram", ("memory",)),
    ("fpga/common/pulsar_wb_bridge", ("dma",)), ("fpga/common/", ("io",)), ("fpga/", ("io",)),
    ("sw/pulsar/compiler/", ("control",)), ("sw/pulsar/isa/", ("control",)),
    ("sw/pulsar/golden/pe", ("array",)), ("sw/pulsar/golden/array", ("array",)),
    ("sw/pulsar/golden/postproc", ("postproc",)), ("sw/pulsar/golden/", ("control",)),
    ("sw/pulsar/perf/f2", ("memory",)), ("sw/pulsar/perf/litedram", ("memory",)),
    ("sw/pulsar/perf/axi_mem", ("memory",)), ("sw/pulsar/perf/", ("control",)),
    ("sw/pulsar/f2/", ("memory",)), ("sw/pulsar/board/", ("io",)),
    ("sim/pe/", ("array",)), ("sim/array/", ("array",)), ("sim/post/", ("postproc",)),
    ("sim/aws_f2/", ("memory",)), ("sim/board", ("memory",)), ("sim/top/", ("control",)),
]
# Name fragments for test cases and files not covered above (first match wins).
NAME_BLOCKS = [("systolic", "array"), ("array", "array"), ("pe", "array"), ("gemm", "array"),
               ("conv", "array"), ("postproc", "postproc"), ("post", "postproc"),
               ("requant", "postproc"), ("act", "postproc"), ("pool", "postproc"),
               ("dma", "dma"), ("fetch", "control"), ("csr", "control"), ("sem", "control"),
               ("compile", "control"), ("isa", "control"), ("ddr", "memory"),
               ("litedram", "memory"), ("f2", "memory"), ("axi", "memory"), ("uart", "io"),
               ("board", "io"), ("mnist", "array"), ("resnet", "array"), ("network", "array")]
BLOCK_NAMES = {"array": "массив", "wbuf": "WBUF", "abuf": "ABUF", "acc": "ACC",
               "postproc": "постпроцессор", "pbuf": "PBUF", "obuf": "OBUF", "dma": "DMA",
               "control": "контроллер", "memory": "память", "io": "ввод-вывод"}
LIVE_SYNTH: dict = {}          # pulsar_top parameters (empty: the RTL defaults, N = 16)


def yosys_path() -> str:
    """$YOSYS, else yosys on PATH, else the OSS CAD Suite in ~/tools (as the Makefile)."""
    import shutil
    if os.environ.get("YOSYS"):
        return os.environ["YOSYS"]
    found = shutil.which("yosys")
    if found:
        return found
    suite = Path.home() / "tools" / "oss-cad-suite" / "bin" / "yosys"
    return str(suite) if suite.exists() else "yosys"


def blocks_for(path: str) -> list[str]:
    """Chip blocks a repository file belongs to ([] = not part of the chip)."""
    p = path.replace("\\", "/").lstrip("./")
    for prefix, blocks in FILE_BLOCKS:
        if p.startswith(prefix):
            return list(blocks)
    if p.startswith(("sw/tests/", "sim/")):
        return blocks_for_name(Path(p).stem)
    return []


def blocks_for_name(name: str) -> list[str]:
    n = name.lower()
    for frag, b in NAME_BLOCKS:
        if re.search(rf"(?:^|[^a-z]){frag}", n):
            return [b]
    return []


def parse_results(text: str) -> list[dict]:
    """Test cases of a JUnit / cocotb XML: name, test file, ok."""
    out = []
    for case in ET.fromstring(text).iter("testcase"):
        props = {p.get("name"): p.get("value") for p in case.iter("property")}
        bad = case.find("failure") is not None or case.find("error") is not None
        skipped = case.find("skipped") is not None
        out.append({"name": case.get("name", ""), "suite": case.get("classname", ""),
                    "file": props.get("file") or case.get("file") or "", "ok": not bad,
                    "skipped": skipped})
    return out


def _case_blocks(c: dict, root: Path) -> list[str]:
    f = c["file"]
    if f:
        rel = os.path.relpath(f, root) if os.path.isabs(f) else f
        b = blocks_for(rel)
        if b:
            return b
    return blocks_for_name(c["name"]) or blocks_for_name(c["suite"])


# Source file of a synthesised cell -> block (the "src" attribute Yosys keeps); scratchpad
# memories are told apart by their instance (hdlname).
SRC_BLOCKS = [("rtl/pe/", "array"), ("rtl/array/", "array"), ("rtl/post/", "postproc"),
              ("rtl/dma/", "dma"), ("rtl/ctrl/pulsar_compute", "acc"), ("rtl/", "control")]


def _bits(cell: dict) -> int:
    """Size of a word-level cell in bits: memory = depth x width, else its widest port."""
    par = {k: int(v, 2) if isinstance(v, str) and set(v) <= {"0", "1"} else v
           for k, v in cell.get("parameters", {}).items()}
    if cell.get("type", "").startswith("$mem"):
        return int(par.get("SIZE", 1)) * int(par.get("WIDTH", 1))
    w = [int(par[k]) for k in ("Y_WIDTH", "WIDTH", "A_WIDTH") if isinstance(par.get(k), int)]
    return max(w) if w else 1


def synth_blocks(netlist: dict) -> dict:
    """Per block of a flattened, coarse (word-level) Yosys netlist: cells, their size in
    bits (memories: depth x width), and multiply-accumulate / multiply cells (the ones an
    FPGA maps to DSPs)."""
    cells: dict = {}
    bits: dict = {}
    muls: dict = {}
    for mod in netlist.get("modules", {}).values():
        for name, cell in mod.get("cells", {}).items():
            t = cell.get("type", "")
            if t == "$scopeinfo":
                continue
            a = cell.get("attributes", {})
            hdl = a.get("hdlname", "")
            src = a.get("src", "").split("|")[0]
            b = None
            if hdl and "pulsar_sram" in src or t.startswith("$mem"):
                b = block_of(hdl.replace(" ", ".")) if hdl else None
            if b is None:
                b = next((blk for frag, blk in SRC_BLOCKS if frag in src), None)
            if b is None:
                b = block_of(name.replace("$flatten\\", "").replace("\\", "")) or "control"
            cells[b] = cells.get(b, 0) + 1
            bits[b] = bits.get(b, 0) + _bits(cell)
            if t in ("$mul", "$macc", "$macc_v2"):
                muls[b] = muls.get(b, 0) + 1
    return {"cells": cells, "bits": bits, "muls": muls}


class Live:
    def __init__(self, root: Path, synth: bool = True):
        self.root = Path(root)
        self.dir = self.root / ".lab"
        self.events_file = self.dir / "live_events.jsonl"
        self.events: list[dict] = []
        self.actions_off = 0
        self.results_seen: dict[str, float] = {}
        self.numstat: dict[str, tuple[int, int]] = {}
        self.known: set[str] = set()
        self.synth_enabled = synth
        self.synth_busy = False
        self.synth_sig = None
        self.sizes: dict = {}
        self.lock = threading.Lock()
        self._load()
        self.start = time.time()
        self.numstat = self._numstat()

    # ------------------------------------------------------------ persistence
    def _load(self) -> None:
        if self.events_file.exists():
            for line in self.events_file.read_text(errors="replace").splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                self.events.append(e)
                if e.get("kind") == "synth":
                    self.sizes = e.get("sizes", self.sizes)
                if e.get("kind") == "test":
                    self.results_seen[e["path"]] = max(self.results_seen.get(e["path"], 0), e["mtime"])
            self.actions_off = max((e.get("offset", 0) for e in self.events), default=0)

    def _emit(self, e: dict) -> None:
        self.events.append(e)
        self.dir.mkdir(exist_ok=True)
        with open(self.events_file, "a") as f:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def _git(self, *args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True,
                                  text=True, timeout=10).stdout
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def _numstat(self) -> dict:
        out = {}
        for line in self._git("diff", "--numstat", "HEAD").splitlines():
            a, d, path = (line.split("\t") + ["", "", ""])[:3]
            if a.isdigit() and d.isdigit():
                out[path] = (int(a), int(d))
        return out

    def _in_head(self, path: str) -> bool:
        return bool(self._git("ls-files", "--error-unmatch", path).strip())

    # ------------------------------------------------------------ sources
    def _actions(self) -> None:
        f = self.dir / "claude_actions.jsonl"
        if not f.exists():
            return
        size = f.stat().st_size
        if size < self.actions_off:            # truncated / replaced
            self.actions_off = 0
        if size == self.actions_off:
            return
        with open(f, "rb") as fh:
            fh.seek(self.actions_off)
            data = fh.read()
        end = data.rfind(b"\n") + 1
        if end == 0:
            return
        self.actions_off += end
        live_now = None
        for raw in data[:end].splitlines():
            try:
                a = json.loads(raw)
            except ValueError:
                continue
            if a.get("tool") not in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
                continue
            path = a.get("target", "")
            blocks = blocks_for(path)
            if not blocks:
                continue
            e = {"kind": "edit", "t": a.get("ts", time.time()), "path": path, "blocks": blocks,
                 "tool": a["tool"], "offset": self.actions_off}
            if a.get("ts", 0) >= self.start - 5:       # seen live: measure lines
                if live_now is None:
                    live_now = self._numstat()
                prev = self.numstat.get(path, (0, 0))
                cur = live_now.get(path, prev)
                e["plus"], e["minus"] = max(0, cur[0] - prev[0]), max(0, cur[1] - prev[1])
                self.numstat[path] = cur
                if (a["tool"] == "Write" and path.endswith((".sv", ".v")) and path not in self.known
                        and not self._in_head(path)):
                    e["kind"] = "grow"
                self.known.add(path)
            self._emit(e)

    def _results(self) -> None:
        files = [*self.root.glob("build/sim/*/*/*.xml"), self.root / "build" / "junit.xml"]
        for f in files:
            if not f.exists():
                continue
            m = f.stat().st_mtime
            rel = os.path.relpath(f, self.root)
            if m <= self.results_seen.get(rel, 0) or time.time() - m < 1.0:
                continue
            try:
                cases = parse_results(f.read_text(errors="replace"))
            except ET.ParseError:
                continue
            self.results_seen[rel] = m
            if not cases:
                continue
            good, bad, failed = set(), set(), []
            for c in cases:
                if c["skipped"]:
                    continue
                bl = _case_blocks(c, self.root)
                (good if c["ok"] else bad).update(bl)
                if not c["ok"]:
                    failed.append(c["name"])
            ran = [c for c in cases if not c["skipped"]]
            label = f.stem.replace(".result", "")
            self._emit({"kind": "test", "t": m, "path": rel, "mtime": m, "label": label,
                        "ok": not failed, "passed": sum(c["ok"] for c in ran), "total": len(ran),
                        "failed": failed[:5], "blocks_ok": sorted(good - bad),
                        "blocks_bad": sorted(bad)})

    # ------------------------------------------------------------ synthesis
    def _rtl_sig(self) -> str:
        h = hashlib.sha256()
        for p in sorted((self.root / "rtl").rglob("*.sv")):
            h.update(str(p.relative_to(self.root)).encode())
            h.update(p.read_bytes())
        return h.hexdigest()[:16]

    DEBOUNCE_S = 5.0

    def _synth_check(self) -> None:
        """Start a synthesis when the RTL has changed and stayed unchanged DEBOUNCE_S (the
        first one at once); cached results are applied without running Yosys."""
        if not self.synth_enabled or self.synth_busy:
            return
        sig = self._rtl_sig()
        if sig == self.synth_sig:
            return
        cache = self.dir / "live_synth" / f"{sig}.json"
        if cache.exists():
            self.synth_sig = sig
            r = json.loads(cache.read_text())
            if r.get("sizes") != self.sizes:
                self.sizes = r["sizes"]
                self._emit({"kind": "synth", "t": time.time(), "sig": sig, "sizes": self.sizes,
                            "cached": True})
            return
        if self.synth_sig is not None:
            if getattr(self, "_pending", None) != sig:
                self._pending, self._pending_t = sig, time.time()
                return
            if time.time() - self._pending_t < self.DEBOUNCE_S:
                return
        self.synth_busy = True
        threading.Thread(target=self._synth, args=(sig, cache), daemon=True).start()

    def _synth(self, sig: str, cache: Path) -> None:
        try:
            import sys
            sys.path.insert(0, str(self.root / "sim"))
            import simlib
            srcs = [str(p) for p in simlib.rtl_sources(self.root / "rtl" / "pulsar.f")]
            work = self.dir / "live_synth"
            work.mkdir(parents=True, exist_ok=True)
            net = work / f"{sig}.net.json"
            chp = " ".join(f"-set {k} {v}" for k, v in LIVE_SYNTH.items())
            chp = f"chparam {chp} pulsar_top; " if chp else ""
            t0 = time.time()
            r = subprocess.run(
                ["nice", "-n", "15", yosys_path(), "-q", "-p",
                 f"read_verilog -sv {' '.join(srcs)}; {chp}"
                 f"synth -flatten -top pulsar_top -run begin:fine; write_json {net}"],
                capture_output=True, text=True, timeout=1800)
            if r.returncode != 0 or not net.exists():
                self.synth_sig = sig            # do not retry these sources
                self._emit({"kind": "synth_error", "t": time.time(), "sig": sig,
                            "message": (r.stderr or r.stdout).strip().splitlines()[-1:][0][:200]
                            if (r.stderr or r.stdout).strip() else "yosys failed"})
                return
            sizes = synth_blocks(json.loads(net.read_text()))
            net.unlink()
            sizes["seconds"] = round(time.time() - t0, 1)
            sizes["config"] = dict(LIVE_SYNTH)
            cache.write_text(json.dumps({"sig": sig, "sizes": sizes}))
            with self.lock:
                self.sizes = sizes
                self.synth_sig = sig
                self._emit({"kind": "synth", "t": time.time(), "sig": sig, "sizes": sizes})
        except Exception as e:          # noqa: BLE001 (keep the Lab running)
            self._emit({"kind": "synth_error", "t": time.time(), "sig": sig, "message": str(e)[:200]})
            self.synth_sig = sig
        finally:
            self.synth_busy = False

    # ------------------------------------------------------------ API
    def poll(self) -> None:
        with self.lock:
            self._actions()
            self._results()
        self._synth_check()

    def snapshot(self, n: int = 4000) -> dict:
        ev = self.events[-n:]
        return {"events": ev, "sizes": self.sizes, "synth_busy": self.synth_busy,
                "t0": ev[0]["t"] if ev else None, "count": len(self.events),
                "block_names": BLOCK_NAMES}
