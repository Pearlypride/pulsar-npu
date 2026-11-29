# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Stage 7c, "Evolution": PULSAR as it was at every commit, from the git objects on disk.

Per commit (oldest first, plus the working tree when it differs):
  arch       blocks that exist in the RTL of that commit (PE, array, buffers, DMA,
             controller, post-processing, activation LUT, board memory / UART / DDR3),
             the array size N and the top-level parameter defaults
  metrics    benchmarks/results of that commit (the Lab's metric extractors)
  counts     RTL lines, test files, ADRs
  resources  Yosys technology mapping of that commit's RTL (xc7, default parameters,
             flattened): LUT / FF / DSP / BRAM / LUTRAM / CARRY. Synthesised in the
             background, one commit at a time, cached under build/evolution/ by commit.
  fpga       Fmax / utilization of FPGA builds: exact for builds that recorded their
             commit (build/fpga/*/build_record.json, scripts/build_qmtech.sh), else
             attributed by time to the last commit before the build (marked "by time").
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import tarfile
import threading
import time
from pathlib import Path

PARAM = re.compile(r"parameter\s+int\s+unsigned\s+(\w+)\s*=\s*([0-9]+|\w+)")
BLOCKS = ["pe", "array", "wbuf", "abuf", "acc", "pbuf", "obuf", "postproc", "lut", "dma",
          "control", "memory", "io", "ddr3"]


class Evolution:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.cache_dir = self.root / "build" / "evolution"
        self._lock = threading.Lock()
        self._busy: str | None = None

    def git(self, *args: str, text: bool = True):
        r = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True,
                           text=text, timeout=60)
        return r.stdout

    # ------------------------------------------------------------ per commit
    def commits(self) -> list[dict]:
        out = []
        for ln in self.git("log", "--reverse", "--format=%H|%h|%ct|%s").splitlines():
            full, short, ts, subj = ln.split("|", 3)
            out.append({"hash": full, "short": short, "time": int(ts), "subject": subj})
        return out

    def _files(self, rev: str | None) -> list[str]:
        if rev is None:
            return [str(p.relative_to(self.root)) for d in ("rtl", "fpga", "sw", "docs", "sim")
                    for p in (self.root / d).rglob("*") if p.is_file()
                    and "__pycache__" not in p.parts]
        return self.git("ls-tree", "-r", "--name-only", rev).splitlines()

    def _show(self, rev: str | None, path: str) -> str:
        if rev is None:
            p = self.root / path
            return p.read_text(errors="replace") if p.exists() else ""
        return self.git("show", f"{rev}:{path}")

    def arch(self, rev: str | None) -> dict:
        files = self._files(rev)
        fs = set(files)
        sv = [f for f in files if f.startswith("rtl/") and f.endswith(".sv")]
        top = self._show(rev, "rtl/top/pulsar_top.sv") if "rtl/top/pulsar_top.sv" in fs else ""
        comp = self._show(rev, "rtl/ctrl/pulsar_compute.sv") if "rtl/ctrl/pulsar_compute.sv" in fs else ""
        params = dict(PARAM.findall(top))
        n = None
        if params.get("N", "").isdigit():
            n = int(params["N"])
        elif "rtl/array/pulsar_systolic_array.sv" in fs:
            ap = dict(PARAM.findall(self._show(rev, "rtl/array/pulsar_systolic_array.sv")))
            n = int(ap["N"]) if ap.get("N", "").isdigit() else 4
        elif "rtl/pe/pulsar_pe.sv" in fs:
            n = 1
        has = {
            "pe": "rtl/pe/pulsar_pe.sv" in fs,
            "array": "rtl/array/pulsar_systolic_array.sv" in fs,
            "wbuf": "u_wbuf" in top, "abuf": "u_abuf" in top, "pbuf": "u_pbuf" in top,
            "obuf": "u_obuf" in top, "acc": "u_acc" in comp,
            "postproc": any(f.startswith("rtl/post/pulsar_postproc") for f in fs),
            "lut": "rtl/post/pulsar_lut_lane.sv" in fs,
            "dma": any(f.startswith("rtl/dma/") and f.endswith(".sv") for f in fs),
            "control": "rtl/ctrl/pulsar_fetch.sv" in fs,
            "memory": "fpga/common/pulsar_axi_bram.sv" in fs,
            "io": "fpga/common/pulsar_uart_rx.sv" in fs,
            "ddr3": "fpga/qmtech_xc7a100t/pulsar_qmtech_ddr3_top.sv" in fs,
        }
        rtl_lines = sum(self._show(rev, f).count("\n") for f in sv)
        return {"n": n, "blocks": [b for b in BLOCKS if has[b]], "params": params,
                "counts": {"rtl_files": len(sv), "rtl_lines": rtl_lines,
                           "tests": len([f for f in files if re.search(r"(^|/)test_\w+\.py$", f)]),
                           "adrs": len([f for f in files if re.match(r"docs/decisions/\d{4}-", f)
                                        and not f.startswith("docs/decisions/0000")])}}

    def metrics(self, rev: str | None) -> dict:
        from .collect import Collector
        out = {}
        for key, name, unit, f, fn in Collector.METRICS:
            txt = self._show(rev, f"benchmarks/results/{f}")
            try:
                v = Collector._extract(fn, json.loads(txt)) if txt else None
            except ValueError:
                v = None
            out[key] = {"name": name, "unit": unit, "value": v}
        return out

    # ------------------------------------------------------------ resources (Yosys)
    def resources(self, key: str) -> dict | None:
        f = self.cache_dir / f"{key}.json"
        try:
            return json.loads(f.read_text()) if f.exists() else None
        except ValueError:
            return None

    def synth(self, rev: str | None, key: str) -> dict:
        """Yosys xc7 mapping of the commit's RTL (default parameters)."""
        import sys
        sys.path.insert(0, str(self.root / "syn"))
        from run_yosys import _CLASS_RE  # noqa: E402
        src = self.cache_dir / "src" / key
        src.mkdir(parents=True, exist_ok=True)
        if rev is None:
            import shutil
            shutil.copytree(self.root / "rtl", src / "rtl", dirs_exist_ok=True)
        else:
            data = subprocess.run(["git", "-C", str(self.root), "archive", rev, "rtl"],
                                  capture_output=True, timeout=60).stdout
            tarfile.open(fileobj=io.BytesIO(data)).extractall(src, filter="data")
        files = []
        for ln in (src / "rtl" / "pulsar.f").read_text().splitlines():
            ln = ln.split("//", 1)[0].strip()
            if ln.endswith(".sv"):
                files.append(str((src / "rtl" / ln).resolve()))
        names = " ".join(Path(f).name for f in files)
        top = ("pulsar_top" if "pulsar_top.sv" in names else
               "pulsar_systolic_array" if "pulsar_systolic_array.sv" in names else "pulsar_pe")
        stat = src / "stat.json"
        t0 = time.time()
        from .live import yosys_path
        r = subprocess.run(["nice", "-n", "15", yosys_path(), "-q", "-p",
                            f"read_verilog -sv {' '.join(files)}; hierarchy -top {top}; "
                            f"synth_xilinx -family xc7 -flatten -noiopad; tee -q -o {stat} stat -json"],
                           capture_output=True, text=True, timeout=7200)
        res = {"top": top, "ok": r.returncode == 0, "seconds": round(time.time() - t0),
               "classes": {}}
        if r.returncode == 0 and stat.exists():
            mods = json.loads(stat.read_text()).get("modules", {})
            cells = (mods.get(top) or next(iter(mods.values()), {})).get("num_cells_by_type", {})
            cls: dict[str, int] = {}
            for t, k in cells.items():
                c = next((name for name, rx in _CLASS_RE.items() if rx.match(t)), "other")
                cls[c] = cls.get(c, 0) + int(k)
            res["classes"] = cls
        else:
            res["error"] = (r.stderr or r.stdout)[-500:]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / f"{key}.json").write_text(json.dumps(res))
        return res

    def worker(self, stop: threading.Event) -> None:
        """Background: synthesise commits without resources, newest first; then idle."""
        while not stop.is_set():
            todo = [c for c in reversed(self.commits()) if self.resources(c["hash"]) is None]
            if self._dirty() and self.resources("worktree") is None:
                todo.insert(0, {"hash": None, "short": "worktree"})
            if not todo:
                stop.wait(30)
                continue
            c = todo[0]
            self._busy = c["short"]
            try:
                self.synth(c["hash"], c["hash"] or "worktree")
            except Exception as e:  # noqa: BLE001 - recorded, not retried
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                (self.cache_dir / f"{c['hash'] or 'worktree'}.json").write_text(
                    json.dumps({"ok": False, "error": str(e)}))
            self._busy = None

    # ------------------------------------------------------------ FPGA builds
    def fpga_builds(self, commits: list[dict]) -> list[dict]:
        from . import parsers as P
        out = []
        for d in sorted((self.root / "build" / "fpga").glob("*/")):
            rep = d / "report.json"
            if not rep.exists():
                continue
            try:
                r = P.parse_report(json.loads(rep.read_text()))
            except ValueError:
                continue
            rec, exact = d / "build_record.json", False
            commit = None
            if rec.exists():
                try:
                    rj = json.loads(rec.read_text())
                    commit, exact = rj.get("commit"), True
                    if rj.get("dirty") and commits and commit == commits[-1]["hash"] and self._dirty():
                        commit = "worktree"
                except ValueError:
                    pass
            if commit is None:
                mt = rep.stat().st_mtime
                prev = [c for c in commits if c["time"] <= mt]
                commit = prev[-1]["hash"] if prev else None
                if prev and prev[-1] is commits[-1] and self._dirty():
                    commit = "worktree"          # built after the last commit, tree modified
            out.append({"build": d.name, "commit": commit, "exact": exact, "fmax": r["fmax"],
                        "utilization": r["utilization"], "mtime": rep.stat().st_mtime})
        return out

    def _dirty(self) -> bool:
        return bool(self.git("status", "--porcelain", "--", "rtl", "fpga", "benchmarks/results").strip())

    # ------------------------------------------------------------ all
    def snapshot(self) -> dict:
        commits = self.commits()
        head = commits[-1]["hash"] if commits else None
        sig_key = head or "none"
        with self._lock:
            cache = getattr(self, "_snap", None)
            if cache and cache[0] == sig_key:
                points = cache[1]
            else:
                points = []
                for c in commits:
                    points.append({**c, "arch": self.arch(c["hash"]), "metrics": self.metrics(c["hash"])})
                self._snap = (sig_key, points)
        points = [dict(p, resources=self.resources(p["hash"])) for p in points]
        if self._dirty():
            wt = {"hash": "worktree", "short": "рабочая копия", "time": int(time.time()),
                  "subject": "незакоммиченные изменения", "arch": self.arch(None),
                  "metrics": self.metrics(None), "resources": self.resources("worktree"),
                  "worktree": True}
            points.append(wt)
        builds = self.fpga_builds(commits)
        for p in points:
            p["fpga"] = [b for b in builds if b["commit"] == p["hash"]]
        return {"points": points, "synth_busy": self._busy}
