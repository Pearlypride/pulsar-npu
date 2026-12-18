# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Snapshot sections of the Lab tab, read only from files on disk (and /proc for the
machine and the running jobs): builds (nextpnr / Yosys logs and reports, FASM die maps,
placement snapshots), tests (JUnit), model vs RTL, local CI, PULSAR metrics from
benchmarks/results with their history over commits (git objects on disk), the Claude
Code action log (.lab/claude_actions.jsonl, written by the PostToolUse hook), the
commit / ADR timeline. No network access."""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import time
from pathlib import Path

from . import parsers as P

ACTIONS = Path(".lab") / "claude_actions.jsonl"
TOOLS = ("pytest", "cocotb", "verilator", "Vtop", "yosys", "nextpnr", "vivado", "make",
         "build_qmtech", "jitter", "sweep.py", "stage7_", "gen_litedram", "pulsar-board",
         "fasm2frames", "xc7frames2bit", "openFPGALoader")


def _read(path: Path, limit: int | None = None) -> str:
    try:
        with open(path, "rb") as f:
            if limit and path.stat().st_size > limit:
                f.seek(-limit, os.SEEK_END)
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _tail(path: Path, n: int = 40) -> list[str]:
    return [P.clean(x) for x in _read(path, 64_000).splitlines()[-n:]]


def _rel(root: Path, p: Path) -> str:
    try:
        return str(p.relative_to(root))
    except ValueError:
        return str(p)


class Collector:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self._cpu_prev: dict[int, tuple[float, float]] = {}
        self._cache: dict[str, tuple[object, object]] = {}
        self._hz = os.sysconf("SC_CLK_TCK")
        self._boot = time.time() - float(_read(Path("/proc/uptime")).split()[0] or 0)

    # -------------------------------------------------------------- helpers
    def _cached(self, key: str, sig, fn):
        hit = self._cache.get(key)
        if hit and hit[0] == sig:
            return hit[1]
        val = fn()
        self._cache[key] = (sig, val)
        return val

    def _git(self, *args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True,
                                  text=True, timeout=20).stdout
        except (OSError, subprocess.TimeoutExpired):
            return ""

    # -------------------------------------------------------------- machine & jobs
    def machine(self) -> dict:
        mem = {}
        for line in _read(Path("/proc/meminfo")).splitlines():
            k, _, v = line.partition(":")
            mem[k] = int(v.split()[0]) // 1024 if v.split() else 0
        load = os.getloadavg()
        return {"load": [round(x, 2) for x in load], "cpus": os.cpu_count(),
                "mem_total": mem.get("MemTotal"), "mem_avail": mem.get("MemAvailable"),
                "swap_total": mem.get("SwapTotal"), "swap_free": mem.get("SwapFree"),
                "uptime_h": round((time.time() - self._boot) / 3600, 1)}

    def jobs(self) -> list[dict]:
        """Running processes of this project: build, test, benchmark and model jobs."""
        out, seen = [], {}
        root = str(self.root)
        now = time.time()
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            pid = int(d)
            try:
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(
                    "utf-8", "replace").strip()
                cwd = os.readlink(f"/proc/{pid}/cwd")
                stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            except OSError:
                continue
            if not cmd or pid == os.getpid():
                continue
            mine = cwd.startswith(root) or root in cmd
            if not (mine and any(t in cmd for t in TOOLS)):
                continue
            if cmd.startswith(("/bin/bash -c source", "bash -c source")) or "pulsar.lab" in cmd:
                continue
            ppid, ut, st, start = int(stat[1]), int(stat[11]), int(stat[12]), int(stat[19])
            rss_mb = int(stat[21]) * os.sysconf("SC_PAGE_SIZE") // 2**20
            cpu_s = (ut + st) / self._hz
            prev = self._cpu_prev.get(pid)
            cpu = round(100 * (cpu_s - prev[0]) / max(now - prev[1], 1e-3)) if prev else None
            seen[pid] = (cpu_s, now)
            kind = ("build" if any(t in cmd for t in ("yosys", "nextpnr", "vivado", "build_qmtech",
                                                     "fasm2frames", "xc7frames2bit"))
                    else "test" if any(t in cmd for t in ("pytest", "Vtop", "cocotb", "make ci"))
                    else "bench" if any(t in cmd for t in ("jitter", "sweep.py", "benchmarks/"))
                    else "other")
            out.append({"pid": pid, "ppid": ppid, "kind": kind, "cpu": cpu, "rss_mb": rss_mb,
                        "elapsed_s": int(now - (self._boot + start / self._hz)),
                        "cmd": cmd.replace(root + "/", "").replace(root, ".")[:220]})
        self._cpu_prev = seen
        pids = {j["pid"] for j in out}
        for j in out:                       # children folded under a listed parent
            j["child"] = j["ppid"] in pids
        return sorted(out, key=lambda j: (j["child"], -j["elapsed_s"]))

    # -------------------------------------------------------------- pipelines & logs
    def pipelines(self) -> list[dict]:
        res = []
        for f in sorted(self.root.glob("build/*.status"), key=os.path.getmtime, reverse=True)[:6]:
            res.append({"name": f.stem, "mtime": f.stat().st_mtime, "lines": _tail(f, 14)})
        return res

    def log_files(self) -> list[Path]:
        pats = ["build/*.log", "build/fpga/*.log", "build/fpga/*/nextpnr.log", "build/f2/*/build.log",
                "build/f2/*/xsim.log", "build/cloud/jobs/*.log",
                "build/fpga/*/yosys.log", "build/sim/*/*/sim.log",
                *os.environ.get("PULSAR_LAB_LOGS", "").split(":")]
        files = {Path(p) for pat in pats if pat for p in glob.glob(str(self.root / pat))}
        return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)

    def logs(self) -> list[dict]:
        out = []
        cutoff = time.time() - 24 * 3600
        for f in self.log_files()[:30]:
            st = f.stat()
            if st.st_mtime < cutoff and len(out) >= 8:
                break
            out.append({"path": _rel(self.root, f), "mtime": st.st_mtime, "size": st.st_size})
        return out

    def log_tail(self, rel: str, n: int = 200) -> dict:
        f = (self.root / rel).resolve()
        if not str(f).startswith(str(self.root / "build")) and f not in self.log_files():
            return {"path": rel, "lines": ["(not a watched log)"]}
        return {"path": rel, "mtime": f.stat().st_mtime if f.exists() else 0,
                "lines": _tail(f, n)}

    # -------------------------------------------------------------- builds
    def build_dirs(self) -> list[Path]:
        dirs = {p.parent for p in self.root.glob("build/fpga/*/nextpnr.log")}
        dirs |= {p.parent for p in self.root.glob("build/fpga/*/yosys.log")}
        dirs |= {p.parent for p in self.root.glob("build/f2/*/build.log")}   # Vivado (F2)
        dirs |= {p.parent for p in self.root.glob("build/f2/*/xsim.log")}    # XSIM (F2 HDK)
        return sorted(dirs, key=lambda d: max(x.stat().st_mtime for x in d.iterdir()),
                      reverse=True)

    def builds(self) -> list[dict]:
        out = []
        running = " ".join(j["cmd"] for j in self.jobs_cache if j["kind"] == "build")
        for d in self.build_dirs()[:12]:
            files = {p.name: p for p in d.iterdir()}
            sig = tuple((n, p.stat().st_mtime, p.stat().st_size) for n, p in sorted(files.items())
                        if n in ("nextpnr.log", "yosys.log", "stat.txt", "report.json",
                                 "build.log", "build_record.json", "xsim.log", "xsim.json"))
            simlog = d / "cl_pulsar" / "verif" / "sim" / "xsim" / "test_pulsar_trace_sv" / "test_pulsar_trace.log"
            if simlog.exists():
                sig += (("simlog", simlog.stat().st_mtime, simlog.stat().st_size),)
            out.append(self._cached(f"build:{d}", sig, lambda d=d, files=files: self._build(d, files)))
            out[-1]["running"] = _rel(self.root, d) in running
        return out

    def _build(self, d: Path, files: dict) -> dict:
        b = {"name": d.name, "dir": _rel(self.root, d),
             "mtime": max(p.stat().st_mtime for p in files.values())}
        if "nextpnr.log" in files:
            b["nextpnr"] = P.parse_nextpnr(_read(files["nextpnr.log"]))
        if "yosys.log" in files:
            b["yosys"] = P.parse_yosys_log(_read(files["yosys.log"], 2_000_000))
        if "stat.txt" in files:
            b["stat"] = P.parse_yosys_stat(_read(files["stat.txt"]))
        if "report.json" in files:
            try:
                b["report"] = P.parse_report(json.loads(_read(files["report.json"])))
            except ValueError:
                pass
        if "build.log" in files:
            b["vivado"] = self._vivado(d, files)
        if "xsim.log" in files:
            # xsim's output reaches xsim.log through a pipe (buffered); its own log is live
            simlog = d / "cl_pulsar" / "verif" / "sim" / "xsim" / "test_pulsar_trace_sv" / "test_pulsar_trace.log"
            text = _read(files["xsim.log"], 20_000_000)
            if simlog.exists() and simlog.stat().st_mtime >= files["xsim.log"].stat().st_mtime - 3600:
                text += "\n" + _read(simlog, 20_000_000)
            b["xsim"] = P.parse_xsim_log(text)
            try:
                b["xsim"]["record"] = json.loads(_read(files["xsim.json"])) if "xsim.json" in files else {}
            except ValueError:
                b["xsim"]["record"] = {}
        b["bitstream"] = any(n.endswith(".bit") for n in files)
        b["frames"] = self.frame_names(d)
        return b

    def _vivado(self, d: Path, files: dict) -> dict:
        """F2 build (scripts/f2_build.sh): the Vivado log, the HDK's reports, the record."""
        v = P.parse_vivado_log(_read(files["build.log"], 20_000_000))
        rep = d / "cl_pulsar" / "build" / "reports"
        newest = lambda pat: max(rep.glob(pat), key=lambda f: f.stat().st_mtime, default=None)  # noqa: E731
        u, t = newest("*utilization*.rpt"), newest("*timing_summary*.rpt")
        if u:
            v["utilization"] = P.parse_vivado_utilization(_read(u))
        if t:
            v["timing_report"] = P.parse_vivado_timing(_read(t))
        if "build_record.json" in files:
            try:
                v["record"] = json.loads(_read(files["build_record.json"]))
            except ValueError:
                pass
        return v

    def frame_names(self, d: Path) -> list[str]:
        """Placement snapshots of a build: snapshots/*.json (nextpnr --write after
        placement, SNAPSHOTS=1) and the routed design's FASM."""
        names = [f"snapshots/{p.name}" for p in sorted((d / "snapshots").glob("*.json"))]
        names += [p.name for p in d.glob("*.fasm")]
        return names

    def frame(self, build_dir: str, name: str) -> dict:
        d = (self.root / build_dir).resolve()
        f = (d / name).resolve()
        if not str(f).startswith(str(self.root / "build" / "fpga")) or not f.exists():
            return {"error": "no such frame"}
        sig = (f.stat().st_mtime, f.stat().st_size)

        def load():
            if f.suffix == ".fasm":
                with open(f, errors="replace") as fh:
                    m = P.parse_fasm(fh)
                m["grid"] = "tile"
            else:
                m = P.parse_placed_json(json.loads(_read(f)))
                m["grid"] = "site"
            m["name"] = name
            return m
        return self._cached(f"frame:{f}", sig, load)

    # -------------------------------------------------------------- tests, model vs RTL, CI
    def tests(self) -> list[dict]:
        files = [self.root / "build" / "junit.xml",
                 *self.root.glob("build/sim/*/*/results.xml"), *self.root.glob("build/sim/*/*/*.result.xml"),
                 *self.root.glob("build/*/results.xml")]
        files = sorted((f for f in files if f.exists()), key=os.path.getmtime, reverse=True)[:30]
        out = []
        for f in files:
            st = f.stat()
            sig = (st.st_mtime, st.st_size)
            try:
                r = self._cached(f"junit:{f}", sig, lambda f=f: P.parse_junit(_read(f)))
            except Exception:              # partially written XML
                continue
            out.append({"path": _rel(self.root, f), "mtime": st.st_mtime, **r})
        return out

    def model_vs_rtl(self) -> list[dict]:
        """Every RTL run that recorded the model's prediction next to the measurement."""
        rows = []
        for f in self.root.glob("build/sim/*/*/*.json"):
            if not f.name.startswith(("board_ddr3_", "latency_")):
                continue
            try:
                d = json.loads(_read(f))
            except ValueError:
                continue
            if f.name.startswith("latency_"):
                meas, model = d.get("cycles", []), d.get("model_cycles", [])
            else:
                meas = [r["cycles"] for r in d.get("runs", [])]
                model = [r.get("model") for r in d.get("runs", [])]
            pairs = [(a, b) for a, b in zip(meas, model) if b is not None]
            rows.append({"source": _rel(self.root, f), "net": d.get("net"), "mtime": f.stat().st_mtime,
                         "runs": len(meas), "with_model": len(pairs),
                         "equal": sum(a == b for a, b in pairs),
                         "max_abs_diff": max((abs(a - b) for a, b in pairs), default=None),
                         "min": min(meas, default=None), "max": max(meas, default=None),
                         "bound": d.get("bound"), "ideal": d.get("ideal")})
        for f in self.root.glob("build/litedram_phases/*.json"):
            try:
                d = json.loads(_read(f))
            except ValueError:
                continue
            c = d.get("cycles", [])
            rows.append({"source": _rel(self.root, f), "net": d.get("net"), "mtime": f.stat().st_mtime,
                         "kind": "model phase set", "runs": len(c), "min": min(c, default=None),
                         "max": max(c, default=None), "bound": d.get("bound"), "ideal": d.get("ideal")})
        return sorted(rows, key=lambda r: -r["mtime"])

    def ci(self) -> dict:
        f = self.root / "build" / "ci.log"
        running = any("make ci" in j["cmd"] or j["cmd"].startswith("make ") for j in self.jobs_cache)
        if not f.exists():
            return {"state": "none"}
        r = P.parse_ci_log(_read(f, 4_000_000))
        state = "running" if running else ("failed" if r["failed_step"] else "passed")
        return {"state": state, "mtime": f.stat().st_mtime, **r, "tail": _tail(f, 12)}

    # -------------------------------------------------------------- metrics (+ history)
    METRICS = [
        ("mnist_acc", "MNIST accuracy, PULSAR", "%", "mnist.json",
         lambda d: 100 * d["accuracy"]["pulsar"]),
        ("mnist_cycles", "MNIST cycles, KV260 N=16 (ideal memory)", "cycles", "mnist.json",
         lambda d: d["predicted_cycles"]["total"]),
        ("mnist_bound", "MNIST guaranteed bound, KV260 DDR model", "cycles", "mnist_latency.json",
         lambda d: d["bound_fast"]),
        ("mnist_spread", "MNIST latency spread, 1000 RTL runs", "%", "mnist_latency.json",
         lambda d: d["spread_pct"]),
        ("wfmt_mnist_int4_acc", "MNIST accuracy, INT4 weights", "%", "wfmt.json",
         lambda d: 100 * next(r for r in d["mnist"]["rows"] if r["format"] == "INT4")["accuracy"]),
        ("wfmt_resnet_int4_bytes", "ResNet-18 weights, INT4", "bytes", "wfmt.json",
         lambda d: next(r for r in d["resnet18"]["rows"] if r["format"] == "INT4")["weight_bytes"]),
        ("resnet_cycles", "ResNet-18 cycles, N=16", "cycles", "resnet18.json",
         lambda d: d["total_cycles"]),
        ("mnist_energy", "MNIST energy (optimistic estimate)", "µJ", "efficiency.json",
         lambda d: d["rows"][0]["energy_uj"]["optimistic"]),
        ("jitter_pulsar_mnist", "Jitter J, PULSAR MNIST (simulated)", "", "jitter.json",
         lambda d: d["mnist"]["series"][[k for k in d["mnist"]["series"] if k.startswith("PULSAR")][0]]["stats"]["jitter"]),
        ("jitter_cpu_mnist", "Jitter J, CPU MNIST (measured)", "", "jitter.json",
         lambda d: d["mnist"]["series"]["CPU (ONNX Runtime, measured)"]["stats"]["jitter"]),
    ]

    @staticmethod
    def _extract(fn, d):
        try:
            v = fn(d)
            return round(float(v), 6) if v is not None else None
        except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
            return None

    def metrics(self) -> dict:
        res = self.root / "benchmarks" / "results"
        head = self._git("rev-parse", "HEAD").strip()
        sig = (head, tuple((p.name, p.stat().st_mtime) for p in sorted(res.glob("*.json"))))
        return self._cached("metrics", sig, lambda: self._metrics(res))

    def _metrics(self, res: Path) -> dict:
        files = sorted({m[3] for m in self.METRICS})
        log = self._git("log", "--reverse", "--format=%H|%h|%ct|%s", "--",
                        *[f"benchmarks/results/{f}" for f in files])
        commits = [ln.split("|", 3) for ln in log.splitlines() if ln.count("|") >= 3]
        history = {m[0]: [] for m in self.METRICS}
        for full, short, ts, subj in commits:
            blobs = {}
            for f in files:
                txt = self._git("show", f"{full}:benchmarks/results/{f}")
                try:
                    blobs[f] = json.loads(txt) if txt else None
                except ValueError:
                    blobs[f] = None
            for key, _n, _u, f, fn in self.METRICS:
                v = self._extract(fn, blobs[f]) if blobs[f] else None
                if v is not None:
                    history[key].append({"commit": short, "time": int(ts), "subject": subj, "value": v})
        current = {}
        for key, name, unit, f, fn in self.METRICS:
            p = res / f
            v = None
            if p.exists():
                try:
                    v = self._extract(fn, json.loads(_read(p)))
                except ValueError:
                    pass
            current[key] = {"name": name, "unit": unit, "value": v, "file": f"benchmarks/results/{f}",
                            "uncommitted": bool(history[key]) and v != history[key][-1]["value"]
                            or (not history[key] and v is not None)}
        return {"current": current, "history": history}

    # -------------------------------------------------------------- Claude Code actions
    def actions(self, n: int = 300) -> list[dict]:
        f = self.root / ACTIONS
        out = []
        for line in _read(f, 400_000).splitlines()[-n:]:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out[::-1]

    # -------------------------------------------------------------- timeline
    def timeline(self) -> dict:
        head = self._git("rev-parse", "HEAD").strip()
        adr_dir = self.root / "docs" / "decisions"
        sig = (head, tuple((p.name, p.stat().st_mtime) for p in sorted(adr_dir.glob("0*.md"))))
        return self._cached("timeline", sig, lambda: self._timeline(adr_dir))

    def _timeline(self, adr_dir: Path) -> dict:
        commits = []
        for ln in self._git("log", "--format=%h|%ct|%s", "-n", "200").splitlines():
            h, ts, subj = ln.split("|", 2)
            commits.append({"commit": h, "time": int(ts), "subject": subj})
        adrs = []
        for f in sorted(adr_dir.glob("[0-9][0-9][0-9][0-9]-*.md")):
            if f.name.startswith("0000"):
                continue
            txt = _read(f, None)[:3000]
            title = re.search(r"^# (.+)$", txt, re.M)
            date = re.search(r"^- Date: (\S+)", txt, re.M)
            status = re.search(r"^- Status: (.+)$", txt, re.M)
            stage = re.search(r"^- Stage: (.+)$", txt, re.M)
            first = self._git("log", "--diff-filter=A", "--format=%h|%ct", "--", _rel(self.root, f))
            adrs.append({"file": f.name, "title": title.group(1) if title else f.stem,
                         "date": date.group(1) if date else None,
                         "status": re.sub(r"\*\*|\[|\]\([^)]*\)", "", status.group(1)) if status else None,
                         "stage": stage.group(1) if stage else None,
                         "commit": first.split("|")[0] if first else None,
                         "committed": bool(first)})
        dirty = len([x for x in self._git("status", "--porcelain").splitlines() if x])
        branch = self._git("rev-parse", "--abbrev-ref", "HEAD").strip()
        return {"commits": commits, "adrs": adrs, "branch": branch, "dirty": dirty}

    # -------------------------------------------------------------- all
    jobs_cache: list = []

    def evolution(self) -> dict:
        if not hasattr(self, "_evo"):
            from .evolution import Evolution
            self._evo = Evolution(self.root)
        return self._evo.snapshot()

    live_synth = True

    def live(self) -> dict:
        if not hasattr(self, "_live"):
            from .live import Live
            self._live = Live(self.root, synth=self.live_synth)
        self._live.poll()
        return self._live.snapshot()

    def showcase(self) -> dict:
        """Key numbers for the presentation's closing slide, each with its kind (measured /
        simulated / prediction) and source: latency jitter vs CPU / GPU (benchmarks/results/
        jitter.json), the guaranteed bound (WCET), ResNet-18 on F2 at N = 32 (cached F2 bounds,
        never computed here), DRC / LVS of the OpenLane runs."""
        jf = self.root / "benchmarks" / "results" / "jitter.json"
        bd = self.root / "build" / "f2_bounds"
        runs = sorted(self.root.glob("asic/*/runs/RUN_*/final/metrics.json"))
        mt = lambda p: p.stat().st_mtime if p.exists() else 0  # noqa: E731
        sig = (mt(jf), mt(bd), tuple((str(r), mt(r)) for r in runs))
        return self._cached("showcase", sig, lambda: self._showcase(jf, runs))

    def _showcase(self, jf: Path, runs: list) -> dict:
        out: dict = {"jitter": [], "wcet": None, "f2": None, "silicon": None}
        try:
            d = json.loads(jf.read_text())["mnist"]
            short = {"CPU (": "CPU", "GPU (": "GPU", "CPU tuned": "CPU, настроенный", "PULSAR": "PULSAR"}
            # language-neutral id of each series for the client's dictionary (label kept as is)
            ids = {"CPU (": "cpu", "GPU (": "gpu", "CPU tuned": "cpu_tuned", "PULSAR": "pulsar"}
            for name, ser in d.get("series", {}).items():
                st = ser.get("stats") or {}
                if not st.get("p50"):
                    continue
                lab = next((v for k, v in short.items() if name.startswith(k)), name)
                sid = next((v for k, v in ids.items() if name.startswith(k)), None)
                out["jitter"].append({"label": lab, "key": sid, "J": (st["p99_9"] - st["p50"]) / st["p50"],
                                      "kind": "simulated" if "simulated" in name else "measured", "source": name})
            kv = d.get("kv260") or {}
            if kv.get("bound"):
                out["wcet"] = {"cycles": kv["bound"], "us": kv["bound"] / kv["mhz"], "kind": "prediction",
                               "label": f"MNIST, N = {kv['n']}, {kv['mhz']:g} МГц (предполагаемые)",
                               "net": "mnist", "n": kv["n"], "mhz": kv["mhz"], "mhz_assumed": True}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        try:
            from pulsar.board.session import board_network
            from pulsar.f2 import cli as F2
            from pulsar.f2 import spec as F2S
            b = F2.bounds(F2S.N32, F2.compile_for(F2S.N32, board_network("resnet18", self.root)), cached_only=True)
            if b:
                out["f2"] = {"label": "ResNet-18 на F2, N = 32, 250 МГц", "net": "resnet18", "n": 32,
                             "mhz": b["clock_mhz"], "set": b["set"], "bound": b["bound"],
                             "ms": [c / b["clock_mhz"] / 1000 for c in b["set"]], "bound_ms": b["bound"] / b["clock_mhz"] / 1000,
                             "kind": "prediction"}
        except Exception:                # noqa: BLE001 - a missing model must not break the Lab
            pass
        drc = lvs = 0
        n = 0
        for r in runs:
            try:
                m = json.loads(r.read_text())
            except (OSError, ValueError):
                continue
            n += 1
            drc += int(m.get("magic__drc_error__count") or 0) + int(m.get("klayout__drc_error__count") or 0)
            lvs += int(m.get("design__lvs_error__count") or 0)
        if n:
            out["silicon"] = {"runs": n, "drc": drc, "lvs": lvs, "kind": "measured"}
        return out

    def cloud(self) -> dict:
        """Cloud worker (scripts/cloud.sh, ADR-0023): build/cloud/status.json, written by
        cloud.sh on up / down / status and every minute while it streams a job, and the job
        records build/cloud/jobs/*.json. The session cost is the launch price times the
        hours since launch: an estimate (spot prices move; AWS bills per second)."""
        d = self.root / "build" / "cloud"
        try:
            st = json.loads(_read(d / "status.json"))
        except (OSError, ValueError):
            return {}
        now = time.time()
        out = {k: st.get(k) for k in ("state", "instance", "type", "market", "price", "az", "volume",
                                       "data_gb", "idle_min_limit", "max_hours", "watchdog", "month")}
        out["age_s"] = int(now - st.get("time", now))
        if st.get("state") == "running" and st.get("launched"):
            up = now - st["launched"]
            out["up_s"] = int(up)
            out["session_cost"] = round(up / 3600 * (st.get("price") or 0), 2)
        jobs = []
        for f in sorted(d.glob("jobs/*.json"), key=os.path.getmtime, reverse=True)[:8]:
            try:
                j = json.loads(_read(f))
            except (OSError, ValueError):
                continue
            log = self.root / (j.get("log") or "")
            # no end: still running while the worker is up; lost if the worker went away
            j["running"] = j.get("end") is None and st.get("state") == "running"
            j["lost"] = j.get("end") is None and st.get("state") != "running"
            j["log_exists"] = log.is_file()
            j["elapsed_s"] = int((j.get("end") or now) - j["start"])
            jobs.append(j)
        out["jobs"] = jobs
        return out

    def openlane(self) -> dict:
        from .openlane import snapshot
        return snapshot(self.root)

    # -------------------------------------------------------------- weight formats (stage 9)
    WFMT_BITS = {"INT8": 8, "INT4": 4, "CB4": 4, "INT3": 3, "CB3": 3, "INT2": 2, "CB2": 2,
                 "TERN": 2}

    def wfmt(self) -> dict:
        """benchmarks/results/wfmt.json (benchmarks/wfmt_eval.py, ADR-0024) for the Lab:
        per model one row per weight format with the bits of every layer."""
        p = self.root / "benchmarks" / "results" / "wfmt.json"
        if not p.exists():
            return {}
        return self._cached("wfmt", p.stat().st_mtime, lambda: self._wfmt(p))

    def _wfmt(self, p: Path) -> dict:
        try:
            d = json.loads(_read(p))
        except ValueError:
            return {}
        models = []
        for key in ("mnist", "imagenette", "resnet18"):
            res = d.get(key)
            if not res:
                continue
            names = next(iter(res.get("configs", {}).values()), {}).get("layers", {})
            rows, by = [], {}
            gptq = " + GPTQ"                    # same format, codes chosen by GPTQ (ADR-0025)
            for r in res["rows"]:
                auto = r.get("layers") is not None
                twin = by.get(r["format"][:-len(gptq)]) if r["format"].endswith(gptq) else None
                if twin is not None and not auto:     # one line per format, two accuracy columns
                    twin["gptq"] = {"accuracy": r.get("accuracy"), "agree": r["agree_int8"],
                                    "nmse": r["nmse"], "woof": r.get("accuracy_imagewoof")}
                    continue
                fm = r.get("layers") or {n: r.get("uniform") or r["format"] for n in names}
                row = {"format": r["format"], "accuracy": r.get("accuracy"),
                       "woof": r.get("accuracy_imagewoof"),
                       "agree": r["agree_int8"], "nmse": r["nmse"],
                       "bytes": r["weight_bytes"], "cycles": r["cycles"],
                       "bound": r.get("bound_cycles"), "auto": auto,
                       "method": r.get("method") or ("none" if r["format"] == "INT8" else "rounding"),
                       "layers": [[n, f, self.WFMT_BITS.get(f, 8)] for n, f in fm.items()]}
                rows.append(row)
                by[r["format"]] = row
            models.append({"key": key, "name": res["model"], "test_images": res["test_images"],
                           "dataset": res.get("dataset"), "fp32": res.get("fp32_accuracy"),
                           "woof_images": res.get("imagewoof_images"),
                           "woof_fp32": res.get("fp32_accuracy_imagewoof"),
                           "bias_mode": res.get("bias_correction_chosen"),
                           "has_gptq": any("gptq" in r or r["method"] == "gptq" for r in rows),
                           "calibration_images": res["calibration_images"], "rows": rows,
                           "no_decoder": res.get("int8_no_decoder", {})})
        return {"quick": bool(d.get("quick")), "models": models, "synth": d.get("synth") or []}

    # -------------------------------------------------------------- language model (stage 11)
    def llm(self) -> dict:
        """benchmarks/results/llm_*.json (llm_eval.py, llm_capacity.py, llm_cycles.py; ADR-0026)
        for the Lab: perplexity / ARC-Easy rows, number-format ablations, layer
        sensitivities, the on-chip memory estimate and the cycle estimate."""
        res = self.root / "benchmarks" / "results"
        p = next(iter(sorted(res.glob("llm_SmolLM2-*M.json"))), None) if res.is_dir() else None
        if p is None:
            return {}
        return self._cached("llm", p.stat().st_mtime, lambda: self._llm(p))

    def _llm(self, p: Path) -> dict:
        def load(f):
            try:
                return json.loads(_read(f)) if f.exists() else None
            except ValueError:
                return None
        d = load(p)
        if not d:
            return {}
        fp = next(r for r in d["rows"] if r["name"] == "FP")
        rows = [{"name": r["name"], "bits": r["weight_bits"], "ppl": r["test_ppl"],
                 "ratio": r["test_ppl"] / fp["test_ppl"], "arc": r["arc_easy"],
                 "mlp16": max(r["act_bits"][k] for k in ("g", "u", "sg", "m")) > 8}
                for r in d["rows"] if r["name"] != "FP"]
        kinds: dict = {}
        for n, v in (d.get("sensitivity") or {}).items():
            k = kinds.setdefault("table" if n == "head" else n.split(".")[1], [0, 0.0, 0.0])
            k[0] += v["weights"]
            k[1] += v["INT4"]
            k[2] += v["INT3"]
        auto = d.get("auto_formats") or {}
        sizes = {n: v["weights"] for n, v in (d.get("sensitivity") or {}).items()}
        tot = sum(sizes.values()) or 1
        cap, cyc = load(p.with_name("llm_capacity.json")), load(p.with_name(f"llm_cycles_{d['model']}.json"))
        out = {"quick": bool(d.get("quick")), "model": d["model"], "repo": d["hf_repo"],
               "weights": d["weights"], "window": d["window"], "test_tokens": d["test_tokens_scored"],
               "calibration_windows": d["calibration_windows"], "held_windows": d["held_out_windows"],
               "arc_questions": d["arc_questions"], "arc_se": d["arc_std_error_pp"],
               "fp": {"ppl": fp["test_ppl"], "arc": fp["arc_easy"]}, "rows": rows,
               "held_fp": d["held_ppl_fp"], "ablation": list(d["ablation_held_ppl"].items()),
               "diag": list((d.get("diagnostic_held_ppl") or {}).items()),
               "sens": [[k, *v] for k, v in kinds.items()],
               "auto": {f: sum(sizes.get(n, 0) for n, x in auto.items() if x == f) / tot
                        for f in ("INT8", "INT4", "INT3")} if auto else None}
        grids = []
        for f in sorted(p.parent.glob("llm_grid_SmolLM2-*M.json")):      # weights only, float activations
            g = load(f)
            if not g:
                continue
            gfp = next(r for r in g["rows"] if r["name"] == "FP")
            grids.append({"model": g["model"], "weights": g["weights"],
                          "fp": {"ppl": gfp["test_ppl"], "arc": gfp["arc_easy"]},
                          "rows": [{"name": r["name"], "side": r["extra_bits"], "held": r["held_ppl"],
                                    "ppl": r["test_ppl"], "ratio": r["test_ppl"] / gfp["test_ppl"],
                                    "arc": r["arc_easy"]} for r in g["rows"] if r["name"] != "FP"]})
        out["grids"] = grids
        v2 = []
        for f in sorted(p.parent.glob("llm_v2_SmolLM2-*M.json")):       # decoder-v2 formats (stage 12)
            g = load(f)
            if not g:
                continue
            gfp = next(r for r in g["rows"] if r["name"] == "FP")
            v2.append({"model": g["model"], "weights": g["weights"], "max_bits": g["max_bits_for_choice"],
                       "fp": {"ppl": gfp["test_ppl"], "arc": gfp["arc_easy"]},
                       "rows": [{"name": r["name"], "bits": r["weight_bits"], "held": r["held_ppl"],
                                 "ppl": r["test_ppl"], "ratio": r["test_ppl"] / gfp["test_ppl"],
                                 "arc": r["arc_easy"], "chosen": bool(r.get("chosen"))}
                                for r in g["rows"] if r["name"] != "FP"]})
        out["v2"] = v2
        own = next((g for g in grids if g["model"] == d["model"]), None)
        if own:                                         # weights or activations: a 2 x 3 table
            gr, ir = {r["name"]: r for r in own["rows"]}, {r["name"]: r for r in rows}
            pick = lambda r: None if r is None else {"ppl": r["ppl"], "ratio": r["ratio"], "arc": r["arc"]}  # noqa: E731
            out["causes"] = [
                ["INT8", pick(gr.get("W8 rounding, row scale")), pick(ir.get("W8")), pick(ir.get("W8, all A8"))],
                ["INT4 + GPTQ", pick(gr.get("W4 GPTQ, tile shift (the PULSAR format)")), pick(ir.get("W4 GPTQ")),
                 pick(ir.get("W4 GPTQ, all A8"))],
                ["INT4 + GPTQ, no row clipping", pick(gr.get("W4 GPTQ, tile shift, row scale without clipping")),
                 pick(ir.get("W4 GPTQ, row scale without clipping")),
                 pick(ir.get("W4 GPTQ, row scale without clipping, all A8"))]]
        if cap:
            out["capacity"] = {"bits": cap["bits"], "fpgas": cap["fpgas"], "models": cap["models"]}
        if cyc:
            out["cycles"] = {"clock_mhz": cyc["clock_mhz"], "n": cyc["n"], "rows": [
                [m, f, v["cycles_per_token"], v["tokens_per_second_one_array"]]
                for m, per in cyc["memories"].items() for f, v in per.items()]}
        return out

    # -------------------------------------------------------------- F2 hardware (stage 13)
    def f2hw(self) -> dict:
        """benchmarks/results/f2_hw.json (benchmarks/f2_hw.py): the first measurements on the
        card next to the models. Every number keeps its kind: measured on AWS F2 (VU47P),
        model (DDR4 timing fitted to the card), assumed (the timing before the session), XSIM."""
        p = self.root / "benchmarks" / "results" / "f2_hw.json"
        if not p.exists():
            return {}
        return self._cached("f2hw", p.stat().st_mtime, lambda: self._f2hw(p))

    def _f2hw(self, p: Path) -> dict:
        try:
            d = json.loads(_read(p))
            nets = []
            for name, n in d["networks"].items():
                m = n["measured"]
                side = lambda k: {"set": n[k]["set"], "bound": n[k]["bound"],  # noqa: E731
                                  "inside": n[k]["inside_share"], "diff_pct": n[k]["median_diff_pct"]}
                nets.append({"net": name, "runs": m["runs"], "wrong": m["wrong_output"] + m["bad_status"],
                             "min": m["min"], "p50": m["p50"], "p99": m["p99"], "max": m["max"],
                             "model": side("model"), "assumed": side("assumed"), "xsim": n.get("xsim"),
                             "exact": all(v["measured"] == [v["model"]] for v in n["exact_counters"].values())})
            soak = (d["networks"].get("mnist") or {}).get("series", {}).get("soak_mnist")
            f, st = d["micro"]["fit"], d["micro"]["stall"]
            keys = ("rd_latency", "b_latency", "row_miss", "miss_serial", "t_refi", "t_rfc")
            return {"source": d["source"], "session": d["session"], "nets": nets,
                    "soak": soak and {"minutes": soak["seconds"] / 60, "runs": soak["runs"],
                                      "wrong": soak["wrong_output"] + soak["bad_status"],
                                      "min": soak["min"], "max": soak["max"],
                                      "memory_checks": soak["memory_checks"],
                                      "bytes_differ": soak["memory_bytes_differ"]
                                      + soak["memory_bytes_differ_final_full"]},
                    "params": [[k, d["ddr4"]["assumed"][k], d["ddr4"]["measured"][k]] for k in keys],
                    "fit": {"programs": f["programs"], "mean_abs": f["mean_abs_error"],
                            "max_abs": f["max_abs_error"], "assumed_mean_abs": f["assumed_mean_abs_error"]},
                    "stall": {"period": st["period"], "length": st["length"], "runs": st["runs"]},
                    "tails": [[k, v["runs"], v["mode"], v["within_1_of_mode"], v["max_over_mode"]]
                              for k, v in d["micro"]["tails"].items()]}
        except (ValueError, KeyError, TypeError):
            return {}

    # -------------------------------------------------------------- determinism on F2 (stages 14, 15)
    def f2det(self) -> dict:
        """benchmarks/results/f2_det.json and f2_det16.json (benchmarks/f2_det.py): the same
        network on the same bitstream from the on-chip memory and through the DDR4. Measured
        on AWS F2 (VU47P); the model's number stands next to it. The histogram of the two
        series of the figure is binned here: one range for both (MNIST), or, when the two
        memories are far apart (ResNet-18), each from its own fastest run. The stage-14
        block is the dictionary itself, later sessions are in "others"."""
        res = self.root / "benchmarks" / "results"
        out: dict = {}
        p = res / "f2_det.json"
        if p.exists():
            out = dict(self._cached("f2det", p.stat().st_mtime, lambda: self._f2det(p)))
        p16 = res / "f2_det16.json"
        if p16.exists():
            d = self._cached("f2det16", p16.stat().st_mtime, lambda: self._f2det(p16))
            if d:
                out["others"] = [d]
        return out

    # -------------------------------------------------------------- a language model on F2 (stage 18)
    def f2llm(self) -> dict:
        """benchmarks/results/f2_llm.json (benchmarks/f2_llm.py): text generated on the card,
        cycles per token from the on-chip memory and through the DDR4. Measured on AWS F2
        (VU47P). The two histograms are binned here, each series from its own fastest
        token, about 40 bars over the DDR4 spread."""
        p = self.root / "benchmarks" / "results" / "f2_llm.json"
        if not p.exists():
            return {}
        return self._cached("f2llm", p.stat().st_mtime, lambda: self._f2llm(p))

    def _f2llm(self, p: Path) -> dict:
        try:
            d = json.loads(_read(p))
            se = d["series"]
            rows = [{"name": n, "memory": x["memory"], "prompts": x["prompts"], "repeats": x["repeats"],
                     "runs": x["token_runs"], "wrong": x["wrong"], "distinct": x["cycles"]["distinct"],
                     "min": x["cycles"]["min"], "median": x["cycles"]["median"], "max": x["cycles"]["max"],
                     "model": x["model_cycles"] if x["memory"] == "sram" else None,
                     "exact": x["equals_model"] if x["memory"] == "sram" else None,
                     "tokens_per_s": x["tokens_per_s"]} for n, x in se.items()]
            out = {"source": d["source"], "session": d["session"], "verdict": d["verdict"], "rows": rows,
                   "model": d["model"], "shape": d["shape"], "image_bytes": (d.get("info") or {}).get("bytes"),
                   "texts": [{k: t[k] for k in ("prompt", "text", "tokens", "tokens_wrong")} for t in d["texts"]]}
            a = se.get("sram_llm_repeat") or se.get("sram_llm")
            b = se.get("ddr_llm_repeat") or se.get("ddr_llm")
            if a and b:
                spread = max(b["cycles"]["max"] - b["cycles"]["min"], a["cycles"]["max"] - a["cycles"]["min"]) + 1
                step = next(m * 10 ** e for e in range(12) for m in (1, 2, 5) if spread <= 40 * m * 10 ** e)
                n = -(-spread // step)

                def bins(x):
                    v = [0] * n
                    for c, k in x["hist"]:
                        v[(c - x["cycles"]["min"]) // step] += k
                    return v
                out["hist"] = {"step": step, "sram": bins(a), "ddr": bins(b), "sram_runs": a["token_runs"],
                               "ddr_runs": b["token_runs"], "sram_cycles": a["cycles"]["min"],
                               "sram_distinct": a["cycles"]["distinct"], "ddr_distinct": b["cycles"]["distinct"],
                               "ddr_min": b["cycles"]["min"], "ddr_max": b["cycles"]["max"],
                               "clock_mhz": a["clock_mhz"]}
            return out
        except (ValueError, KeyError, TypeError):
            return {}

    def _f2det(self, p: Path) -> dict:
        try:
            d = json.loads(_read(p))
            rows = []
            for name, x in d["series"].items():
                m, sram = x["measured"], x["memory"] == "sram"
                mod = x["model"]
                best = None if sram else mod.get("bus") or mod["stage13"]   # the command-path model if computed
                rows.append({"name": name, "net": x["net"], "memory": x["memory"], "wfmt": x["wfmt"],
                             "layout": "groups" if x["store_groups"] else "beat" if x["store_beat"] else "",
                             "runs": m["runs"], "wrong": x["wrong_output"] + x["bad_status"],
                             "distinct": m["distinct"], "min": m["min"], "median": m["median"], "max": m["max"],
                             "model": mod["cycles"] if sram else None,
                             "exact": bool(x.get("cycle_exact")) if sram else None,
                             "set": None if sram else [best["min"], best["max"]],
                             "inside": None if sram else best.get("inside_share"),
                             "bound": None if sram else mod["bound"]})
            fig = d.get("figure") or {"series": ["sram_mnist", "ddr_mnist"], "net": "MNIST",
                                      "relative": False, "bin": 10}
            out = {"source": d["source"], "session": d["session"], "verdict": d["verdict"], "rows": rows,
                   "stage": d.get("stage", 14), "sram_mib": d.get("sram_mib", 1), "net": fig["net"]}
            a, b = (d["series"].get(k) for k in fig["series"])
            if a and b:
                step, rel = fig["bin"], bool(fig["relative"])
                if rel:     # each series from its own fastest run
                    lo = 0
                    hi = -(-(max(x["measured"]["max"] - x["measured"]["min"] for x in (a, b)) + step) // (10 * step)) * 10 * step
                else:
                    lo = (min(a["measured"]["min"], b["measured"]["min"]) - 6 * step) // 100 * 100
                    hi = lo + -(-(max(a["measured"]["max"], b["measured"]["max"]) + 6 * step - lo) // 100) * 100

                def bins(x):
                    v = [0] * ((hi - lo) // step)
                    off = lo + (x["measured"]["min"] if rel else 0)
                    for c, n in x["hist"]:
                        v[(c - off) // step] += n
                    return v
                out["hist"] = {"lo": lo, "hi": hi, "step": step, "relative": rel, "sram": bins(a), "ddr": bins(b),
                               "sram_runs": a["measured"]["runs"], "ddr_runs": b["measured"]["runs"],
                               "sram_cycles": a["measured"]["min"], "ddr_distinct": b["measured"]["distinct"],
                               "ddr_min": b["measured"]["min"], "ddr_max": b["measured"]["max"]}
            return out
        except (ValueError, KeyError, TypeError):
            return {}

    def gpuvs(self) -> dict:
        """benchmarks/results/gpu_vs_pulsar.json (benchmarks/gpu_vs_pulsar.py): one answer under
        any load and the spread of token time, PULSAR (measured on AWS F2) against a GPU
        (measured on the GPU named), plus the stored receipts of docs/evidence/receipts."""
        p = self.root / "benchmarks" / "results" / "gpu_vs_pulsar.json"
        rd = self.root / "docs" / "evidence" / "receipts"
        sig = (p.stat().st_mtime if p.exists() else 0, rd.stat().st_mtime if rd.exists() else 0)
        if sig == (0, 0):
            return {}
        return self._cached("gpuvs", sig, lambda: self._gpuvs(p))

    def _gpuvs(self, p: Path) -> dict:
        from .receipts import receipts
        out = {"receipts": receipts(self.root)}
        try:
            d = json.loads(_read(p)) if p.exists() else {}
        except ValueError:
            d = {}
        if d:
            g = d["gpu"]
            out.update(gpu={"name": g["name"], "session": g["session"], "env": g.get("env", {}),
                            "modes": g["modes"]},
                       pulsar={"session": d["pulsar"]["session"], "afi": d["pulsar"]["afi"],
                               "series": d["pulsar"]["series"]},
                       hist=d.get("hist"), figure_mode=d.get("figure_mode"))
        # stage 22 (ADR-0032): the speed on stories15M, the sessions s4 -> s6a -> s6b against the same GPU data
        res = p.parent
        try:
            sp = json.loads(_read(res / "gpu_vs_pulsar_s6b.json"))["speed"]
            steps = []
            for name, f in (("s4", "f2_llm.json"), ("s6a", "f2_llm_s6a.json"), ("s6b", "f2_llm_s6b.json")):
                x = json.loads(_read(res / f))
                steps.append({"session": name, "config": x["session"].get("config", "n16t"), "afi": x["session"]["afi"],
                              "cycles": x["verdict"]["sram_cycles"], "tokens_per_s": x["verdict"]["tokens_per_s"],
                              "token_runs": x["verdict"]["sram_token_runs"], "wrong": x["verdict"]["sram_wrong"],
                              "distinct": x["verdict"]["sram_distinct_cycles"]})
            out["speed22"] = {**sp, "steps": steps}
        except (OSError, ValueError, KeyError):
            pass
        # stage 23 (ADR-0033): stories42M on one card (session s8) against its own GPU session
        try:
            d8 = json.loads(_read(res / "gpu_vs_pulsar_s8.json"))
            x = json.loads(_read(res / "f2_llm_s8.json"))
            v, c = x["verdict"], x.get("control_model") or {}
            out["speed23"] = {**d8["speed"], "gpu_name": d8["gpu"]["name"], "gpu_session": d8["gpu"]["session"],
                              "config": x["session"]["config"], "afi": x["session"]["afi"],
                              "token_runs": v["sram_token_runs"], "wrong": v["sram_wrong"],
                              "distinct": v["sram_distinct_cycles"], "model_cycles": v["model_cycles"],
                              "ddr_min": v["ddr_min"], "ddr_max": v["ddr_max"], "ddr_distinct": v["ddr_distinct_cycles"],
                              "control": {"model": c.get("model"), "token_runs": c.get("token_runs"),
                                          "wrong": c.get("wrong"), "cycles": c.get("cycles")}}
        except (OSError, ValueError, KeyError):
            pass
        return out

    def snapshot(self) -> dict:
        self.jobs_cache = self.jobs()
        return {"time": time.time(), "root": str(self.root), "machine": self.machine(),
                "jobs": self.jobs_cache, "pipelines": self.pipelines(), "logs": self.logs(),
                "builds": self.builds(), "tests": self.tests(), "model_vs_rtl": self.model_vs_rtl(),
                "ci": self.ci(), "metrics": self.metrics(), "actions": self.actions(),
                "timeline": self.timeline(), "evolution": self.evolution(), "openlane": self.openlane(),
                "cloud": self.cloud(), "live": self.live(), "showcase": self.showcase(),
                "wfmt": self.wfmt(), "llm": self.llm(), "f2hw": self.f2hw(), "f2det": self.f2det(),
                "f2llm": self.f2llm(), "gpuvs": self.gpuvs()}
