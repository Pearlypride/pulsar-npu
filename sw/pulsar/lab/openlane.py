# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Live view of OpenLane 2 runs (asic/<design>/runs/RUN_*), from the files the flow writes:

  steps     one directory per step (NN-tool-step): start = its first file, end = its
            state_out.json; runtime / peak memory from *.process_stats.json
  phase     synthesis -> floorplan -> place -> CTS -> route -> signoff, by step name
            (monotonic: a step never moves the run back to an earlier phase)
  metrics   the latest state_out.json: instances, area, utilization, slack, power, DRC,
            LVS, antenna, as soon as a step reports them
  progress  of the running (or last) step: global-placement overflow per Nesterov
            iteration, detailed-routing violations per optimisation iteration
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

PHASES = ["synthesis", "floorplan", "place", "cts", "route", "signoff"]
_RULES = [  # (phase, step-name pattern); first match wins
    ("signoff", r"stapostpnr|irdrop|magic|klayout|netgen|lvs|xor|spice|manufacturab|writelef|streamout|"
                r"setupviolations|holdviolations|maxslew|maxcap|illegaloverlap"),
    ("route", r"globalrouting|antenna|diodes|detailedrouting|fillinsertion|wirelength|disconnected|trdrc|"
              r"rcx|cellfrequency"),
    ("cts", r"-cts$|resizertimingpostcts"),
    ("place", r"globalplacement$|repairdesignpostgpl|detailedplacement|manualglobalplacement"),
    ("floorplan", r"floorplan|cutrows|tapendcap|ioplacement|pdn|powerconnections|macro|obstructions|"
                  r"globalplacementskipio|applydeftemplate|customioplacement|powergrid"),
    ("synthesis", r"yosys|verilator|lint|synth|checker-yosys|netlist|unmapped|latch"),
]
KEY_METRICS = [
    ("design__instance__count__stdcell", "экземпляров"), ("design__instance__count", "экземпляров"),
    ("design__instance__area", "площадь ячеек, мкм²"), ("design__instance__utilization", "заполнение"),
    ("timing__setup__ws__corner:nom_tt_025C_1v80", "запас setup tt, нс"),
    ("timing__setup__ws__corner:max_ss_100C_1v60", "запас setup ss, нс"),
    ("timing__hold__ws__corner:min_ff_n40C_1v95", "запас hold ff, нс"),
    ("power__total", "мощность, Вт (оценка)"), ("route__drc_errors", "DRC трассировки"),
    ("magic__drc_error__count", "DRC Magic"), ("klayout__drc_error__count", "DRC KLayout"),
    ("design__lvs_error__count", "ошибок LVS"), ("antenna__violating__nets", "цепей с антеннами"),
]
_GPL = re.compile(r"\[NesterovSolve\] Iter:\s*(\d+) overflow:\s*([\d.]+)")
_DRT_IT = re.compile(r"Start (\d+)\w* optimization iteration")
_DRT_V = re.compile(r"Number of violations = (\d+)")
_cache: dict = {}


_NEUTRAL = r"checkmacroantenna|stamidpnr|writeverilogheader|odb-reportwirelength"


def _phase(step: str, prev: int) -> int:
    if re.search(_NEUTRAL, step):          # checks that run in several phases
        return prev
    for ph, rx in _RULES:
        if re.search(rx, step):
            return max(prev, PHASES.index(ph))
    return prev


def _first_mtime(d: Path) -> float:
    ts = [p.stat().st_mtime for p in d.iterdir()] if d.exists() else []
    return min(ts) if ts else d.stat().st_mtime


def _progress(d: Path) -> dict | None:
    logs = list(d.glob("*.log"))
    if not logs:
        return None
    txt = "".join(p.read_text(errors="replace")[-400_000:] for p in logs)
    if "globalplacement" in d.name:
        pts = [[int(a), float(b)] for a, b in _GPL.findall(txt)]
        return {"kind": "overflow", "label": "переполнение размещения по итерациям", "points": pts} if pts else None
    if "detailedrouting" in d.name:
        its, out = _DRT_IT.findall(txt), []
        for k, v in enumerate(_DRT_V.findall(txt)):
            out.append([int(its[k]) if k < len(its) else k, int(v)])
        return {"kind": "violations", "label": "нарушения детальной трассировки по итерациям", "points": out} if out else None
    return None


def run_status(run: Path) -> dict:
    flow = run / "flow.log"
    steps_dirs = sorted((d for d in run.iterdir() if d.is_dir() and re.match(r"\d+-", d.name)),
                        key=lambda d: int(d.name.split("-", 1)[0]))
    sig = (flow.stat().st_mtime if flow.exists() else 0, len(steps_dirs),
           (run / "final" / "metrics.json").exists())
    hit = _cache.get(str(run))
    if hit and hit[0] == sig and not (hit[1]["state"] == "running"):
        return hit[1]
    done = (run / "final" / "metrics.json").exists()
    err = (run / "error.log").exists() and (run / "error.log").stat().st_size > 0
    now = time.time()
    steps, ph, metrics = [], 0, {}
    for d in steps_dirs:
        name = d.name.split("-", 1)[1]
        ph = _phase(name, ph)
        st = d / "state_out.json"
        start = _first_mtime(d)
        end = st.stat().st_mtime if st.exists() else None
        ps = next(d.glob("*.process_stats.json"), None)
        rt = rss = None
        if ps:
            try:
                j = json.loads(ps.read_text())
                rt, rss = j.get("time", {}).get("runtime"), j.get("peak_resources", {}).get("memory_rss")
            except ValueError:
                pass
        steps.append({"n": int(d.name.split("-", 1)[0]), "name": name, "phase": PHASES[ph],
                      "start": start, "end": end, "runtime": rt, "peak_rss": rss,
                      "def": bool(list(d.glob("*.def")))})
        if st.exists():
            try:
                metrics = json.loads(st.read_text()).get("metrics", metrics) or metrics
            except ValueError:
                pass
    stale = flow.exists() and now - flow.stat().st_mtime > 1800
    state = "done" if done else "failed" if err else ("stopped" if stale else "running")
    cur = steps[-1] if steps else None
    prog_dir = None
    for s in reversed(steps):
        if "globalplacement" == s["name"].split("-", 1)[-1] or "detailedrouting" in s["name"]:
            prog_dir = run / f"{s['n']:02d}-{s['name']}"
            break
    key, key_ids = [], []          # key_ids: the OpenLane metric name of each row (language-neutral)
    for k, label in KEY_METRICS:
        if k in metrics and not any(lbl == label for lbl, _ in key):
            key.append((label, metrics[k]))
            key_ids.append(k)
    out = {"design": run.parent.parent.name, "run": run.name, "state": state,
           "phase": cur["phase"] if cur else "synthesis",
           "phase_index": PHASES.index(cur["phase"]) if cur else 0, "phases": PHASES,
           "current": cur, "elapsed_s": (now - cur["start"]) if cur and state == "running" else None,
           "started": steps[0]["start"] if steps else None,
           "finished": (run / "final" / "metrics.json").stat().st_mtime if done else None,
           "steps": steps, "n_steps": len(steps), "metrics": key, "metric_ids": key_ids,
           "progress": _progress(prog_dir) if prog_dir else None,
           "defs": [f"{s['n']:02d}-{s['name']}" for s in steps if s["def"]]}
    _cache[str(run)] = (sig, out)
    return out


def snapshot(root: Path, keep: int = 4) -> dict:
    runs = sorted(Path(root).glob("asic/*/runs/RUN_*"), key=lambda r: r.stat().st_mtime)
    latest = {}
    for r in runs:
        latest[r.parent.parent.name] = r
    rs = sorted(latest.values(), key=lambda r: r.stat().st_mtime, reverse=True)[:keep]
    return {"runs": [dict(run_status(r), path=str(r.relative_to(root))) for r in rs]}
