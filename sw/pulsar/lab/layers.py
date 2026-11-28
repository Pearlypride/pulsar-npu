# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Stage 7c, "Build by layers": the files of one FPGA build (build/fpga/<tag>/) as four
layers of an exploded 3D view, updated while the build runs.

  synth   Yosys netlist (<top>.json): cells per PULSAR block and type
  place   placement snapshot (snapshots/placed_seed*.json, SNAPSHOTS=1): every placed
          cell's site and block (sampled to at most MAX_CELLS for the browser)
  route   routed design (<top>.fasm): programmed PIPs per interconnect tile, and the
          router's overuse per iteration (nextpnr.log; the log has counts, not places)
  timing  critical path (report.json), each cell located in the placement snapshot

Grids: nextpnr sites (snapshot) and FASM tile names are different coordinate systems;
the layers are aligned by the die extent of each (stated on the page).
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from . import parsers as P

MAX_CELLS = 8000
_cache: dict = {}


def _cached(key, sig, fn):
    hit = _cache.get(key)
    if hit and hit[0] == sig:
        return hit[1]
    v = fn()
    _cache[key] = (sig, v)
    return v


def _sig(*paths: Path):
    return tuple((str(p), p.stat().st_mtime, p.stat().st_size) for p in paths if p.exists())


def _netlist_cells(data: dict):
    for mod in (data.get("modules") or {}).values():
        if not mod.get("cells"):
            continue
        for name, cell in mod["cells"].items():
            yield name, cell


def synth_layer(top_json: Path) -> dict:
    def load():
        data = json.loads(top_json.read_text())
        per: dict[str, Counter] = defaultdict(Counter)
        for name, cell in _netlist_cells(data):
            src = (cell.get("attributes") or {}).get("src", "")
            per[P.block_of(name, src) or "other"][cell.get("type", "?")] += 1
        return {"blocks": {b: dict(c.most_common(12)) for b, c in per.items()},
                "totals": {b: sum(c.values()) for b, c in per.items()}}
    return _cached(("synth", str(top_json)), _sig(top_json), load)


def place_layer(snap: Path) -> dict:
    def load():
        data = json.loads(snap.read_text())
        cells, ext = [], [0, 0]
        for name, cell in _netlist_cells(data):
            attrs = cell.get("attributes") or {}
            bel = attrs.get("NEXTPNR_BEL")
            mo = P._BEL.match(bel) if bel else None
            if not mo:
                continue
            x, y = int(mo.group(1)), int(mo.group(2))
            ext = [max(ext[0], x), max(ext[1], y)]
            t = cell.get("type", "")
            cls = ("dsp" if "DSP" in t else "bram" if "RAMB" in t else
                   "io" if ("IOB" in t or "PAD" in t or "SERDES" in t) else "logic")
            cells.append([x, y, cls, P.block_of(name, attrs.get("src", "")) or "other", name])
        rnd = random.Random(1)
        keep = cells if len(cells) <= MAX_CELLS else (
            [c for c in cells if c[2] != "logic"] +
            rnd.sample([c for c in cells if c[2] == "logic"], MAX_CELLS - sum(c[2] != "logic" for c in cells)))
        pos = {c[4]: (c[0], c[1]) for c in cells}
        return {"name": snap.name, "extent": ext, "total": len(cells),
                "cells": [c[:4] for c in keep], "pos": pos}
    return _cached(("place", str(snap)), _sig(snap), load)


def route_layer(fasm: Path | None, log: Path | None) -> dict:
    out = {"iters": [], "tiles": [], "extent": [1, 1], "stage": None}
    if log and log.exists():
        n = _cached(("log", str(log)), _sig(log), lambda: P.parse_nextpnr(log.read_text(errors="replace")))
        out["iters"], out["stage"] = n["router"], n["stage"]
        out["fmax"] = n["fmax_post"] or n["fmax_pre"]
    if fasm and fasm.exists():
        def load():
            with open(fasm, errors="replace") as fh:
                f = P.parse_fasm(fh)
            return {"tiles": f.get("route", []), "extent": f["extent"]}
        out.update(_cached(("fasm", str(fasm)), _sig(fasm), load))
    return out


def timing_layer(report: Path, place: dict | None) -> dict:
    if not report.exists():
        return {}
    r = P.parse_report(json.loads(report.read_text()))
    pos = (place or {}).get("pos", {})
    paths = []
    for p in r["critical_paths"][:1]:
        pts = []
        for s in p["steps"]:
            for key in ("from", "to"):
                c = s.get(key)
                if c and c in pos and (not pts or pts[-1]["cell"] != c):
                    pts.append({"cell": c, "x": pos[c][0], "y": pos[c][1], "delay": s.get("delay"),
                                "type": s.get("type")})
        paths.append({"from": p["from"], "to": p["to"], "delay_ns": p["delay_ns"], "points": pts,
                      "steps": len(p["steps"])})
    return {"fmax": r["fmax"], "paths": paths}


def layers(build_dir: Path) -> dict:
    d = Path(build_dir)
    jsons = [p for p in d.glob("*.json") if p.name not in ("report.json", "build_record.json")]
    top = max(jsons, key=lambda p: p.stat().st_size) if jsons else None
    snaps = sorted((d / "snapshots").glob("placed_seed*.json"))
    fasm = next(iter(d.glob("*.fasm")), None)
    out = {"build": d.name, "files": {"netlist": top.name if top else None,
                                      "snapshots": [s.name for s in snaps],
                                      "fasm": fasm.name if fasm else None,
                                      "report": (d / "report.json").exists()}}
    out["synth"] = synth_layer(top) if top else None
    place = place_layer(snaps[-1]) if snaps else None
    out["place"] = {k: v for k, v in place.items() if k != "pos"} if place else None
    out["route"] = route_layer(fasm, d / "nextpnr.log")
    out["timing"] = timing_layer(d / "report.json", place)
    return out
