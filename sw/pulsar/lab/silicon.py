# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Stage 7c, "Silicon": PULSAR through the open ASIC flow (OpenLane 2 + SkyWater sky130,
asic/run.sh) as real layers of the die.

  layers   the final GDS of a run, one coverage raster per sky130 layer (nwell, diff, tap,
           poly, licon, li1, mcon, met1, via, met2 ... met5) -> PNG textures
  steps    the DEF written by the flow's steps (floorplan, tap/endcap, global placement,
           detailed placement, CTS, detailed routing, fill): placed-cell density and,
           after routing, routed-wire density -> PNG frames
  metrics  final/metrics.json: area, instances, utilization, setup / hold slack per
           corner, power (OpenROAD's estimate), DRC / LVS / antenna, and the size in Tiny
           Tapeout tiles (sky130 1x1 tile = 161 x 111.52 um; largest project 8 x 2)
"""
from __future__ import annotations

import json
import math
import re
import struct
import zlib
from pathlib import Path

import numpy as np

LAYERS = [  # name, (layer, datatype), role
    ("nwell", (64, 20), "well"), ("diff", (65, 20), "FEOL"), ("tap", (65, 44), "FEOL"),
    ("poly", (66, 20), "FEOL"), ("licon1", (66, 44), "contact"), ("li1", (67, 20), "local interconnect"),
    ("mcon", (67, 44), "contact"), ("met1", (68, 20), "metal"), ("via", (68, 44), "via"),
    ("met2", (69, 20), "metal"), ("via2", (69, 44), "via"), ("met3", (70, 20), "metal"),
    ("via3", (70, 44), "via"), ("met4", (71, 20), "metal"), ("via4", (71, 44), "via"),
    ("met5", (72, 20), "metal"),
]
TT_TILE_UM2 = 161.0 * 111.52
TT_MAX_TILES = 16
STEP_NAMES = {"floorplan": "floorplan", "tapendcapinsertion": "tap / endcap",
              "globalplacement": "глобальное размещение", "detailedplacement": "детальное размещение",
              "cts": "дерево тактов (CTS)", "detailedrouting": "детальная трассировка",
              "fillinsertion": "заполнение"}
_cache: dict = {}


def png(gray: np.ndarray) -> bytes:
    """Minimal 8-bit grayscale PNG (row 0 = top)."""
    h, w = gray.shape
    raw = b"".join(b"\x00" + gray[r].tobytes() for r in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _raster(boxes: np.ndarray, extent, res: float, shape) -> np.ndarray:
    """Coverage of axis-aligned boxes [x0, y0, x1, y1] (um) on a grid of `res` um, via a
    2-D difference array (shapes are counted once per pixel they touch)."""
    h, w = shape
    if not len(boxes):
        return np.zeros(shape, np.uint8)
    x0 = np.clip(((boxes[:, 0] - extent[0]) / res).astype(int), 0, w - 1)
    y0 = np.clip(((boxes[:, 1] - extent[1]) / res).astype(int), 0, h - 1)
    x1 = np.clip(np.ceil((boxes[:, 2] - extent[0]) / res).astype(int), 1, w)
    y1 = np.clip(np.ceil((boxes[:, 3] - extent[1]) / res).astype(int), 1, h)
    d = np.zeros((h + 1, w + 1), np.int32)
    np.add.at(d, (y0, x0), 1)
    np.add.at(d, (y0, x1), -1)
    np.add.at(d, (y1, x0), -1)
    np.add.at(d, (y1, x1), 1)
    c = d.cumsum(0).cumsum(1)[:h, :w]
    return (np.minimum(c, 4) * 63).astype(np.uint8)[::-1]          # y up -> image rows down


def runs(root: Path) -> list[dict]:
    out = []
    for r in sorted(Path(root).glob("asic/*/runs/RUN_*")):
        m = r / "final" / "metrics.json"
        out.append({"design": r.parent.parent.name, "run": r.name, "path": str(r.relative_to(root)),
                    "done": m.exists(), "mtime": r.stat().st_mtime})
    return out


def metrics(run: Path) -> dict:
    f = run / "final" / "metrics.json"
    if not f.exists():
        return {}
    m = json.loads(f.read_text())
    cfg = json.loads((run / "resolved.json").read_text()) if (run / "resolved.json").exists() else {}
    period = cfg.get("CLOCK_PERIOD")
    corners = {}
    for k, v in m.items():
        mo = re.match(r"timing__(setup|hold)__ws__corner:(\w+)", k)
        if mo:
            corners.setdefault(mo.group(2), {})[mo.group(1)] = v
    fmax = {c: round(1000.0 / (period - v["setup"]), 1) for c, v in corners.items()
            if period and "setup" in v and period - v["setup"] > 0}
    std = m.get("design__instance__area__stdcell", 0.0)
    core = m.get("design__core__area", 0.0)
    tt = {"tile_um2": TT_TILE_UM2, "max_tiles": TT_MAX_TILES,
          "tiles_at_run_utilization": math.ceil(core / TT_TILE_UM2) if core else None,
          "tiles_at_60pct": math.ceil(std / 0.6 / TT_TILE_UM2) if std else None,
          "tiles_at_45pct": math.ceil(std / 0.45 / TT_TILE_UM2) if std else None}
    return {"design": cfg.get("DESIGN_NAME"), "period_ns": period, "params": cfg.get("SYNTH_PARAMETERS"),
            "die_um2": m.get("design__die__area"), "core_um2": core, "stdcell_um2": std,
            "instances": m.get("design__instance__count__stdcell"),
            "sequential": m.get("design__instance__count__class:sequential_cell"),
            "utilization": m.get("design__instance__utilization"), "corners": corners,
            "fmax_mhz_estimate": fmax,
            "power_w": {"total": m.get("power__total"), "internal": m.get("power__internal__total"),
                        "switching": m.get("power__switching__total"), "leakage": m.get("power__leakage__total")},
            "drc": {"magic": m.get("magic__drc_error__count"), "klayout": m.get("klayout__drc_error__count")},
            "lvs_errors": m.get("design__lvs_error__count"),
            "antenna_nets": m.get("antenna__violating__nets"),
            "max_slew_violations": m.get("design__max_slew_violation__count"),
            "tiny_tapeout": tt}


def gds_layers(run: Path, res: float = 1.0) -> dict:
    gds = next((run / "final" / "gds").glob("*.gds"), None)
    if gds is None:
        return {}
    key = ("layers", str(gds), gds.stat().st_mtime, res)
    if key in _cache:
        return _cache[key]
    import gdstk
    top = gdstk.read_gds(str(gds)).top_level()[0]
    (bx0, by0), (bx1, by1) = top.bounding_box()
    shape = (int(math.ceil((by1 - by0) / res)), int(math.ceil((bx1 - bx0) / res)))
    out = {"extent_um": [bx0, by0, bx1, by1], "res_um": res, "layers": {}}
    for name, (lay, dt), role in LAYERS:
        polys = top.get_polygons(layer=lay, datatype=dt)
        boxes = np.array([(*p.bounding_box()[0], *p.bounding_box()[1]) for p in polys], float) \
            if polys else np.zeros((0, 4))
        img = _raster(boxes, (bx0, by0), res, shape)
        out["layers"][name] = {"png": png(img), "shapes": len(polys), "role": role,
                               "coverage": round(float((img > 0).mean()), 4)}
    _cache[key] = out
    return out


# ---------------------------------------------------------------- DEF steps
_COMP = re.compile(r"^\s*-\s+(\S+)\s+(\S+).*?\+\s+(?:PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)")
_PT = re.compile(r"\(\s*(-?\d+|\*)\s+(-?\d+|\*)(?:\s+-?\d+)?\s*\)")


def parse_def(path: Path) -> dict:
    units, die = 1000, None
    cells, wires = [], {}
    sect = None
    layer = None
    with open(path, errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("UNITS DISTANCE MICRONS"):
                units = int(s.split()[3])
            elif s.startswith("DIEAREA"):
                nums = [int(x) for x in re.findall(r"-?\d+", s)]
                die = [nums[0] / units, nums[1] / units, nums[-2] / units, nums[-1] / units]
            elif s.startswith("COMPONENTS"):
                sect = "C"
            elif s.startswith("END COMPONENTS") or s.startswith("END NETS"):
                sect = None
            elif s.startswith("NETS") and not s.startswith("NETSHAPES"):
                sect = "N"
            elif sect == "C":
                mo = _COMP.match(line)
                if mo:
                    cells.append((mo.group(2), int(mo.group(3)) / units, int(mo.group(4)) / units))
            elif sect == "N":
                mo = re.search(r"(?:ROUTED|NEW)\s+(\w+)", s)
                if mo:
                    layer = mo.group(1)
                pts = _PT.findall(s)
                if layer and len(pts) >= 2:
                    px = py = None
                    seg = wires.setdefault(layer, [])
                    for x, y in pts:
                        x = px if x == "*" else int(x) / units
                        y = py if y == "*" else int(y) / units
                        if px is not None:
                            seg.append((min(px, x), min(py, y), max(px, x), max(py, y)))
                        px, py = x, y
    return {"die": die, "cells": cells, "wires": wires}


def steps(run: Path) -> list[dict]:
    out = []
    for d in sorted(run.iterdir()):
        mo = re.match(r"(\d+)-openroad-(\w+)$", d.name)
        if not mo or mo.group(2) not in STEP_NAMES or not list(d.glob("*.def")):
            continue
        out.append({"dir": d.name, "step": mo.group(2), "label": STEP_NAMES[mo.group(2)]})
    return out


def step_frame(run: Path, step_dir: str, res: float = 2.0) -> dict:
    d = run / step_dir
    f = next(d.glob("*.def"), None)
    if f is None:
        return {}
    key = ("step", str(f), f.stat().st_mtime, res)
    if key in _cache:
        return _cache[key]
    df = parse_def(f)
    x0, y0, x1, y1 = df["die"] or (0, 0, 1, 1)
    shape = (int(math.ceil((y1 - y0) / res)), int(math.ceil((x1 - x0) / res)))
    kinds = {"logic": [], "clock": [], "buffer": [], "physical": []}
    for cell, x, y in df["cells"]:
        k = ("physical" if re.search(r"tap|fill|decap|endcap|diode", cell) else
             "clock" if "clk" in cell else "buffer" if re.search(r"buf|_inv", cell) else "logic")
        kinds[k].append((x, y, x + 2.0, y + 2.72))
    out = {"die_um": [x0, y0, x1, y1], "res_um": res, "counts": {k: len(v) for k, v in kinds.items()},
           "cells": {k: png(_raster(np.array(v) if v else np.zeros((0, 4)), (x0, y0), res, shape))
                     for k, v in kinds.items() if k != "physical"},
           "wires": {L: png(_raster(np.array(v), (x0, y0), res, shape)) for L, v in df["wires"].items() if v},
           "wire_counts": {L: len(v) for L, v in df["wires"].items()}}
    _cache[key] = out
    return out
