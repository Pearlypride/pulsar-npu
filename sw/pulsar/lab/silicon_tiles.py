# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Silicon deep zoom: the final GDS of an OpenLane run as a tile pyramid, re-rendered
from geometry at every zoom level (no pixelation from the whole die down to single
cells and wires).

Preprocessing (once per run, in a background thread, one run at a time) reads the GDS
layer by layer (gdstk filtered read, so only one layer's shapes are ever held as gdstk
objects), turns the flattened shapes into compact numpy arrays and writes them to
build/silicon/<design>__<run>/<layer>/*.npy:

  rects  float32 [N, 4]  x0, y0, x1, y1 (um) of the axis-aligned rectangles (most shapes)
  rofs   int64 [G*G + 2] CSR offsets of a G x G bucket grid over the layer's bounding box
                         (bucket of the lower-left corner; shapes larger than a bucket go
                         to the last, "big" bucket and are always tested)
  pbox, parea, pofs, ppts, pofs_b   the same for the non-rectangular polygons (bounding
                         box, area, ragged points)

Tiles are then served from the memory-mapped cache: tile (z, x, y) covers a square of
side S / 2^z (S = the longer side of the die) anchored at the die's top-left corner; it is
256 x 256 px. Shapes intersecting the tile are found with the bucket grid, rectangles are
rasterised exactly with fractional (anti-aliased) coverage via a 2-D difference array of
their separable edge profiles; shapes much smaller than a pixel are splatted by area, so
coarse levels show coverage density (the whole die reads as a chip photograph, not
noise); non-rectangular polygons are drawn with Pillow at 4x supersampling when a tile has
a moderate number of them, otherwise as their bounding boxes weighted by area.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .silicon import LAYERS

TILE = 256
VERSION = 6
FINEST_UM_PER_PX = 0.004          # deepest level: ~4 nm per tile pixel
_CHUNK = 200_000                  # gdstk polygons converted per step
_EXACT_MAX = 40_000               # rectangles per tile rasterised exactly regardless of size
_POLY_MAX = 6_000                 # non-rectangular polygons per tile drawn as polygons
_POLY_PX_UM = 0.08                # ... and only when a pixel is at most this many um

# name -> (colour on a dark background, colour on a light background, default opacity)
PALETTE = {
    "nwell":  ("#8f7a52", "#cdb27e", 0.30),
    "diff":   ("#7fae72", "#6f9e62", 0.80),
    "tap":    ("#b6d98f", "#93bf6c", 0.80),
    "poly":   ("#e0603a", "#c94f2a", 0.85),
    "licon1": ("#b8ad9a", "#857c6e", 0.90),
    "li1":    ("#a57bb5", "#8d62a0", 0.55),
    "mcon":   ("#cbbfa9", "#776f62", 0.90),
    "met1":   ("#5f92d8", "#3f6fb3", 0.62),
    "via":    ("#d6cdbb", "#71695c", 0.90),
    "met2":   ("#3fb5a4", "#22907f", 0.58),
    "via2":   ("#dcd3c2", "#6c655a", 0.90),
    "met3":   ("#e3a83c", "#c08a20", 0.55),
    "via3":   ("#e0d8c8", "#686156", 0.90),
    "met4":   ("#dc8790", "#bd6670", 0.50),
    "via4":   ("#e6dfd1", "#645d52", 0.90),
    "met5":   ("#c9cdd3", "#8e939a", 0.45),
}
BACKGROUND = {"dark": "#1f1d1a", "light": "#f5f0e8"}
LAYER_NAMES = [n for n, _ld, _r in LAYERS]
# level of detail: at coarse levels (a pixel spans many cells) the layers under the
# routing step back, so the die reads like a photograph of its metal stack; opacity is
# opacity * lerp(1, COARSE[role], t), t = clamp(log2(p / LOD_UM[0]) / log2(LOD_UM[1] / LOD_UM[0]), 0, 1)
COARSE = {"well": 0.55, "FEOL": 0.45, "contact": 0.15, "local interconnect": 0.45, "via": 0.25, "metal": 1.0}
LOD_UM = (0.05, 0.6)
_LD = {n: ld for n, ld, _r in LAYERS}
_ROLE = {n: r for n, _ld, r in LAYERS}

_RENDER_THREADS = 3               # tiles render on a small fixed pool: bounded CPU share and
_pool = None                      # few malloc arenas (memory stays flat under many requests)
_pool_lock = threading.Lock()
_jobs: dict[str, dict] = {}        # cache dir -> preprocessing status
_jobs_lock = threading.Lock()
_build_lock = threading.Lock()     # one heavy preprocessing at a time


# ------------------------------------------------------------------ paths and validation
def resolve_run(root: Path, run: str) -> Path | None:
    """The run directory for a path relative to the repository root, or None unless it
    resolves to an existing directory under <root>/asic."""
    if not run or "\x00" in run:
        return None
    root = Path(root).resolve()
    p = (root / run).resolve()
    if not p.is_relative_to(root / "asic") or not p.is_dir():
        return None
    return p


def gds_of(run: Path) -> Path | None:
    return next(iter(sorted((run / "final" / "gds").glob("*.gds"))), None)


def cache_dir(root: Path, run: Path) -> Path:
    return Path(root).resolve() / "build" / "silicon" / f"{run.parent.parent.name}__{run.name}"


def _die_from_def(run: Path):
    f = next(iter(sorted((run / "final" / "def").glob("*.def"))), None)
    if f is None:
        return None
    units = 1000
    with open(f, errors="replace") as fh:
        for i, line in enumerate(fh):
            if line.startswith("UNITS DISTANCE MICRONS"):
                units = int(line.split()[3])
            elif line.startswith("DIEAREA"):
                n = [int(x) for x in re.findall(r"-?\d+", line)]
                return [n[0] / units, n[1] / units, n[-2] / units, n[-1] / units]
            if i > 200:
                return None
    return None


# ------------------------------------------------------------------ preprocessing
def _convert(polys) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """gdstk polygons -> (rects [N,4] f32, other points [P,2] f32, other sizes [M] i64).
    Frees the gdstk objects chunk by chunk (the list entries are set to None)."""
    rects, opts, osz = [], [], []
    for k in range(0, len(polys), _CHUNK):
        chunk = polys[k:k + _CHUNK]
        n = np.fromiter((p.size for p in chunk), np.int64, len(chunk))
        pts = np.concatenate([p.points for p in chunk]) if len(chunk) else np.zeros((0, 2))
        polys[k:k + _CHUNK] = [None] * len(chunk)
        del chunk
        start = np.concatenate([[0], np.cumsum(n)[:-1]])
        four = np.flatnonzero(n == 4)
        q = pts[start[four, None] + np.arange(4)]                     # [m, 4, 2]
        e = q - np.roll(q, 1, axis=1)
        axis = np.all((np.abs(e[..., 0]) < 1e-6) | (np.abs(e[..., 1]) < 1e-6), axis=1)
        r = q[axis]
        rects.append(np.concatenate([r.min(1), r.max(1)], axis=1).astype(np.float32))
        other = np.ones(len(n), bool)
        other[four[axis]] = False
        oi = np.flatnonzero(other)
        if len(oi):
            idx = np.repeat(start[oi], n[oi]) + (np.arange(n[oi].sum()) -
                                                 np.repeat(np.cumsum(n[oi]) - n[oi], n[oi]))
            opts.append(pts[idx].astype(np.float32))
            osz.append(n[oi])
        del pts, q, e, r
    rects = np.concatenate(rects) if rects else np.zeros((0, 4), np.float32)
    opts = np.concatenate(opts) if opts else np.zeros((0, 2), np.float32)
    osz = np.concatenate(osz) if osz else np.zeros(0, np.int64)
    return rects, opts, osz


def _bucket(box: np.ndarray, ext, G: int):
    """Bucket key per box (lower-left corner; G*G = 'big') and the CSR offsets."""
    bs = max(ext[2] - ext[0], ext[3] - ext[1], 1e-6) / G
    bx = np.clip(((box[:, 0] - ext[0]) / bs).astype(np.int64), 0, G - 1)
    by = np.clip(((box[:, 1] - ext[1]) / bs).astype(np.int64), 0, G - 1)
    key = by * G + bx
    key[((box[:, 2] - box[:, 0]) > bs) | ((box[:, 3] - box[:, 1]) > bs)] = G * G
    order = np.argsort(key, kind="stable")
    ofs = np.zeros(G * G + 2, np.int64)
    ofs[1:] = np.cumsum(np.bincount(key, minlength=G * G + 1))
    return order, ofs, bs


def _grid_for(n: int) -> int:
    return int(np.clip(round(math.sqrt(max(n, 1) / 24)), 1, 512))


def _save_layer(d: Path, rects, opts, osz) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    allbox = [rects[:, :2].min(0), rects[:, 2:].max(0)] if len(rects) else []
    pbox = np.zeros((0, 4), np.float32)
    if len(osz):
        st = np.concatenate([[0], np.cumsum(osz)[:-1]])
        pbox = np.stack([np.minimum.reduceat(opts[:, 0], st), np.minimum.reduceat(opts[:, 1], st),
                         np.maximum.reduceat(opts[:, 0], st), np.maximum.reduceat(opts[:, 1], st)],
                        1).astype(np.float32)
        allbox += [pbox[:, :2].min(0), pbox[:, 2:].max(0)]
    if not allbox:
        ext = [0.0, 0.0, 1.0, 1.0]
    else:
        lo = np.min([a for a in allbox[0::2]], axis=0)
        hi = np.max([a for a in allbox[1::2]], axis=0)
        ext = [round(float(v), 4) for v in (lo[0], lo[1], hi[0], hi[1])]
    meta = {"extent": ext, "rects": int(len(rects)), "polys": int(len(osz))}
    # rectangles
    G = _grid_for(len(rects))
    order, ofs, bs = _bucket(rects, ext, G)
    np.save(d / "rects.npy", rects[order])
    np.save(d / "rofs.npy", ofs)
    meta["rG"], meta["rbs"] = G, bs
    # polygons
    G = _grid_for(len(osz))
    order, ofs, bs = _bucket(pbox, ext, G)
    if len(osz):
        st = np.concatenate([[0], np.cumsum(osz)[:-1]])
        n = osz[order]
        nst = np.concatenate([[0], np.cumsum(n)[:-1]])
        idx = np.repeat(st[order] - nst, n) + np.arange(n.sum())
        ppts = opts[idx]
        x, y = ppts[:, 0].astype(np.float64), ppts[:, 1].astype(np.float64)
        nxt = np.arange(len(ppts)) + 1
        nxt[np.cumsum(n) - 1] = nst
        area = np.abs(np.add.reduceat(x * y[nxt] - x[nxt] * y, nst)) / 2
    else:
        n, ppts, area = np.zeros(0, np.int64), np.zeros((0, 2), np.float32), np.zeros(0)
    np.save(d / "pbox.npy", pbox[order])
    np.save(d / "parea.npy", area.astype(np.float32))
    np.save(d / "pofs.npy", np.concatenate([[0], np.cumsum(n)]).astype(np.int64))
    np.save(d / "ppts.npy", ppts.astype(np.float32))
    np.save(d / "pbofs.npy", ofs)
    meta["pG"], meta["pbs"] = G, bs
    return meta


def _status(key: str, **kw) -> None:
    with _jobs_lock:
        _jobs.setdefault(key, {}).update(kw)


def preprocess(root: Path, run: Path) -> Path:
    """Build the tile cache of a run (blocking). Returns the cache directory."""
    import gdstk
    gds = gds_of(run)
    if gds is None:
        raise FileNotFoundError("no final GDS in this run")
    out = cache_dir(root, run)
    key = str(out)
    with _build_lock:
        if _fresh(_meta(out), run):
            return out
        t0 = time.time()
        _status(key, state="running", done=0, total=len(LAYERS), layer=None, started=t0, error=None)
        tmp = out.with_name(out.name + f".tmp{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        layers = {}
        for i, (name, (lay, dt), _role) in enumerate(LAYERS):
            _status(key, layer=name, done=i)
            lib = gdstk.read_gds(str(gds), filter={(lay, dt)})
            tops = lib.top_level()
            top = max(tops, key=lambda c: len(c.references) + len(c.polygons)) if tops else None
            polys = top.get_polygons(layer=lay, datatype=dt) if top is not None else []
            del lib, tops, top
            rects, opts, osz = _convert(polys)
            del polys
            layers[name] = _save_layer(tmp / name, rects, opts, osz)
            del rects, opts, osz
        exts = [m["extent"] for m in layers.values() if m["rects"] or m["polys"]] or [[0, 0, 1, 1]]
        ext = [min(e[0] for e in exts), min(e[1] for e in exts), max(e[2] for e in exts), max(e[3] for e in exts)]
        die = _die_from_def(run)
        if die:
            ext = [min(ext[0], die[0]), min(ext[1], die[1]), max(ext[2], die[2]), max(ext[3], die[3])]
        S = max(ext[2] - ext[0], ext[3] - ext[1])
        st = gds.stat()
        meta = {"version": VERSION, "gds": gds.name, "gds_size": st.st_size, "gds_mtime": st.st_mtime,
                "extent_um": ext, "die_um": die, "size_um": S,
                "max_zoom": int(np.clip(math.ceil(math.log2(max(S / (TILE * FINEST_UM_PER_PX), 1))), 0, 18)),
                "layers": layers, "preprocess_s": round(time.time() - t0, 2)}
        meta["hotspot_um"] = _hotspot(tmp, ext)
        meta["tag"] = "build"
        for name in LAYER_NAMES:                # levels 0..1 (every shape in view) pre-rendered
            pre = np.stack([np.rint(coverage(tmp, meta, name, z, x, y) * 255).astype(np.uint8)
                            for z, x, y in _PRE])
            np.save(tmp / name / "pre.npy", pre)
            nz = pre[1:][pre[1:] > 0]       # tone curve of the density at coarse levels
            if len(nz) > 100:
                hi, med = float(np.percentile(nz, 98)), float(np.percentile(nz, 50))
                g = math.log(0.5) / math.log(min(max(med / max(hi, 1), 0.02), 0.98))
                meta["layers"][name]["tone"] = [hi / 255.0, float(np.clip(g, 0.4, 2.5))]
        with _layers_lock:
            for k in [k for k in _layers if k[0] == str(tmp)]:
                del _layers[k]
        meta["tag"] = hashlib.sha1(f"{gds}:{st.st_size}:{st.st_mtime}:{VERSION}".encode()).hexdigest()[:10]
        (tmp / "meta.json").write_text(json.dumps(meta))
        shutil.rmtree(out, ignore_errors=True)
        os.replace(tmp, out)
        _status(key, state="ready", done=len(LAYERS), layer=None, elapsed=meta["preprocess_s"])
        return out


def _hotspot(d: Path, ext, n: int = 24):
    """A dense spot of the die (cells and local wiring) for the fly-through dive."""
    acc = np.zeros((n, n))
    S = max(ext[2] - ext[0], ext[3] - ext[1], 1e-6)
    for name, w in (("li1", 1.0), ("poly", 1.0), ("met1", 0.6), ("met2", 0.4)):
        f = d / name / "rects.npy"
        if not f.exists():
            continue
        r = np.load(f, mmap_mode="r")
        for k in range(0, len(r), 1_000_000):
            c = np.asarray(r[k:k + 1_000_000], np.float64)
            cx = np.clip(((c[:, 0] + c[:, 2]) / 2 - ext[0]) / S * n, 0, n - 1).astype(int)
            cy = np.clip(((c[:, 1] + c[:, 3]) / 2 - ext[1]) / S * n, 0, n - 1).astype(int)
            a = (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
            acc += w * np.bincount(cy * n + cx, a, n * n).reshape(n, n) / max(a.sum(), 1e-9)
    # prefer the interior: a mild centre weight avoids picking the pad ring
    yy, xx = np.mgrid[0:n, 0:n]
    acc *= np.exp(-(((xx + 0.5) / n - 0.5) ** 2 + ((yy + 0.5) / n - 0.5) ** 2) / 0.18)
    j, i = np.unravel_index(int(np.argmax(acc)), acc.shape)
    return [ext[0] + (i + 0.5) * S / n, ext[1] + (j + 0.5) * S / n]


def _meta(d: Path) -> dict | None:
    f = d / "meta.json"
    try:
        m = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    return m if m.get("version") == VERSION else None


def _fresh(meta: dict | None, run: Path) -> bool:
    gds = gds_of(run)
    if meta is None or gds is None:
        return False
    st = gds.stat()
    return meta.get("gds_size") == st.st_size and meta.get("gds_mtime") == st.st_mtime


def _start(root: Path, run: Path) -> None:
    key = str(cache_dir(root, run))
    with _jobs_lock:
        j = _jobs.get(key)
        if j and j.get("state") in ("queued", "running"):
            return
        _jobs[key] = {"state": "queued", "done": 0, "total": len(LAYERS), "layer": None,
                      "started": time.time(), "error": None}

    def work():
        try:
            out = cache_dir(root, run)
            if not _fresh(_meta(out), run):
                shutil.rmtree(out, ignore_errors=True)
            preprocess(root, run)
        except Exception as e:     # reported through geom()
            _status(key, state="error", error=f"{type(e).__name__}: {e}")
        finally:
            try:                   # hand the preprocessing peak back to the OS
                import ctypes
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except (OSError, AttributeError):
                pass
    threading.Thread(target=work, daemon=True, name="silicon-preprocess").start()


def geom(root: Path, run: Path, start: bool = True) -> dict:
    d = cache_dir(root, run)
    m = _meta(d)
    if not _fresh(m, run):
        if gds_of(run) is None:
            return {"ready": False, "error": "no final GDS in this run"}
        if start:
            _start(root, run)
        with _jobs_lock:
            j = dict(_jobs.get(str(d), {}))
        if j.get("started"):
            j["elapsed_s"] = round(time.time() - j["started"], 1)
        return {"ready": False, "progress": j, "error": j.get("error"), "tile_px": TILE}
    layers = []
    for name in LAYER_NAMES:
        lm = m["layers"].get(name, {})
        c, cl, op = PALETTE[name]
        layers.append({"name": name, "role": _ROLE[name], "gds": list(_LD[name]),
                       "color": c, "color_light": cl, "opacity": op, "opacity_coarse": op * COARSE[_ROLE[name]],
                       "count": lm.get("rects", 0) + lm.get("polys", 0),
                       "rects": lm.get("rects", 0), "polys": lm.get("polys", 0)})
    return {"ready": True, "run": str(run.relative_to(Path(root).resolve())), "gds": m["gds"],
            "extent_um": m["extent_um"], "die_um": m["die_um"], "size_um": m["size_um"],
            "max_zoom": m["max_zoom"], "tile_px": TILE, "tag": m["tag"], "hotspot_um": m["hotspot_um"],
            "preprocess_s": m["preprocess_s"], "layers": layers,
            "background": BACKGROUND, "lod_um": list(LOD_UM)}


# ------------------------------------------------------------------ cached layer access
class _Layer:
    def __init__(self, d: Path, lm: dict):
        ld = lambda n: np.load(d / f"{n}.npy", mmap_mode="r")       # noqa: E731
        self.rects, self.rofs = ld("rects"), np.asarray(ld("rofs"))
        self.pbox, self.parea, self.pofs = ld("pbox"), ld("parea"), np.asarray(ld("pofs"))
        self.ppts, self.pbofs = ld("ppts"), np.asarray(ld("pbofs"))
        f = d / "pre.npy"
        self.pre = np.load(f, mmap_mode="r") if f.exists() else None
        self.ext, self.rG, self.rbs, self.pG, self.pbs = lm["extent"], lm["rG"], lm["rbs"], lm["pG"], lm["pbs"]


_PRE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1)]
_layers: OrderedDict = OrderedDict()
_layers_lock = threading.Lock()
_metas: dict = {}


def _get_layer(d: Path, meta: dict, name: str) -> _Layer:
    key = (str(d), meta["tag"], name)
    with _layers_lock:
        L = _layers.get(key)
        if L is not None:
            _layers.move_to_end(key)
            return L
    L = _Layer(d / name, meta["layers"][name])
    with _layers_lock:
        _layers[key] = L
        while len(_layers) > 48:
            _layers.popitem(last=False)
    return L


def _ranges(ofs, G, bs, ext, q) -> list[tuple[int, int]]:
    """Index ranges of the bucket grid that may hold shapes intersecting box q."""
    i0 = max(0, int(math.floor((q[0] - ext[0]) / bs)) - 1)
    i1 = min(G - 1, int(math.floor((q[2] - ext[0]) / bs)))
    j0 = max(0, int(math.floor((q[1] - ext[1]) / bs)) - 1)
    j1 = min(G - 1, int(math.floor((q[3] - ext[1]) / bs)))
    out: list[list[int]] = []
    if i0 <= i1 and j0 <= j1:
        rows = np.arange(j0, j1 + 1) * G
        for s, e in zip(ofs[rows + i0].tolist(), ofs[rows + i1 + 1].tolist()):
            if e > s:
                if out and out[-1][1] == s:
                    out[-1][1] = e
                else:
                    out.append([s, e])
    s, e = int(ofs[G * G]), int(ofs[G * G + 1])
    if e > s:
        if out and out[-1][1] == s:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def _take(arr, rng) -> np.ndarray:
    if not rng:
        return np.zeros((0,) + arr.shape[1:], arr.dtype)
    if len(rng) == 1:
        return np.asarray(arr[rng[0][0]:rng[0][1]])
    return np.concatenate([arr[a:b] for a, b in rng])


# ------------------------------------------------------------------ rasterisation
_PAD = 3                           # coverage is computed with a margin (no tile seams)
_N = TILE + 2 * _PAD


def _coverage_rects(r: np.ndarray, w: np.ndarray | None, q, p: float, cov: np.ndarray) -> None:
    """Add the area coverage (0..1 per pixel, may exceed 1 where shapes overlap) of boxes
    r [N,4] (um) weighted by w (or 1) to cov [_N, _N]: the tile q (row 0 = top) with a
    margin of _PAD pixels on every side."""
    if not len(r):
        return
    r = r.astype(np.float64)
    u0 = np.clip((r[:, 0] - q[0]) / p + _PAD, 0, _N)
    u1 = np.clip((r[:, 2] - q[0]) / p + _PAD, 0, _N)
    v0 = np.clip((q[3] - r[:, 3]) / p + _PAD, 0, _N)
    v1 = np.clip((q[3] - r[:, 1]) / p + _PAD, 0, _N)
    ok = (u1 > u0) & (v1 > v0)
    if not ok.all():
        u0, u1, v0, v1 = u0[ok], u1[ok], v0[ok], v1[ok]
        w = w[ok] if w is not None else None
    if not len(u0):
        return
    if len(u0) > _EXACT_MAX:
        # sub-pixel shapes: their area, spread bilinearly around the centre (a tent filter:
        # regular arrays of contacts and rows much finer than a pixel do not alias)
        small = ((u1 - u0) < 1) & ((v1 - v0) < 1)
        if small.any():
            a = (u1[small] - u0[small]) * (v1[small] - v0[small])
            if w is not None:
                a = a * w[small]
            cu = (u0[small] + u1[small]) * 0.5 - 0.5
            cv = (v0[small] + v1[small]) * 0.5 - 0.5
            iu, iv = np.floor(cu), np.floor(cv)
            fu, fv = cu - iu, cv - iv
            iu, iv = iu.astype(np.int64) + 1, iv.astype(np.int64) + 1     # +1: room for -1
            M = _N + 2
            idx = np.concatenate([iv * M + iu, iv * M + iu + 1, (iv + 1) * M + iu, (iv + 1) * M + iu + 1])
            wt = np.concatenate([a * (1 - fu) * (1 - fv), a * fu * (1 - fv), a * (1 - fu) * fv, a * fu * fv])
            cov += np.bincount(idx, wt, M * M).reshape(M, M)[1:-1, 1:-1]
            big = ~small
            u0, u1, v0, v1 = u0[big], u1[big], v0[big], v1[big]
            w = w[big] if w is not None else None
        if not len(u0):
            return
    # exact coverage, separable: 1-D difference entries (index, weight) along each axis,
    # their outer products accumulated in a 2-D difference array, then integrated
    W = _N + 2

    def prof(a, b):
        ka, kb = np.floor(a), np.floor(b)
        fa, fb = a - ka, b - kb
        ka, kb = ka.astype(np.int64), kb.astype(np.int64)
        return (np.stack([ka, ka + 1, kb, kb + 1], 1),
                np.stack([1 - fa, fa, fb - 1, -fb], 1))
    xi, xw = prof(u0, u1)
    yi, yw = prof(v0, v1)
    idx = (yi[:, :, None] * W + xi[:, None, :]).ravel()
    wt = (yw[:, :, None] * xw[:, None, :])
    if w is not None:
        wt = wt * w[:, None, None]
    d = np.bincount(idx, wt.ravel(), W * W).reshape(W, W)
    cov += d.cumsum(0).cumsum(1)[:_N, :_N]


def _draw_polys(L: _Layer, sel: np.ndarray, q, p: float) -> np.ndarray:
    """Coverage [_N, _N] of the selected polygons, drawn at 4x supersampling."""
    from PIL import Image, ImageDraw
    ss = 4
    im = Image.new("L", (_N * ss, _N * ss), 0)
    dr = ImageDraw.Draw(im)
    k = ss / p
    pofs = L.pofs
    for i in sel.tolist():
        pts = np.asarray(L.ppts[pofs[i]:pofs[i + 1]], np.float64)
        xy = np.empty_like(pts)
        xy[:, 0] = (pts[:, 0] - q[0]) * k + _PAD * ss
        xy[:, 1] = (q[3] - pts[:, 1]) * k + _PAD * ss
        dr.polygon(xy.ravel().tolist(), fill=255)
    return np.asarray(im.reduce(ss), np.float64) / 255.0


def _blur_sigma(p: float) -> float:
    """Gaussian sigma (px) of the low-pass at a level of p um per pixel: none while
    single shapes are resolved, up to ~1 px when a pixel spans many cells."""
    if p < 0.12:
        return 0.0
    return float(min(1.0, 0.45 + 0.22 * math.log2(p / 0.12)))


def _sep_blur(cov: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Separable blur of the padded [_N, _N] coverage, cropped to [TILE, TILE]."""
    n = len(k)
    rows = sum(k[i] * cov[i:i + TILE, :] for i in range(n))                 # [TILE, _N]
    return sum(k[i] * rows[:, i:i + TILE] for i in range(n))


def _tile_box(meta: dict, z: int, x: int, y: int):
    ext, S = meta["extent_um"], meta["size_um"]
    T = S / (1 << z)
    x0, y1 = ext[0] + x * T, ext[3] - y * T
    return (x0, y1 - T, x0 + T, y1), T / TILE


def coverage(d: Path, meta: dict, layer: str, z: int, x: int, y: int) -> np.ndarray:
    """Coverage [TILE, TILE] in 0..1 of one layer in tile (z, x, y)."""
    L = _get_layer(d, meta, layer)
    q, p = _tile_box(meta, z, x, y)
    g = _PAD * p
    qq = (q[0] - g, q[1] - g, q[2] + g, q[3] + g)          # tile plus margin
    cov = np.zeros((_N, _N))
    # rectangles
    r = _take(L.rects, _ranges(L.rofs, L.rG, L.rbs, L.ext, qq))
    if len(r):
        m = (r[:, 0] < qq[2]) & (r[:, 2] > qq[0]) & (r[:, 1] < qq[3]) & (r[:, 3] > qq[1])
        r = r[m]
        for k in range(0, len(r), 500_000):              # bounded temporaries on whole-die tiles
            _coverage_rects(r[k:k + 500_000], None, q, p, cov)
    # non-rectangular polygons
    if len(L.parea):
        rng = _ranges(L.pbofs, L.pG, L.pbs, L.ext, qq)
        if rng:
            idx = np.concatenate([np.arange(a, b) for a, b in rng])
            b = np.asarray(L.pbox[idx])
            m = (b[:, 0] < qq[2]) & (b[:, 2] > qq[0]) & (b[:, 1] < qq[3]) & (b[:, 3] > qq[1])
            idx, b = idx[m], b[m]
            if len(idx):
                if p <= _POLY_PX_UM and len(idx) <= _POLY_MAX:
                    cov += _draw_polys(L, idx, q, p)
                else:
                    ba = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-12)
                    _coverage_rects(b, np.asarray(L.parea[idx], np.float64) / ba, q, p, cov)
    sigma = _blur_sigma(p)
    if sigma > 0:            # coarse levels: density, low-passed like an optical photograph
        x = np.arange(-_PAD, _PAD + 1)
        k = np.exp(-x * x / (2 * sigma * sigma))
        k /= k.sum()
        cov = _sep_blur(np.minimum(cov, 1.0), k)
    else:
        cov = cov[_PAD:_PAD + TILE, _PAD:_PAD + TILE]
    return np.clip(cov, 0.0, 1.0)


def _png(alpha: np.ndarray, color: str) -> bytes:
    """Palette PNG: one RGB colour, 256 alpha levels (tRNS) -> 1 byte per pixel."""
    from PIL import Image
    im = Image.frombytes("P", (alpha.shape[1], alpha.shape[0]), alpha.tobytes())
    rgb = bytes(int(color[i:i + 2], 16) for i in (1, 3, 5))
    im.putpalette(rgb * 256)
    buf = io.BytesIO()
    im.save(buf, "PNG", transparency=bytes(range(256)), compress_level=3)
    return buf.getvalue()


_EMPTY: bytes | None = None


def empty_png() -> bytes:
    global _EMPTY
    if _EMPTY is None:
        _EMPTY = _png(np.zeros((TILE, TILE), np.uint8), "#000000")
    return _EMPTY


class _LRU:
    def __init__(self, cap_bytes: int):
        self.cap, self.size, self.d, self.lock = cap_bytes, 0, OrderedDict(), threading.Lock()

    def get(self, k):
        with self.lock:
            v = self.d.get(k)
            if v is not None:
                self.d.move_to_end(k)
            return v

    def put(self, k, v: bytes) -> None:
        with self.lock:
            if k in self.d:
                return
            self.d[k] = v
            self.size += len(v)
            while self.size > self.cap and self.d:
                _k, old = self.d.popitem(last=False)
                self.size -= len(old)


_tiles = _LRU(64 << 20)


def _load_meta(d: Path) -> dict | None:
    f = d / "meta.json"
    try:
        mt = f.stat().st_mtime
    except OSError:
        return None
    c = _metas.get(str(d))
    if c and c[0] == mt:
        return c[1]
    m = _meta(d)
    _metas[str(d)] = (mt, m)
    return m


_alphas = _LRU(96 << 20)          # uint8 coverage per (layer, tile): re-composited cheaply


def _alpha(d: Path, meta: dict, layer: str, z: int, x: int, y: int) -> np.ndarray:
    key = (str(d), meta["tag"], layer, z, x, y)
    a = _alphas.get(key)
    if a is not None:
        return a
    L = _get_layer(d, meta, layer)
    if L.pre is not None and (z, x, y) in _PRE:
        a = np.array(L.pre[_PRE.index((z, x, y))])
    else:
        a = np.rint(coverage(d, meta, layer, z, x, y) * 255).astype(np.uint8)
    tone = meta["layers"][layer].get("tone")
    t = _lod_t(_tile_box(meta, z, x, y)[1])
    if tone and t > 0 and a.any():
        # coarse levels: stretch the density so its variation (blocks, channels,
        # congestion) spans the full range instead of a uniform tint
        lut = np.clip(np.arange(256) / 255.0 / tone[0], 0, 1) ** tone[1]
        lut = (1 - t) * np.arange(256) / 255.0 + t * lut
        a = np.rint(lut * 255).astype(np.uint8)[a]
    _alphas.put(key, a)
    return a


def _lod_t(p: float) -> float:
    return min(1.0, max(0.0, math.log2(max(p, 1e-9) / LOD_UM[0]) / math.log2(LOD_UM[1] / LOD_UM[0])))


def opacity(name: str, p: float) -> float:
    """Opacity of a layer in the stacked view at p um per pixel (see COARSE)."""
    return PALETTE[name][2] * (1 + (COARSE[_ROLE[name]] - 1) * _lod_t(p))


def _rgb(color: str) -> np.ndarray:
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


def tile(root: Path, run: Path, layer: str, z: int, x: int, y: int, theme: str = "dark") -> bytes | None:
    """PNG (palette + alpha) of one layer in a tile, or None while the cache is not built."""
    d = cache_dir(root, run)
    meta = _load_meta(d)
    if meta is None:
        return None
    key = (str(d), meta["tag"], layer, z, x, y, theme)
    b = _tiles.get(key)
    if b is not None:
        return b
    a = _alpha(d, meta, layer, z, x, y)
    b = _png(a, PALETTE[layer][1 if theme == "light" else 0]) if a.any() else empty_png()
    _tiles.put(key, b)
    return b


def composite(root: Path, run: Path, layers: list[str], z: int, x: int, y: int,
              theme: str = "dark") -> bytes | None:
    """Opaque RGB PNG of the given layers stacked bottom-up (each with its palette colour
    and default opacity) over the theme's background: the flat view needs one image per
    tile position instead of one per layer."""
    d = cache_dir(root, run)
    meta = _load_meta(d)
    if meta is None:
        return None
    want = [n for n in LAYER_NAMES if n in set(layers)]
    key = (str(d), meta["tag"], "+".join(want), z, x, y, theme)
    b = _tiles.get(key)
    if b is not None:
        return b
    k = 1 if theme == "light" else 0
    out = np.empty((TILE, TILE, 3), np.float32)
    out[:] = _rgb(BACKGROUND[theme])
    p = _tile_box(meta, z, x, y)[1]
    for n in want:
        a = _alpha(d, meta, n, z, x, y)
        if not a.any():
            continue
        af = a.astype(np.float32) * (opacity(n, p) / 255.0)
        out += (_rgb(PALETTE[n][k]) - out) * af[..., None]
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.rint(out).astype(np.uint8), "RGB").save(buf, "PNG", compress_level=1)
    b = buf.getvalue()
    _tiles.put(key, b)
    return b


def _render(fn, *args):
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                from concurrent.futures import ThreadPoolExecutor
                _pool = ThreadPoolExecutor(_RENDER_THREADS, thread_name_prefix="silicon-tile")
    return _pool.submit(fn, *args).result()


# ------------------------------------------------------------------ HTTP glue
_JSON = "application/json"


def handle(root: Path, what: str, q: dict) -> tuple[int, bytes, str, dict]:
    """(status, body, content type, extra headers) for /api/silicon/{geom,tile}.

    tile: run, z, x, y, theme=dark|light and either layer=<name> (PNG with alpha in the
    layer's colour) or layers=<name,name,...> (opaque composite over the background)."""
    nostore = {"Cache-Control": "no-store"}
    root = Path(root).resolve()
    run = resolve_run(root, q.get("run", ""))
    if run is None:
        return 400, b'{"error": "no such run"}', _JSON, nostore
    if what == "geom":
        return 200, json.dumps(geom(root, run)).encode(), _JSON, nostore
    if what != "tile":
        return 404, b'{"error": "unknown"}', _JSON, nostore
    if "layers" in q:
        names = [n for n in q["layers"].split(",") if n]
        if not names or any(n not in PALETTE for n in names):
            return 400, b'{"error": "unknown layer"}', _JSON, nostore
    elif q.get("layer", "") not in PALETTE:
        return 400, b'{"error": "unknown layer"}', _JSON, nostore
    try:
        z, x, y = int(q.get("z", "")), int(q.get("x", "")), int(q.get("y", ""))
    except ValueError:
        return 400, b'{"error": "z, x, y must be integers"}', _JSON, nostore
    meta = _load_meta(cache_dir(root, run))
    if meta is None or not _fresh(meta, run):
        return 409, b'{"error": "not preprocessed"}', _JSON, nostore
    if not (0 <= z <= meta["max_zoom"] and 0 <= x < (1 << z) and 0 <= y < (1 << z)):
        return 400, b'{"error": "tile out of range"}', _JSON, nostore
    theme = "light" if q.get("theme") == "light" else "dark"
    hdr = {"Cache-Control": "public, max-age=604800"}
    if "layers" in q:
        return 200, _render(composite, root, run, names, z, x, y, theme), "image/png", hdr
    b = _render(tile, root, run, q["layer"], z, x, y, theme)
    if b is empty_png():
        hdr["X-Tile-Empty"] = "1"
    return 200, b, "image/png", hdr
