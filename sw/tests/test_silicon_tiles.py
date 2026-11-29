# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Silicon deep zoom: GDS -> per-layer numpy cache -> 256 px tiles re-rendered from
geometry at every zoom level (pulsar.lab.silicon_tiles)."""
import io
import json

import gdstk
import numpy as np
import pytest
from PIL import Image

from pulsar.lab import silicon_tiles as St

RUN = "asic/demo/runs/RUN_1"


@pytest.fixture()
def root(tmp_path):
    lib = gdstk.Library()
    cell = gdstk.Cell("CELLA")                      # a sub-cell, referenced twice (flattening)
    cell.add(gdstk.rectangle((0, 0), (2, 1), layer=68, datatype=20))
    top = gdstk.Cell("top")
    top.add(gdstk.Reference(cell, (10, 10)), gdstk.Reference(cell, (20, 30), rotation=np.pi))
    top.add(gdstk.rectangle((0, 0), (40, 0.5), layer=68, datatype=20))    # long wire ("big")
    # L-shape on poly: 10 x 10 box with the upper-right 5 x 5 quadrant missing
    top.add(gdstk.Polygon([(25, 5), (35, 5), (35, 10), (30, 10), (30, 15), (25, 15)], layer=66, datatype=20))
    top.add(gdstk.rectangle((1, 35), (3, 40), layer=66, datatype=20))
    lib.add(cell, top)
    run = tmp_path / RUN
    (run / "final" / "gds").mkdir(parents=True)
    lib.write_gds(str(run / "final" / "gds" / "demo.gds"))
    return tmp_path


def _rgba(b: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(b))
    assert im.size == (256, 256)
    return np.asarray(im.convert("RGBA"))


def _alpha_at(meta, a, z, x, y, px, py):
    """Alpha of tile (z, x, y) at the die point (px, py) um."""
    q, p = St._tile_box(meta, z, x, y)
    return a[int((q[3] - py) / p), int((px - q[0]) / p), 3]


def test_preprocess_and_tiles(root):
    run = St.resolve_run(root, RUN)
    out = St.preprocess(root, run)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["layers"]["met1"]["rects"] == 3 and meta["layers"]["poly"] == {**meta["layers"]["poly"],
                                                                              "rects": 1, "polys": 1}
    assert meta["extent_um"] == pytest.approx([0, 0, 40, 40])
    g = St.geom(root, run)
    assert g["ready"] and g["max_zoom"] >= 4 and g["tile_px"] == 256
    assert {L["name"]: L["count"] for L in g["layers"]}["met1"] == 3
    assert all(L["color"].startswith("#") for L in g["layers"])

    # z = 0: the whole die in one tile
    code, b, ctype, hdr = St.handle(root, "tile", {"run": RUN, "layer": "met1", "z": "0", "x": "0", "y": "0"})
    assert code == 200 and ctype == "image/png" and "max-age" in hdr["Cache-Control"]
    a = _rgba(b)
    assert _alpha_at(meta, a, 0, 0, 0, 20, 0.25) > 200           # the long wire
    assert _alpha_at(meta, a, 0, 0, 0, 11, 10.5) > 100           # the referenced cell at (10, 10)
    assert _alpha_at(meta, a, 0, 0, 0, 19, 29.5) > 100           # ... and the rotated one
    assert _alpha_at(meta, a, 0, 0, 0, 30, 20) == 0               # nothing there
    assert a[..., 3].mean() < 20

    # deep zoom on the L-shape: filled arm vs empty notch
    z = 4                                                           # tile side 2.5 um
    T = 40 / 16
    for (px, py), want in (((26, 6), True), ((33, 7), True), ((27, 13), True), ((33, 13), False)):
        x, y = int(px // T), int((40 - py) // T)
        code, b, _ct, _cc = St.handle(root, "tile", {"run": RUN, "layer": "poly", "z": str(z), "x": str(x), "y": str(y)})
        a = _rgba(b)
        v = _alpha_at(meta, a, z, x, y, px, py)
        assert (v == 255) if want else (v == 0), (px, py, v)
    # the notch's edges are sharp: 0.1 um on either side at ~10 nm per pixel
    for (px, py), want in (((29.9, 10.5), 255), ((30.1, 10.5), 0), ((30.5, 9.9), 255), ((30.5, 10.1), 0)):
        x, y = int(px // T), int((40 - py) // T)
        a = _rgba(St.handle(root, "tile", {"run": RUN, "layer": "poly", "z": str(z), "x": str(x), "y": str(y)})[1])
        assert _alpha_at(meta, a, z, x, y, px, py) == want, (px, py)

    # a rectangle at deep zoom: exact edges, partial coverage on the boundary pixel only
    z = St.geom(root, run)["max_zoom"]
    x, y = int(2.0 / (40 / (1 << z))), int((40 - 37.0) / (40 / (1 << z)))
    a = _rgba(St.handle(root, "tile", {"run": RUN, "layer": "poly", "z": str(z), "x": str(x), "y": str(y)})[1])
    col = a[128, :, 3]
    q, p = St._tile_box(meta, z, x, y)
    edge = int((3.0 - q[0]) / p)
    assert (col[:edge - 1] == 255).all() and (col[edge + 1:] == 0).all()

    # empty tile
    code, b, _ct, hdr = St.handle(root, "tile", {"run": RUN, "layer": "met5", "z": "0", "x": "0", "y": "0"})
    assert code == 200 and (_rgba(b)[..., 3] == 0).all() and hdr.get("X-Tile-Empty") == "1"

    # composite of several layers: opaque, background where nothing is, layer colour on shapes
    code, b, _ct, _h = St.handle(root, "tile", {"run": RUN, "layers": "met1,poly", "z": "0", "x": "0", "y": "0",
                                                "theme": "light"})
    a = _rgba(b)
    assert code == 200 and (a[..., 3] == 255).all()
    q, p = St._tile_box(meta, 0, 0, 0)
    bg = [int(St.BACKGROUND["light"][i:i + 2], 16) for i in (1, 3, 5)]
    assert list(a[int((q[3] - 20) / p), int((30 - q[0]) / p), :3]) == bg
    assert list(a[int((q[3] - 0.25) / p), int((20 - q[0]) / p), :3]) != bg


def test_invalid_params(root):
    St.preprocess(root, St.resolve_run(root, RUN))
    ok = {"run": RUN, "layer": "met1", "z": "1", "x": "1", "y": "0"}
    assert St.handle(root, "tile", ok)[0] == 200
    for bad in ({"run": "../etc"}, {"run": "asic/../sw"}, {"run": "asic/nope"}, {"layer": "met9"},
                {"layer": ""}, {"layers": "met1,met9"}, {"layers": ""}, {"z": "a"}, {"z": "-1"}, {"z": "99"}, {"x": "2"}, {"y": "-1"}, {"x": "1.5"}):
        code, body, ctype, _cc = St.handle(root, "tile", {**ok, **bad})
        assert code == 400 and ctype == "application/json", bad
    assert St.handle(root, "geom", {"run": "/etc"})[0] == 400


def test_geom_starts_background_preprocessing(root, monkeypatch):
    run = St.resolve_run(root, RUN)
    g = St.geom(root, run)
    assert not g["ready"] and "progress" in g
    for t in [th for th in __import__("threading").enumerate() if th.name == "silicon-preprocess"]:
        t.join(10)
    assert St.geom(root, run)["ready"]
