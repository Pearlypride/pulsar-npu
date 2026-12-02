# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Imagenette: a freely downloadable 10-class subset of ImageNet (fast.ai,
https://github.com/fastai/imagenette), used to measure a real top-1 for ResNet-18.

The 10 classes are ImageNet classes, so the ImageNet-pretrained network is evaluated as
it is: the label of an image is the ImageNet index of its class. Top-1 here is over the
1000 ImageNet outputs on images of these 10 classes only — a real accuracy, but of a
subset; it is not the ImageNet-1k validation accuracy.

Preprocessing is the standard one of the pretrained weights: shorter side to 256
(bilinear), center crop 224, ImageNet mean / std.
"""
from __future__ import annotations

import os
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
DIR = Path(os.environ.get("PULSAR_IMAGENETTE", ROOT / "benchmarks" / "data" / "imagenette2-320"))
# WordNet id -> ImageNet-1k class index
CLASSES = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491,
           "n03028079": 497, "n03394916": 566, "n03417042": 569, "n03425413": 571,
           "n03445777": 574, "n03888257": 701}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def ensure() -> Path:
    """Download and unpack the dataset (about 340 MB) if it is not there."""
    if (DIR / "val").is_dir():
        return DIR
    DIR.parent.mkdir(parents=True, exist_ok=True)
    tgz = DIR.parent / "imagenette2-320.tgz"
    if not tgz.exists():
        print(f"downloading {URL}", flush=True)
        urllib.request.urlretrieve(URL, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(DIR.parent, filter="data")
    tgz.unlink()
    return DIR


def files(split: str) -> list[tuple[Path, int]]:
    """(file, ImageNet label) of a split ("train" | "val"), in sorted order."""
    out = []
    for wnid, idx in sorted(CLASSES.items()):
        out += [(f, idx) for f in sorted((DIR / split / wnid).glob("*.JPEG"))]
    return out


def per_class(split: str, start: int, count: int) -> list[tuple[Path, int]]:
    """Images start .. start+count-1 of every class (sorted file order)."""
    out = []
    for wnid, idx in sorted(CLASSES.items()):
        out += [(f, idx) for f in sorted((DIR / split / wnid).glob("*.JPEG"))[start:start + count]]
    return out


def load(path: Path) -> np.ndarray:
    """One image as the network input: float32 [3, 224, 224], normalized."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BILINEAR)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    x = np.asarray(im.crop((left, top, left + 224, top + 224)), np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)
