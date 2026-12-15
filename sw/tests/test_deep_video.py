# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 21: the video "PULSAR inside" says only what the repository shows.

- every number of the voice-over is a key of numbers.json, recomputed here from the files;
- no digit is typed in a template outside a number key, except the names in script.NAMES;
- every file excerpt on screen equals the lines of that file now (excerpts.json);
- every picture names a source, and every screenshot is one of the masked PNGs of docs/img/aws;
- the subtitles of the built videos are the text of the script, word for word;
- the videos of the release are listed with their SHA-256;
- the short cut says only lines of the script, with their chosen takes, and lasts 60-90 s;
- none of the words the brief forbids is said or shown.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DEEP = ROOT / "media" / "video" / "deep"
OUT = DEEP / "out"


def _load(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return sys.modules[name]


S = _load("deep_script", DEEP / "script.py")
data = _load("deep_data", DEEP / "data.py")

FORBIDDEN = ["мой ИИ-чип", "собственный чип", "революцион", "прорыв", "уникальн", "невероятн", "меняет правила игры",
             "revolutionary", "breakthrough", "unique", "incredible", "game-chang", "game chang"]


@pytest.fixture(scope="module")
def numbers():
    if not (ROOT / "benchmarks" / "results" / "f2_hw" / "s4").exists():
        pytest.skip("the raw files of the card sessions are not here")
    return data.numbers()


def test_numbers_file_is_recomputed(numbers):
    pub = json.loads((OUT / "numbers.json").read_text())
    assert {k: x["value"] for k, x in pub.items()} == {k: x["value"] for k, x in numbers.items()}
    assert {k: x["label"] for k, x in pub.items()} == {k: x["label"] for k, x in numbers.items()}


def test_every_number_is_a_key():
    pub = json.loads((OUT / "numbers.json").read_text())
    names = sorted(S.NAMES, key=len, reverse=True)
    for lid, _, en, ru, _ in S.LINES:
        for t in (en, ru):
            for m in S.TOKEN.finditer(t):
                if m.group(1) in ("n", "p"):
                    assert m.group(2).split(":")[0] in pub, (lid, m.group(0))
            bare = S.TOKEN.sub(lambda m: "" if m.group(1) in "np" else m.group(2).split("|")[0], t)
            for n in names:
                bare = bare.replace(n, "")
            assert not re.search(r"\d", bare), (lid, bare)


def test_excerpts_equal_the_files():
    ex = json.loads((OUT / "excerpts.json").read_text())
    want = set()
    for lid, _, _, _, vis in S.LINES:
        if vis["k"] == "code":
            for p in {vis["path"], vis.get("ru_path") or vis["path"]}:
                want.add((lid, p, vis["a"], vis["b"]))
    assert {(x["line"], x["path"], x["a"], x["b"]) for x in ex} == want
    for x in ex:
        lines = (ROOT / x["path"]).read_text().splitlines()
        assert len(lines) >= x["b"], x
        assert hashlib.sha256("\n".join(lines[x["a"] - 1:x["b"]]).encode()).hexdigest() == x["sha256"], x


def test_pictures_have_sources_and_are_masked():
    readme = (ROOT / "docs" / "img" / "aws" / "README.md").read_text()
    no_source = {"questions", "agenda", "statement", "same", "v20", "final", "bigcounter", "gpubig", "onchip",
                 "exactbound", "blocks", "ladder", "modelcard", "limits", "hostpath", "slack", "cnnruns", "r18hist",
                 "accuracy", "public", "roadmap", "pipeline", "cilog", "code", "image", "images", "cast"}
    for lid, _, _, _, vis in S.LINES:
        k = vis["k"]
        assert k in no_source, (lid, k)
        paths = [vis["path"]] if k in ("code", "image", "cast") else vis.get("paths", [])
        for p in paths:
            assert (ROOT / p).exists(), (lid, p)
            if p.startswith("docs/img/aws/"):
                assert Path(p).name in readme, (lid, p)
                assert not (ROOT / "build" / "aws_raw").exists() or Path(p).suffix == ".png"
        if k not in ("code", "image", "images", "cast", "v20", "same", "questions", "agenda", "statement", "final",
                     "blocks", "ladder", "limits"):
            assert vis.get("src"), (lid, k)


def test_subtitles_are_the_script():
    for lang in ("en", "ru"):
        p = OUT / f"timeline_{lang}.json"
        if not p.exists():
            pytest.skip("the video is not built")
        tl = json.loads(p.read_text())
        shown = {x["id"]: x["shown"] for x in S.lines(json.loads((OUT / "numbers.json").read_text())) if x["lang"] == lang}
        lines = [it for it in tl["items"] if it["kind"] == "line"]
        assert [it["id"] for it in lines] == list(shown)
        for it in lines:
            assert " ".join(s["text"] for s in it["subs"]).split() == shown[it["id"]].split(), it["id"]
            assert it["shown"] == shown[it["id"]]
            ts = [(s["start"], s["end"]) for s in it["subs"]]
            assert all(a < b for a, b in ts) and all(ts[i][1] <= ts[i + 1][0] + 1e-6 for i in range(len(ts) - 1))


def test_release_hashes_listed():
    p = OUT / "SHA256SUMS"
    if not p.exists():
        pytest.skip("the video is not built")
    names = {ln.split()[1] for ln in p.read_text().splitlines() if ln.strip()}
    assert {"pulsar_inside_en.mp4", "pulsar_inside_ru.mp4", "pulsar_inside_en.srt", "pulsar_inside_ru.srt"} <= names
    ch = (OUT / "chapters.txt").read_text()
    assert ch.count("0:00 ") == 2


def test_short_cut_is_the_script():
    sel = {c["line"]: c["file"] for c in json.loads((DEEP / "selection.json").read_text())["chosen"]}
    p = OUT / "short.json"
    if not p.exists():
        pytest.skip("the short cut is not built")
    rep = json.loads(p.read_text())
    assert set(rep) == {f"{f}_{lang}" for f in ("16x9", "9x16") for lang in ("en", "ru")}
    shown = {x["id"]: x["shown"] for x in S.lines(json.loads((OUT / "numbers.json").read_text()))}
    names = {ln.split()[1] for ln in (OUT / "SHA256SUMS").read_text().splitlines() if ln.strip()}
    for key, r in rep.items():
        fmt, lang = key.split("_")
        assert 60 <= r["seconds"] <= 90, key
        assert f"pulsar_inside_short_{fmt}_{lang}.mp4" in names and f"pulsar_inside_short_{lang}.srt" in names
        tl = json.loads((OUT / f"timeline_short_{fmt}_{lang}.json").read_text())
        for it in tl["items"]:
            assert it["take"] == sel[it["id"]], it["id"]          # the take of the full video, no new phrase
            assert it["shown"] == shown[it["id"]]
            assert " ".join(s["text"] for s in it["subs"]).split() == shown[it["id"]].split(), it["id"]
        assert [it["line"] for it in tl["items"]] == r["lines"]


def test_no_forbidden_words():
    pub = json.loads((OUT / "numbers.json").read_text())
    text = " ".join(x["shown"] + " " + x["spoken"] for x in S.lines(pub)).lower()
    for w in FORBIDDEN:
        assert w.lower() not in text, w
