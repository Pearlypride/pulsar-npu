# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""The investor deck (stage 17): every figure written in its strings
(sw/pulsar/lab/static/i18n/investor.js) is recomputed here from benchmarks/results and
docs/evidence, in both languages; both languages have the same keys; the Lab serves
docs/img and nothing outside it."""
import json
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path

from pulsar.lab.server import serve

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "benchmarks" / "results"
I18N = ROOT / "sw" / "pulsar" / "lab" / "static" / "i18n" / "investor.js"


def _dicts():
    """{"ru": {key: text}, "en": {...}} from the register() call."""
    src = I18N.read_text()
    ru, en = src.split("\n  ru: {", 1)[1].split("\n  en: {", 1)
    pair = re.compile(r'"([\w.]+)":\s*"((?:[^"\\]|\\.)*)"')
    return {"ru": dict(pair.findall(ru)), "en": dict(pair.findall(en))}


def _n(v, lang):
    """10016402 -> "10,016,402" (en) / "10 016 402" (ru)."""
    return f"{v:,}" if lang == "en" else f"{v:,}".replace(",", " ")


def _runs():
    """Network runs per (session, network) and wrong outputs over the three F2 sessions."""
    runs, wrong = {}, 0
    for net, v in json.loads((RES / "f2_hw.json").read_text())["networks"].items():
        for s in v["series"].values():
            runs[("s1", net)] = runs.get(("s1", net), 0) + s["runs"]
            wrong += s["wrong_output"]
    series = {}
    for f, sess in (("f2_det", "s2"), ("f2_det16", "s3")):
        for k, s in json.loads((RES / f"{f}.json").read_text())["series"].items():
            runs[(sess, s["net"])] = runs.get((sess, s["net"]), 0) + s["measured"]["runs"]
            wrong += s["wrong_output"]
            series[(sess, k)] = s
    return runs, wrong, series


def test_same_keys_in_both_languages():
    d = _dicts()
    assert d["ru"].keys() == d["en"].keys()
    assert len(d["en"]) > 150


def test_figures_match_the_results():
    d = _dicts()
    runs, wrong, series = _runs()
    total = sum(runs.values())
    mnist = sum(v for (s, n), v in runs.items() if n == "mnist")
    assert wrong == 0 and total == 1_754_515 and mnist == 1_626_229
    # ResNet-18 from on-chip memory (s3): one cycle count over every series
    sram = [s for (sess, k), s in series.items() if sess == "s3" and k.startswith("sram_") and s["net"] == "resnet18"]
    cyc = {s["measured"]["min"] for s in sram} | {s["measured"]["max"] for s in sram}
    n_sram = sum(s["measured"]["runs"] for s in sram)
    ddr = series[("s3", "ddr_resnet18_af4")]["measured"]
    # MNIST INT8 default layout, on-chip, s2
    s2m = [s for (sess, k), s in series.items() if sess == "s2" and k.startswith("sram_") and s["net"] == "mnist"
           and s["wfmt"] == "INT8" and not s["store_groups"] and not s["store_beat"]]
    assert {s["measured"]["min"] for s in s2m} == {s["measured"]["max"] for s in s2m} == {25_212}
    ddr_m = series[("s2", "ddr_mnist")]["measured"]
    for lang, t in d.items():
        ms = lambda v: f"{v:.3f}" if lang == "en" else f"{v:.3f}".replace(".", ",")   # noqa: E731
        assert cyc == {10_016_402} and n_sram == 8_206
        assert _n(8_206, lang) in t["present.inv_resnet.h"] and _n(10_016_402, lang) in t["present.inv_resnet.h"]
        assert t["present.inv_resnet.a.n"].startswith(ms(10_016_402 / 250_000))
        assert t["present.inv_resnet.c.n"] == _n(ddr["distinct"], lang)
        assert ms(ddr["min"] / 250_000) in t["present.inv_resnet.c.l"]
        assert ms(ddr["max"] / 250_000) in t["present.inv_resnet.c.l"]
        assert t["present.inv_mnist.a.n"] == _n(mnist, lang)
        assert t["present.inv_mnist.b.n"] == _n(25_212, lang)
        assert _n(sum(s["measured"]["runs"] for s in s2m), lang) in t["present.inv_mnist.b.l"]
        assert t["present.inv_mnist.c.n"] == _n(ddr_m["distinct"], lang)
        assert ("1.75" if lang == "en" else "1,75") in t["present.inv_mnist.h"]
        assert t["present.inv_stack.eq.n"] == _n(10_016_402, lang)
        assert t["present.inv_compare.pul_sram.med"].startswith(ms(10_016_402 / 250_000))
        assert t["present.inv_compare.pul_ddr.med"].startswith(ms(ddr["median"] / 250_000))
        assert _n(8_206, lang) in t["present.inv_compare.pul_sram.net"]
        assert _n(ddr["runs"], lang) in t["present.inv_compare.pul_ddr.net"]


def test_sessions_match_the_evidence():
    d = _dicts()
    ev = json.loads((ROOT / "docs" / "evidence" / "sessions.json").read_text())
    hashes = {"s1": "SHA256SUMS.published", "s2": "SHA256SUMS.published", "s3": "SHA256SUMS"}
    for s in ev["sessions"]:
        k = s["session"]
        n = sum(1 for line in (RES / "f2_hw" / k / hashes[k]).read_text().splitlines() if line.strip())
        launch, term = s["launch_utc"].rstrip("Z").split("T"), s["terminate_utc"].rstrip("Z").split("T")
        for t in d.values():
            assert t[f"present.inv_evidence.{k}.inst"] == s["instance_id"]
            assert t[f"present.inv_evidence.{k}.afi"] == s["afi"]
            assert t[f"present.inv_evidence.{k}.time"] == f"{launch[0]} {launch[1]} → {term[1]}"
            assert t[f"present.inv_evidence.{k}.hash"].startswith(str(n))
    assert sum(1 for k in hashes for line in (RES / "f2_hw" / k / hashes[k]).read_text().splitlines() if line.strip()) == 52


def test_public_figures_match_the_report():
    """The comparison rows are the ones of benchmarks/REPORT.md (same digits, either separator)."""
    rep = (ROOT / "benchmarks" / "REPORT.md").read_text()
    en = _dicts()["en"]
    for k in ("orin", "nx", "l4"):
        for col in ("med", "tail", "spread"):
            assert en[f"present.inv_compare.{k}.{col}"] in rep, (k, col)
    for v in ("50.9 %", "-0.97", "1.22×", "1.20×"):
        assert v in (RES / "wfmt.md").read_text() + (RES / "llm.md").read_text(), v


def test_lab_serves_docs_img_only(tmp_path):
    img = tmp_path / "docs" / "img"
    img.mkdir(parents=True)
    (img / "a.svg").write_text("<svg/>")
    (tmp_path / "docs" / "secret.txt").write_text("no")
    (img / "notes.txt").write_text("no")
    httpd, _ = serve(tmp_path, port=0, period=5, synth=False)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/docs/img/a.svg")
        assert r.headers["Content-Type"] == "image/svg+xml" and r.read() == b"<svg/>"
        for bad in ("/docs/img/../secret.txt", "/docs/img/%2e%2e/secret.txt", "/docs/img/notes.txt", "/docs/img/none.png"):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}{bad}")
                raise AssertionError(bad)
            except urllib.error.HTTPError as e:
                assert e.code == 404, bad
    finally:
        httpd.shutdown()
