# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 20: the voice-over text takes its numbers from numbers.json, the word error rate used to
choose takes treats digits and words alike, and the chosen takes fit their scenes."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytest.importorskip("num2words")
_spec = importlib.util.spec_from_file_location("voice_script", ROOT / "media" / "video" / "voice" / "script.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def test_no_number_typed_in_the_text():
    for lang, scenes in S.TEXT.items():
        for scene, variants in scenes.items():
            for t in variants:
                bare = re.sub(r"\{[^}]+\}", "", t).replace("DDR4", "")
                assert not re.search(r"\d", bare), f"{lang} {scene}: a number typed by hand: {t}"


def test_numbers_come_from_numbers_json():
    v = S.numbers()
    ls = {x["id"]: x for x in S.lines(v)}
    assert f"{v['sram_cycles']:,}" in ls["en_slow_v0"]["shown"]
    assert "one million, seven hundred forty-one thousand, five hundred seventy-three" in ls["en_slow_v0"]["spoken"]
    assert "один миллион семьсот сорок одна тысяча пятьсот семьдесят три такта" in ls["ru_slow_v0"]["spoken"]
    assert f"{v['gpu_batched_changed']} of {v['gpu_batched_runs']}" in ls["en_gpu_v0"]["shown"]
    assert "в шестидесяти шести из восьмидесяти восьми" in ls["ru_gpu_v0"]["spoken"]


def test_word_error_rate():
    assert S.wer("Every word takes exactly one million, seven hundred forty-one thousand cycles.",
                 "Every word takes exactly 1,741,000 cycles", "en") == 0.0
    assert S.wer("Через внешнюю память текст тот же.", "через внешнюю память текст тот же", "ru") == 0.0
    assert S.wer("Пульсар открыт.", "PULSAR открыт", "ru") == 0.0
    assert S.wer("a b c d", "a x c d", "en") == 0.25
    assert [S._plural_ru(n, ["такт", "такта", "тактов"]) for n in (1, 3, 5, 11, 21, 1741573)] == \
        ["такт", "такта", "тактов", "тактов", "такт", "такта"]


def test_chosen_takes_fit_their_scenes():
    sel = S.TAKES / "selection.json"
    if not sel.exists():
        pytest.skip("no takes chosen yet")
    d = json.loads(sel.read_text())
    sc = S.scenes()
    for c in d["chosen"]:
        s = sc[c["scene"]]
        assert [s["start"], s["end"]] == c["window"]
        assert c["tempo"] <= S.MAX_TEMPO
        assert c["seconds"] / c["tempo"] <= s["end"] - s["start"] - S.LEAD - S.TAIL + 1e-6
    assert {(c["lang"], c["scene"]) for c in d["chosen"]} == {(lang, s) for lang in S.TEXT for s in S.TEXT[lang]}


def test_readme_lists_the_chosen_takes():
    sums = S.TAKES / "SHA256SUMS"
    if not sums.exists():
        pytest.skip("no takes chosen yet")
    for readme in ("README.md", "README.ru.md"):
        text = (ROOT / "media" / "video" / readme).read_text()
        for line in sums.read_text().splitlines():
            h, name = line.split()
            assert f"| `{name}` | `{h}` |" in text, f"{readme}: {name} not listed with its sha256"


def test_chosen_takes_match_their_hashes():
    import hashlib
    sums = S.TAKES / "SHA256SUMS"
    if not sums.exists():
        pytest.skip("no takes chosen yet")
    for line in sums.read_text().splitlines():
        h, name = line.split()
        assert hashlib.sha256((S.TAKES / name).read_bytes()).hexdigest() == h, name
