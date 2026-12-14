# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 20: every number of the video, as media/video/build.py reads it from the raw evidence,
equals the published summaries made earlier by other code (f2_llm.json, gpu_vs_pulsar.json,
the receipt check), and the hashes of the raw files are checked on the way."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "media" / "video"))

import build as V  # noqa: E402


def _numbers():
    N = V.Numbers()
    D = V.load(N)
    return D, {k: x["value"] for k, x in N.items.items()}


def test_video_numbers_equal_the_summaries():
    D, v = _numbers()
    f2 = json.loads((ROOT / "benchmarks" / "results" / "f2_llm.json").read_text())["series"]
    gv = json.loads((ROOT / "benchmarks" / "results" / "gpu_vs_pulsar.json").read_text())
    # on-chip memory, s5 and s4
    assert v["sram_cycles"] == f2["sram_llm"]["model_cycles"] == 1741573
    assert v["sram_runs"] == 4 * 255
    assert abs(v["sram_ms"] - f2["sram_llm"]["ms_per_token"]) < 1e-6
    assert v["s4_sram_tokens"] == sum(f2[k]["token_runs"] for k in ("sram_llm", "sram_llm_repeat", "sram_llm_again"))
    assert v["s4_sram_distinct"] == 1
    assert v["s4_passes"] == sum(f2[k]["prompts"] * f2[k]["repeats"] for k in f2) == 192
    assert v["s4_changed"] == sum(f2[k]["wrong"] for k in f2) == 0
    # DDR4 of s5 lies inside the range measured in s4
    assert gv["pulsar"]["series"]["ddr4"]["cycles_min"] <= v["ddr_min"] <= v["ddr_max"] <= \
        gv["pulsar"]["series"]["ddr4"]["cycles_max"]
    assert v["ddr_same_tokens"] == v["ddr_total_tokens"]
    # GPU: bf16 batched runs whose text changed, from the groups of the comparison
    bf = [g for g in gv["gpu"]["modes"]["bf16"]["groups"] if g["batch"] > 1]
    assert v["gpu_batched_runs"] == sum(g["runs"] for g in bf) == 88
    assert v["gpu_batched_changed"] == sum(g["runs"] - g["tokens_equal"] for g in bf) == 66
    b1l = next(g for g in gv["gpu"]["modes"]["bf16"]["groups"] if g["batch"] == 1 and g["load"])
    assert v["gpu_hist_tokens"] == b1l["step_ms"]["n"]
    assert abs(v["gpu_hist_max"] - b1l["step_ms"]["max"]) < 1e-9
    assert v["gpu"] == gv["gpu"]["name"]
    # the receipt check
    assert v["verify_runs"] == 255
    assert D["cast_ok"]["events"] and "OK" in "".join(s for _, s in D["cast_ok"]["events"])
    assert "REJECTED" in "".join(s for _, s in D["cast_rejected"]["events"])
    # the terminal summary line printed on the card's host equals the counts
    assert "(1 distinct)" in D["done_sram"][0] and "0 differ" in D["done_sram"][0]
    assert f"({v['ddr_distinct']} distinct)" in D["done_ddr"][0]


def test_a_changed_raw_file_stops_the_build(tmp_path):
    src = ROOT / "docs" / "evidence" / "s5"
    (tmp_path / "demo_ddr.json").write_bytes((src / "demo_ddr.json").read_bytes() + b" ")
    (tmp_path / "SHA256SUMS").write_text((src / "SHA256SUMS").read_text())
    try:
        V.checked(tmp_path / "demo_ddr.json", tmp_path / "SHA256SUMS")
    except AssertionError as e:
        assert "SHA-256" in str(e)
    else:
        raise AssertionError("a changed file was accepted")
