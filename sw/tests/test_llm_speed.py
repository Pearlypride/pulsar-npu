# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 22 (ADR-0032): the profile of a token and the what-if switches of the cycle model.

- the switches change nothing unless they are given;
- the reordered program is the same instructions, every LOAD before the step that uses it;
- the committed report splits exactly the cycles measured on the card.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from pulsar.isa.encoding import Buf, Gemm, Load, Queue, Sub, Sync, Vec, End
from pulsar.perf.tfm import vec_cycles

ROOT = Path(__file__).resolve().parents[2]


def _mod():
    name = "bench_llm_speed"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "benchmarks" / "llm_speed.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return sys.modules[name]


def test_vec_whatif_is_off_by_default():
    shape = dict(d=288, heads=6, hd=48, ctx=256)
    for v in (Vec(Sub.ARGMAX, n=48), Vec(Sub.ATTN, n=288), Vec(Sub.NORM, n=288), Vec(Sub.RQ, n=288)):
        assert vec_cycles(v, **shape) == vec_cycles(v, **shape, whatif={}) == vec_cycles(v, **shape, whatif=None)
    assert vec_cycles(Vec(Sub.ARGMAX, n=48), **shape, whatif={"argmax_lanes": 16}) == 6 + 1 + 3 + 24 + 1
    wide = vec_cycles(Vec(Sub.ATTN, n=288), **shape, whatif={"kv_wide": True})
    assert vec_cycles(Vec(Sub.ATTN, n=288), **shape) - wide == 6 * 2 * (256 * 3 - 256)


def test_reorder_keeps_the_instructions():
    m = _mod()
    prog = []
    for k in range(5):
        if k >= 2:
            prog.append(Sync(Queue.DMA, wait=True, chan=1))
        prog += [Load(Buf.W, 0, 4096 * k, seg_rows=8), Sync(Queue.DMA, signal=True, chan=2),
                 Sync(Queue.COMPUTE, wait=True, chan=2), Gemm(w_addr=0, a_base=0, acc_addr=k, m=1),
                 Sync(Queue.COMPUTE, signal=True, chan=1)]
    prog.append(End())
    st = m.steps(prog)
    assert len(st) == 5 and all(len(c) == 3 for _, c in st)
    out = m.reorder(prog)
    assert sorted(map(repr, out)) == sorted(map(repr, prog)) and isinstance(out[-1], End)
    loads = [i for i, x in enumerate(out) if isinstance(x, Load)]
    gemms = [i for i, x in enumerate(out) if isinstance(x, Gemm)]
    assert all(loads[k] < gemms[k] for k in range(5))            # a step's LOAD before its GEMM
    assert all(loads[k + 1] < gemms[k] for k in range(4))        # and the next step's LOAD too
    w = m.wide(prog, 4)
    assert [x.seg_rows for x in w if isinstance(x, Load)] == [2] * 5


def test_report_splits_the_measured_token():
    p = ROOT / "benchmarks" / "results" / "llm_speed.json"
    if not p.exists():
        pytest.skip("benchmarks/llm_speed.py has not run")
    r = json.loads(p.read_text())
    hw = json.loads((ROOT / "benchmarks" / "results" / "f2_llm.json").read_text())
    assert str(r["measured_cycles_s4"]) in json.dumps(hw)
    assert r["profile"]["cycles"] == r["measured_cycles_s4"] == r["variants"]["baseline"]["counters"]["cycles"]
    assert sum(r["profile"]["categories"].values()) == r["profile"]["cycles"]
    assert r["variants"]["baseline"]["kind"] == r["variants"]["reorder"]["kind"] == "simulation"
    assert all(v["kind"] == "estimate" for k, v in r["variants"].items() if k not in ("baseline", "reorder"))
    assert r["n32"]["kind"] == "estimate"
