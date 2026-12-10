# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Stage 11: the integer reference of a Llama-family decoder (pulsar.llm) on a small random
model — no download. Exact integer arithmetic, determinism, agreement with the float model
when the formats are wide, GPTQ in the sequential mode."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pulsar.llm import build as B
from pulsar.llm import intref as I
from pulsar.llm import model as M

CFG = M.Config(d=32, layers=2, heads=4, kv_heads=2, ffn=64, vocab=96, rope_theta=100.0)
WIDE = {**{k: 16 for k in I.BITS}, "res": 32, "p": 16}


@pytest.fixture(scope="module")
def setup():
    m = M.random_model(CFG, seed=1)
    rng = np.random.default_rng(2)
    wins = [rng.integers(0, CFG.vocab, 24) for _ in range(12)]
    return m, B.Calib(m, wins, rows=8), wins


def test_isqrt_and_shift_are_exact():
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.integers(0, 1 << 61, 2000), np.arange(70),
                        np.array([(1 << 30) ** 2 - 1, (1 << 30) ** 2, (1 << 30) ** 2 + 1])])
    assert [int(r) for r in I.isqrt(v)] == [math.isqrt(int(x)) for x in v]
    x = np.array([-5, -4, -3, 3, 4, 5, 6])
    assert I.rshift(x, 1).tolist() == [-2, -2, -1, 2, 2, 3, 3]          # round half up
    m, sh = I.fixed([0.3, 1.0, 1234.5])
    assert ((1 << 14) <= m).all() and (m < (1 << 15)).all()
    assert np.allclose(m / 2.0 ** sh, [0.3, 1.0, 1234.5], rtol=1e-4)


def test_blas_products_equal_integer_products(setup, monkeypatch):
    m, cal, wins = setup
    q = B.quantize(m, cal, wins, "INT8", method="round")
    fast = q.logits_acc(wins[0])
    monkeypatch.setattr(I, "_mm", lambda x, lin: x.astype(np.int64) @ lin.w8.T.astype(np.int64))
    assert np.array_equal(fast, q.logits_acc(wins[0]))
    assert fast.dtype == np.int64 and np.abs(fast).max() < 2 ** 31         # an INT32 accumulator


def test_tensor_ranges(setup):
    m, cal, wins = setup
    q = B.quantize(m, cal, wins, "INT8", method="round")
    x = q.embed(wins[0])
    assert np.abs(x).max() < 2 ** 15
    h = q.rmsnorm(x, "0.n1")
    assert h.min() >= -128 and h.max() <= 127
    p = q.softmax(np.random.default_rng(0).integers(-4000, 4000, (4, 24, 24)), *q.att[0][:2])
    assert p.min() >= 0 and p.max() <= 255
    assert (np.triu(p, 1) == 0).all()                                    # causal
    assert np.abs(p.sum(axis=-1) - 256).max() <= 24                      # rows sum to ~1.0


def test_wide_formats_follow_the_float_model(setup):
    m, cal, wins = setup
    q = B.quantize(m, cal, wins, "INT8", method="round", bits=WIDE, alpha=0.0)
    for w in wins[:3]:
        ref, got = M.forward(m, w), q.logits(w)
        # what is left is the INT8 rounding of the weights
        assert np.sqrt(((got - ref) ** 2).mean()) < 0.05 * ref.std()
    # the default formats are coarser but still the same function
    q8 = B.quantize(m, cal, wins, "INT8", method="round")
    ref, got = M.forward(m, wins[0]), q8.logits(wins[0])
    assert np.corrcoef(ref.ravel(), got.ravel())[0, 1] > 0.98


def test_norm_matches_float(setup):
    m, cal, wins = setup
    q = B.quantize(m, cal, wins, "INT8", method="round", bits=WIDE, alpha=0.0)
    x = q.embed(wins[1])
    real = x * q.scales["res_base"] * 2.0 ** q.res_e
    ref = real / np.sqrt((real ** 2).mean(axis=1, keepdims=True)) * m.w["0.norm1"]
    got = q.rmsnorm(x, "0.n1") * q.scales["0.n1"]
    assert np.abs(got - ref).max() < 2e-3 * np.abs(ref).max()


@pytest.mark.parametrize("sequential", [True, False])
def test_gptq_is_deterministic_and_not_worse_than_rounding(setup, sequential):
    m, cal, wins = setup
    a = B.quantize(m, cal, wins, "INT4", method="gptq", sequential=sequential)
    b = B.quantize(m, cal, wins, "INT4", method="gptq", sequential=sequential)
    assert all(np.array_equal(a.lin[k].w8, b.lin[k].w8) for k in a.lin)
    assert np.array_equal(a.logits_acc(wins[0]), b.logits_acc(wins[0]))
    assert a.weight_bits() == 4.0 and set(a.lin) == {"head", *m.linear_names()}
    r = B.quantize(m, cal, wins, "INT4", method="round")
    err = lambda q: float(np.mean([((q.logits(w) - M.forward(m, w)) ** 2).mean() for w in wins]))  # noqa: E731
    assert err(a) < err(r)


def test_mixed_formats(setup):
    m, cal, wins = setup
    fm = {k: ("INT3" if k.endswith((".gate", ".up")) else "INT4") for k in m.linear_names()}
    q = B.quantize(m, cal, wins, fm, method="gptq")                       # "head" missing: INT8
    assert q.lin["head"].fmt == "INT8" and q.lin["1.up"].fmt == "INT3"
    assert 3.0 < q.weight_bits() < 8.0
    assert np.isfinite(q.logits(wins[0])).all()
