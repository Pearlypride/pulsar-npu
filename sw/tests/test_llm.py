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


def test_weight_grids_with_float_activations(setup):
    """pulsar.llm.grid: weights only, float arithmetic (the stage-11 grid comparison)."""
    from pulsar.llm import grid as G
    m, _, wins = setup
    w = m.w["0.gate"]
    for kind in ("row", "tile-shift", "tile-free", "in-shift", "in-free", "in-asym"):
        g = G.Grid(bits=4, kind=kind, group=16, gptq=False)
        step, zero, lo, hi = G.steps(w, g)
        code = np.rint(G.quantize_weights(w, g) / step + zero)
        assert hi - lo == 15 and code.min() >= lo and code.max() <= hi, kind
    # the shift grids are the row scale times a power of two; a free multiplier is at
    # least as good as the best shift, tile by tile
    row, _, _, _ = G.steps(w, G.Grid(kind="row"))
    sh, _, _, _ = G.steps(w, G.Grid(kind="tile-shift"))
    assert np.allclose(np.log2(row / sh), np.rint(np.log2(row / sh))) and (row / sh).max() <= 16
    err = lambda q: float(np.mean([((M.forward(q, t) - M.forward(m, t)) ** 2).mean() for t in wins[:4]]))  # noqa: E731
    e = {(k, gp): err(G.quantize_float(m, wins, G.Grid(kind=k, group=16, gptq=gp)))
         for k, gp in (("row", False), ("tile-shift", False), ("tile-shift", True), ("in-asym", True))}
    assert e[("tile-shift", True)] < e[("tile-shift", False)] <= e[("row", False)]
    a = G.quantize_float(m, wins, G.Grid(kind="tile-free"), table="float")
    b = G.quantize_float(m, wins, G.Grid(kind="tile-free"), table="float")
    assert np.array_equal(a.w["emb"], m.w["emb"]) and all(np.array_equal(a.w[k], b.w[k]) for k in a.w)
    assert G.Grid(kind="in-asym").extra_bits() == 20 / 128 and G.Grid().extra_bits() == 0


def test_row_scale_without_clipping(setup):
    """row_clip False: every weight row keeps its largest weight (a full-range code)."""
    m, cal, wins = setup
    q = B.quantize(m, cal, wins, "INT4", method="round", row_clip=False)
    w8 = q.lin["0.gate"].w8.astype(np.int64)
    assert (np.abs(w8).max(axis=1) >= 7 * 16).all()               # code +-7 or -8 at the largest shift
    c = B.quantize(m, cal, wins, "INT4", method="round", row_clip=True)   # the stage-9 quantizer
    assert not np.array_equal(c.lin["0.gate"].w8, q.lin["0.gate"].w8)
    d = B.quantize(m, cal, wins, "INT4", method="round")                  # LLM default since stage 12
    assert np.array_equal(d.lin["0.gate"].w8, q.lin["0.gate"].w8)
    assert np.isfinite(B.quantize(m, cal, wins, "INT4", method="gptq", row_clip=False).logits(wins[0])).all()


@pytest.mark.parametrize("group,zp", [(1, True), (2, False)])
def test_affine_formats_on_the_integer_reference(setup, group, zp):
    """Decoder-v2 formats in the LLM path (stage 12): w8 = (code - z) * m inside INT8, the
    side bytes counted in the bits per weight, GPTQ better than rounding."""
    m, cal, wins = setup
    q = B.quantize(m, cal, wins, "AF4", method="gptq", aff_group=group, zp=zp)
    assert q.weight_bits() == pytest.approx(4 + 8 / (group * 16))
    assert all(L.w8.dtype == np.int8 for L in q.lin.values())
    r = B.quantize(m, cal, wins, "AF4", method="round", aff_group=group, zp=zp)
    err = lambda qq: float(np.mean([((qq.logits(w) - M.forward(m, w)) ** 2).mean() for w in wins]))  # noqa: E731
    assert err(q) < err(r)
    q3 = B.quantize(m, cal, wins, "AF3", method="gptq", aff_group=group, zp=zp)
    assert err(q) < err(q3)


def test_llama2c_checkpoint_loader(tmp_path):
    """A llama2.c file read back: the float pass equals a direct pass with llama2.c's own
    rotation of adjacent pairs (the loader permutes q / k rows to this module's layout)."""
    from pulsar.llm import model as M
    rng = np.random.default_rng(3)
    d, f, layers, heads, vocab, seq = 16, 24, 2, 2, 40, 12
    hd = d // heads
    t = {k: rng.normal(0, 0.3, s).astype(np.float32) for k, s in (
        ("emb", (vocab, d)), ("n1", (layers, d)), ("q", (layers, d, d)), ("k", (layers, d, d)),
        ("v", (layers, d, d)), ("o", (layers, d, d)), ("n2", (layers, d)), ("w1", (layers, f, d)),
        ("w2", (layers, d, f)), ("w3", (layers, f, d)), ("nf", (d,)))}
    path = tmp_path / "m.bin"
    path.write_bytes(np.array([d, f, layers, heads, heads, vocab, seq], "<i4").tobytes()
                     + b"".join(t[k].tobytes() for k in t) + bytes(seq * hd * 4))
    m = M.load_llama2c(path)
    assert m.cfg.max_seq == seq and m.n_weights() == sum(v.size for v in t.values())
    toks = rng.integers(0, vocab, 9)
    n = len(toks)
    w = {k: v.astype(np.float64) for k, v in t.items()}
    rms = lambda x, g: x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g   # noqa: E731
    ang = np.arange(n)[:, None] / 10000.0 ** (np.arange(0, hd, 2) / hd)
    rot = np.exp(1j * ang)[:, None, :]

    def rope(x):                                     # adjacent pairs as complex numbers
        z = (x.reshape(n, heads, hd // 2, 2) @ np.array([1, 1j])) * rot
        return np.stack([z.real, z.imag], -1).reshape(n, heads, hd)

    x = w["emb"][toks]
    for i in range(layers):
        h = rms(x, w["n1"][i])
        q, k = rope(h @ w["q"][i].T), rope(h @ w["k"][i].T)
        v = (h @ w["v"][i].T).reshape(n, heads, hd)
        s = np.einsum("thd,uhd->htu", q, k) / np.sqrt(hd) + np.triu(np.full((n, n), -np.inf), 1)
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        x = x + np.einsum("htu,uhd->thd", p, v).reshape(n, d) @ w["o"][i].T
        h = rms(x, w["n2"][i])
        g = h @ w["w1"][i].T
        x = x + (g / (1 + np.exp(-g)) * (h @ w["w3"][i].T)) @ w["w2"][i].T
    want = rms(x, w["nf"]) @ w["emb"].T
    np.testing.assert_allclose(M.forward(m, toks), want, rtol=1e-9, atol=1e-9)
