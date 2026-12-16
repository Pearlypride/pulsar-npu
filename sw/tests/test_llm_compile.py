# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Stage 18 (ADR-0030): a language model compiled to PULSAR programs, run token by token on
the golden machine with the transformer unit, against the integer reference (which computes
a whole sequence at once). A small random model, no download."""
from __future__ import annotations

import numpy as np
import pytest

from pulsar.config import PulsarConfig
from pulsar.golden.machine import Machine
from pulsar.isa.encoding import Program
from pulsar.llm import build as B
from pulsar.llm import model as M
from pulsar.llm.compile import compile_llm, run_tokens

CFG = M.Config(d=32, layers=2, heads=2, kv_heads=2, ffn=48, vocab=64, rope_theta=100.0, max_seq=16)
HW = PulsarConfig(w_pack=True, w_aff=True, w_zp=True, tfm=True)


@pytest.fixture(scope="module")
def setup():
    m = M.random_model(CFG, seed=1)
    rng = np.random.default_rng(2)
    wins = [rng.integers(0, CFG.vocab, 16) for _ in range(12)]
    return m, B.Calib(m, wins, rows=8), wins


@pytest.mark.parametrize("fmt", ["INT8", "AF4"])
def test_machine_equals_reference_token_by_token(setup, fmt):
    m, cal, wins = setup
    q = B.quantize(m, cal, wins, fmt, method="round" if fmt == "INT8" else "gptq", aff_group=1)
    img = compile_llm(q, HW, 1 << 20)
    assert Program.from_bytes(bytes(img.data[img.token_addr:img.token_addr + 16 * len(img.token)])) == img.token
    for prompt in ([1], [5, 9, 3]):
        mach = Machine(HW, img.data)
        got = run_tokens(mach, img, prompt, 12)
        assert got == q.generate(prompt, 12)
        assert np.array_equal(mach.dram, img.data)          # a token run writes nothing to the memory


def test_every_position_and_state(setup):
    """Positions up to the full context; the unit's norm output equals the reference's."""
    m, cal, wins = setup
    q = B.quantize(m, cal, wins, "AF4", method="gptq", aff_group=1)
    img = compile_llm(q, HW, 1 << 20)
    mach = Machine(HW, img.data)
    seq = [int(t) for t in wins[0]]
    mach.run(img.init)
    for pos, tok in enumerate(seq):
        mach.tfm.token, mach.tfm.pos = tok, pos
        mach.run(img.token)
        want = q.logits_acc(np.array(seq[:pos + 1], np.int64), rows=[pos])[0] * q.emb[0]
        assert mach.tfm.next == int(np.argmax(want)), pos
        assert mach.tfm.best[0] == int(want.max())
    h = q.rmsnorm(q.hidden(np.array(seq, np.int64)), "nf")[-1]
    assert np.array_equal(mach.abuf[:CFG.d // 16].reshape(-1), h)


def test_f2_session_on_the_model_card_and_one_cycle_count(setup):
    """The host sequences of pulsar.f2.llm on the Python model of the card (configuration
    n16t, on-chip memory): text equals the reference; the cycle model gives the same ten
    counters for every token and position (indexed LOADs are aligned to their bursts)."""
    from pulsar.f2 import llm as L
    from pulsar.f2 import session as ses
    from pulsar.f2 import spec as S
    from pulsar.f2.device import ModelCard
    m, cal, wins = setup
    sp = S.CONFIGS["n16t"].on_sram()
    q = B.quantize(m, cal, wins, "AF4", method="gptq", aff_group=1)
    b = L.bundle_of(compile_llm(q, sp.cfg, 1 << 20))
    dev = ModelCard(sp, llm=b, mem_bytes=1 << 20)
    info = ses.run(ses.probe(), dev)
    assert info["tfm"] and info["axi_w"] == 128 and info["config_word"] == sp.config_word()
    ses.run(ses.select_mem(S.MEM_SRAM), dev)
    ses.run(L.load(b), dev)
    assert ses.run(L.loaded(b), dev)
    assert ses.run(L.init(b), dev)["status"] & 0b110 == 0b010
    prompt = [2, 11]
    out, runs = ses.run(L.generate(b, prompt, 14), dev)
    assert out == q.generate(prompt, 14)
    base, _ = L.predicted(sp, b, 1, 0)
    assert all({k: r[k] for k in S.COUNTERS} == base for r in runs)
    for tok, pos in [(0, 0), (63, 15), (17, 7), (40, 3), (31, 12)]:
        assert L.predicted(sp, b, tok, pos)[0] == base, (tok, pos)
    # through the DDR4 model the same program, other counters
    assert L.predicted(S.CONFIGS["n16t"], b, 1, 0)[0]["cycles"] != base["cycles"]
    # the bundle survives a round trip through its files
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        b.save(tmp)
        b2 = L.Bundle.load(tmp)
    assert (b2.data, b2.words("token"), b2.shape) == (b.data, b.words("token"), b.shape)


def test_early_load_is_the_same_token_in_fewer_cycles(setup):
    """ADR-0032, option A: the LOADs of step k + 1 before the compute of step k. The same
    instructions and image, the same tokens on the golden machine, one (smaller) cycle
    count for every token and position."""
    from pulsar.f2 import llm as L
    from pulsar.f2 import spec as S
    # wide enough for its layers to take several steps (the model of `setup` takes three,
    # each with the table LOAD that keeps the old order)
    mc = M.Config(d=128, layers=2, heads=4, kv_heads=4, ffn=192, vocab=64, rope_theta=100.0, max_seq=16)
    m = M.random_model(mc, seed=7)
    rng = np.random.default_rng(8)
    wins = [rng.integers(0, mc.vocab, 16) for _ in range(12)]
    cal = B.Calib(m, wins, rows=8)
    sp = S.CONFIGS["n16t"].on_sram()
    q = B.quantize(m, cal, wins, "AF4", method="gptq", aff_group=1)
    old, new = compile_llm(q, sp.cfg, 1 << 20), compile_llm(q, sp.cfg, 1 << 20, early_load=True)
    assert old.info["steps"] >= 8
    assert sorted(map(repr, old.token)) == sorted(map(repr, new.token)) and old.token != new.token
    assert old.init == new.init and (old.init_addr, old.token_addr) == (new.init_addr, new.token_addr)
    a, b = np.array(old.data), np.array(new.data)
    diff = np.flatnonzero(a != b)
    assert diff.size and old.token_addr <= diff.min() and diff.max() < old.token_addr + 16 * len(old.token)
    for prompt in ([1], [5, 9, 3]):
        mach = Machine(HW, new.data)
        assert run_tokens(mach, new, prompt, 12) == q.generate(prompt, 12)
    bo, bn = L.bundle_of(old), L.bundle_of(new)
    base = L.predicted(sp, bn, 1, 0)[0]
    assert base["cycles"] < L.predicted(sp, bo, 1, 0)[0]["cycles"]
    for tok, pos in [(0, 0), (63, 15), (17, 7)]:
        assert L.predicted(sp, bn, tok, pos)[0] == base, (tok, pos)


@pytest.mark.parametrize("fmt", ["AF4", "INT8"])
def test_wide_weight_path_is_the_same_token_in_fewer_cycles(fmt):
    """ADR-0032, options B + C8 + D (configuration n16w): eight weight rows per beat, the
    side row read under the first beat, ARGMAX over 16 logits per cycle. The same tokens as
    the integer reference on the golden machine; one cycle count for every token and
    position, smaller than on n16t with the same program order."""
    from pulsar.f2 import llm as L
    from pulsar.f2 import spec as S
    mc = M.Config(d=128, layers=2, heads=4, kv_heads=4, ffn=192, vocab=64, rope_theta=100.0, max_seq=16)
    m = M.random_model(mc, seed=7)
    rng = np.random.default_rng(8)
    wins = [rng.integers(0, mc.vocab, 16) for _ in range(12)]
    q = B.quantize(m, B.Calib(m, wins, rows=8), wins, fmt, method="round" if fmt == "INT8" else "gptq",
                   aff_group=1)
    old, new = S.CONFIGS["n16t"].on_sram(), S.CONFIGS["n16w"].on_sram()
    assert new.cfg.w_par == 8 and new.cfg.amax_par == 16 and new.cfg.wrow_bytes == new.cfg.beat_bytes == 64
    for early in (False, True):
        img = compile_llm(q, new.cfg, 1 << 21, early_load=early)
        for prompt in ([1], [5, 9, 3]):
            assert run_tokens(Machine(new.cfg, img.data), img, prompt, 12) == q.generate(prompt, 12)
        b = L.bundle_of(img)
        base = L.predicted(new, b, 1, 0)[0]
        for tok, pos in [(0, 0), (63, 15), (17, 7)]:
            assert L.predicted(new, b, tok, pos)[0] == base, (tok, pos)
        ref = L.predicted(old, L.bundle_of(compile_llm(q, old.cfg, 1 << 21, early_load=early)), 1, 0)[0]
        assert base["cycles"] < ref["cycles"]
