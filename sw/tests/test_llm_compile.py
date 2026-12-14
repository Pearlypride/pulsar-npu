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
