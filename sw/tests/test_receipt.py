# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 19 (ADR-0031): a receipt for an answer and its check in software. A real receipt
(made from a run of the card's Python model, configuration n16t, on-chip memory) passes; a
changed weight, token, cycle count or logit hash is refused, with the place."""
import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from pulsar import cli
from pulsar import receipt as R
from pulsar.f2 import llm as L
from pulsar.f2 import session as ses
from pulsar.f2 import spec as S
from pulsar.f2.device import ModelCard
from pulsar.llm import build as LB
from pulsar.llm import model as LM
from pulsar.llm.compile import compile_llm


@pytest.fixture(scope="module")
def card():
    mc = LM.Config(d=32, layers=2, heads=2, kv_heads=2, ffn=48, vocab=64, rope_theta=100.0, max_seq=16)
    model = LM.random_model(mc, seed=5)
    rng = np.random.default_rng(6)
    wins = [rng.integers(0, mc.vocab, 16) for _ in range(12)]
    q = LB.quantize(model, LB.Calib(model, wins, rows=8), wins, "AF4", method="gptq", aff_group=1)
    sp = S.CONFIGS["n16t"].on_sram()
    b = L.bundle_of(compile_llm(q, sp.cfg, 1 << 20), model="tiny")
    dev = ModelCard(sp, llm=b, mem_bytes=1 << 20)
    ses.run(ses.select_mem(S.MEM_SRAM), dev)
    ses.run(L.load(b), dev)
    ses.run(L.init(b), dev)
    prompt = [1, 9, 4]
    out, runs = ses.run(L.generate(b, prompt, 16 - len(prompt)), dev)
    raw = {"meta": {"config": "n16t", "afi": "agfi-test", "memory": S.MEM_SRAM, "device": "model card",
                    "when_utc": "2026-12-14T00:00:00+00:00"},
           "rows": [{"repeat": 0, "prompt_tokens": prompt, "tokens": out, "cycles": [r["cycles"] for r in runs]}]}
    rec = R.from_card(raw, 0, b, {"session": "test"}, {"package": "pulsar test", "commit": None})
    return b, rec, q, prompt, out


def _fails(res, name):
    bad = [c for c in res["checks"] if not c["ok"]]
    assert not res["ok"] and bad and bad[0]["name"] == name, res["checks"]
    return bad[0]["detail"]


def test_a_real_receipt_passes(card):
    b, rec, q, prompt, out = card
    assert rec["input_tokens"] == prompt and rec["input_tokens"] + rec["output_tokens"] == out
    assert out == q.generate(prompt, 16 - len(prompt))
    assert len(set(rec["cycles"])) == 1 and len(rec["step_logits_sha256"]) == 15
    res = R.verify(rec, b)
    assert res["ok"] and not res["partial"], res["checks"]
    part = R.verify(rec, b, tokens=4)
    assert part["ok"] and part["partial"] and part["token_runs_checked"] == 4


def test_a_changed_token_is_refused(card):
    b, rec, *_ = card
    r = copy.deepcopy(rec)
    r["output_tokens"][5] = (r["output_tokens"][5] + 1) % 64
    pos = len(r["input_tokens"]) + 5
    assert f"position {pos}:" in _fails(R.verify(r, b), "tokens")


def test_changed_cycles_are_refused(card):
    b, rec, *_ = card
    r = copy.deepcopy(rec)
    r["cycles"][7] += 1
    assert "token run 7" in _fails(R.verify(r, b), "cycles")


def test_a_changed_logit_hash_is_refused(card):
    b, rec, *_ = card
    r = copy.deepcopy(rec)
    r["step_logits_sha256"][3] = "0" * 64
    _fails(R.verify(r, b), "logit chain")
    r["logits_sha256"] = R.chain(r["step_logits_sha256"])     # a consistent forgery
    assert "step 3" in _fails(R.verify(r, b), "logits")


def test_a_changed_weight_is_refused(card):
    """One byte of the image changed: the image hash fails; with the receipt's hash forged to
    match, the golden machine gives other logits."""
    b, rec, *_ = card
    data = bytearray(b.data)
    for off in range(0, min(b.init_addr, b.token_addr), 97):   # weights and parameters (programs last)
        d2 = bytearray(data)
        d2[off] ^= 0x5A
        b2 = replace(b, data=bytes(d2))
        if R.Golden(b2, S.CONFIGS["n16t"].cfg).step(rec["input_tokens"][0], 0)[1] != rec["step_logits_sha256"][0]:
            break
    else:
        pytest.fail("no byte of the image changes the logits")
    _fails(R.verify(rec, b2), "image")
    r = copy.deepcopy(rec)
    r["model"]["image_sha256"] = b2.sha256
    res = R.verify(r, b2)
    assert not res["ok"] and [c["name"] for c in res["checks"] if not c["ok"]][0] in ("tokens", "logits")
    assert not next(c for c in res["checks"] if c["name"] == "logits")["ok"]


def test_cli_receipt_and_verify(card, tmp_path):
    b, *_ = card
    b.save(tmp_path / "bundle")
    out = tmp_path / "r.json"
    assert cli.main(["receipt", "--bundle", str(tmp_path / "bundle"), "--tokens", "1,9,4", "--count", "6",
                     "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["cycles_source"].startswith("cycle model") and len(rec["output_tokens"]) == 6
    assert cli.main(["verify", str(out), "--bundle", str(tmp_path / "bundle"), "--json", str(tmp_path / "v.json")]) == 0
    rec["output_tokens"][0] ^= 1
    out.write_text(json.dumps(rec))
    assert cli.main(["verify", str(out), "--bundle", str(tmp_path / "bundle")]) == 1


def test_lab_receipt_api(card, tmp_path, monkeypatch):
    """The Lab's receipt button: the listing, the request checks, a background check of a
    prefix that passes, and one with a changed token that fails."""
    import time
    from pulsar.lab import receipts as Rc
    b, rec, *_ = card
    d = tmp_path / "docs" / "evidence" / "receipts"
    d.mkdir(parents=True)
    (d / "s4-prompt0.json").write_text(json.dumps(rec))
    b.save(tmp_path / "bundle")
    monkeypatch.setattr(Rc, "BUNDLE", ("bundle",))
    ls = Rc.receipts(tmp_path)
    assert ls[0]["name"] == "s4-prompt0" and ls[0]["cycles"] == sorted(set(rec["cycles"]))
    assert Rc.start(tmp_path, {"name": "../x"}) == {"error": "bad request"}
    assert Rc.start(tmp_path, {"name": "s4-prompt1"}) == {"error": "no such receipt"}

    def wait(q):
        jid = Rc.start(tmp_path, q)["id"]
        for _ in range(600):
            j = Rc.job({"id": jid})
            if j["state"] != "running":
                return j
            time.sleep(0.05)
        raise AssertionError("timeout")
    ok = wait({"name": "s4-prompt0", "tokens": "6"})
    assert ok["state"] == "done" and ok["result"]["ok"] and ok["result"]["partial"], ok
    for tamper in ("token", "cycles", "weight"):
        bad = wait({"name": "s4-prompt0", "tokens": "6", "tamper": tamper})
        assert bad["state"] == "done" and not bad["result"]["ok"] and bad["result"]["tamper"], (tamper, bad)


def test_demo_command_streams_and_records(card, tmp_path, capsys):
    """pulsar-f2 demo (stage 20) on the card's Python model: the text appears token by token,
    every token run is recorded with its host time and counters, and the result can be made
    into a receipt that verifies."""
    from dataclasses import replace as rp
    from pulsar.f2 import cli as F
    b, rec, q, prompt, out = card
    vocab = ["<unk>", "<s>", "</s>"] + [f"▁w{i}" for i in range(3, 63)] + ["<0x0A>"]
    b2 = rp(b, meta={**b.meta, "vocab": vocab, "prompts": [{"text": "w9 w4", "prompt_tokens": prompt, "tokens": out}]})
    b2.save(tmp_path / "bundle")
    rc = F.main(["--config", "n16t", "--mem", "sram", "--model", "demo", "--bundle", str(tmp_path / "bundle"),
                 "--prompts", "0", "--out", str(tmp_path / "d.json")])
    assert rc == 0
    shown = capsys.readouterr().out
    d = json.loads((tmp_path / "d.json").read_text())
    row = d["rows"][0]
    assert row["tokens"] == out and row["tokens_wrong"] == 0 and len(row["events"]) == len(out) - 1
    ev = row["events"]
    assert all(e["cycles"] == ev[0]["cycles"] for e in ev) and ev[-1]["t_ns"] >= ev[0]["t_ns"] > 0
    assert "".join(e["piece"] for e in ev if e["generated"]) in shown
    r2 = R.from_card(d, 0, b2)
    assert R.verify(r2, b2, tokens=4)["ok"]
