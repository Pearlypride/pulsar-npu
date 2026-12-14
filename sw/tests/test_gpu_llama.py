# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 19: the PyTorch decoder (pulsar.gpu.llama) equals the numpy float model on CPU."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pulsar.gpu.llama import Llama, greedy  # noqa: E402
from pulsar.llm import model as M  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    cfg = M.Config(d=32, layers=2, heads=4, kv_heads=4, ffn=48, vocab=64, rope_theta=100.0, max_seq=16)
    return M.random_model(cfg, seed=3)


def test_step_equals_the_numpy_forward(tiny):
    """fp32 on CPU: the logits of every position equal the numpy model (float64) to float32
    rounding, and greedy decoding gives the same tokens."""
    seq = [1, 7, 30, 2]
    llm = Llama(tiny, device="cpu", mode="fp32", batch=1)
    rows = []
    out = greedy(llm, [seq], 15, on_step=lambda pos, lg: rows.append(lg[0].numpy().copy()))
    toks = out[0].tolist()
    assert toks[:len(seq)] == seq
    ref = M.forward(tiny, np.array(toks))
    for pos, r in enumerate(rows):
        assert np.allclose(r, ref[pos], rtol=1e-4, atol=1e-4), pos
    want = list(seq)
    while len(want) < 16:
        want.append(int(np.argmax(M.forward(tiny, np.array(want))[-1])))
    assert toks == want


def test_batch_rows_are_independent_sequences(tiny):
    """Every row of a step-synchronous batch is its own sequence: a row's tokens do not
    depend on its neighbours (on CPU in float32 they come out the same)."""
    a = [1, 5, 9]
    one = greedy(Llama(tiny, device="cpu", mode="fp32", batch=1), [a], 15)[0].tolist()
    llm = Llama(tiny, device="cpu", mode="fp32", batch=3)
    many = greedy(llm, [[2, 3], a, [4, 60, 61, 62, 8]], 15)
    assert many[1].tolist() == one


def test_bf16_runs(tiny):
    out = greedy(Llama(tiny, device="cpu", mode="bf16", batch=2), [[1, 2], [3]], 8)
    assert out.shape == (2, 9)


def test_gpu_runner_on_cpu(tiny, tmp_path, monkeypatch):
    """benchmarks/gpu_llm.py run on CPU with a tiny model: the file layout, the batch-1
    reference, every run of a batch compared with it step by step."""
    import importlib.util
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("gpu_llm", root / "benchmarks" / "gpu_llm.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    inp = tmp_path / "inputs.json"
    inp.write_text(json.dumps({"model_sha256": "x", "prompts": [{"prompt_tokens": [1, 5]}, {"prompt_tokens": [1, 9, 3]}],
                               "pool": [[1, 2], [1, 7, 7], [1, 40]]}))
    monkeypatch.setattr(g, "INPUTS", inp)
    monkeypatch.setattr(g, "BATCHES", (3,))
    g.run(tmp_path / "out", ["fp32"], 2, None, device="cpu", model=tiny)
    d = json.loads((tmp_path / "out" / "fp32.json").read_text())
    runs = d["runs"]
    assert len(runs) == 2 * 2 + 2 * 2                # batch 1 and batch 3, two repeats, two prompts
    for r in runs:
        assert len(r["tokens"]) == 16 and len(r["logit_sha256"]) == len(r["step_ms"]) == 15
        assert r["tokens_equal_ref"]
    first = [r for r in runs if r["batch"] == 1 and r["rep"] == 0]
    assert all(r["logits_equal_ref"] and max(r["max_abs_diff"]) == 0 for r in first)
    assert {r["batch"] for r in runs} == {1, 3} and all(0 <= r["row"] < r["batch"] for r in runs)


def test_gpu_vs_pulsar_pack_and_report(tiny, tmp_path, monkeypatch):
    """benchmarks/gpu_vs_pulsar.py on a CPU run of the tiny model: the instance's SHA256SUMS
    is checked, raw JSON is kept (gzipped), the report and both figures are written."""
    import hashlib
    import importlib.util
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]

    def mod(name):
        spec = importlib.util.spec_from_file_location(name, root / "benchmarks" / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    g, v = mod("gpu_llm"), mod("gpu_vs_pulsar")
    inp = tmp_path / "inputs.json"
    inp.write_text(json.dumps({"model_sha256": "x", "prompts": [{"prompt_tokens": [1, 5]}], "pool": [[1, 2], [1, 40]]}))
    monkeypatch.setattr(g, "INPUTS", inp)
    monkeypatch.setattr(g, "BATCHES", (2,))
    s = tmp_path / "build" / "gpu" / "hw" / "t"
    g.run(s, ["fp32"], 2, None, device="cpu", model=tiny)
    (s / "env.json").write_text(json.dumps({"gpu": "test CPU"}))
    (s / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.name}\n"
                                          for p in sorted(s.iterdir()) if p.is_file()))
    monkeypatch.setattr(v, "ROOT", tmp_path)
    monkeypatch.setattr(v, "RES", tmp_path / "res")
    d = v.pack("t")
    assert (d / "fp32.json.gz").exists() and (d / "SHA256SUMS.instance").exists()
    rep = v.report("t")
    grp = rep["gpu"]["modes"]["fp32"]["groups"]
    assert [(x["batch"], x["load"]) for x in grp] == [(1, False), (2, False)]
    assert grp[0]["runs"] == 1 and grp[1]["runs"] == 2
    assert rep["pulsar"]["series"]["sram"]["ms"]["p50"] == rep["pulsar"]["series"]["sram"]["ms"]["max"]
    H = json.loads((tmp_path / "res" / "gpu_vs_pulsar.json").read_text())["hist"]
    assert sum(H["series"]["sram"]) == rep["pulsar"]["series"]["sram"]["token_runs"]
    assert sum(H["series"]["gpu_b1"]) == 2 * 15 and len(H["edges_ms"]) == len(H["series"]["ddr4"]) + 1
    for f in ("gpu_vs_pulsar.md", "gpu_vs_pulsar.svg", "gpu_vs_pulsar.ru.svg"):
        assert (tmp_path / "res" / f).stat().st_size > 1000
    assert "measured on GPU test CPU" in (tmp_path / "res" / "gpu_vs_pulsar.md").read_text()
