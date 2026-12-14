#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 18, step 2 (ADR-0030): the language model that goes on the chip of AWS F2, in
software -> results/llm_f2_<model>.json. SOFTWARE ONLY: the integer reference
pulsar.llm.intref, nothing here ran on RTL or on a card.

Model: karpathy/tinyllamas stories15M (MIT), a Llama-family decoder trained on TinyStories.
Data: TinyStories-valid.txt (roneneldan/TinyStories, CDLA-Sharing-1.0), tokenized with the
vocabulary of llama2.c, one stream of stories with a BOS token before each. Three disjoint
parts of that stream, in windows of the model's context (256 tokens):

  * calibration (activation scales, Hessians): the first 32 windows;
  * choices between number formats: 16 windows from token 1,000,000 on;
  * final numbers: the last 256 windows (every token but the first of a window is scored).

The training split is not used: the model was trained on it, the file is 1.9 GB, and
calibration needs 8,192 tokens.

Text: greedy decoding (the largest output wins, as on the chip) from fixed prompts, the float
model and the integer model next to each other.

  python benchmarks/llm_f2.py [--model stories15M] [--quick] [--jobs N]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import llm_data as D  # noqa: E402
import llm_eval as E  # noqa: E402
from pulsar.llm import build as B  # noqa: E402
from pulsar.llm import intref as I  # noqa: E402
from pulsar.llm import model as M  # noqa: E402
from pulsar.config import PulsarConfig  # noqa: E402
from pulsar.golden.machine import Machine  # noqa: E402
from pulsar.llm.compile import compile_llm, run_tokens  # noqa: E402

MODELS = {"stories15M": "stories15M.bin", "stories42M": "stories42M.bin"}
PROMPTS = ("Once upon a time", "One day, a little girl named Lily found",
           "Tom and his dog went to the park. They saw", "The sun was shining and the birds")
NEW_TOKENS = 96
MACHINE_TOKENS = 32           # tokens per prompt generated on the golden machine as well
HW = PulsarConfig(w_pack=True, w_aff=True, w_zp=True, tfm=True)
MEM_BYTES = 16 << 20          # the on-chip memory of the F2 build (ADR-0029)
BOS = 1
G = {"method": "gptq", "bits": E.MLP16}


def configs() -> dict:
    return {
        "W8": {"formats": "INT8", "method": "round", "bits": E.MLP16},
        "W8, all activations INT8": {"formats": "INT8", "method": "round", "bits": E.A8},
        "AF4 GPTQ, G = 8 (128 inputs)": {"formats": "AF4", **G, "aff_group": 8},
        "AF4 GPTQ, G = 1 (16 inputs)": {"formats": "AF4", **G, "aff_group": 1},
        "AF4 GPTQ, G = 1, all activations INT8": {"formats": "AF4", "method": "gptq", "bits": E.A8,
                                                  "aff_group": 1},
        "AF4 GPTQ, G = 1, table INT8": {"formats": {**{f"{i}.{k}": "AF4" for i in range(64) for k in M.LINEARS},
                                                    "head": "INT8"}, **G, "aff_group": 1},
        "AF4 GPTQ, G = 1, all activations wide (weights only)": {"formats": "AF4", "method": "gptq",
                                                                  "bits": E.WIDE, "alpha": 0.0,
                                                                  "aff_group": 1},
    }


QUICK = ("W8", "AF4 GPTQ, G = 1, all activations INT8")
# What the hardware of stage 18 runs (ADR-0030): every activation INT8, the residual stream
# INT16. The rows with the MLP inner path INT16 say what that simplification costs.
CHOICE = ("AF4 GPTQ, G = 1, all activations INT8",)


def files(model: str):
    from huggingface_hub import hf_hub_download
    w = hf_hub_download("karpathy/tinyllamas", MODELS[model], cache_dir=D.CACHE)
    text = hf_hub_download("roneneldan/TinyStories", "TinyStories-valid.txt", repo_type="dataset",
                           cache_dir=D.CACHE)
    tok = D.CACHE / "llama2c_tokenizer.model"
    if not tok.exists():
        import urllib.request
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.model", tok)
    return Path(w), Path(text), tok


def stream(text: Path, sp) -> np.ndarray:
    stories = [s.strip() for s in text.read_text(encoding="utf-8").split("<|endoftext|>")]
    ids = sp.encode([s for s in stories if s])
    return np.array([t for s in ids for t in (BOS, *s)], np.int64)


def gen_float(m, prompt, count):
    out = list(prompt)
    for _ in range(count):
        out.append(int(np.argmax(M.forward(m, np.array(out, np.int64))[-1])))
    return out


def _machine_job(k):
    img, ids = _M["img"], _M["ids"][k]
    return run_tokens(Machine(HW, img.data), img, ids, MACHINE_TOKENS)


_M: dict = {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stories15M", choices=list(MODELS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    t0 = time.time()
    import sentencepiece
    wfile, text, tokfile = files(a.model)
    sp = sentencepiece.SentencePieceProcessor(model_file=str(tokfile))
    m = M.load_llama2c(wfile)
    window = m.cfg.max_seq
    E.WINDOW = window
    tag = a.model + ("-quick" if a.quick else "")
    cache = ROOT / "build" / "llm" / (tag + "-f2-v2")
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / "tokens.npy"
    if f.exists():
        toks = np.load(f)
    else:
        toks = stream(text, sp)
        np.save(f, toks)
    n_cal, n_held, n_test = (4, 2, 4) if a.quick else (32, 16, 256)
    cal_w = D.windows(toks, window, n_cal)
    held = D.windows(toks, window, n_held, start=1_000_000)
    test_w = D.windows(toks, window, n_test, start=len(toks) - n_test * window)
    assert 1_000_000 + n_held * window < len(toks) - n_test * window
    f = cache / "calib.pkl"
    if f.exists():
        cal = pickle.loads(f.read_bytes())
    else:
        cal = B.Calib(m, cal_w)
        f.write_bytes(pickle.dumps(cal))
    print(f"{a.model}: {m.n_weights():,} weights, {len(toks):,} tokens, calibration at "
          f"{time.time() - t0:.0f} s", flush=True)
    cf = configs()
    if a.quick:
        cf = {k: cf[k] for k in QUICK}
    E._G.update(m=m, cals={None: (cal, cal_w)}, cache=cache, row_clip_default=False,
                more_cal=lambda n: None)
    nets = E.build_all(cf, cache, a.jobs)
    E._G["nets"] = nets
    print(f"networks built at {time.time() - t0:.0f} s", flush=True)
    hn = E.nll_windows(["FP", *nets], held, a.jobs, "held")
    held_ppl = {k: E.ppl(v, held) for k, v in hn.items()}
    bits = {k: q.weight_bits() for k, q in nets.items()}
    chosen = min((k for k in CHOICE if k in nets), key=held_ppl.get)
    tn = E.nll_windows(["FP", *nets], test_w, a.jobs, "test")
    rows = []
    for k in ["FP", *nets]:
        row = {"name": k, "held_ppl": held_ppl[k], "test_ppl": E.ppl(tn[k], test_w)}
        if k != "FP":
            kw = cf[k]
            row.update(weight_bits=bits[k], chosen=k == chosen,
                       act_bits={**I.BITS, **kw.get("bits", {})}, aff_group=kw.get("aff_group"))
        rows.append(row)
        print(f"{k:60s} bits {row.get('weight_bits', 32):5.2f}  held {row['held_ppl']:7.3f}  "
              f"test {row['test_ppl']:7.3f}", flush=True)
    q = nets[chosen]
    q.warm()
    texts = []
    for p in PROMPTS[:1 if a.quick else None]:
        ids = [BOS, *sp.encode(p)]
        n = 16 if a.quick else NEW_TOKENS
        gf, gq = gen_float(m, ids, n), q.generate(ids, n)
        same = next((i for i, (x, y) in enumerate(zip(gf, gq)) if x != y), len(gf)) - len(ids)
        texts.append({"prompt": p, "prompt_tokens": ids, "float_tokens": gf, "integer_tokens": gq,
                      "float_text": sp.decode(gf), "integer_text": sp.decode(gq),
                      "first_tokens_equal": same})
        print(f"\n[{p}] first {same} of {n} tokens equal\n float:   {sp.decode(gf)}\n integer: {sp.decode(gq)}",
              flush=True)
    q.warm(False)
    (cache / "chosen.pkl").write_bytes(pickle.dumps(q))
    # the same model as PULSAR programs on the golden machine (pulsar.llm.compile): the memory
    # it needs, and the first tokens of every text generated token by token with the KV memory
    img = compile_llm(q, HW, MEM_BYTES)
    np.save(cache / "image.npy", img.data[:img.info["bytes"]])
    (cache / "image.json").write_text(json.dumps({"init_addr": img.init_addr, "token_addr": img.token_addr,
                                                  "context": img.context, **img.info}))
    _M.update(img=img, ids=[t["prompt_tokens"] for t in texts])
    with E._pool(min(a.jobs, len(texts))) as pool:
        mt = list(pool.map(_machine_job, range(len(texts))))
    for t, g in zip(texts, mt):
        t["machine_tokens"] = g
        t["machine_equals_reference"] = g == t["integer_tokens"][:len(g)]
    print(f"image: {json.dumps(img.info)}\ngolden machine = reference on the first {MACHINE_TOKENS} tokens: "
          f"{[t['machine_equals_reference'] for t in texts]}", flush=True)
    assert all(t["machine_equals_reference"] for t in texts)
    c = m.cfg
    res = {"kind": "software: integer reference, nothing on RTL or on a card",
           "model": a.model, "source": f"karpathy/tinyllamas {MODELS[a.model]} (MIT)",
           "weights": m.n_weights(),
           "shape": {"d": c.d, "layers": c.layers, "heads": c.heads, "ffn": c.ffn, "vocab": c.vocab,
                     "context": c.max_seq},
           "data": "roneneldan/TinyStories TinyStories-valid.txt, llama2.c vocabulary",
           "quick": a.quick, "window": window, "tokens": int(len(toks)),
           "calibration_windows": len(cal_w), "held_out_windows": len(held),
           "test_windows": len(test_w), "test_tokens_scored": sum(len(w) - 1 for w in test_w),
           "chosen": chosen, "rows": rows, "image": {**img.info, "memory_bytes": MEM_BYTES},
           "machine_tokens": MACHINE_TOKENS, "new_tokens": NEW_TOKENS, "texts": texts,
           "seconds": time.time() - t0}
    (E.OUT / f"llm_f2_{tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
