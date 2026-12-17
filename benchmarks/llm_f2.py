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
from pulsar.f2 import llm as FL  # noqa: E402
from pulsar.f2 import spec as F2S  # noqa: E402

MODELS = {"stories15M": "stories15M.bin", "stories42M": "stories42M.bin"}
PROMPTS = ("Once upon a time", "One day, a little girl named Lily found",
           "Tom and his dog went to the park. They saw", "The sun was shining and the birds")
NEW_TOKENS = 96
# Prompts of the card session (pulsar-f2 llm): each is continued to the full context, so
# every position 0 .. 254 is run; the reference tokens come from the integer reference.
CARD_PROMPTS = PROMPTS + ("Lily and Ben were playing in the garden when", "The little cat was very hungry, so",
                          "Mom said, \"Do not touch the", "A big red ball rolled down the hill and")
BUNDLE = ROOT / "benchmarks" / "results" / "llm_f2_bundle"     # not committed (.gitignore)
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


def _reference_job(k):
    ids = _M["card_ids"][k]
    return _M["q"].generate(ids, _M["window"] - len(ids))


def _predict_job(job):
    mem, tok, pos = job
    spec = F2S.CONFIGS[_M.get("config", "n16t")]
    c, pr = FL.predicted(spec.on_sram() if mem == F2S.MEM_SRAM else spec, _M["bundle"], tok, pos)
    return {"memory": mem, "token": tok, "pos": pos, "counters": c, "probe": pr}


def _machine_job(k):
    img, ids = _M["img"], _M["ids"][k]
    return run_tokens(Machine(_M.get("cfg", HW), img.data), img, ids, MACHINE_TOKENS)


_M: dict = {}


def early(model: str, jobs: int, config: str = "n16t") -> None:
    """Stage 22 (ADR-0032): the same quantized model (the cache of the full run) compiled
    with the LOADs of step k + 1 before the compute of step k; the reference tokens are
    those of stage 18.
      n16t  option A, the bundle <model>-early: the image differs from the bundle of stage
            18 in the token program only (the same instructions in another order).
      n16w  options B + C8 + D, the bundle <model>-n16w: the same weights and tables laid
            out for WBUF rows of one 512-bit beat; another image and another program."""
    t0 = time.time()
    spec = F2S.CONFIGS[config]
    old = FL.Bundle.load(BUNDLE / model)
    q = pickle.loads((ROOT / "build" / "llm" / (model + "-f2-v2") / "chosen.pkl").read_bytes())
    img = compile_llm(q, spec.cfg, MEM_BYTES, early_load=True)
    bundle = FL.bundle_of(img)
    lo, hi = old.token_addr, old.token_addr + 16 * old.token_len
    if config == "n16t":
        assert (bundle.init_addr, bundle.token_addr, bundle.init_len, bundle.token_len) == \
            (old.init_addr, old.token_addr, old.init_len, old.token_len)
        assert bundle.data[:lo] == old.data[:lo] and bundle.data[hi:] == old.data[hi:], "the image moved"
        was, now = old.words("token"), bundle.words("token")
        assert sorted(was) == sorted(now) and was != now, "not the same instructions in another order"
    else:
        assert len(bundle.data) <= spec.sram_bytes, "the image does not fit the on-chip memory"
    prompts = old.meta["prompts"]
    _M.update(img=img, ids=[p["prompt_tokens"] for p in prompts], bundle=bundle, config=config, cfg=spec.cfg)
    window = old.shape["ctx"]
    pj = [(F2S.MEM_SRAM, 1, 0), (F2S.MEM_SRAM, 31999, window - 1), (F2S.MEM_SRAM, 12345, 100), (F2S.MEM_DDR4, 1, 0)]
    with E._pool(min(jobs, len(prompts) + len(pj))) as pool:
        fm = [pool.submit(_machine_job, k) for k in range(len(prompts))]
        fp = [pool.submit(_predict_job, j) for j in pj]
        mt, preds = [f.result() for f in fm], [f.result() for f in fp]
    same = [g == p["tokens"][:len(g)] for g, p in zip(mt, prompts)]
    print(f"golden machine = reference on the first {MACHINE_TOKENS} generated tokens of every prompt: {same}", flush=True)
    assert all(same)
    sram = [p for p in preds if p["memory"] == F2S.MEM_SRAM]
    assert all(p["counters"] == sram[0]["counters"] and p["probe"] == sram[0]["probe"] for p in sram), \
        "the cycle model gives different counters for different tokens / positions"
    predicted = {F2S.MEM_SRAM: {"counters": sram[0]["counters"], "probe": sram[0]["probe"],
                                "checked": [[p["token"], p["pos"]] for p in sram]},
                 F2S.MEM_DDR4: {"counters": preds[-1]["counters"], "probe": preds[-1]["probe"],
                                "note": "refresh phase 0; on the card the phase is not controlled"}}
    program = ("early loads (ADR-0032, option A)" if config == "n16t" else
               "early loads, 512-bit weight rows, ARGMAX over 16 logits (ADR-0032, options A + B + C8 + D)")
    bundle.meta = {**old.meta, "info": img.info, "predicted": predicted, "program": program,
                   "base_image_sha256": old.sha256, "config": config}
    tag = model + ("-early" if config == "n16t" else "-" + config)
    bundle.save(BUNDLE / tag)
    mhz = spec.clock_mhz
    cyc, cyc0 = predicted[F2S.MEM_SRAM]["counters"]["cycles"], old.meta["predicted"][F2S.MEM_SRAM]["counters"]["cycles"]
    res = {"kind": "software: golden machine and cycle model, nothing on RTL or on a card",
           "model": model, "config": config, "clock_mhz": mhz, "program": bundle.meta["program"],
           "image_sha256": bundle.sha256, "base_image_sha256": old.sha256, "image_bytes": len(bundle.data),
           **({"bytes_changed": sum(x != y for x, y in zip(bundle.data[lo:hi], old.data[lo:hi])),
               "token_program": {"addr": lo, "instructions": old.token_len, "same_instructions": True}}
              if config == "n16t" else
              {"token_program": {"addr": bundle.token_addr, "instructions": bundle.token_len,
                                 "instructions_before": old.token_len}}),
           "machine_tokens": MACHINE_TOKENS, "machine_equals_reference": same,
           "predicted": predicted, "predicted_before": old.meta["predicted"],
           "cycles": cyc, "cycles_before": cyc0, "seconds": time.time() - t0}
    (E.OUT / f"llm_f2_{tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"bundle {BUNDLE / tag}: sha256 {bundle.sha256[:16]}; cycle model: {cyc:,} cycles per token from the "
          f"on-chip memory ({mhz * 1e6 / cyc:.1f} tokens/s at {mhz:g} MHz), was {cyc0:,}; "
          f"{predicted[F2S.MEM_DDR4]['counters']['cycles']:,} through the DDR4 model; {time.time() - t0:.0f} s", flush=True)


def one_card(model: str, jobs: int, config: str) -> None:
    """Stage 23 (ADR-0033): the bundle <model>-<config> of a configuration with a memory of
    its own size (n16x). stories42M: the AF4 network of benchmarks/llm_two_fpga.py (its
    cache), compiled with the dense table; reference tokens of the card prompts from the
    integer reference, the first MACHINE_TOKENS of each also on the golden machine.
    stories15M: the image of the bundle stories15M-n16w as it is (a control on the same
    bitstream), the cycle model of this configuration."""
    t0 = time.time()
    spec = F2S.CONFIGS[config]
    tag = f"{model}-{config}"
    window = 256
    pj = [(F2S.MEM_SRAM, 1, 0), (F2S.MEM_SRAM, 31999, window - 1), (F2S.MEM_SRAM, 12345, 100), (F2S.MEM_DDR4, 1, 0)]
    if model == "stories15M":
        old = FL.Bundle.load(BUNDLE / "stories15M-n16w")
        bundle = FL.Bundle(old.data, old.init_addr, old.token_addr, old.init_len, old.token_len, old.shape)
        meta, info, same = dict(old.meta), old.meta["info"], None
        _M.update(bundle=bundle, config=config)
        with E._pool(min(jobs, len(pj))) as pool:
            preds = list(pool.map(_predict_job, pj))
    else:
        import sentencepiece
        import llm_two_fpga as T
        q = pickle.loads((ROOT / "build" / "llm" / (model + "-two-fpga") / (E._fname(T.AF4) + ".pkl")).read_bytes())
        _, _, tokfile = files(model)
        sp = sentencepiece.SentencePieceProcessor(model_file=str(tokfile))
        img = compile_llm(q, spec.cfg, spec.sram_bytes, context=window, early_load=True, dense_table=True)
        bundle = FL.bundle_of(img)
        card = [[BOS, *sp.encode(p)] for p in CARD_PROMPTS]
        q.warm()
        _M.update(q=q, card_ids=card, window=window, bundle=bundle, config=config, img=img, ids=card, cfg=spec.cfg)
        with E._pool(min(jobs, 2 * len(card) + len(pj))) as pool:
            fr = [pool.submit(_reference_job, k) for k in range(len(card))]
            fm = [pool.submit(_machine_job, k) for k in range(len(card))]
            fp = [pool.submit(_predict_job, j) for j in pj]
            refs, mt, preds = [f.result() for f in fr], [f.result() for f in fm], [f.result() for f in fp]
        same = [g == r[:len(g)] for g, r in zip(mt, refs)]
        print(f"golden machine = reference on the first {MACHINE_TOKENS} generated tokens of every prompt: {same}", flush=True)
        assert all(same)
        info = img.info
        meta = {"model": model, "prompts": [{"text": t, "prompt_tokens": ids, "tokens": r, "reference_text": sp.decode(r)}
                                            for t, ids, r in zip(CARD_PROMPTS, card, refs)],
                "vocab": [sp.id_to_piece(i) for i in range(sp.get_piece_size())],
                "weights": "AF4 GPTQ, G = 1, every activation INT8 (benchmarks/llm_two_fpga.py)"}
    assert len(bundle.data) <= spec.sram_bytes, "the image does not fit the on-chip memory"
    sram = [p for p in preds if p["memory"] == F2S.MEM_SRAM]
    assert all(p["counters"] == sram[0]["counters"] and p["probe"] == sram[0]["probe"] for p in sram), \
        "the cycle model gives different counters for different tokens / positions"
    predicted = {F2S.MEM_SRAM: {"counters": sram[0]["counters"], "probe": sram[0]["probe"],
                                "checked": [[p["token"], p["pos"]] for p in sram]},
                 F2S.MEM_DDR4: {"counters": preds[-1]["counters"], "probe": preds[-1]["probe"],
                                "note": "refresh phase 0; on the card the phase is not controlled"}}
    bundle.meta = {**meta, "info": info, "predicted": predicted, "config": config,
                   "program": "early loads, 512-bit weight rows, ARGMAX over 16 logits"
                              + (", dense table (ADR-0033)" if info.get("dense_table") else "")}
    bundle.save(BUNDLE / tag)
    cyc, mhz = predicted[F2S.MEM_SRAM]["counters"]["cycles"], spec.clock_mhz
    res = {"kind": "software: integer reference, golden machine and cycle model, nothing on RTL or on a card",
           "model": model, "config": config, "clock_mhz": mhz, "image_sha256": bundle.sha256,
           "image_bytes": len(bundle.data), "memory_bytes": spec.sram_bytes, "info": info,
           "machine_tokens": MACHINE_TOKENS, "machine_equals_reference": same, "predicted": predicted,
           "cycles": cyc, "tokens_per_s": mhz * 1e6 / cyc, "seconds": time.time() - t0}
    (E.OUT / f"llm_f2_{tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"bundle {BUNDLE / tag}: sha256 {bundle.sha256[:16]}, {len(bundle.data):,} bytes of {spec.sram_bytes:,}; "
          f"cycle model: {cyc:,} cycles per token from the on-chip memory ({mhz * 1e6 / cyc:.1f} tokens/s at {mhz:g} MHz); "
          f"{predicted[F2S.MEM_DDR4]['counters']['cycles']:,} through the DDR4 model; {time.time() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stories15M", choices=list(MODELS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--early", action="store_true", help="stage 22: the bundle <model>-early from the cache")
    ap.add_argument("--card", action="store_true", help="stage 23: the bundle <model>-<config> (n16x)")
    ap.add_argument("--config", default="n16t", help="with --early: n16t (bundle -early) or n16w (bundle -n16w)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    if a.card:
        return one_card(a.model, a.jobs, a.config)
    if a.early:
        return early(a.model, a.jobs, a.config)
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
    # the bundle of the card session: the image, the reference tokens of CARD_PROMPTS up to
    # the full context, the vocabulary, the cycle model's counters of a token
    assert HW == F2S.CONFIGS["n16t"].cfg
    card = [[BOS, *sp.encode(p)] for p in CARD_PROMPTS[:2 if a.quick else None]]
    bundle = FL.bundle_of(img)
    _M.update(q=q, card_ids=card, window=window, bundle=bundle)
    jobs = [(F2S.MEM_SRAM, 1, 0), (F2S.MEM_SRAM, 31999, window - 1), (F2S.MEM_SRAM, 12345, 100),
            (F2S.MEM_DDR4, 1, 0)]
    with E._pool(min(a.jobs, len(card) + len(jobs))) as pool:
        fr = [pool.submit(_reference_job, k) for k in range(len(card))]
        fp = [pool.submit(_predict_job, j) for j in jobs]
        refs, preds = [f.result() for f in fr], [f.result() for f in fp]
    sram = [p for p in preds if p["memory"] == F2S.MEM_SRAM]
    assert all(p["counters"] == sram[0]["counters"] and p["probe"] == sram[0]["probe"] for p in sram), \
        "the cycle model gives different counters for different tokens / positions"
    predicted = {F2S.MEM_SRAM: {"counters": sram[0]["counters"], "probe": sram[0]["probe"],
                                "checked": [[p["token"], p["pos"]] for p in sram]},
                 F2S.MEM_DDR4: {"counters": preds[-1]["counters"], "probe": preds[-1]["probe"],
                                "note": "refresh phase 0; on the card the phase is not controlled"}}
    card_prompts = [{"text": t, "prompt_tokens": ids, "tokens": r, "reference_text": sp.decode(r)}
                    for t, ids, r in zip(CARD_PROMPTS, card, refs)]
    bundle.meta = {"model": a.model, "info": img.info, "prompts": card_prompts, "predicted": predicted,
                   "vocab": [sp.id_to_piece(i) for i in range(sp.get_piece_size())]}
    bundle.save(BUNDLE / tag)
    mhz = F2S.CONFIGS["n16t"].clock_mhz
    cyc = predicted[F2S.MEM_SRAM]["counters"]["cycles"]
    print(f"bundle {BUNDLE / tag}: sha256 {bundle.sha256[:16]}, {len(card)} prompts to the full context; cycle "
          f"model: {cyc:,} cycles per token from the on-chip memory ({mhz * 1e6 / cyc:.1f} tokens/s at {mhz:g} MHz), "
          f"{predicted[F2S.MEM_DDR4]['counters']['cycles']:,} through the DDR4 model", flush=True)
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
           "card": {"config": "n16t", "clock_mhz": mhz, "image_sha256": bundle.sha256,
                    "prompts": card_prompts, "predicted": predicted},
           "seconds": time.time() - t0}
    (E.OUT / f"llm_f2_{tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
