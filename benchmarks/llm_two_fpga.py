#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 23, step 1 (ADR-0033): candidates for a language model on two FPGAs of one
f2.12xlarge. SOFTWARE ONLY, nothing here ran on RTL or on a card.

  quality --model NAME   the float model against the integer reference with the weights in AF4
                         and AF3 (GPTQ, G = 1) and every activation INT8, as the transformer
                         unit computes: perplexity on windows of 256 tokens (the unit's
                         context), greedy text side by side. For the llama2.c models also
                         the image and the cycle model of ONE WHAT-IF CARD: configuration
                         n16w with a memory, a key / value memory and vector memories large
                         enough for the model. That card is not built; its cycle count says
                         what the token costs in cycles wherever the layers lie.
                         -> results/llm_two_fpga_<model>.json
  report                 results/llm_two_fpga.{json,md} from those files

Data: stories* on TinyStories-valid (as stage 18); SmolLM2-135M-Instruct on WikiText-2
(calibration on train windows, numbers on test windows, as stage 11) and chat prompts in the
model's own template.

  python benchmarks/llm_two_fpga.py quality --model stories42M [--quick] [--jobs N]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import llm_data as D  # noqa: E402
import llm_eval as E  # noqa: E402
import llm_f2 as F  # noqa: E402
from pulsar.f2 import llm as FL  # noqa: E402
from pulsar.f2 import spec as F2S  # noqa: E402
from pulsar.llm import build as B  # noqa: E402
from pulsar.llm import compile as C  # noqa: E402
from pulsar.llm import model as M  # noqa: E402

WINDOW = 256                                   # the context of the transformer unit
LLAMA2C = {"stories15M": "stories15M.bin", "stories42M": "stories42M.bin", "stories110M": "stories110M.bin"}
HF = {"SmolLM2-135M-Instruct": "HuggingFaceTB/SmolLM2-135M-Instruct", "Monad": "PleIAs/Monad"}
LICENSE = {"stories15M": "MIT", "stories42M": "MIT", "stories110M": "MIT", "SmolLM2-135M-Instruct": "Apache-2.0", "Monad": "Apache-2.0"}
AF4, AF3 = "AF4 GPTQ, G = 1, all activations INT8", "AF3 GPTQ, G = 1, all activations INT8"
CONFIGS = {AF4: {"formats": "AF4", "method": "gptq", "bits": E.A8, "aff_group": 1},
           AF3: {"formats": "AF3", "method": "gptq", "bits": E.A8, "aff_group": 1}}
CHAT = ("What is the capital of France?", "Write one sentence about the sea.",
        "What is 2 + 2?", "Name three colors.")
SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
NEW = 48
_S: dict = {}


def _gen_job(job):
    key, ids, n, stop = job
    if key == "FP":
        out = list(ids)
        for _ in range(n):
            out.append(int(np.argmax(M.forward(_S["m"], np.array(out, np.int64))[-1])))
            if out[-1] == stop:
                break
        return out
    q = _S["nets"][key]
    out = [int(t) for t in ids]
    for _ in range(n):
        out.append(q.next_token(np.array(out, np.int64)))
        if out[-1] == stop:
            break
    return out


def whatif(q, jobs: int) -> dict:
    """The image and the cycle model of one n16w card large enough for the whole model."""
    c = q.cfg
    kv_rows = 1 << int(np.ceil(np.log2(c.layers * WINDOW * 2 * c.d // 16)))
    cfg = replace(F2S.N16W.cfg, kv_rows=kv_rows, wbuf_rows=512, abuf_rows=8192, acc_rows=2048)
    C.VEC_LEN = 4096
    img = C.compile_llm(q, cfg, 512 << 20, context=WINDOW, early_load=True)
    bundle = FL.bundle_of(img)
    aw = int(np.ceil(np.log2(len(bundle.data) / 64)))
    spec = replace(F2S.N16W, cfg=cfg, sram_aw=aw).on_sram()
    pos = [(1, 0), (c.vocab - 1, WINDOW - 1), (12345 % c.vocab, 100)]
    with E._pool(min(jobs, 3)) as pool:
        pr = list(pool.map(_predict, [(spec, bundle, t, p) for t, p in pos]))
    assert all(x == pr[0] for x in pr), "the cycle model gives different counters for different tokens / positions"
    return {"kind": "simulation: cycle model of a configuration that is not built (n16w with a larger memory, "
                    "key / value memory and vector memories; memory timing of the 16 MiB build)",
            "image_bytes": len(bundle.data), "info": {k: v for k, v in img.info.items() if k != "tiles"},
            "kv_rows": kv_rows, "wbuf_rows": cfg.wbuf_rows, "abuf_rows": cfg.abuf_rows, "acc_rows": cfg.acc_rows, "cycles": pr[0]["cycles"], "counters": pr[0],
            "tokens_per_s_250mhz": 250e6 / pr[0]["cycles"], "checked": pos}


def _predict(a):
    spec, bundle, t, p = a
    return FL.predicted(spec, bundle, t, p)[0]


def quality(model: str, quick: bool, jobs: int) -> None:
    t0 = time.time()
    tag = model + ("-quick" if quick else "")
    cache = ROOT / "build" / "llm" / (tag + "-two-fpga")
    cache.mkdir(parents=True, exist_ok=True)
    n_cal, n_test = (4, 4) if quick else (32, 128)
    if model in LLAMA2C:
        import sentencepiece
        F.MODELS.update(LLAMA2C)
        wfile, text, tokfile = F.files(model)
        sp = sentencepiece.SentencePieceProcessor(model_file=str(tokfile))
        m = M.load_llama2c(wfile)
        f = cache / "tokens.npy"
        toks = np.load(f) if f.exists() else F.stream(text, sp)
        np.save(f, toks)
        cal_w = D.windows(toks, WINDOW, n_cal)
        test_w = D.windows(toks, WINDOW, n_test, start=len(toks) - n_test * WINDOW)
        prompts = [(p, [F.BOS, *sp.encode(p)]) for p in F.PROMPTS[:2]]
        dec, stop, data = sp.decode, -1, "roneneldan/TinyStories TinyStories-valid.txt, llama2.c vocabulary"
    else:
        D.MODELS.update(HF)
        tok = D.tokenizer(model)
        m = M.load_hf(D.model_dir(model))
        cal_w = D.windows(D.wikitext("train", tok), WINDOW, n_cal)
        test_w = D.windows(D.wikitext("test", tok), WINDOW, n_test)
        tpl = ("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n" if model.startswith("SmolLM") else "") \
            + "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
        prompts = [(p, tok.encode(tpl.format(p), add_special_tokens=False).ids) for p in CHAT]
        stop = tok.token_to_id("<|im_end|>")
        assert all(len(i) < 64 for _, i in prompts), "a chat marker is not one token of this vocabulary"
        stop = -1 if stop is None else stop
        dec = lambda ids: tok.decode(ids, skip_special_tokens=False)   # noqa: E731
        data = "Salesforce/wikitext wikitext-2-raw-v1 (calibration: train, numbers: test); chat prompts in the model's template"
    E.WINDOW = WINDOW
    c = m.cfg
    print(f"{model}: {m.n_weights():,} weights, d {c.d}, layers {c.layers}, heads {c.heads}/{c.kv_heads}, "
          f"ffn {c.ffn}, vocab {c.vocab}", flush=True)
    f = cache / "calib.pkl"
    if f.exists():
        cal = pickle.loads(f.read_bytes())
    else:
        cal = B.Calib(m, cal_w)
        f.write_bytes(pickle.dumps(cal))
    E._G.update(m=m, cals={None: (cal, cal_w)}, cache=cache, row_clip_default=False, more_cal=lambda n: None)
    nets = E.build_all(CONFIGS, cache, jobs)
    E._G["nets"] = nets
    print(f"networks built at {time.time() - t0:.0f} s", flush=True)
    tn = E.nll_windows(["FP", *nets], test_w, jobs, "test")
    ppl = {k: E.ppl(v, test_w) for k, v in tn.items()}
    rows = [{"name": k, "test_ppl": ppl[k], "ratio_to_float": ppl[k] / ppl["FP"],
             **({"weight_bits": nets[k].weight_bits()} if k != "FP" else {})} for k in ["FP", *nets]]
    for r in rows:
        print(f"{r['name']:45s} bits {r.get('weight_bits', 32):5.2f}  ppl {r['test_ppl']:8.3f}  x{r['ratio_to_float']:.3f}", flush=True)
    _S.update(m=m, nets=nets)
    for q in nets.values():
        q.warm()
    jl = [(k, ids, 16 if quick else NEW, stop) for _, ids in prompts for k in ("FP", AF4, AF3)]
    with E._pool(min(jobs, len(jl))) as pool:
        gen = list(pool.map(_gen_job, jl))
    texts = []
    for i, (p, ids) in enumerate(prompts):
        g = dict(zip(("float", "af4", "af3"), gen[3 * i:3 * i + 3]))
        texts.append({"prompt": p, "prompt_tokens": len(ids),
                      **{k: dec(v[len(ids):] if model in HF else v) for k, v in g.items()},
                      "af4_first_tokens_equal": next((j for j, (x, y) in enumerate(zip(g["float"], g["af4"])) if x != y),
                                                     min(len(g["float"]), len(g["af4"]))) - len(ids)})
        print(f"\n[{p}]\n float: {texts[-1]['float']}\n AF4:   {texts[-1]['af4']}\n AF3:   {texts[-1]['af3']}", flush=True)
    for q in nets.values():
        q.warm(False)
    lin = {k: list(L.w8.shape) for k, L in nets[AF4].lin.items()}
    res = {"kind": "software: integer reference, nothing on RTL or on a card", "stage": 23,
           "model": model, "license": LICENSE[model], "weights": m.n_weights(), "quick": quick,
           "shape": {"d": c.d, "layers": c.layers, "heads": c.heads, "kv_heads": c.kv_heads, "head_dim": c.head_dim,
                     "ffn": c.ffn, "vocab": c.vocab, "context": c.max_seq},
           "linears": lin, "data": data, "window": WINDOW, "calibration_windows": len(cal_w),
           "test_windows": len(test_w), "test_tokens_scored": sum(len(w) - 1 for w in test_w),
           "rows": rows, "texts": texts}
    if model in LLAMA2C:
        try:
            res["whatif_card"] = whatif(nets[AF4], jobs)
            w = res["whatif_card"]
            print(f"what-if card: image {w['image_bytes']:,} B, {w['cycles']:,} cycles per token "
                  f"({w['tokens_per_s_250mhz']:.1f} tokens/s at 250 MHz)", flush=True)
        except AssertionError as e:
            import traceback
            tb = traceback.extract_tb(e.__traceback__)[-1]
            res["whatif_card"] = {"failed": str(e) or f"{Path(tb.filename).name}:{tb.lineno}: {tb.line}"}
            print("what-if card: the compiler refused:", res["whatif_card"]["failed"], flush=True)
    res["seconds"] = time.time() - t0
    (E.OUT / f"llm_two_fpga_{tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"done in {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------- report
# Device and build numbers the capacity is derived from (every derived number is an ESTIMATE):
URAM_DEVICE = 960            # xcvu47p: 270.0 Mb of UltraRAM (AMD product table) / 288 Kb
URAM_CL = 864                # UltraRAM sites of the CL region of the Small Shell, counted in Vivado on the routed
                             # checkpoint of n16w (fpga/aws_f2/build/scripts/analyze_routed.tcl, stage 23): measured
URAM_N16W = {"memory 16 MiB": 512, "key / value 1 MiB": 32, "wide V memory": 2}   # synthesis of n16w: 546 URAM288
URAM_PER_MIB = 32            # a bank of 1 MiB: 16,384 beats of 512 bit, 64 of the 72 bits of a word used
HOST_HOP_S = 1 / 508.5 - 1 / 530.6   # s6b, measured: host loop 508.5 tokens/s against 530.6 of card time (mean, Python)
HOPS = 2                     # per token: residual A -> B, embedded next token B -> A
OTHER = {  # candidates not run here: shapes read from config.json (model cards), licence as tagged
    "Lite-Oute-1-65M-Instruct": {"weights": 65_020_416, "license": "Apache-2.0", "instruct": True,
                                 "note": "untied table, GQA 16 / 8; quality not measured (our loader takes tied tables); "
                                         "the card calls it experimental"},
    "Minueza-2-96M-Instruct": {"weights": 96_005_280, "license": "Apache-2.0", "instruct": True,
                               "note": "untied table, GQA 12 / 4, ffn 2688; quality not measured"}}
INSTRUCT = {"SmolLM2-135M-Instruct": True, "Monad": True}


def report() -> None:
    usable = URAM_CL
    card_now = 16 << 20
    card_max = (usable - URAM_N16W["wide V memory"]) // URAM_PER_MIB << 20      # weights + key / value together
    cap = {"kind": "UltraRAM sites counted in Vivado (864 of 960 in the CL region, 546 used by n16w); MiB per card derived from them",
           "uram_device": URAM_DEVICE, "uram_cl_region": usable, "uram_n16w": URAM_N16W,
           "card_now_bytes": card_now, "card_all_uram_bytes": card_max,
           "two_cards_now_bytes": 2 * card_now, "two_cards_all_uram_bytes": 2 * card_max}
    runs = {}
    for f in sorted(E.OUT.glob("llm_two_fpga_*.json")):
        d = json.loads(f.read_text())
        if "rows" in d and not d.get("quick"):
            runs[d["model"]] = d
    exact = {k: d["whatif_card"] for k, d in runs.items() if "cycles" in d.get("whatif_card", {})}
    big = max(exact, key=lambda k: runs[k]["weights"])
    cpw = exact[big]["cycles"] / runs[big]["weights"]               # cycles per weight of the largest compiled model
    rows = []
    for name, d in [*runs.items(), *OTHER.items()]:
        w = d["weights"]
        r = {"model": name, "license": d["license"], "weights": w, "instruct": bool(d.get("instruct") or INSTRUCT.get(name)),
             "af4_bytes": w * 4.5 / 8, "af3_bytes": w * 3.5 / 8, "note": d.get("note", "")}
        if "rows" in d:
            q = {x["name"]: x for x in d["rows"]}
            c = d["shape"]
            r.update(ppl_float=q["FP"]["test_ppl"], af4_ratio=q[AF4]["ratio_to_float"], af3_ratio=q[AF3]["ratio_to_float"],
                     shape=c, kv_bytes=c["layers"] * WINDOW * 2 * c["d"] * c["kv_heads"] // c["heads"],
                     data=d["data"], test_tokens=d["test_tokens_scored"], texts=d["texts"])
            wi = d.get("whatif_card", {})
            if "cycles" in wi:
                r.update(image_bytes=wi["image_bytes"], cycles=wi["cycles"], cycles_kind="simulation (what-if card, not built)")
            elif wi:
                r["whatif_failed"] = wi["failed"]
        if "cycles" not in r:
            r.update(cycles=int(w * cpw), cycles_kind=f"estimate: weights x {cpw:.4f} cycles per weight of {big}")
        size = r.get("image_bytes", r["af4_bytes"])
        if "image_bytes" in r:
            # card B holds the tied table as the compiler lays it out (one block per 16 tokens, each on a
            # boundary of C.BLOCK scratchpad rows, with its side rows) and the two lookup tables of the embedding
            kt = c["d"] // 16
            al = C.BLOCK * 64 // 16
            stride = -(-(kt * 128 + -(-kt // 4) * 64) // al) * al
            table = c["vocab"] // 16 * stride + c["vocab"] * 4 + c["vocab"] // 4 * 64
            r["split"] = {"table_card_bytes_min": table, "table_dense_bytes": c["vocab"] // 16 * (kt * 128 + -(-kt // 4) * 64),
                          "other_bytes": r["image_bytes"] - table}
            per = (r["image_bytes"] - table) / c["layers"]           # blocks, their parameters and programs, per layer
            ok = [k for k in range(1, c["layers"] + 1) if k * per <= card_now and table + (c["layers"] - k) * per <= card_now]
            r["split"].update(per_layer_bytes=per, layers_on_card_a=ok, fits_two_cards_now=bool(ok),
                              margin_bytes=max((min(card_now - k * per, card_now - table - (c["layers"] - k) * per) for k in ok), default=None))
        r["tokens_per_s_one_sequence"] = 1 / (r["cycles"] / 250e6 + HOPS * HOST_HOP_S)
        r["fits"] = {"af4_two_cards_now": r["split"]["fits_two_cards_now"] if "split" in r else size <= 2 * card_now, "af4_two_cards_all_uram": size + r.get("kv_bytes", 0) <= 2 * card_max,
                     "af3_two_cards_all_uram": r["af3_bytes"] + r.get("kv_bytes", 0) <= 2 * card_max,
                     "af4_cards_needed_all_uram": int(-(-(r["af4_bytes"] + r.get("kv_bytes", 0)) // card_max))}
        rows.append(r)
    rep = {"kind": "stage 23, step 1: software and arithmetic; nothing ran on RTL or on a card", "stage": 23,
           "adr": "docs/decisions/0033-llm-two-fpga.md", "capacity": cap, "window": WINDOW,
           "host_hop": {"seconds": HOST_HOP_S, "hops_per_token": HOPS,
                        "source": "session s6b (f2.6xlarge), measured: host loop 508.5 tokens/s against 530.6 tokens/s of card "
                                  "time; a mean over 20,400 token runs, no distribution was recorded"},
           "models": rows}
    (E.OUT / "llm_two_fpga.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    mb = lambda b: f"{b / 1e6:.1f}"       # noqa: E731
    yn = lambda v: "yes" if v else "no"   # noqa: E731
    L = ["# A language model on two FPGAs: candidates (stage 23, step 1)", "",
         "ADR: `docs/decisions/0033-llm-two-fpga.md`. Generated by `benchmarks/llm_two_fpga.py report`. "
         "**Software and arithmetic only: nothing here ran on RTL or on a card.**", "",
         "## Capacity of a card", "",
         f"- xcvu47p: {URAM_DEVICE} UltraRAM blocks, {usable} of them in the CL region of the Small Shell (counted in Vivado on "
         "the routed checkpoint of n16w).",
         f"- n16w as built (synthesis): {sum(URAM_N16W.values())} blocks: " + ", ".join(f"{k} {v}" for k, v in URAM_N16W.items()) + ".",
         f"- A card today: {card_now >> 20} MiB of weights and programs + 1 MiB of key / value memory. "
         f"All usable UltraRAM: {card_max >> 20} MiB for weights and key / value together. Two cards: "
         f"{mb(2 * card_now)} MB today, {mb(2 * card_max)} MB with all UltraRAM.", "",
         "## Candidates", "",
         f"Quality: integer reference in software, every activation INT8 as in the transformer unit, windows of {WINDOW} tokens. "
         "Sizes: 4.5 and 3.5 stored bits per weight (AF4 / AF3, G = 1); `image` is the compiled image of n16w where the compiler took the model.", "",
         "| model | licence | weights | instruct | float ppl | AF4 / float | AF3 / float | AF4, MB | image n16w, MB | AF3, MB | key / value, MB | "
         "two cards today (AF4) | two cards, all UltraRAM (AF4 / AF3) | cycles per token | tokens/s, one sequence |",
         "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|"]
    for r in rows:
        f = r["fits"]
        L.append(f"| {r['model']} | {r['license']} | {r['weights']:,} | {yn(r['instruct'])} | "
                 + (f"{r['ppl_float']:.3f} | {r['af4_ratio']:.3f}× | {r['af3_ratio']:.3f}× | " if "ppl_float" in r else "not measured | — | — | ")
                 + f"{mb(r['af4_bytes'])} | {mb(r['image_bytes']) if 'image_bytes' in r else '—'} | {mb(r['af3_bytes'])} | "
                 f"{mb(r['kv_bytes']) if 'kv_bytes' in r else '—'} | {yn(f['af4_two_cards_now'])} | "
                 f"{yn(f['af4_two_cards_all_uram'])} / {yn(f['af3_two_cards_all_uram'])} | {r['cycles']:,} ({r['cycles_kind'].split(':')[0].split(' (')[0]}) | "
                 f"{r['tokens_per_s_one_sequence']:.0f} |")
    L += ["", f"tokens/s: 250 MHz, the cycles of the token plus {HOPS} passes through the host of {HOST_HOP_S * 1e6:.0f} µs each "
          "(the mean host overhead of a token run measured in session s6b; an estimate for two cards). A second card adds memory, not speed: "
          "a token passes both cards one after the other.", ""]
    for r in rows:
        if "split" in r:
            sp = r["split"]
            L.append(f"- {r['model']}: the tied table with its lookups is {mb(sp['table_card_bytes_min'])} MB as laid out today (blocks on {C.BLOCK * 4 // 1024} KiB "
                     f"boundaries; {mb(sp['table_dense_bytes'])} MB of it are weights and side rows), everything else {mb(sp['other_bytes'])} MB; "
                     f"a card today holds {mb(card_now)} MB. "
                     + (f"Split that fits two cards of today: {' or '.join(str(k) for k in sp['layers_on_card_a'])} layers on card A, the rest and the table on "
                        f"card B, {mb(sp['margin_bytes'])} MB to spare on the fuller card." if sp["layers_on_card_a"] else "No split by layers fits two cards of today."))
        if "whatif_failed" in r:
            L.append(f"- {r['model']}: the compiler did not take the model even with larger buffers (`{r['whatif_failed']}`); cycles are an estimate.")
        if r["note"]:
            L.append(f"- {r['model']}: {r['note']}.")
    L += ["", "## Text, float against the integer reference", ""]
    for r in rows:
        for t in r.get("texts", [])[:4 if r["instruct"] else 1]:
            cut = lambda x: " ".join(x.split())[:230]   # noqa: E731
            L += [f"**{r['model']}** — `{t['prompt']}`", "", f"- float: {cut(t['float'])}", f"- AF4: {cut(t['af4'])}",
                  f"- AF3: {cut(t['af3'])}", ""]
    (E.OUT / "llm_two_fpga.md").write_text("\n".join(L))
    print("\n".join(L[:40]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("quality", "report"))
    ap.add_argument("--model", default="stories42M", choices=[*LLAMA2C, *HF])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    if a.cmd == "quality":
        quality(a.model, a.quick, a.jobs)
    else:
        report()


if __name__ == "__main__":
    main()
