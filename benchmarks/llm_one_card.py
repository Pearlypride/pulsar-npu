#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 23, step 2a (ADR-0033): does stories42M fit ONE card? SOFTWARE ONLY, nothing here
ran on RTL or on a card.

  run      the image of stories42M (AF4, G = 1) for a what-if configuration n16w, compiled in
           the layouts that are candidates (table as today / dense, context 256 / 128) with
           the cycle model of each; and the quality of mixes of AF3 and AF4 against float
           (integer reference, every activation INT8, windows of 256 tokens)
           -> results/llm_one_card_stories42M.json
  report   results/llm_one_card.md: bytes and UltraRAM blocks against the CL region

  python benchmarks/llm_one_card.py run [--jobs N]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import llm_two_fpga as T  # noqa: E402
from llm_two_fpga import B, C, D, E, F, FL, F2S, M  # noqa: E402

MODEL = "stories42M"
URAM_CL = 864                 # UltraRAM sites of the CL region (Vivado, measured; ADR-0033)
URAM_OTHER = 2                # the wide V memory of the transformer unit (n16w as built)
URAM_PER_MIB = 32             # a bank: 16,384 beats of 512 bit, 64 of the 72 bits of a block
BRAM_CL, BRAM_USED = 1788, 80.5   # block RAM tiles of the CL region and those of n16w (Vivado, measured)
ATT, MLP = ("q", "k", "v", "o"), ("gate", "up", "down")
G = {"method": "gptq", "bits": E.A8, "aff_group": 1}


def mixes(names: list) -> dict:
    def mk(pick):
        return {"formats": {n: ("AF3" if pick(n) else "AF4") for n in ["head", *names]}, **G}
    kind = lambda n: n.split(".")[-1]          # noqa: E731
    layer = lambda n: int(n.split(".")[0]) if n != "head" else -1   # noqa: E731
    return {
        "AF3 the table only": mk(lambda n: n == "head"),
        "AF3 attention only (q, k, v, o)": mk(lambda n: kind(n) in ATT),
        "AF3 MLP only (gate, up, down)": mk(lambda n: kind(n) in MLP),
        "AF3 layers 4-7 only": mk(lambda n: layer(n) >= 4),
        "AF3 layers 0-3 only": mk(lambda n: 0 <= layer(n) < 4),
        "AF3 all layers, the table AF4": mk(lambda n: n != "head"),
        "AF3 MLP and the table": mk(lambda n: n == "head" or kind(n) in MLP),
    }


def card(q, ctx: int, dense: bool, jobs: int) -> dict:
    c = q.cfg
    kv_rows = 1 << int(np.ceil(np.log2(c.layers * ctx * 2 * c.d // 16)))
    cfg = replace(F2S.N16W.cfg, kv_rows=kv_rows, wbuf_rows=512, abuf_rows=8192, acc_rows=2048)
    C.VEC_LEN = 4096
    img = C.compile_llm(q, cfg, 512 << 20, context=ctx, early_load=True, dense_table=dense)
    bundle = FL.bundle_of(img)
    aw = int(np.ceil(np.log2(len(bundle.data) / 64)))
    spec = replace(F2S.N16W, cfg=cfg, sram_aw=aw).on_sram()
    pos = [(1, 0), (c.vocab - 1, ctx - 1), (12345 % c.vocab, 100)]
    with E._pool(min(jobs, 3)) as pool:
        pr = list(pool.map(T._predict, [(spec, bundle, t, p) for t, p in pos]))
    same = all(x == pr[0] for x in pr)
    return {"context": ctx, "dense_table": dense, "image_bytes": len(bundle.data),
            "info": {k: v for k, v in img.info.items() if k not in ("tiles", "shape")}, "tiles": img.info["tiles"],
            "one_cycle_count_for_every_token_and_position": same, "cycles": pr[0]["cycles"],
            "cycles_seen": sorted({x["cycles"] for x in pr}), "tokens_per_s_250mhz": 250e6 / pr[0]["cycles"]}


def run(jobs: int) -> None:
    import sentencepiece
    t0 = time.time()
    cache = ROOT / "build" / "llm" / (MODEL + "-two-fpga")
    cache.mkdir(parents=True, exist_ok=True)
    F.MODELS.update(T.LLAMA2C)
    wfile, text, tokfile = F.files(MODEL)
    sp = sentencepiece.SentencePieceProcessor(model_file=str(tokfile))
    m = M.load_llama2c(wfile)
    f = cache / "tokens.npy"
    toks = np.load(f) if f.exists() else F.stream(text, sp)
    np.save(f, toks)
    cal_w = D.windows(toks, T.WINDOW, 32)
    test_w = D.windows(toks, T.WINDOW, 128, start=len(toks) - 128 * T.WINDOW)
    E.WINDOW = T.WINDOW
    f = cache / "calib.pkl"
    if f.exists():
        cal = pickle.loads(f.read_bytes())
    else:
        cal = B.Calib(m, cal_w)
        f.write_bytes(pickle.dumps(cal))
    E._G.update(m=m, cals={None: (cal, cal_w)}, cache=cache, row_clip_default=False, more_cal=lambda n: None)
    configs = {**T.CONFIGS, **mixes(m.linear_names())}
    nets = E.build_all(configs, cache, jobs)
    E._G["nets"] = nets
    print(f"networks built at {time.time() - t0:.0f} s", flush=True)
    cards = []
    for ctx, dense in ((256, False), (256, True), (128, True)):
        cards.append(card(nets[T.AF4], ctx, dense, jobs))
        w = cards[-1]
        print(f"card ctx {ctx} dense {dense}: image {w['image_bytes']:,} B, table {w['info']['table_bytes']:,}, "
              f"program {w['info']['program_bytes']:,}, {w['cycles']:,} cycles, one count: "
              f"{w['one_cycle_count_for_every_token_and_position']}", flush=True)
    tn = E.nll_windows(["FP", *nets], test_w, jobs, "test")
    ppl = {k: E.ppl(v, test_w) for k, v in tn.items()}
    shapes = {k: list(L.w8.shape) for k, L in nets[T.AF4].lin.items()}
    rows = []
    for k in ["FP", *nets]:
        r = {"name": k, "test_ppl": ppl[k], "ratio_to_float": ppl[k] / ppl["FP"]}
        if k != "FP":
            r["weight_bits"] = nets[k].weight_bits()
            r["af3_weights"] = int(sum(np.prod(shapes[n]) for n, L in nets[k].lin.items() if L.fmt == "AF3"))
            r["af3_table"] = nets[k].lin["head"].fmt == "AF3"
        rows.append(r)
        print(f"{k:45s} ppl {r['test_ppl']:8.3f}  x{r['ratio_to_float']:.3f}", flush=True)
    c = m.cfg
    res = {"kind": "software: compiler, cycle model and integer reference; nothing on RTL or on a card", "stage": 23,
           "model": MODEL, "weights": m.n_weights(),
           "shape": {"d": c.d, "layers": c.layers, "heads": c.heads, "ffn": c.ffn, "vocab": c.vocab},
           "linears": shapes, "window": T.WINDOW, "test_windows": len(test_w), "cards": cards, "rows": rows,
           "seconds": time.time() - t0}
    (E.OUT / f"llm_one_card_{MODEL}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


def blocks(image: int, kv: int) -> int:
    """UltraRAM blocks: the memory in slices of 256 KiB (8 blocks: one row of the cascade of a
    bank), the key / value memory in whole blocks, the wide V memory."""
    q = 256 << 10
    return -(-image // q) * 8 + -(-kv * 8 // (4096 * 64)) + URAM_OTHER


def report() -> None:
    d = json.loads((E.OUT / f"llm_one_card_{MODEL}.json").read_text())
    c0, c1, c2 = d["cards"]
    i1 = c1["info"]
    img, kv, prog = c1["image_bytes"], i1["kv_bytes"], i1["program_bytes"]
    par = i1["weights_and_parameters_bytes"] - i1["table_bytes"] - i1["layer_weight_bytes"]
    ratio = {r["name"]: r["ratio_to_float"] for r in d["rows"]}
    tile3 = 32                                   # bytes an AF3 tile is shorter than an AF4 tile (96 against 128)
    lay = {k: v for k, v in d["linears"].items() if k != "head"}
    tiles = lambda pick: sum(a * b // 256 for k, (a, b) in lay.items() if pick(k))   # noqa: E731
    kind = lambda n: n.split(".")[-1]            # noqa: E731
    af3 = {"AF3 attention only (q, k, v, o)": tiles(lambda n: kind(n) in ATT) * tile3,
           "AF3 layers 4-7 only": tiles(lambda n: int(n.split(".")[0]) >= 4) * tile3,
           "AF3 MLP only (gate, up, down)": tiles(lambda n: kind(n) in MLP) * tile3,
           "AF3 all layers, the table AF4": tiles(lambda n: True) * tile3}
    tab3 = i1["table_bytes"] - 2000 * 4096       # an AF3 block (3,072 + 512 bytes) still starts on 2 KiB: 4 KiB a block
    af3["AF3 the table only"] = tab3
    af3[T.AF3] = af3["AF3 all layers, the table AF4"] + tab3
    af3["AF3 MLP and the table"] = af3["AF3 MLP only (gate, up, down)"] + tab3
    bram = lambda b: -(-b * 8 // 36864)          # noqa: E731  block RAM tiles (36 Kb) for b bytes
    free = BRAM_CL - BRAM_USED
    V = []

    def v(name, image, kvb, q, rtl, br=0, cyc=c1["cycles"], kind="simulation"):
        n = blocks(image, kvb)
        V.append({"variant": name, "image_bytes": image, "kv_uram_bytes": kvb, "uram": n, "spare_pct": 100 * (1 - n / URAM_CL),
                  "bram_tiles": br, "ppl_ratio": q, "cycles": cyc, "cycles_kind": kind, "new_rtl": rtl})

    q4 = ratio[T.AF4]
    v("0. layout of today (step 1 study)", c0["image_bytes"], kv, q4, "memory 30 MiB")
    v("1. dense table (the plan of step 2b)", img, kv, q4, "memory 27 MiB")
    v("2. dense table, context 128", c2["image_bytes"], c2["info"]["kv_bytes"], q4, "memory 27 MiB", cyc=c2["cycles"])
    v("3. dense table, key / value memory in block RAM", img, 0, q4, "key / value memory in block RAM", bram(kv))
    v("4. as 3, programs in block RAM banks too", img - prog, 0, q4,
      "key / value memory and 3 banks of the memory in block RAM", bram(kv) + bram(3 << 20))
    for k in ("AF3 attention only (q, k, v, o)", "AF3 layers 4-7 only", "AF3 MLP only (gate, up, down)"):
        v(f"5. as 3, {k}", img - af3[k], 0, ratio[k], "key / value memory in block RAM; AF3 in the 512-bit weight path",
          bram(kv), None, "not modelled")
    v("6. dense table, AF3 everywhere, key / value in UltraRAM", img - af3[T.AF3], kv, ratio[T.AF3],
      "AF3 in the 512-bit weight path", 0, None, "not modelled")
    v("7. dense table, a GEMM that repeats (program of a few KiB), context 128", c2["image_bytes"] - prog, c2["info"]["kv_bytes"], q4,
      "a new instruction in the fetch unit", 0, None, "not modelled")
    out = {"kind": "compiler and cycle model (simulation), integer reference (software), arithmetic on their numbers; "
                   "UltraRAM and block RAM sites of the CL region measured in Vivado",
           "uram_cl": URAM_CL, "bram_tiles_cl": BRAM_CL, "bram_tiles_free": free,
           "dense": {"image_bytes": img, "table": i1["table_bytes"], "layer_weights": i1["layer_weight_bytes"],
                     "parameters_and_tables": par, "programs": prog, "kv": kv},
           "af3_saves_bytes": af3, "variants": V, "quality": d["rows"]}
    (E.OUT / "llm_one_card.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    n = lambda x: f"{x:,}"                       # noqa: E731
    L = ["# stories42M on one card: does it fit? (stage 23, step 2a)", "",
         "ADR: `docs/decisions/0033-llm-two-fpga.md`. Generated by `benchmarks/llm_one_card.py report`. "
         "**Compiler, cycle model and integer reference only: nothing here ran on RTL or on a card.**", "",
         "## The image, exactly (compiler, AF4, G = 1, configuration n16w with larger buffers)", "",
         "| part | bytes |", "|---|---:|",
         f"| tied table, as laid out today | {n(c0['info']['table_bytes'])} |",
         f"| tied table, dense (side rows on 512-byte blocks of their own) | {n(i1['table_bytes'])} |",
         f"| weights of the 8 layers | {n(i1['layer_weight_bytes'])} |",
         f"| parameter rows, multiplier and rotary tables, GELU tables | {n(par)} |",
         f"| programs ({n(i1['instructions'])} instructions of 16 bytes) | {n(prog)} |",
         f"| **image, dense table** | **{n(img)}** ({img / 2**20:.3f} MiB) |",
         f"| key / value memory, 8 layers, context 256 | {n(kv)} |",
         f"| **image + key / value** | **{n(img + kv)}** ({(img + kv) / 2**20:.3f} MiB) |", "",
         f"The CL region has {URAM_CL} UltraRAM blocks (Vivado, measured); 32 blocks hold 1 MiB (64 of the 72 bits of a block "
         f"are used); {URAM_OTHER} blocks are the wide V memory. So {URAM_CL - URAM_OTHER} blocks hold "
         f"{(URAM_CL - URAM_OTHER) / 32:.3f} MiB = {n((URAM_CL - URAM_OTHER) * 32768)} bytes. Block RAM of the region: "
         f"{BRAM_CL} tiles of 36 Kb, {free:g} free (Vivado, measured).", "",
         "The dense table costs no cycles: the cycle model gives "
         f"{n(c1['cycles'])} cycles per token for both layouts, one count for every token and position checked "
         f"({250e6 / c1['cycles']:.1f} tokens per second at 250 MHz; simulation, memory timing of the 16 MiB build).", "",
         "## Variants", "",
         "| variant | image in UltraRAM, bytes | UltraRAM blocks | spare of 864 | block RAM tiles | perplexity / float | cycles per token | new RTL |",
         "|---|---:|---:|---:|---:|---:|---:|---|"]
    for x in V:
        cyc = f"{n(x['cycles'])} (simulation)" if x["cycles"] else "not modelled"
        L.append(f"| {x['variant']} | {n(x['image_bytes'])} | {x['uram']} | {x['spare_pct']:+.1f} % | {x['bram_tiles'] or '—'} | "
                 f"{x['ppl_ratio']:.3f}× | {cyc} | {x['new_rtl']} |")
    L += ["", "UltraRAM blocks: the memory in slices of 256 KiB (8 blocks), the key / value memory if it stays in UltraRAM "
          "(64 blocks at context 256), 2 blocks of the wide V memory. Block RAM tiles: bits / 36 Kb, no rounding to the shape of a memory "
          "(estimate). AF3 sizes: 96 bytes a tile instead of 128 (arithmetic; the compiler of n16w has no AF3 yet).", "",
          "## Quality of the mixes (software, integer reference, 128 windows of 256 tokens of TinyStories-valid)", "",
          "| weights | bits per weight | perplexity | to float | bytes saved in the dense image |", "|---|---:|---:|---:|---:|"]
    for r in d["rows"]:
        L.append(f"| {r['name']} | {r.get('weight_bits', 32):.2f} | {r['test_ppl']:.3f} | {r['ratio_to_float']:.3f}× | "
                 f"{n(af3[r['name']]) if r['name'] in af3 else '—'} |")
    (E.OUT / "llm_one_card.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--jobs", type=int, default=0)
    a = ap.parse_args()
    import os
    report() if a.cmd == "report" else run(a.jobs or os.cpu_count())


if __name__ == "__main__":
    main()
