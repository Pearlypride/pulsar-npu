#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 22 (ADR-0032): where the cycles of one token go, and what would make it faster.

  python benchmarks/llm_speed.py        ->  results/llm_speed.json, .md, .svg, .ru.svg

Nothing here runs on RTL or on a card. Two kinds of numbers, each labelled in the output:

  * SIMULATION: the cycle model the RTL is verified against (pulsar.perf.cyclesim) on the
    token program of the stories15M bundle and the on-chip memory of configuration n16t.
    The baseline must give the number measured on the card (session s4). The profile is that
    run seen cycle by cycle; "reorder" is the same RTL with the program's instructions in
    another order.
  * ESTIMATE: the same model with ``whatif`` switches and a rewritten program standing for
    hardware that does not exist (a wider weight path, a faster arg-max, wider key / value
    rows), and one figure by arithmetic (N = 32). No RTL, no timing closure behind them.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from pulsar.f2 import spec as S  # noqa: E402
from pulsar.f2.llm import Bundle  # noqa: E402
from pulsar.isa.encoding import Buf, Program, Sub, decode  # noqa: E402
from pulsar.perf.cyclesim import Probe, simulate  # noqa: E402
from pulsar.perf.tfm import FLUSH  # noqa: E402

RES = ROOT / "benchmarks" / "results"
BUNDLE = RES / "llm_f2_bundle" / "stories15M"
SPEC = S.CONFIGS["n16t"].on_sram()
MEASURED = 1_741_573                      # cycles per token on the card, session s4 (f2_llm.json)
GPU_X = 1.42                              # A10G fp32 batch 1 against PULSAR per token (gpu_vs_pulsar.json)

# category: (EN, RU, front states or VEC operations)
CATS = [
    ("burst", "weights into the array: WBUF → decoder → array, 16 beats per tile",
     "веса в массив: WBUF → декодер → массив, 16 тактов на плитку"),
    ("dma_wait", "waiting for the DMA: weights from the memory to WBUF",
     "ожидание DMA: веса из памяти в WBUF"),
    ("decode", "AF4 decoder set-up before every tile (side row), 2 cycles",
     "подготовка декодера AF4 перед каждой плиткой, 2 такта"),
    ("attn_kv", "attention: walks of the key / value memory (scores, mix)",
     "attention: проходы по памяти KV (скалярные произведения, смесь)"),
    ("attn_rest", "attention: softmax, 1 / sum, requantization",
     "attention: softmax, 1 / сумма, реквантизация"),
    ("argmax", "arg-max over the 32,000 logits, one per cycle",
     "arg-max по 32 000 логитов, один за такт"),
    ("rq", "requantization and residual add", "реквантизация и остаточное сложение"),
    ("norm", "RMSNorm", "RMSNorm"),
    ("rope_mlp_emb", "rotary positions, gated MLP product, embedding",
     "ротация позиций, вентильное произведение MLP, эмбеддинг"),
    ("overhead", "instruction overhead: one cycle between instructions",
     "накладные расходы: такт между командами"),
    ("drain", "waiting for the array and post-processing to drain",
     "ожидание, пока опустеют массив и постобработка"),
]


def _nm(x) -> str:
    return type(x).__name__


def load():
    b = Bundle.load(BUNDLE)
    return b, [decode(w) for w in b.words("token")]


def _words(ins) -> list:
    raw = Program(ins).to_bytes()
    return [int.from_bytes(raw[k:k + 16], "little") for k in range(0, len(raw), 16)]


def steps(ins) -> list:
    """The token program as (DMA instructions, compute instructions) per step."""
    out, d, c, mode = [], [], [], "d"
    for x in ins[:-1]:
        is_d = _nm(x) == "Load" or (_nm(x) == "Sync" and int(x.queue) == 0)
        if is_d and mode == "c":
            out.append((d, c))
            d, c, mode = [], [], "d"
        if is_d:
            d.append(x)
        else:
            c.append(x)
            mode = "c"
    out.append((d, c))
    return out


def reorder(ins) -> list:
    """The LOADs of step k + 1 before the GEMMs of step k. The fetch unit dispatches in
    program order and the compute queue holds 8 instructions, so as compiled the LOADs of
    the next step reach the DMA only when the current step is 8 tiles from its end."""
    st = steps(ins)
    out = list(st[0][0])
    for k in range(len(st)):
        if k + 1 < len(st):
            out += st[k + 1][0]
        out += st[k][1]
    return out + [ins[-1]]


def wide(ins, r: int) -> list:
    """The LOADs for a port r times wider: a WBUF / parameter / table row holds r of today's."""
    out = []
    for x in ins:
        if _nm(x) == "Load":
            x = dataclasses.replace(x)
            if x.buf in (Buf.W, Buf.V, Buf.L):
                x.seg_rows = -(-x.seg_rows // r)
            x.dram_addr = x.dram_addr // (16 * r) * (16 * r)
        out.append(x)
    return out


def run(ins, axi_w: int = 128, whatif: dict | None = None, probe=None) -> dict:
    b, _ = load()
    sh = b.shape
    cfg = dataclasses.replace(SPEC.cfg, axi_w=axi_w)
    path = SPEC.path(SPEC.mem) if axi_w == 128 else S.F2Path(SPEC.mem, cfg.beat_bytes)
    r = simulate(_words(ins), cfg, path, b.token_addr // (axi_w // 8) * (axi_w // 8), whatif=whatif, probe=probe,
                 tfm={"token": 1, "pos": 0, "d": sh["d"], "heads": sh["heads"], "hd": sh["hd"], "ctx": sh["ctx"]})
    return dict(r.counters)


# ----------------------------------------------------------------------------- the profile
class _Profile(Probe):
    def __init__(self, ins):
        self.ins, self.c = ins, collections.Counter()

    def cycle(self, t, s):
        f, k = s["front"], s["cmp_idx"]
        sub = Sub(self.ins[k].sub).name if f.startswith("VEC") and k >= 0 else ""
        self.c[(f, sub)] += 1
        self.c["dma_busy"] += bool(s["dma_busy"])
        self.c["array_row"] += bool(s["row_in"])


def profile() -> dict:
    b, ins = load()
    p = _Profile(ins)
    cnt = run(ins, probe=p)
    c = p.c
    sh = b.shape
    hr = sh["hd"] // SPEC.cfg.n
    kv = sh["layers"] * sh["heads"] * 2 * (1 + sh["ctx"] * hr + FLUSH)       # the two walks per head
    vec = lambda name: c[("VEC_RUN", name)]  # noqa: E731
    cat = {
        "burst": c[("BURST", "")] + c[("BURST_WAIT", "")],
        "dma_wait": c[("SYNC_WAIT", "")],
        "decode": c[("CB0", "")] + c[("CB1", "")],
        "attn_kv": kv, "attn_rest": vec("ATTN") - kv,
        "argmax": vec("ARGMAX"), "rq": vec("RQ"), "norm": vec("NORM"),
        "rope_mlp_emb": vec("ROPE") + vec("MLP") + vec("EMB"),
        "overhead": c[("IDLE", "")],
        "drain": c[("SYNC_DRAIN", "")] + sum(v for (k, v) in c.items() if isinstance(k, tuple) and k[0] == "VEC_DRAIN"),
    }
    assert sum(cat.values()) == cnt["cycles"], (sum(cat.values()), cnt["cycles"])
    kinds = collections.Counter(_nm(x) for x in ins)
    return {"cycles": cnt["cycles"], "counters": cnt, "categories": cat,
            "array_row_cycles": c["array_row"], "dma_busy_cycles": c["dma_busy"],
            "instructions": dict(kinds), "tiles": kinds["Gemm"], "steps": len(steps(ins))}


# ----------------------------------------------------------------------------- the options
def _n32(shape: dict, reorder_cycles: int, tiles16: int) -> dict:
    """N = 32 by arithmetic: a quarter of the tiles, 32 beats + 2 + 1 cycles each, everything
    else as in the reordered run (the transformer unit assumed unchanged)."""
    d, f, v, L = shape["d"], shape["ffn"], shape["vocab"], shape["layers"]
    t = lambda co, ci: -(-co // 32) * -(-ci // 32)  # noqa: E731
    tiles = L * (4 * t(d, d) + 2 * t(f, d) + t(d, f)) + t(v, d) + t(32, d)
    other = reorder_cycles - tiles16 * 19
    return {"tiles": tiles, "cycles": tiles * 35 + other}


VARIANTS = [   # key, kind, port bits, whatif, rewrite
    ("baseline", "simulation", 128, None, "as"),
    ("reorder", "simulation", 128, None, "re"),
    ("reorder_nocb", "estimate", 128, {"cb": False}, "re"),
    ("rows2_128", "estimate", 128, {"cb": False, "burst": 8}, "re"),
    ("rows4_256", "estimate", 256, {"cb": False, "burst": 4}, "re"),
    ("rows8_512", "estimate", 512, {"cb": False, "burst": 2}, "re"),
    ("rows8_512_cb", "estimate", 512, {"burst": 2}, "re"),
    ("rows8_512_asis", "estimate", 512, {"cb": False, "burst": 2}, "as"),
    ("rows8_argmax", "estimate", 512, {"cb": False, "burst": 2, "argmax_lanes": 16}, "re"),
    ("rows8_argmax_kv", "estimate", 512, {"cb": False, "burst": 2, "argmax_lanes": 16, "kv_wide": True}, "re"),
]


def _variant(v) -> tuple:
    key, kind, bits, whatif, how = v
    _, ins = load()
    prog = reorder(ins) if how == "re" else ins
    if bits != 128:
        prog = wide(prog, bits // 128)
    return key, {"kind": kind, "port_bits": bits, "whatif": whatif or {}, "reordered": how == "re",
                 "counters": run(prog, bits, whatif)}


def variants(jobs: int) -> dict:
    with mp.get_context("fork").Pool(jobs) as pool:
        out = dict(pool.map(_variant, VARIANTS))
    assert out["baseline"]["counters"]["cycles"] == MEASURED, "the model no longer gives the card's number"
    return out


# ----------------------------------------------------------------------------- outputs
def _svg(prof: dict, lang: str) -> str:
    cat, total = prof["categories"], prof["cycles"]
    rows = sorted(((cat[k], en if lang == "en" else ru) for k, en, ru in CATS), reverse=True)
    W, left, bar_w, rh = 1180, 560, 420, 34
    H = 92 + rh * len(rows) + 46
    ink, ink2, grid, fill = "#1c2330", "#5b6677", "#d9dee7", "#3b6fd4"
    num = (lambda x: f"{x:,}".replace(",", " ")) if lang == "ru" else (lambda x: f"{x:,}")
    pct = lambda x: (f"{100 * x / total:.1f}".replace(".", ",") if lang == "ru" else f"{100 * x / total:.1f}") + " %"  # noqa: E731
    title = ("One token of stories15M on PULSAR n16t: where the cycles go" if lang == "en"
             else "Один токен stories15M на PULSAR n16t: куда уходят такты")
    sub = (f"{num(total)} cycles = the count measured on the card (s4); split by the cycle model (simulation)"
           if lang == "en" else
           f"{num(total)} тактов = число, измеренное на карте (s4); разложение по потактовой модели (симуляция)")
    foot = ((f"The array takes an activation row in {num(prof['array_row_cycles'])} cycles: "
             f"{pct(prof['array_row_cycles'])} of the token. Source: benchmarks/llm_speed.py")
            if lang == "en" else
            (f"Массив принимает строку активаций в {num(prof['array_row_cycles'])} тактах: "
             f"{pct(prof['array_row_cycles'])} токена. Источник: benchmarks/llm_speed.py"))
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Inter, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="24" y="34" font-size="21" font-weight="600" fill="{ink}">{title}</text>',
         f'<text x="24" y="60" font-size="14" fill="{ink2}">{sub}</text>']
    top = rows[0][0]
    for i, (v, name) in enumerate(rows):
        y = 84 + i * rh
        w = max(2, bar_w * v / top)
        o.append(f'<text x="{left - 14}" y="{y + 19}" font-size="14" fill="{ink}" text-anchor="end">{name}</text>')
        o.append(f'<line x1="{left}" y1="{y + rh - 3}" x2="{W - 24}" y2="{y + rh - 3}" stroke="{grid}" stroke-width="1"/>')
        o.append(f'<path d="M{left},{y + 4} h{w - 4:.1f} a4,4 0 0 1 4,4 v14 a4,4 0 0 1 -4,4 h-{w - 4:.1f} z" fill="{fill}"/>')
        o.append(f'<text x="{left + w + 10:.1f}" y="{y + 20}" font-size="14" fill="{ink}">{num(v)}</text>')
        o.append(f'<text x="{W - 24}" y="{y + 20}" font-size="14" fill="{ink2}" text-anchor="end">{pct(v)}</text>')
    o.append(f'<text x="24" y="{H - 16}" font-size="13" fill="{ink2}">{foot}</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


def _md(res: dict) -> str:
    p, v = res["profile"], res["variants"]
    total = p["cycles"]
    mhz = SPEC.clock_mhz
    tps = lambda c: mhz * 1e6 / c  # noqa: E731
    o = ["# Stage 22: the cycles of one token, and what would make it faster", "",
         "Generated by `benchmarks/llm_speed.py` (`make llm-speed`). Nothing here ran on RTL or on a card.",
         f"Model: stories15M, configuration n16t, on-chip memory, {mhz:.0f} MHz. The baseline of the cycle model is",
         f"{total:,} cycles, the number measured on the card in session s4.", "",
         "## Profile of one token (simulation)", "",
         "| where the compute engine is | cycles | share |", "|---|---:|---:|"]
    for k, en, _ in sorted(CATS, key=lambda c: -p["categories"][c[0]]):
        o.append(f"| {en} | {p['categories'][k]:,} | {100 * p['categories'][k] / total:.1f} % |")
    o += [f"| **one token** | **{total:,}** | 100 % |", "",
          f"- The array takes an activation row in {p['array_row_cycles']:,} cycles, {100 * p['array_row_cycles'] / total:.1f} % of",
          f"  the token: one row per tile, {p['tiles']:,} tiles. For the rest of a tile's 19 cycles its 256",
          "  multipliers wait for the next 256 weights, which arrive 16 per cycle.",
          f"- The DMA is busy in {p['dma_busy_cycles']:,} cycles ({100 * p['dma_busy_cycles'] / total:.1f} %), at about one 128-bit beat per",
          "  cycle. The memory behind it gives 512 bits per cycle; the port takes a quarter.",
          "- The program loads step k + 1 into the other half of the buffers while step k computes, but the",
          "  fetch unit dispatches in program order and the compute queue holds 8 instructions: the LOADs of",
          "  the next step start only when the current step is 8 tiles from its end. That is the",
          "  \"waiting for the DMA\" row.",
          f"- Program: {p['instructions'].get('Gemm', 0):,} GEMM, {p['instructions'].get('Load', 0):,} LOAD, "
          f"{p['instructions'].get('Sync', 0):,} SYNC, {p['instructions'].get('Vec', 0):,} VEC in {p['steps']:,} steps.",
          "", "![profile](llm_speed.svg)", "",
          "## Options", "",
          "| option | label | cycles per token | against today | tokens/s at 250 MHz | against the A10G |",
          "|---|---|---:|---:|---:|---:|"]
    names = {
        "baseline": "today (n16t)",
        "reorder": "A. compiler: LOADs of step k + 1 before the GEMMs of step k",
        "reorder_nocb": "A + B. no decoder set-up cycles per tile",
        "rows2_128": "A + B + C2. two weight rows per cycle, 128-bit port",
        "rows4_256": "A + B + C4. four weight rows per cycle, 256-bit port",
        "rows8_512": "A + B + C8. eight weight rows per cycle, 512-bit port",
        "rows8_512_cb": "A + C8 (the decoder set-up kept)",
        "rows8_512_asis": "B + C8 (the program order kept)",
        "rows8_argmax": "A + B + C8 + D. arg-max 16 logits per cycle",
        "rows8_argmax_kv": "A + B + C8 + D + E. a key / value row per head",
    }
    gpu = tps(total) * GPU_X
    for key, _, _, _, _ in VARIANTS:
        c = v[key]["counters"]["cycles"]
        o.append(f"| {names[key]} | {v[key]['kind']} | {c:,} | {total / c:.2f}× | {tps(c):,.1f} | {tps(c) / gpu:.2f}× |")
    n32 = res["n32"]
    o += [f"| N = 32 array with A, 256-bit port (arithmetic: {n32['tiles']:,} tiles × 35 cycles) | estimate | "
          f"{n32['cycles']:,} | {total / n32['cycles']:.2f}× | {tps(n32['cycles']):,.1f} | {tps(n32['cycles']) / gpu:.2f}× |", "",
          f"- \"Against the A10G\": the GPU at batch 1 in fp32 is {GPU_X}× today's PULSAR per token",
          "  (`gpu_vs_pulsar.json`, measured in g1), taken here as a fixed number of tokens per second.",
          "- Tokens per second assume 250 MHz. Options B to E are new RTL: if the build closes timing only at a",
          "  lower clock, the tokens per second fall with it; the cycles do not.",
          "- In every option the length of every instruction still depends on the program and the shape of",
          "  the model only. None makes a token's time depend on the data.", "",
          "**Кратко (RU).** Симуляция и оценки, без RTL и без карты. Базовая модель даёт 1 741 573 такта, число",
          "с карты (s4). Массив принимает строку активаций всего в 3,4 % тактов; больше половины токена уходит на",
          "подачу весов в массив по 16 в такт, ещё 22 % — на ожидание DMA из-за порядка команд в программе.",
          "Перестановка команд в компиляторе (без RTL) даёт ×1,29. Широкий тракт весов (512 бит, восемь строк",
          "весов за такт) с перестановкой даёт ×3,55, с быстрым arg-max и широкими строками KV — ×4,05. Массив",
          "32×32 по оценке даёт ×2,3: узкое место не число умножителей, а подача весов.", ""]
    return "\n".join(o)


def main() -> None:
    jobs = min(len(VARIANTS), mp.cpu_count())
    prof = profile()
    var = variants(jobs)
    b, _ = load()
    res = {"model": "stories15M", "config": "n16t", "memory": "on-chip", "clock_mhz": SPEC.clock_mhz,
           "measured_cycles_s4": MEASURED, "bundle_sha256": b.sha256, "profile": prof, "variants": var,
           "n32": {"kind": "estimate", **_n32({**b.shape, **b.meta.get("shape", {})}, var["reorder"]["counters"]["cycles"],
                                              prof["tiles"])}}
    (RES / "llm_speed.json").write_text(json.dumps(res, indent=1) + "\n")
    (RES / "llm_speed.md").write_text(_md(res))
    (RES / "llm_speed.svg").write_text(_svg(prof, "en"))
    (RES / "llm_speed.ru.svg").write_text(_svg(prof, "ru"))
    for k, v in var.items():
        print(f"{k:18s} {v['counters']['cycles']:>9,}  x{MEASURED / v['counters']['cycles']:.2f}")
    print("n32", res["n32"])


if __name__ == "__main__":
    main()
