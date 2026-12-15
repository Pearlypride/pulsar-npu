#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 21: the video "PULSAR inside" (EN, RU), 1920 x 1080, 30 fps, H.264, -16 LUFS.

  media/video/deep/build.py --stills          one still per line and a sheet per language (no voice needed)
  media/video/deep/build.py --out DIR         pulsar_inside_{en,ru}.mp4, .srt, chapters, timeline.json

Every line of media/video/deep/script.py is one voice take and one picture. The picture is
drawn from the repository: code and reports are rendered from their files (the lines are
checked again by sw/tests/test_deep_video.py), screenshots are the masked PNGs of docs/img/aws,
numbers come from out/numbers.json (data.py), and the recordings of the card are the stage-20
scenes (media/video/build.py), drawn by that code. Every picture names its source on screen;
every number carries its label (measured, simulation, Vivado report, estimate, public, plan).
The voice: the takes of media/video/deep/selection.json (SHA-256 checked), placed LEAD s after
the picture starts, nothing sped up. Subtitles are burned in and written as .srt, from the
same text. Frames are rendered in parallel pieces and joined without re-encoding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "media" / "video"))
sys.path.insert(0, str(HERE))


def _stage20_builder():
    """media/video/build.py (stage 20) under the module name "build", which this file also has."""
    import importlib.util
    m = sys.modules.get("build")
    if m is None or not hasattr(m, "Video"):
        spec = importlib.util.spec_from_file_location("build", ROOT / "media" / "video" / "build.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules["build"] = m
        spec.loader.exec_module(m)
    return m


v20 = _stage20_builder()
import data              # noqa: E402
import script as S       # noqa: E402

W, H, FPS = 1920, 1080, 30
TITLE = 3.5                                   # s, the opening card (silent)
OUT = HERE / "out"
TAKES = HERE / "takes"
REPO = "github.com/Pearlypride/pulsar-npu"
BG, PANEL, EDGE, INK, INK2, MUTED = v20.BG, v20.PANEL, v20.EDGE, v20.INK, v20.INK2, v20.MUTED
GREEN, AMBER, ORANGE, RED, BLUE = v20.GREEN, v20.AMBER, v20.ORANGE, v20.RED, v20.BLUE
VIOLET = (170, 140, 235)
CONTENT = (60, 92, 1860, 900)                 # the picture; the subtitles live below 950
V20_SCALE = 0.84

LABELS = {  # label: colour, EN, RU (the order is the order of the pills)
    "measured": (GREEN, "measured", "измерено"),
    "simulation": (BLUE, "simulation", "симуляция"),
    "vivado": ((120, 170, 255), "Vivado report", "отчёт Vivado"),
    "estimate": (AMBER, "estimate", "оценка"),
    "public": (VIOLET, "public", "публично"),
    "plan": (INK2, "plan", "план"),
}

TX = {
    "en": {
        "title": "PULSAR inside", "sub": "an inference accelerator on an FPGA prototype: how it works and how we check it",
        "legend": "every number is labelled:", "src": "source", "chapter": "chapter",
        "q1": "How long will the answer take?", "q2": "Will it be the same answer next time?",
        "cyc_tok": "cycles per token", "ms": "ms", "s4_one": "session s4: {n} token runs, {d} distinct count",
        "gpu_changed": "batched runs whose text changed", "gpu_sub": "NVIDIA A10G, bf16, batches of 4 / 16 / 64",
        "pulsar_changed": "PULSAR, session s4: {a} of {b} passes changed",
        "chip": "on the chip", "array": "{n} × {n} systolic array", "sram": "on-chip memory, {m} MiB",
        "sram_items": "weights · activations · KV cache · program", "ddr": "DDR4 (external memory)",
        "ddr_note": "not used in on-chip mode", "host": "host CPU", "pcie": "PCIe",
        "exact": "on-chip memory", "exact2": "time = the cycle model, exactly",
        "bound": "through DDR4", "bound2": "time ≤ the bound (WCET); no run above it",
        "before": "computed before the run", "statement": "Not speed. Predictability.",
        "b_ctrl": "control unit", "b_ctrl2": "instruction queue, sync", "b_ld": "load / store",
        "b_wd": "weight decoder", "b_wd2": "AF4 → INT{b}", "b_arr2": "{m} MACs, INT{i} × INT{i} → INT{a}",
        "b_post": "activation · pooling", "b_tfm": "transformer unit", "b_tfm2": "norm · RoPE · attention · MLP",
        "b_csr": "cycle counter", "b_csr2": "START → DONE",
        "p_onnx": "quantized ONNX", "p_q": "GPTQ → AF4 codes", "p_q2": "calibration data, layer by layer",
        "p_sched": "tile and schedule", "p_prog": "program", "p_img": "memory image",
        "p_run": "golden machine · cycle model · RTL · card",
        "acc_woof": "top-1 on Imagewoof (classes the calibration never saw)", "acc_ppl": "test perplexity, stories15M",
        "fp": "float", "lower": "lower is better",
        "l_ref": "NumPy reference", "l_ref2": "the network computed directly",
        "l_gold": "golden machine", "l_gold2": "executes the PULSAR program, bit for bit",
        "l_cyc": "cycle model", "l_cyc2": "predicts every counter",
        "l_rtl": "RTL in Verilator", "l_rtl2": "cocotb tests: equal, not close",
        "h_host": "EC2 host", "h_shell": "AWS shell", "h_cl": "PULSAR", "h_fpga": "AMD Virtex UltraScale+ VU47P",
        "h_uram": "UltraRAM, 16 banks", "slack_t": "post-route timing at {c} MHz (clock period {p} ns)",
        "slack_llm": "language-model build (n16t)", "slack_r18": "ResNet-18 build (n16v3)",
        "slack_note": "slack: how much earlier than needed the slowest path settles",
        "runs_t": "network runs on the card, every output bit-exact with the golden model",
        "sess": "session", "total": "total", "wrong": "wrong outputs: 0",
        "h_sram": "on-chip memory: {n} runs, 1 count", "h_ddr": "through DDR4: {n} runs, {d} counts",
        "h_bound": "bound (WCET, cycle model)", "h_x": "time per run, ms", "h_zoom": "DDR4 runs, cycles (bins of 50)",
        "mc": [("weights", "llm_params_m", " M"), ("layers", "llm_layers", ""), ("width", "llm_d", ""),
               ("heads", "llm_heads", ""), ("MLP width", "llm_ffn", ""), ("vocabulary", "llm_vocab", ""),
               ("context", "llm_ctx", ""), ("KV cache, bytes", "kv_bytes", "")],
        "mc_t": "stories15M on the card", "mc_w": "weights: AF4 · activations: INT8",
        "pub_t": "Defeating Nondeterminism in LLM Inference", "pub_by": "Horace He, Thinking Machines Lab, 10 Sep 2025",
        "pub_setup": "Qwen3-8B, vLLM, 1000 sequences", "pub_def": "default kernels", "pub_inv": "batch-invariant kernels",
        "pub_s": "s", "pub_note": "their numbers, their test; not measured by us",
        "lim": ["FPGA prototype, not silicon", "small model: {p} M weights",
                "ResNet-18 here: {r} ms · ResNet-50 on Jetson AGX Orin: {o} ms (public MLPerf) — different networks",
                "TOPS/W: estimate only, {a}–{b}; power not read during the runs", "timing slack: +{s} ns"],
        "lim_t": "limits",
        "rm": [("now", "one FPGA (AWS F2), stories15M on the chip", "measured"),
               ("next", "two FPGAs, a larger model", "plan"), ("then", "a test chip", "plan")],
        "rm_note": "timing depends on funding",
        "fin1": "Everything on screen has a source in the repository.", "fin2": "make evidence-check",
        "fin3": "checks the raw files of every session",
    },
    "ru": {
        "title": "PULSAR изнутри", "sub": "ускоритель инференса, прототип на FPGA: как он устроен и как мы его проверяем",
        "legend": "у каждого числа есть пометка:", "src": "источник", "chapter": "глава",
        "q1": "Сколько займёт ответ?", "q2": "Будет ли он тем же в следующий раз?",
        "cyc_tok": "тактов на токен", "ms": "мс", "s4_one": "сессия s4: {n} прогонов токена, {d} число тактов",
        "gpu_changed": "пакетных прогонов, где текст изменился", "gpu_sub": "NVIDIA A10G, bf16, пакеты 4 / 16 / 64",
        "pulsar_changed": "PULSAR, сессия s4: изменилось {a} из {b} проходов",
        "chip": "на кристалле", "array": "систолический массив {n} × {n}", "sram": "память на кристалле, {m} МиБ",
        "sram_items": "веса · активации · KV-кэш · программа", "ddr": "DDR4 (внешняя память)",
        "ddr_note": "в режиме памяти на кристалле не используется", "host": "хост", "pcie": "PCIe",
        "exact": "память на кристалле", "exact2": "время = потактовая модель, точно",
        "bound": "через DDR4", "bound2": "время ≤ границы (WCET); ни один прогон выше",
        "before": "считается до запуска", "statement": "Не скорость. Предсказуемость.",
        "b_ctrl": "блок управления", "b_ctrl2": "очередь инструкций, синхронизация", "b_ld": "загрузка / выгрузка",
        "b_wd": "декодер весов", "b_wd2": "AF4 → INT{b}", "b_arr2": "{m} MAC, INT{i} × INT{i} → INT{a}",
        "b_post": "активация · пулинг", "b_tfm": "блок трансформера", "b_tfm2": "норма · RoPE · внимание · MLP",
        "b_csr": "счётчик тактов", "b_csr2": "START → DONE",
        "p_onnx": "квантованная ONNX", "p_q": "GPTQ → коды AF4", "p_q2": "калибровочные данные, слой за слоем",
        "p_sched": "тайлы и расписание", "p_prog": "программа", "p_img": "образ памяти",
        "p_run": "золотая машина · потактовая модель · RTL · карта",
        "acc_woof": "top-1 на Imagewoof (классы, которых калибровка не видела)", "acc_ppl": "перплексия на тесте, stories15M",
        "fp": "float", "lower": "меньше — лучше",
        "l_ref": "эталон на NumPy", "l_ref2": "сеть считается напрямую",
        "l_gold": "золотая машина", "l_gold2": "исполняет программу PULSAR бит в бит",
        "l_cyc": "потактовая модель", "l_cyc2": "предсказывает каждый счётчик",
        "l_rtl": "RTL в Verilator", "l_rtl2": "тесты cocotb: равенство, а не близость",
        "h_host": "хост EC2", "h_shell": "оболочка AWS", "h_cl": "PULSAR", "h_fpga": "AMD Virtex UltraScale+ VU47P",
        "h_uram": "UltraRAM, 16 банков", "slack_t": "тайминг после трассировки, {c} МГц (период {p} нс)",
        "slack_llm": "сборка с языковой моделью (n16t)", "slack_r18": "сборка ResNet-18 (n16v3)",
        "slack_note": "запас: насколько раньше нужного успевает самый медленный путь",
        "runs_t": "прогонов сетей на карте, каждый выход бит в бит с золотой моделью",
        "sess": "сессия", "total": "всего", "wrong": "неверных выходов: 0",
        "h_sram": "память на кристалле: {n} прогонов, 1 число", "h_ddr": "через DDR4: {n} прогонов, {d} чисел",
        "h_bound": "граница (WCET, потактовая модель)", "h_x": "время прогона, мс", "h_zoom": "прогоны через DDR4, такты (корзины по 50)",
        "mc": [("весов", "llm_params_m", " млн"), ("слоёв", "llm_layers", ""), ("ширина", "llm_d", ""),
               ("голов", "llm_heads", ""), ("ширина MLP", "llm_ffn", ""), ("словарь", "llm_vocab", ""),
               ("контекст", "llm_ctx", ""), ("KV-кэш, байт", "kv_bytes", "")],
        "mc_t": "stories15M на карте", "mc_w": "веса: AF4 · активации: INT8",
        "pub_t": "Defeating Nondeterminism in LLM Inference", "pub_by": "Horace He, Thinking Machines Lab, 10.09.2025",
        "pub_setup": "Qwen3-8B, vLLM, 1000 последовательностей", "pub_def": "обычные ядра",
        "pub_inv": "ядра, независимые от пакета", "pub_s": "с", "pub_note": "их числа, их тест; мы это не измеряли",
        "lim": ["прототип на FPGA, а не кремний", "маленькая модель: {p} млн весов",
                "ResNet-18 здесь: {r} мс · ResNet-50 на Jetson AGX Orin: {o} мс (публичный MLPerf) — сети разные",
                "TOPS/Вт: только оценка, {a}–{b}; мощность во время прогонов не снималась", "запас по таймингу: +{s} нс"],
        "lim_t": "ограничения",
        "rm": [("сейчас", "одна FPGA (AWS F2), stories15M на кристалле", "measured"),
               ("дальше", "две FPGA, модель крупнее", "plan"), ("затем", "тестовый кристалл", "plan")],
        "rm_note": "сроки зависят от финансирования",
        "fin1": "У всего, что было на экране, есть источник в репозитории.", "fin2": "make evidence-check",
        "fin3": "сверяет сырые файлы каждой сессии",
    },
}


def ease(x):
    return v20.ease(x)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ----------------------------------------------------------------------------- the timeline
def selection() -> dict:
    """The chosen takes (selection.json), each checked against takes.SHA256SUMS. Empty before the voice exists."""
    p = HERE / "selection.json"
    if not p.exists():
        return {}
    sums = dict(reversed(x.split()) for x in (HERE / "takes.SHA256SUMS").read_text().splitlines() if x.strip())
    out = {}
    for c in json.loads(p.read_text())["chosen"]:
        f = TAKES / c["file"]
        if f.exists():
            assert sha_bytes(f.read_bytes()) == sums[c["file"]], f"{c['file']}: SHA-256 differs from takes.SHA256SUMS"
        out[c["line"]] = c
    return out


def v20_seconds(scenes) -> float:
    d = dict([("real", 3.2), ("slow", 9.0), ("ddr", 9.0), ("gpu", 7.5), ("verify", 7.0)])
    return sum(d[s] for s in scenes)


def chunks(text: str, c, width=1720, px=36) -> list:
    """The subtitle of one line in pieces of at most two rows, cut at sentence ends, then commas, then words."""
    parts = re.split(r"(?<=[.?!])\s+(?=\S)", text)
    out = []
    for p in parts:
        rows = wrap_px(c, p, "semi", px, width)
        while len(rows) > 2:
            sub = re.split(r"(?<=[,—])\s+", p)
            if len(sub) > 1:
                cut, acc = 0, ""
                for i, s_ in enumerate(sub):
                    trial = (acc + " " + s_).strip()
                    if len(wrap_px(c, trial, "semi", px, width)) > 2 and acc:
                        break
                    acc, cut = trial, i + 1
                if 0 < cut < len(sub):
                    out.append(acc)
                    p = " ".join(sub[cut:])
                    rows = wrap_px(c, p, "semi", px, width)
                    continue
            words, acc = p.split(), ""
            for i, w in enumerate(words):
                trial = (acc + " " + w).strip()
                if len(wrap_px(c, trial, "semi", px, width)) > 2:
                    out.append(acc)
                    p = " ".join(words[i:])
                    break
                acc = trial
            rows = wrap_px(c, p, "semi", px, width)
        if out and len(wrap_px(c, out[-1] + " " + p, "semi", px, width)) <= 2 and len(out[-1]) + len(p) < 70:
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


def wrap_px(c, text, kind, px, width) -> list:
    rows, cur = [], ""
    for w in text.split():
        trial = (cur + " " + w).strip()
        if cur and c.width(trial, kind, px) > width:
            rows.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        rows.append(cur)
    return rows


def timeline(lang: str, c) -> dict:
    sel = selection()
    ls = [x for x in S.lines() if x["lang"] == lang]
    items, t = [{"kind": "title", "start": 0.0, "dur": TITLE, "chapter": S.CHAPTERS[0][0]}], TITLE
    chapters = []
    prev_vis = None
    for ci, (cid, en, ru) in enumerate(S.CHAPTERS):
        chapters.append({"id": cid, "title": en if lang == "en" else ru, "start": 0.0 if ci == 0 else round(t, 3)})
        items.append({"kind": "chapter", "start": t, "dur": S.CHAPTER_CARD, "chapter": cid, "index": ci + 1,
                      "title": en if lang == "en" else ru})
        t += S.CHAPTER_CARD
        for x in [x for x in ls if x["chapter"] == cid]:
            take = sel.get(x["id"])
            voice = take["seconds"] if take else round(len(x["spoken"].split()) / (2.4 if lang == "en" else 2.1), 2)
            vis = x["visual"]
            offset = 0.0
            if vis["k"] == "same":
                base = dict(prev_vis["vis"])
                base.update({k: v for k, v in vis.items() if k != "k"})
                offset = prev_vis["offset"] + prev_vis["dur"]
                vis = base
            dur = S.LEAD + voice + S.TAIL
            if vis["k"] == "v20":
                dur = max(dur, v20_seconds(vis["scenes"]) - offset)
            it = {"kind": "line", "id": x["id"], "line": x["line"], "chapter": cid, "start": t, "dur": round(dur, 3),
                  "voice_start": round(t + S.LEAD, 3), "voice_seconds": voice, "vis": vis, "offset": offset,
                  "shown": x["shown"], "template": x["template"], "take": take["file"] if take else None}
            parts = chunks(x["shown"], c)
            n = sum(len(p) for p in parts)
            subs, a = [], t + S.LEAD
            for p in parts:
                b = a + voice * len(p) / n
                subs.append({"start": round(a, 3), "end": round(b, 3), "text": p})
                a = b
            subs[-1]["end"] = round(min(t + dur, subs[-1]["end"] + 0.4), 3)
            it["subs"] = subs
            items.append(it)
            prev_vis = it
            t += dur
    return {"lang": lang, "seconds": round(t, 3), "fps": FPS, "items": items, "chapters": chapters,
            "voice": bool(sel)}


# ----------------------------------------------------------------------------- the painter
class Painter:
    def __init__(self, lang: str):
        self.lang = lang
        self.F = v20.fetch_fonts()
        self.c = v20.Canvas(W, H, self.F)
        self.c.new()
        self.N = json.loads(S.NUMBERS.read_text())
        self.v = {k: x["value"] for k, x in self.N.items()}
        self.tx = TX[lang]
        self._v20 = None
        self._cache = {}

    # helpers --------------------------------------------------------------
    def n(self, key, absolute=False) -> str:
        return S.show_number(self.N[key], self.lang, absolute)

    def v20(self):
        if self._v20 is None:
            mod, N, D = data.stage20()
            self._v20 = mod.Video(D, N, self.F, "16x9", self.lang)
        return self._v20

    def box(self, b, title, sub=None, col=INK, fill=PANEL, outline=EDGE, tpx=30, spx=22, center=True):
        c = self.c
        x0, y0, x1, y1 = b
        c.rect(b, fill=fill, outline=outline, r=14)
        cx = (x0 + x1) / 2
        lines = wrap_px(c, title, "semi", tpx, x1 - x0 - 30)
        subl = wrap_px(c, sub, "sans", spx, x1 - x0 - 30) if sub else []
        hgt = len(lines) * (tpx + 8) + (len(subl) * (spx + 6) + 6 if subl else 0)
        y = (y0 + y1) / 2 - hgt / 2
        for ln in lines:
            if center:
                c.text((cx, y), ln, "semi", tpx, col, anchor="ma")
            else:
                c.text((x0 + 20, y), ln, "semi", tpx, col)
            y += tpx + 8
        y += 6
        for ln in subl:
            if center:
                c.text((cx, y), ln, "sans", spx, INK2, anchor="ma")
            else:
                c.text((x0 + 20, y), ln, "sans", spx, INK2)
            y += spx + 6

    def arrow(self, p0, p1, col=INK2, w=3):
        c = self.c
        c.d.line(c.P(*p0, *p1), fill=col, width=w)
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        a, s = 0.45, 16
        pts = [p1, (p1[0] - s * math.cos(ang - a), p1[1] - s * math.sin(ang - a)),
               (p1[0] - s * math.cos(ang + a), p1[1] - s * math.sin(ang + a))]
        c.d.polygon([tuple(c.P(*p)) for p in pts], fill=col)

    def pills(self, labels):
        x = W - 60
        for lab in reversed([k for k in LABELS if k in labels]):
            col, en, ru = LABELS[lab]
            w = self.c.pill(x, 26, en if self.lang == "en" else ru, col, px=22, anchor="r")
            x -= w + 12

    def source(self, s):
        if not s:
            return
        s = f"{self.tx['src']}: {s}"
        px = self.c.fit(s, "sans", 20, W - 120)
        self.c.text((60, 912), s, "sans", px, MUTED)

    def header(self, it):
        idx = [c for c, _, _ in S.CHAPTERS].index(it["chapter"]) + 1
        name = dict((c, (en, ru)) for c, en, ru in S.CHAPTERS)[it["chapter"]][0 if self.lang == "en" else 1]
        self.c.text((60, 34), f"{idx:02d}  ·  {name}", "semi", 22, MUTED)

    def labels_of(self, it) -> list:
        vis = it["vis"]
        if "pill" in vis:
            return [vis["pill"][0]]
        keys = [m.group(2).split(":")[0] for m in S.TOKEN.finditer(it["template"]) if m.group(1) == "n"]
        return sorted({self.N[k]["label"] for k in keys} & set(LABELS), key=list(LABELS).index)

    # the frame -------------------------------------------------------------
    def frame(self, tl, t: float) -> tuple:
        """(key, image): frames with the same key are the same picture."""
        it = next(x for x in tl["items"] if x["start"] <= t < x["start"] + x["dur"]) \
            if t < tl["seconds"] else tl["items"][-1]
        local = t - it["start"]
        sub = None
        if it["kind"] == "line":
            sub = next((s for s in it["subs"] if s["start"] <= t < s["end"]), None)
        base_key, base = self.base(it, local)
        key = (base_key, sub["text"] if sub else None)
        if sub is None:
            return key, base
        im = base.copy()
        self.subtitle(im, sub["text"])
        return key, im

    def subtitle(self, im, text):
        c = self.c
        c.im, c.d = im, ImageDraw.Draw(im)
        rows = wrap_px(c, text, "semi", 36, 1720)
        y0 = 1062 - len(rows) * 48
        wmax = max(c.width(r, "semi", 36) for r in rows)
        c.d.rounded_rectangle(c.P(W / 2 - wmax / 2 - 22, y0 - 12, W / 2 + wmax / 2 + 22, 1066), radius=12,
                              fill=(6, 8, 12))
        for i, r in enumerate(rows):
            c.text((W / 2, y0 + i * 48), r, "semi", 36, INK, anchor="ma")

    def base(self, it, local):
        kind = it["kind"]
        vis = it.get("vis", {})
        anim = self.anim(it)
        frozen = local >= anim
        key = (it.get("id") or f"{kind}{it.get('index', '')}", "static" if frozen else round(local * FPS))
        if frozen and key in self._cache:
            return key, self._cache[key]
        c = self.c
        c.new()
        tt = local + it.get("offset", 0.0)
        if kind == "title":
            self.title_card(local)
        elif kind == "chapter":
            self.chapter_card(it, local)
        else:
            self.header(it)
            if vis["k"] == "v20":
                self.v20_scene(vis, tt)
            else:
                self.pills(self.labels_of(it))
                getattr(self, "k_" + vis["k"])(vis, tt, it)
                self.source(self.src_of(vis))
            if it.get("offset", 0) == 0 and local < 0.35:
                c.im = Image.blend(Image.new("RGB", c.im.size, BG), c.im, ease(local / 0.35))
        im = c.im
        if frozen:
            self._cache = {k: v for k, v in self._cache.items() if k[0] == key[0]}
            self._cache[key] = im
        return key, im

    def anim(self, it) -> float:
        if it["kind"] == "title":
            return 1.6
        if it["kind"] == "chapter":
            return 0.8
        k = it["vis"]["k"]
        if k == "v20":
            return 1e9
        if k == "cast":
            return 3.0
        if k == "images":
            return 1e9 if len(it["vis"]["paths"]) > 1 else 0.4
        # the seconds after which the picture no longer moves (it is drawn once and kept): the end of its last fade
        return {"bigcounter": 1.4, "cnnruns": 1.2, "r18hist": 1.2, "accuracy": 1.0, "public": 1.0,
                "slack": 1.0, "gpubig": 1.2, "questions": 2.3}.get(k, 0.4)

    def src_of(self, vis) -> str:
        if "src" in vis:
            return vis["src"]
        if vis["k"] == "code":
            p = vis.get("ru_path") if self.lang == "ru" and vis.get("ru_path") else vis["path"]
            return f"{p}:{vis['a']}–{vis['b']}"
        if vis["k"] == "image":
            return vis["path"]
        if vis["k"] == "images":
            return " · ".join(vis["paths"])
        if vis["k"] == "cast":
            return vis["path"]
        return ""

    # cards -------------------------------------------------------------------
    def title_card(self, t):
        c, tx = self.c, self.tx
        c.text((W / 2, 400), tx["title"], "bold", 104, INK, anchor="mm", alpha=ease(t / 0.6))
        c.text((W / 2, 500), tx["sub"], "semi", c.fit(tx["sub"], "semi", 36, W - 200), INK2, anchor="mm",
               alpha=ease((t - 0.4) / 0.6))
        a = ease((t - 0.9) / 0.6)
        c.text((W / 2, 640), tx["legend"], "sans", 26, MUTED, anchor="mm", alpha=a)
        labs = [(LABELS[k][0], LABELS[k][1 if self.lang == "en" else 2]) for k in LABELS]
        widths = [c.width(s, "semi", 24) + 36 for _, s in labs]
        x = W / 2 - (sum(widths) + 14 * (len(widths) - 1)) / 2
        if a > 0.5:
            for (col, s), w in zip(labs, widths):
                c.pill(x, 680, s, col, px=24)
                x += w + 14
        c.text((W / 2, 980), REPO, "mono", 26, BLUE, anchor="mm", alpha=a)

    def chapter_card(self, it, t):
        c = self.c
        a = ease(t / 0.5)
        c.text((W / 2, 440), f"{it['index']:02d}", "monob", 64, MUTED, anchor="mm", alpha=a)
        c.text((W / 2, 540), it["title"], "bold", 84, INK, anchor="mm", alpha=a)
        c.text((W / 2, 640), self.tx["title"], "sans", 26, MUTED, anchor="mm", alpha=a)

    # the stage-20 scenes --------------------------------------------------------
    def v20_scene(self, vis, tt):
        v = self.v20()
        d = dict([("real", 3.2), ("slow", 9.0), ("ddr", 9.0), ("gpu", 7.5), ("verify", 7.0)])
        scenes = vis["scenes"]
        t0, name, local = 0.0, scenes[-1], None
        for s in scenes:
            if tt < t0 + d[s] or s == scenes[-1]:
                name, local = s, tt - t0
                break
            t0 += d[s]
        if name in ("real", "gpu", "verify"):
            local = min(local, d[name] - 0.01)
        v.c.new()
        getattr(v, "s_" + name)(local, d[name])
        im = v.c.im.resize((round(W * V20_SCALE), round(H * V20_SCALE)), Image.LANCZOS)
        self.c.im.paste(im, (round((W - im.width) / 2), 70))
        self.c.d = ImageDraw.Draw(self.c.im)
        self.c.d.rectangle(self.c.P((W - im.width) / 2, 70, (W + im.width) / 2, 70 + im.height), outline=EDGE)

    # code -----------------------------------------------------------------
    @lru_cache(maxsize=64)
    def code_lines(self, path, a, b):
        from pygments import lex
        from pygments.lexers import get_lexer_for_filename, TextLexer
        from pygments.token import Token
        src = (ROOT / path).read_text()
        try:
            lexer = get_lexer_for_filename(path, stripnl=False, ensurenl=False)
        except Exception:
            lexer = TextLexer()
        if path.endswith(".txt"):
            lexer = TextLexer()
        rows, cur = [], []
        for tok, val in lex(src, lexer):
            parts = val.split("\n")
            for j, part in enumerate(parts):
                if j:
                    rows.append(cur)
                    cur = []
                if part:
                    cur.append((tok, part))
        rows.append(cur)

        def col(tok):
            for t_, c_ in ((Token.Comment, MUTED), (Token.Literal.String, (152, 195, 121)),
                           (Token.Literal.Number, (209, 154, 102)), (Token.Keyword, (198, 120, 221)),
                           (Token.Name.Function, BLUE), (Token.Name.Class, (229, 192, 123)),
                           (Token.Name.Builtin, (86, 182, 194)), (Token.Name.Tag, (224, 108, 117)),
                           (Token.Generic.Heading, BLUE), (Token.Generic.Strong, INK), (Token.Operator, INK2),
                           (Token.Punctuation, INK2)):
                if tok in t_:
                    return c_
            return INK
        return [[(col(tok), s) for tok, s in r] for r in rows[a - 1:b]]

    def k_code(self, vis, tt, it):
        c = self.c
        path = vis.get("ru_path") if self.lang == "ru" and vis.get("ru_path") else vis["path"]
        a, b = vis["a"], vis["b"]
        rows = self.code_lines(path, a, b)
        text = (ROOT / path).read_text().splitlines()[a - 1:b]
        hl = set(vis.get("hl", []))
        for f in vis.get("find", []):
            hl |= {a + i for i, ln in enumerate(text) if f in ln}
        extra = any(k in vis for k in ("grid", "banks", "fill"))
        x0, y0, x1, y1 = CONTENT[0], CONTENT[1] + 10, (1240 if extra else CONTENT[2]), CONTENT[3] - 10
        c.rect((x0, y0, x1, y1), fill=(10, 12, 17), outline=EDGE, r=16)
        c.text((x0 + 24, y0 + 18), path, "mono", 20, MUTED)
        gutter = 70
        width = x1 - x0 - gutter - 50
        wrap = vis.get("wrap")
        disp = []                                      # (line number or None, [(colour, text)])
        for i, r in enumerate(rows):
            n = a + i
            if wrap:
                line = "".join(s for _, s in r)
                cw = width / (0.6 * 24)
                pieces = wrap_words_keep(line, int(cw))
                for j, p in enumerate(pieces):
                    disp.append((n if j == 0 else None, [(INK, p)], n))
            else:
                disp.append((n, r, n))
        avail = y1 - y0 - 70
        px = min(26, int(avail / max(1, len(disp)) / 1.45))
        longest = max((sum(len(s) for _, s in r) for _, r, _ in disp
                       if not re.fullmatch(r"[\s\-=]*", "".join(s for _, s in r))), default=1)
        px = max(14, min(px, int(width / max(1, longest) / 0.6)))
        lh = px * 1.45
        y = y0 + 60
        for num, r, src_n in disp:
            if src_n in hl:
                c.d.rectangle(c.P(x0 + 6, y - 4, x1 - 6, y + lh - 4), fill=(38, 44, 30))
                c.d.rectangle(c.P(x0 + 6, y - 4, x0 + 11, y + lh - 4), fill=AMBER)
            if num is not None:
                c.text((x0 + gutter - 8, y), str(num), "mono", px, MUTED, anchor="ra")
            x = x0 + gutter + 14
            cw = c.width("M", "mono", px)
            for col, s in r:
                s = s.replace("\t", "    ")
                room = int((x0 + gutter + 14 + width - x) / cw)
                if room <= 0:
                    break
                s = s[:room]
                c.text((x, y), s, "mono", px, col)
                x += c.width(s, "mono", px)
            y += lh
        if extra:
            self.code_extra(vis, (1280, y0, CONTENT[2], y1))

    def code_extra(self, vis, b):
        c, v = self.c, self.v
        x0, y0, x1, y1 = b
        c.rect(b, fill=PANEL, outline=EDGE, r=16)
        cx = (x0 + x1) / 2
        if "grid" in vis:
            n = v["array_n"]
            s = min((x1 - x0 - 80) / n, (y1 - y0 - 200) / n)
            gx, gy = cx - s * n / 2, y0 + 60
            for i in range(n):
                for j in range(n):
                    c.d.rectangle(c.P(gx + j * s + 2, gy + i * s + 2, gx + (j + 1) * s - 2, gy + (i + 1) * s - 2),
                                  fill=(36, 74, 62) if (i, j) != (0, 0) else GREEN)
            c.text((cx, gy + s * n + 30), f"{self.n('array_n')} × {self.n('array_n')} = {self.n('macs')} PE", "semi",
                   30, INK, anchor="ma")
        if "banks" in vis:
            n = v["banks"]
            k = int(math.sqrt(n))
            s = min((x1 - x0 - 80) / k, (y1 - y0 - 200) / k)
            gx, gy = cx - s * k / 2, y0 + 60
            for i in range(n):
                r_, q = divmod(i, k)
                bb = (gx + q * s + 6, gy + r_ * s + 6, gx + (q + 1) * s - 6, gy + (r_ + 1) * s - 6)
                c.rect(bb, fill=(30, 52, 44), outline=GREEN, r=8)
                c.text(((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2), f"{self.n('bank_mib')} MiB", "semi", 20, INK,
                       anchor="mm")
            c.text((cx, gy + s * k + 30), f"{self.n('banks')} × {self.n('bank_mib')} MiB UltraRAM", "semi", 30, INK,
                   anchor="ma")
        if "fill" in vis:
            used, tot = v["llm_image_bytes"], v["sram_mib"] * 2 ** 20
            bx0, bx1, by = x0 + 50, x1 - 50, y0 + 140
            c.text((cx, y0 + 60), self.tx["p_img"], "semi", 30, INK, anchor="ma")
            c.rect((bx0, by, bx1, by + 60), fill=(10, 12, 17), outline=EDGE, r=10)
            c.rect((bx0, by, bx0 + (bx1 - bx0) * used / tot, by + 60), fill=(36, 74, 62), outline=GREEN, r=10)
            c.text((bx0, by + 80), f"{self.n('llm_image_bytes')} B", "mono", 24, GREEN)
            c.text((bx1, by + 80), f"{self.n('sram_mib')} MiB", "mono", 24, INK2, anchor="ra")

    # pictures ----------------------------------------------------------------
    @lru_cache(maxsize=16)
    def picture(self, path, zoom):
        im = Image.open(ROOT / path).convert("RGB")
        if zoom:
            im = im.crop(zoom)
        x0, y0, x1, y1 = CONTENT[0], CONTENT[1] + 20, CONTENT[2], CONTENT[3] - 20
        s = min((x1 - x0) / im.width, (y1 - y0) / im.height, 2.0)
        return im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)

    def show_picture(self, path, zoom):
        im = self.picture(path, tuple(zoom) if zoom else None)
        x = round((W - im.width) / 2)
        y = round((CONTENT[1] + CONTENT[3]) / 2 - im.height / 2)
        self.c.im.paste(im, (x, y))
        self.c.d = ImageDraw.Draw(self.c.im)
        self.c.d.rectangle(self.c.P(x - 1, y - 1, x + im.width, y + im.height), outline=EDGE, width=2)

    def k_image(self, vis, tt, it):
        self.show_picture(vis["path"], vis.get("zoom"))

    def k_images(self, vis, tt, it):
        n = len(vis["paths"])
        span = (it["dur"] - S.LEAD) / n
        i = min(n - 1, int(max(0.0, tt - S.LEAD * 0.5) / span))
        zooms = vis.get("zooms") or [None] * n
        self.show_picture(vis["paths"][i], zooms[i])
        if n > 1:
            for j in range(n):
                cx = W / 2 + (j - (n - 1) / 2) * 26
                self.c.d.ellipse(self.c.P(cx - 6, 880, cx + 6, 892), fill=INK if j == i else EDGE)

    # diagrams and cards --------------------------------------------------------
    def k_questions(self, vis, tt, it):
        c, tx = self.c, self.tx
        for i, (q, col) in enumerate(((tx["q1"], AMBER), (tx["q2"], GREEN))):
            a = ease((tt - 0.3 - i * 1.4) / 0.5)
            c.text((W / 2, 380 + i * 150), q, "bold", 64, col, anchor="mm", alpha=max(a, 0.0))

    def k_bigcounter(self, vis, tt, it):
        c, v, tx = self.c, self.v, self.tx
        frac = ease(tt / 1.2)
        val = round(v["sram_cycles"] * frac)
        s = v20.fint(val, self.lang).replace(" ", " ")
        c.text((W / 2, 360), s, "monob", 150, GREEN, anchor="mm")
        c.text((W / 2, 480), f"{tx['cyc_tok']}  ·  {self.n('sram_ms')} {tx['ms']}", "semi", 40, INK, anchor="mm")
        c.text((W / 2, 580), tx["s4_one"].format(n=self.n("s4_sram_tokens"), d=self.n("s4_sram_distinct")), "sans",
               30, INK2, anchor="mm")

    def k_gpubig(self, vis, tt, it):
        c, tx = self.c, self.tx
        c.text((W / 2, 360), f"{self.n('gpu_batched_changed')} / {self.n('gpu_batched_runs')}", "monob", 150, ORANGE,
               anchor="mm", alpha=ease(tt / 0.6))
        c.text((W / 2, 480), tx["gpu_changed"], "semi", 40, INK, anchor="mm")
        c.text((W / 2, 540), tx["gpu_sub"], "sans", 28, INK2, anchor="mm")
        c.text((W / 2, 680), tx["pulsar_changed"].format(a=self.n("s4_changed"), b=self.n("s4_passes")), "semi", 32,
               GREEN, anchor="mm", alpha=ease((tt - 0.6) / 0.5))

    def k_agenda(self, vis, tt, it):
        c = self.c
        for i, (cid, en, ru) in enumerate(S.CHAPTERS):
            col, row = divmod(i, 6)
            x, y = 260 + col * 760, 180 + row * 110
            c.text((x, y), f"{i + 1:02d}", "monob", 34, MUTED)
            c.text((x + 80, y), en if self.lang == "en" else ru, "semi", 38, INK)

    def k_onchip(self, vis, tt, it):
        c, tx = self.c, self.tx
        c.rect((220, 150, 1340, 800), fill=(16, 22, 30), outline=GREEN, r=24, width=3)
        c.text((250, 170), tx["chip"], "semi", 26, GREEN)
        self.box((280, 250, 780, 520), tx["array"].format(n=self.n("array_n")), None, INK)
        self.box((840, 250, 1290, 740), tx["sram"].format(m=self.n("sram_mib")), tx["sram_items"], GREEN,
                 fill=(24, 44, 38), outline=GREEN)
        self.arrow((790, 385), (830, 385), GREEN)
        self.arrow((830, 415), (790, 415), GREEN)
        self.box((280, 580, 780, 740), tx["b_tfm"], tx["b_tfm2"], INK)
        self.box((1480, 300, 1800, 600), tx["ddr"], tx["ddr_note"], MUTED, fill=(18, 20, 26))
        c.d.line(c.P(1350, 450, 1470, 450), fill=MUTED, width=2)
        c.d.line(c.P(1385, 420, 1435, 480), fill=RED, width=4)
        c.d.line(c.P(1385, 480, 1435, 420), fill=RED, width=4)

    def k_exactbound(self, vis, tt, it):
        c, tx = self.c, self.tx
        self.box((160, 200, 860, 520), tx["exact"], tx["exact2"], GREEN, fill=(24, 44, 38), outline=GREEN, tpx=40,
                 spx=28)
        self.box((1060, 200, 1760, 520), tx["bound"], tx["bound2"], AMBER, fill=(44, 36, 22), outline=AMBER, tpx=40,
                 spx=28)
        c.text((W / 2, 640), tx["before"], "semi", 44, INK, anchor="mm")

    def k_statement(self, vis, tt, it):
        self.c.text((W / 2, 470), self.tx["statement"], "bold", 84, INK, anchor="mm")

    def k_blocks(self, vis, tt, it):
        tx, n = self.tx, self.n
        self.box((80, 150, 470, 330), tx["b_ctrl"], tx["b_ctrl2"])
        self.box((80, 400, 470, 560), tx["b_ld"], "")
        self.box((80, 630, 470, 810), tx["sram"].format(m=n("sram_mib")), None, GREEN, fill=(24, 44, 38),
                 outline=GREEN)
        self.box((580, 400, 960, 560), tx["b_wd"], tx["b_wd2"].format(b=n("in_bits")))
        self.box((1060, 300, 1500, 660), tx["array"].format(n=n("array_n")),
                 tx["b_arr2"].format(m=n("macs"), i=n("in_bits"), a=n("acc_bits")), GREEN, outline=GREEN)
        self.box((1580, 300, 1860, 460), tx["b_post"], "")
        self.box((1580, 500, 1860, 660), tx["b_tfm"], tx["b_tfm2"], spx=20)
        self.box((1060, 720, 1500, 840), tx["b_csr"], tx["b_csr2"], AMBER, outline=AMBER)
        self.arrow((275, 330), (275, 395))
        self.arrow((275, 625), (275, 565))
        self.arrow((470, 480), (575, 480))
        self.arrow((960, 480), (1055, 480))
        self.arrow((1500, 380), (1575, 380))
        self.arrow((1500, 580), (1575, 580))

    def k_pipeline(self, vis, tt, it):
        tx = self.tx
        xs = [(80, 400), (480, 880), (960, 1340), (1420, 1840)]
        self.box((80, 330, 400, 520), tx["p_onnx"], "")
        self.box((480, 330, 880, 520), tx["p_q"], tx["p_q2"], GREEN, outline=GREEN)
        self.box((960, 330, 1340, 520), tx["p_sched"], "")
        self.box((1420, 250, 1840, 400), tx["p_prog"], "")
        self.box((1420, 450, 1840, 600), tx["p_img"], "")
        for (a0, a1), (b0, b1) in zip(xs[:-1], xs[1:]):
            self.arrow((a1 + 5, 425), (b0 - 8, 425))
        self.c.text((1630, 660), tx["p_run"], "sans", 24, INK2, anchor="ma")

    def k_accuracy(self, vis, tt, it):
        c, tx, v = self.c, self.tx, self.v
        g = ease(tt / 0.8)
        if vis["which"] == "woof":
            title, rows, top = tx["acc_woof"], [("INT8", "int8_woof", BLUE), ("AF4 + GPTQ", "af4_woof", GREEN)], 100.0
            suffix = " %"
        else:
            title, rows, top = tx["acc_ppl"], [(tx["fp"], "ppl_fp", INK2), ("AF4 + GPTQ", "ppl_af4", GREEN)], None
            suffix = ""
        top = top or max(v[k] for _, k, _ in rows) * 1.25
        c.text((160, 200), title, "semi", 36, INK)
        if vis["which"] == "ppl":
            c.text((160, 250), tx["lower"], "sans", 24, MUTED)
        for i, (name, k, col) in enumerate(rows):
            y = 340 + i * 170
            c.text((160, y + 30), name, "semi", 32, INK, anchor="lm")
            x0, x1 = 480, 1600
            c.rect((x0, y, x1, y + 64), fill=(10, 12, 17), outline=EDGE, r=10)
            c.rect((x0, y, x0 + (x1 - x0) * v[k] / top * g, y + 64), fill=tuple(int(q * 0.45) for q in col),
                   outline=col, r=10)
            c.text((x1 + 30, y + 32), self.n(k) + suffix, "monob", 36, col, anchor="lm")
        if vis["which"] == "woof":
            c.text((480, 700), f"{self.n('int8_woof')} − {self.n('af4_woof')} = {self.n('af4_woof_pp', True)}", "mono",
                   30, INK2)
        else:
            c.text((480, 700), f"{self.n('ppl_af4')} / {self.n('ppl_fp')} = {self.n('ppl_ratio')}", "mono", 30, INK2)

    def k_ladder(self, vis, tt, it):
        tx = self.tx
        steps = [("l_ref", BLUE), ("l_gold", BLUE), ("l_cyc", BLUE), ("l_rtl", GREEN)]
        for i, (k, col) in enumerate(steps[:vis["upto"]]):
            x0 = 80 + i * 450
            self.box((x0, 300, x0 + 400, 560), tx[k], tx[k + "2"], col, outline=col)
            if i:
                self.c.text((x0 - 25, 430), "=", "bold", 48, INK, anchor="mm")
        for i in range(vis["upto"], 4):
            x0 = 80 + i * 450
            self.c.rect((x0, 300, x0 + 400, 560), fill=BG, outline=EDGE, r=14)

    def k_cilog(self, vis, tt, it):
        c = self.c
        lines = (HERE / "evidence" / "ci.log").read_text().splitlines()
        keep = [ln for ln in lines if re.search(r"passed|random-init|PULSAR_VSEED|^ci:|make ci|sha256", ln)]
        keep = keep[-18:]
        rows = [(ln[:118], GREEN if re.search(r"\d+ passed", ln) else INK2) for ln in keep]
        x0, y0, x1, y1 = CONTENT[0], CONTENT[1] + 10, CONTENT[2], CONTENT[3] - 10
        c.rect((x0, y0, x1, y1), fill=(10, 12, 17), outline=EDGE, r=16)
        c.text((x0 + 24, y0 + 18), "media/video/deep/evidence/ci.log", "mono", 20, MUTED)
        y = y0 + 64
        for s, col in rows:
            c.text((x0 + 28, y), s, "mono", 24, col)
            y += 24 * 1.45

    def k_hostpath(self, vis, tt, it):
        tx = self.tx
        self.box((80, 330, 420, 530), tx["h_host"], "f2.6xlarge")
        self.c.rect((560, 200, 1840, 760), fill=(16, 22, 30), outline=BLUE, r=24, width=3)
        self.c.text((590, 220), tx["h_fpga"], "semi", 28, BLUE)
        self.box((620, 330, 960, 530), tx["h_shell"], "PCIe · DDR4")
        self.box((1060, 290, 1480, 570), tx["h_cl"], tx["array"].format(n=self.n("array_n")), GREEN, outline=GREEN)
        self.box((1540, 330, 1800, 530), tx["h_uram"], f"{self.n('sram_mib')} MiB", GREEN, fill=(24, 44, 38),
                 outline=GREEN, spx=24)
        self.arrow((420, 430), (615, 430))
        self.arrow((960, 430), (1055, 430))
        self.arrow((1480, 430), (1535, 430), GREEN)

    def k_slack(self, vis, tt, it):
        c, tx, v = self.c, self.tx, self.v
        c.text((160, 190), tx["slack_t"].format(c=self.n("clock_mhz"), p=self.n("period_ns")), "semi", 34, INK)
        g = ease(tt / 0.8)
        for i, (name, k) in enumerate(((tx["slack_llm"], "wns_llm"), (tx["slack_r18"], "wns_r18"))):
            y = 320 + i * 190
            c.text((160, y), name, "semi", 30, INK2)
            x0, x1 = 160, 1500
            c.rect((x0, y + 50, x1, y + 110), fill=(10, 12, 17), outline=EDGE, r=10)
            c.rect((x0, y + 50, x0 + (x1 - x0) * (1 - v[k] / v["period_ns"]) * g, y + 110), fill=(40, 52, 80),
                   outline=BLUE, r=10)
            c.text((x1 + 30, y + 80), f"+{self.n(k)} ns", "monob", 36, AMBER, anchor="lm")
        c.text((160, 760), tx["slack_note"], "sans", 26, MUTED)

    def k_cnnruns(self, vis, tt, it):
        c, tx, v = self.c, self.tx, self.v
        c.text((160, 170), f"{self.n('cnn_runs')} {tx['runs_t']}", "semi", 34, INK)
        g = ease(tt / 0.9)
        top = max(v[f"s{i}_runs"] for i in (1, 2, 3))
        for i in (1, 2, 3):
            y = 260 + (i - 1) * 150
            c.text((160, y + 32), f"{tx['sess']} s{i}", "semi", 32, INK, anchor="lm")
            x0, x1 = 420, 1500
            c.rect((x0, y, x0 + max(6, (x1 - x0) * v[f's{i}_runs'] / top * g), y + 64), fill=(30, 60, 50),
                   outline=GREEN, r=10)
            c.text((x0 + max(6, (x1 - x0) * v[f's{i}_runs'] / top * g) + 24, y + 32), self.n(f"s{i}_runs"), "monob", 34,
                   GREEN, anchor="lm")
        c.text((160, 760), tx["wrong"], "semi", 34, GREEN)

    def k_r18hist(self, vis, tt, it):
        c, tx, v = self.c, self.tx, self.v
        d16 = json.loads((ROOT / "benchmarks" / "results" / "f2_det16.json").read_text())
        ddr = d16["series"]["ddr_resnet18_af4"]["hist"]
        ms = lambda cy: cy / (v["clock_mhz"] * 1e3)                 # noqa: E731
        lo, hi = ms(v["r18_cycles"]) - 0.25, ms(v["r18_ddr_bound"]) + 0.25
        x0, x1, y0, y1 = 140, 1100 if vis["stage"] == 2 else 1780, 220, 760
        c.rect((x0 - 40, y0 - 80, x1 + 40, y1 + 90), fill=PANEL, outline=EDGE, r=16)
        X = lambda m: x0 + (m - lo) / (hi - lo) * (x1 - x0)          # noqa: E731
        g = ease(tt / 0.8)
        c.d.line(c.P(x0, y1, x1, y1), fill=INK2, width=2)
        for m in range(math.ceil(lo), int(hi) + 1):
            c.text((X(m), y1 + 12), str(m), "sans", 20, MUTED, anchor="ma")
        c.text((x1, y1 + 44), tx["h_x"], "sans", 20, MUTED, anchor="ra")
        xs = X(ms(v["r18_cycles"]))
        c.d.rectangle(c.P(xs - 5, y1 - (y1 - y0) * g, xs + 5, y1), fill=GREEN)
        c.text((x0, y0 - 60), tx["h_sram"].format(n=self.n("r18_runs")), "semi", 26, GREEN)
        xb = X(ms(v["r18_ddr_bound"]))
        for yy in range(int(y0), int(y1), 18):
            c.d.line(c.P(xb, yy, xb, yy + 9), fill=RED, width=2)
        c.text((xb - 10, y0 + 6), tx["h_bound"], "sans", 20, RED, anchor="ra")
        if vis["stage"] == 2:
            c.text((x0, y0 - 28), tx["h_ddr"].format(n=self.n("r18_ddr_runs"), d=self.n("r18_ddr_distinct")), "semi",
                   26, AMBER)
            xa, xz = X(ms(v["r18_ddr_min"])), X(ms(v["r18_ddr_max"]))
            c.d.rectangle(c.P(xa - 3, y1 - (y1 - y0) * 0.06 * g, max(xz, xa + 3) + 3, y1), fill=AMBER)
            # zoom of the DDR4 runs in bins of 50 cycles
            zx0, zx1 = 1240, 1800
            c.rect((zx0 - 40, y0 - 80, zx1 + 40, y1 + 90), fill=PANEL, outline=EDGE, r=16)
            c.text((zx0, y0 - 60), tx["h_zoom"], "semi", 24, AMBER)
            lo2, hi2 = v["r18_ddr_min"] // 50 * 50, (v["r18_ddr_max"] // 50 + 1) * 50
            bins = np.zeros((hi2 - lo2) // 50)
            for cy, k in ddr:
                bins[(cy - lo2) // 50] += k
            bw = (zx1 - zx0) / len(bins)
            for i, k in enumerate(bins):
                if k:
                    hh = (y1 - y0) * k / bins.max() * g
                    c.d.rectangle(c.P(zx0 + i * bw, y1 - hh, zx0 + (i + 1) * bw - 1, y1), fill=AMBER)
            c.d.line(c.P(zx0, y1, zx1, y1), fill=INK2, width=2)
            c.text((zx0, y1 + 12), self.n("r18_ddr_min"), "mono", 18, MUTED)
            c.text((zx1, y1 + 12), self.n("r18_ddr_max"), "mono", 18, MUTED, anchor="ra")

    def k_modelcard(self, vis, tt, it):
        c, tx = self.c, self.tx
        c.text((300, 170), tx["mc_t"], "bold", 48, INK)
        c.text((300, 240), tx["mc_w"], "semi", 30, GREEN)
        for i, (name, k, suf) in enumerate(tx["mc"]):
            col, row = divmod(i, 4)
            x, y = 300 + col * 700, 340 + row * 110
            c.text((x, y), name, "sans", 28, INK2)
            c.text((x + 600, y), self.n(k) + suf, "monob", 34, INK, anchor="ra")
            c.d.line(c.P(x, y + 60, x + 600, y + 60), fill=EDGE, width=1)

    def k_public(self, vis, tt, it):
        c, tx, v = self.c, self.tx, self.v
        c.text((160, 170), tx["pub_t"], "bold", 44, INK)
        c.text((160, 235), tx["pub_by"], "semi", 28, VIOLET)
        c.text((160, 285), tx["pub_setup"], "sans", 26, INK2)
        g = ease(tt / 0.8)
        top = v["tm_invariant_s"] * 1.15
        for i, (name, k) in enumerate(((tx["pub_def"], "tm_default_s"), (tx["pub_inv"], "tm_invariant_s"))):
            y = 390 + i * 150
            c.text((160, y + 32), name, "semi", 30, INK, anchor="lm")
            x0, x1 = 700, 1600
            c.rect((x0, y, x0 + (x1 - x0) * v[k] / top * g, y + 64), fill=(50, 40, 80), outline=VIOLET, r=10)
            c.text((x0 + (x1 - x0) * v[k] / top * g + 24, y + 32), f"{self.n(k)} {tx['pub_s']}", "monob", 34, VIOLET,
                   anchor="lm")
        c.text((160, 740), tx["pub_note"], "sans", 26, MUTED)

    def k_limits(self, vis, tt, it):
        c, tx = self.c, self.tx
        vals = dict(p=self.n("llm_params_m"), r=self.n("r18_ms_int"), o=self.n("orin_r50_ms"), a=self.n("tops_w_lo"),
                    b=self.n("tops_w_hi"), s=self.n("wns_llm"))
        y = 180
        for i, s in enumerate(tx["lim"][:vis["upto"]]):
            rows = wrap_px(c, s.format(**vals), "semi", 34, 1500)
            c.text((160, y), "—", "semi", 34, AMBER)
            for r in rows:
                c.text((220, y), r, "semi", 34, INK)
                y += 50
            y += 40

    def k_roadmap(self, vis, tt, it):
        c, tx = self.c, self.tx
        for i, (when, what, lab) in enumerate(tx["rm"]):
            x0 = 120 + i * 590
            col = GREEN if lab == "measured" else INK2
            self.box((x0, 300, x0 + 500, 560), what, None, col, outline=col,
                     fill=(24, 44, 38) if lab == "measured" else (18, 20, 26))
            c.text((x0 + 250, 260), when, "semi", 30, col, anchor="mm")
            cl, en, ru = LABELS[lab]
            c.pill(x0 + 250, 590, en if self.lang == "en" else ru, cl, px=22, anchor="l")
            if i:
                self.arrow((x0 - 80, 430), (x0 - 10, 430))
        c.text((W / 2, 760), tx["rm_note"], "sans", 28, MUTED, anchor="mm")

    def k_cast(self, vis, tt, it):
        c = self.c
        lines = (ROOT / vis["path"]).read_text().splitlines()
        head = json.loads(lines[0])
        ev = [json.loads(x) for x in lines[1:]]
        typing = 1.2
        cmd = "$ make evidence-check"
        rows = [cmd[:max(2, int(len(cmd) * min(1.0, tt / typing)))]]
        if tt >= typing + 0.2:
            out = "".join(e[2] for e in ev if e[0] <= tt - typing - 0.2).replace("\r\n", "\n")
            rows += [x for x in out.split("\n")]
        x0, y0, x1, y1 = CONTENT[0], CONTENT[1] + 10, CONTENT[2], CONTENT[3] - 10
        c.rect((x0, y0, x1, y1), fill=(10, 12, 17), outline=EDGE, r=16)
        c.text((x0 + 24, y0 + 18), vis["path"] + f"  ({head['width']}×{head['height']})", "mono", 20, MUTED)
        y = y0 + 70
        for r in rows[-20:]:
            col = BLUE if r.startswith("$") else GREEN if "match" in r else INK2
            c.text((x0 + 28, y), r[:120], "mono", 26, col)
            y += 26 * 1.5

    def k_final(self, vis, tt, it):
        c, tx = self.c, self.tx
        c.text((W / 2, 300), tx["fin1"], "semi", 40, INK, anchor="mm")
        c.text((W / 2, 420), tx["fin2"], "monob", 48, GREEN, anchor="mm")
        c.text((W / 2, 490), tx["fin3"], "sans", 30, INK2, anchor="mm")
        c.text((W / 2, 640), REPO, "monob", 56, BLUE, anchor="mm")


def wrap_words_keep(line: str, cols: int) -> list:
    """A line cut into pieces of at most cols characters, at spaces when it can."""
    if len(line) <= cols:
        return [line]
    out, cur = [], ""
    for w in re.split(r"(\s+)", line):
        if len(cur) + len(w) > cols and cur.strip():
            out.append(cur.rstrip())
            cur = w.lstrip()
        else:
            cur += w
    if cur.strip():
        out.append(cur)
    return out


# ----------------------------------------------------------------------------- outputs
def srt(tl) -> str:
    def ts(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    out, k = [], 0
    for it in tl["items"]:
        for s in it.get("subs", []):
            k += 1
            out.append(f"{k}\n{ts(s['start'])} --> {ts(s['end'])}\n{s['text']}\n")
    return "\n".join(out)


def chapters_txt(tls) -> str:
    out = []
    for tl in tls:
        out.append(f"# {'EN' if tl['lang'] == 'en' else 'RU'} ({tl['seconds']:.1f} s)")
        for ch in tl["chapters"]:
            s = int(ch["start"])
            out.append(f"{s // 60}:{s % 60:02d} {ch['title']}")
        out.append("")
    return "\n".join(out)


def excerpts() -> list:
    """Every file excerpt on screen with the SHA-256 of its lines (sw/tests/test_deep_video.py reads them again)."""
    out = []
    for lid, _, _, _, vis in S.LINES:
        if vis["k"] != "code":
            continue
        for p in {vis["path"], vis.get("ru_path") or vis["path"]}:
            lines = (ROOT / p).read_text().splitlines()[vis["a"] - 1:vis["b"]]
            out.append({"line": lid, "path": p, "a": vis["a"], "b": vis["b"],
                        "sha256": sha_bytes("\n".join(lines).encode())})
    return out


def segments(tl, k: int) -> list:
    """Frame ranges of about the same size, cut at picture boundaries."""
    total = int(round(tl["seconds"] * FPS))
    cuts = [int(round(it["start"] * FPS)) for it in tl["items"]][1:]
    out, a = [], 0
    step = total / k
    for i in range(1, k):
        want = i * step
        b = min(cuts, key=lambda x: abs(x - want))
        if b > a:
            out.append((a, b))
            a = b
    out.append((a, total))
    return out


def render_piece(job):
    lang, a, b, path, tl = job
    import imageio_ffmpeg
    p = Painter(lang)
    wr = imageio_ffmpeg.write_frames(path, (W, H), fps=FPS, codec="libx264", quality=None, pix_fmt_out="yuv420p",
                                     macro_block_size=8,
                                     output_params=["-crf", "20", "-preset", "medium", "-tune", "stillimage",
                                                    "-g", "60", "-bf", "0"])
    wr.send(None)
    last, data_ = None, None
    for f in range(a, b):
        key, im = p.frame(tl, f / FPS)
        if key != last:
            data_ = im.tobytes()
            last = key
        wr.send(data_)
    wr.close()
    return path, b - a


def voice_track(tl) -> tuple:
    import sound
    n = int(round(tl["seconds"] * sound.SR))
    track = np.zeros(n, np.float32)
    placed = []
    for it in tl["items"]:
        if it["kind"] != "line" or not it["take"]:
            continue
        w = sound.decode(TAKES / it["take"])
        a = int(round(it["voice_start"] * sound.SR))
        track[a:a + len(w)] += w[:max(0, n - a)]
        end = it["voice_start"] + len(w) / sound.SR
        assert end <= it["start"] + it["dur"] + 1e-3, f"{it['id']}: the voice ends after its picture"
        placed.append({"line": it["id"], "start": it["voice_start"], "end": round(end, 3)})
    return track, placed


def stills(lang, out: Path):
    p = Painter(lang)
    tl = timeline(lang, p.c)
    ims = []
    for it in tl["items"]:
        t = it["start"] + min(it["dur"] - 0.05, max(1.6, it["dur"] * 0.6))
        ims.append(p.frame(tl, t)[1].copy())
    th = (480, 270)
    cols = 6
    grid = Image.new("RGB", (cols * th[0], math.ceil(len(ims) / cols) * th[1]), BG)
    for i, im in enumerate(ims):
        grid.paste(im.resize(th, Image.LANCZOS), ((i % cols) * th[0], (i // cols) * th[1]))
    out.mkdir(parents=True, exist_ok=True)
    grid.save(out / f"sheet_{lang}.jpg", quality=85)
    sd = ROOT / "build" / "video" / "deep" / "stills"
    sd.mkdir(parents=True, exist_ok=True)
    for it, im in zip(tl["items"], ims):
        im.save(sd / f"{lang}_{it.get('id', it['kind'] + str(it.get('index', '')))}.png")
    return tl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--langs", default="en,ru")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data.write()
    langs = a.langs.split(",")
    if a.stills:
        tls = [stills(lang, out) for lang in langs]
        print(chapters_txt(tls))
        return
    import sound
    p = Painter("en")
    tls = {lang: timeline(lang, p.c) for lang in langs}
    for lang, tl in tls.items():
        assert tl["voice"], "no voice: run media/video/deep/script.py select first"
    tmp = ROOT / "build" / "video" / "deep" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    jobs = []
    per = max(1, a.jobs // len(langs))
    for lang, tl in tls.items():
        for i, (x, y) in enumerate(segments(tl, per)):
            jobs.append((lang, x, y, str(tmp / f"{lang}_{i:03d}.mp4"), tl))
    with ProcessPoolExecutor(a.jobs) as ex:
        done = list(ex.map(render_piece, jobs))
    report = {}
    for lang, tl in tls.items():
        parts = [pth for pth, _ in done if Path(pth).name.startswith(lang + "_")]
        lst = tmp / f"{lang}.txt"
        lst.write_text("".join(f"file '{x}'\n" for x in sorted(parts)))
        silent = tmp / f"{lang}_silent.mp4"
        subprocess.run([sound.ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        str(silent)], check=True)
        track, placed = voice_track(tl)
        master, m = sound.master(track, tmp / lang)
        mp4 = out / f"pulsar_inside_{lang}.mp4"
        sound.mux(silent, master, mp4)
        (out / f"pulsar_inside_{lang}.srt").write_text(srt(tl))
        report[lang] = {"seconds": tl["seconds"], "frames": int(round(tl["seconds"] * FPS)), "phrases": len(placed),
                        **sound.measure(mp4)}
        (out / f"timeline_{lang}.json").write_text(json.dumps(tl, ensure_ascii=False, indent=1) + "\n")
        print(lang, report[lang], flush=True)
    (out / "chapters.txt").write_text(chapters_txt(list(tls.values())))
    (out / "excerpts.json").write_text(json.dumps(excerpts(), indent=1) + "\n")
    (out / "audio.json").write_text(json.dumps(report, indent=1) + "\n")
    sums = "".join(f"{sha_bytes((out / f).read_bytes())}  {f}\n" for f in sorted(os.listdir(out))
                   if f.endswith((".mp4", ".srt")))
    (out / "SHA256SUMS").write_text(sums)


if __name__ == "__main__":
    sys.exit(main())
