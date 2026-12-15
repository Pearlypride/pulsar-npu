#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 20: the video "a language model on the PULSAR chip", built from the evidence files.

  media/video/build.py [--only 16x9-ru,...] [--stills] [--shots]   (make video: cloud worker)

Every number on screen is read here from a file of the evidence package after its SHA-256 is
checked against the hash list made where the data was measured (on the F2 or GPU instance),
and written to media/video/out/numbers.json with its source. Nothing is typed by hand.
Time on screen is the recorded time: at the real speed, or scaled by an integer factor that
the screen names ("slowed down N×" / "sped up N×").

Outputs (media/video/out/): pulsar_llm_<16x9|9x16>_<ru|en>.mp4 (H.264, 30 fps, no sound),
numbers.json, cues.json and cues.csv (points for sound), sheet_<format>_<lang>.jpg (one still
per scene). --stills writes the per-scene stills only; --shots the pictures of docs/img/llm/.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import sys
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "media" / "video" / "out"
FONT_DIR = ROOT / "build" / "video" / "fonts"
FPS = 30
SLOW = 20                       # the slowed-down scenes: every recorded interval × 20
FONTS = {   # SIL Open Font License 1.1 (the licence files are extracted next to the fonts)
    "https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip":
        ("9883fdd4a49d4fb66bd8177ba6625ef9a64aa45899767dde3d36aa425756b11e",
         ["extras/ttf/Inter-Regular.ttf", "extras/ttf/Inter-SemiBold.ttf", "extras/ttf/InterDisplay-Bold.ttf",
          "LICENSE.txt"]),
    "https://github.com/JetBrains/JetBrainsMono/releases/download/v2.304/JetBrainsMono-2.304.zip":
        ("6f6376c6ed2960ea8a963cd7387ec9d76e3f629125bc33d1fdcd7eb7012f7bbf",
         ["fonts/ttf/JetBrainsMono-Regular.ttf", "fonts/ttf/JetBrainsMono-Bold.ttf", "OFL.txt"]),
}

# ----------------------------------------------------------------------------- colours
BG = (13, 16, 22)
PANEL = (21, 26, 35)
EDGE = (40, 47, 60)
INK = (233, 237, 243)
INK2 = (160, 170, 186)
MUTED = (108, 118, 135)
GREEN = (52, 199, 140)          # on-chip memory, OK
AMBER = (240, 168, 64)          # DDR4
ORANGE = (235, 104, 52)         # GPU
RED = (235, 77, 75)             # REJECTED
BLUE = (96, 152, 230)


# ----------------------------------------------------------------------------- sources
def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_fonts() -> dict:
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    for url, (h, members) in FONTS.items():
        if all((FONT_DIR / Path(m).name).exists() for m in members):
            continue
        z = urllib.request.urlopen(url, timeout=60).read()
        assert sha256(z) == h, f"{url}: SHA-256 differs"
        with zipfile.ZipFile(io.BytesIO(z)) as f:
            for m in members:
                (FONT_DIR / Path(m).name).write_bytes(f.read(m))
    return {"sans": FONT_DIR / "Inter-Regular.ttf", "semi": FONT_DIR / "Inter-SemiBold.ttf",
            "bold": FONT_DIR / "InterDisplay-Bold.ttf", "mono": FONT_DIR / "JetBrainsMono-Regular.ttf",
            "monob": FONT_DIR / "JetBrainsMono-Bold.ttf"}


def hashlist(p: Path) -> dict:
    out = {}
    for line in p.read_text().splitlines():
        h, name = line.split(maxsplit=1)
        out[name.lstrip("*").removeprefix("./")] = h
    return out


def checked(path: Path, sums: Path) -> tuple[bytes, str]:
    """The bytes of a raw file (gunzipped if stored as .gz) after its SHA-256 is found equal to
    the one in the hash list made where it was measured."""
    raw = path.read_bytes()
    name = path.name
    if name.endswith(".gz"):
        raw, name = gzip.decompress(raw), name[:-3]
    rel = str(path.relative_to(sums.parent)).removesuffix(".gz")
    want = hashlist(sums).get(rel)
    got = sha256(raw)
    assert want == got, f"{path}: SHA-256 {got[:16]} is not the one in {sums} ({want})"
    return raw, got


class Numbers:
    """Every number shown, with where it comes from (media/video/out/numbers.json)."""

    def __init__(self):
        self.items = {}

    def put(self, key, value, source: str, sha: str | None, how: str):
        self.items[key] = {"value": value, "source": source, "sha256": sha, "how": how}
        return value


def load(N: Numbers) -> dict:
    D = {}
    s5 = ROOT / "docs" / "evidence" / "s5"
    sums5 = s5 / "SHA256SUMS"
    for name in ("demo_sram", "demo_ddr", "demo_sram_again"):
        raw, h = checked(s5 / f"{name}.json", sums5)
        D[name] = (json.loads(raw), f"docs/evidence/s5/{name}.json", h)
    for name in ("demo_sram", "demo_ddr"):         # the terminal as recorded: its header and summary lines
        cast_raw, _ = checked(s5 / f"{name}.cast", sums5)
        out = "".join(json.loads(x)[2] for x in cast_raw.decode().splitlines()[1:] if json.loads(x)[1] == "o")
        lines = ANSI.sub("", out).replace("\r\n", "\n").split("\n")
        key = name.removeprefix("demo_")
        D["header_" + key] = next(x for x in lines if "PULSAR" in x).strip()
        D["done_" + key] = [x.strip() for x in lines if x.startswith("[") and "token runs" in x]
    sram, src, h = D["demo_sram"]
    ddr, dsrc, dh = D["demo_ddr"]
    meta = sram["meta"]
    N.put("instance", meta["instance_id"], src, h, "meta.instance_id (the instance's metadata service)")
    N.put("afi", meta["afi"], src, h, "meta.afi")
    mhz = N.put("clock_mhz", 250.0, "sw/pulsar/f2/spec.py", None, "nominal CL clock of n16t (measured in s4: 249.9982)")
    rows = {r["index"]: r for r in sram["rows"]}
    D["real"], D["slow"], D["ddr"] = rows[0], rows[0], ddr["rows"][0]      # one recording, shown twice
    allc = [c for r in sram["rows"] for c in r["cycles"]]
    assert len(set(allc)) == 1
    N.put("sram_cycles", allc[0], src, h, "rows[*].cycles, every token run of the 4 prompts (one value)")
    N.put("sram_runs", len(allc), src, h, "token runs of the 4 prompts")
    N.put("sram_ms", allc[0] / (mhz * 1e3), src, h, "cycles / 250 MHz")
    t = rows[0]["events"]
    gen = [e for e in t if e["generated"]]
    N.put("real_tokens_per_s", len(t) / (t[-1]["t_ns"] / 1e9), src, h,
          "prompt 0: token runs / host time of the last one (host loop, PCIe included)")
    dc = D["ddr"]["cycles"]
    N.put("ddr_min", min(dc), dsrc, dh, "rows[0].cycles min")
    N.put("ddr_max", max(dc), dsrc, dh, "rows[0].cycles max")
    N.put("ddr_distinct", len(set(dc)), dsrc, dh, "distinct values among the 255 token runs")
    N.put("ddr_runs", len(dc), dsrc, dh, "token runs")
    med = float(np.median(dc))
    N.put("strip_cycles", int(math.ceil(max(abs(x - med) for x in dc) / 500.0) * 500), dsrc, dh,
          "scale of the strip under the counter: the largest DDR4 deviation from its median, rounded up to 500")
    same = sum(a == b for a, b in zip(D["ddr"]["tokens"], rows[0]["tokens"]))
    N.put("ddr_same_tokens", same, f"{src} + {dsrc}", None, "tokens equal between the DDR4 and the on-chip run of prompt 0")
    N.put("ddr_total_tokens", len(rows[0]["tokens"]), src, h, "prompt + generated tokens of prompt 0")
    assert same == len(rows[0]["tokens"]) and D["ddr"]["tokens_wrong"] == 0 and sram["wrong"] == 0
    D["gen_real"] = gen
    # session s4: the histogram of PULSAR and the count of answers that changed (none)
    s4 = ROOT / "benchmarks" / "results" / "f2_hw" / "s4"
    cyc, passes, changed = [], 0, 0
    s4src = []
    for name in ("sram_llm", "sram_llm_repeat", "sram_llm_again", "ddr_llm", "ddr_llm_repeat"):
        raw, hh = checked(s4 / f"{name}.json.gz", s4 / "SHA256SUMS")
        d = json.loads(raw)
        s4src.append((f"benchmarks/results/f2_hw/s4/{name}.json.gz", hh))
        for r in d["rows"]:
            passes += 1
            changed += r["tokens_wrong"] > 0
            if name.startswith("sram"):
                cyc += r["cycles"]
    N.put("s4_passes", passes, "; ".join(s for s, _ in s4src), None, "rows (one prompt to the full context) of all llm files of s4")
    N.put("s4_changed", changed, "same", None, "rows with any token other than the integer reference")
    N.put("s4_sram_tokens", len(cyc), "benchmarks/results/f2_hw/s4/sram_llm*.json.gz", None, "token runs from the on-chip memory")
    N.put("s4_sram_distinct", len(set(cyc)), "same", None, "distinct cycle counts")
    D["s4_ms"] = np.array(cyc, float) / (mhz * 1e3)
    # session g1: the GPU
    g1 = ROOT / "benchmarks" / "results" / "gpu_hw" / "g1"
    raw, gh = checked(g1 / "bf16.json.gz", g1 / "SHA256SUMS.instance")
    g = json.loads(raw)
    raw_env, _ = checked(g1 / "env.json.gz", g1 / "SHA256SUMS.instance")
    gpu = json.loads(raw_env)["gpu"]
    gsrc = "benchmarks/results/gpu_hw/g1/bf16.json.gz"
    N.put("gpu", gpu, "benchmarks/results/gpu_hw/g1/env.json.gz", None, "torch.cuda.get_device_name")
    bt = [r for r in g["runs"] if r["batch"] > 1]
    N.put("gpu_batched_runs", len(bt), gsrc, gh, "bf16 runs at batch 4 / 16 / 64 (also under load)")
    N.put("gpu_batched_changed", sum(not r["tokens_equal_ref"] for r in bt), gsrc, gh,
          "of those, runs whose token sequence differs from batch 1 of the same prompt")
    lb = [x for r in g["runs"] if r["batch"] == 1 and r["load"] for x in r["step_ms"]]
    D["gpu_ms"] = np.array(lb, float)
    N.put("gpu_hist_tokens", len(lb), gsrc, gh, "bf16, batch 1, another process loading the GPU: decode steps")
    N.put("gpu_hist_min", float(min(lb)), gsrc, gh, "fastest step, ms (CUDA events)")
    N.put("gpu_hist_max", float(max(lb)), gsrc, gh, "slowest step, ms (CUDA events)")
    # the receipt of s5 and its check
    rc = ROOT / "docs" / "evidence" / "receipts"
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import receipts_s5 as RS                     # the commands it recorded (asciinema keeps no command line)
    for k, cmd in (("ok", RS.CMD_OK), ("rejected", RS.CMD_BAD)):
        b = (rc / f"s5-verify-{k}.cast").read_bytes()
        D[f"cast_{k}"] = parse_cast(b)
        D[f"cast_{k}"]["command"] = cmd
        N.put(f"verify_{k}_cast", f"s5-verify-{k}.cast", f"docs/evidence/receipts/s5-verify-{k}.cast", sha256(b),
              "asciinema recording of pulsar verify (cloud worker, make receipts-s5)")
    v = json.loads((rc / "verify-s5-0.json").read_text())
    N.put("verify_runs", v["token_runs_checked"], "docs/evidence/receipts/verify-s5-0.json",
          sha256((rc / "verify-s5-0.json").read_bytes()), "token runs checked on the golden machine")
    return D


def parse_cast(b: bytes) -> dict:
    lines = b.decode().splitlines()
    head = json.loads(lines[0])
    ev = [json.loads(x) for x in lines[1:]]
    return {"command": head.get("command", ""), "events": [(t, s) for t, k, s in ev if k == "o"],
            "duration": ev[-1][0] if ev else 0.0}


# ----------------------------------------------------------------------------- text
T = {
    "ru": {
        "title1": "Языковая модель на моём ИИ-чипе",
        "title2": "Реальное железо: AWS F2 FPGA",
        "honest": "Прототип на FPGA, не кремний. GPU быстрее; мы продаём предсказуемость.",
        "cyc": "тактов на токен", "ms_word": "{ms} мс на каждое слово", "ms_this": "{ms} мс у этого слова",
        "tok": "токен {i} из {n}", "strip": "такты токена минус медиана прогона", "same": "одно и то же число {k} раз подряд",
        "distinct": "разных значений: {k}",
        "real": "реальная скорость", "slow": "замедлено в {n} раз", "slow2": "та же запись, замедлено в {n} раз", "fast": "ускорено в {n} раз",
        "s2": "Память на кристалле", "s3": "Тот же промпт через DDR4",
        "s3b": "текст тот же: {a} из {b} токенов совпали",
        "src_f2": "измерено на AWS F2 (FPGA VU47P) · сессия s5 · {inst}",
        "s4": "Предсказуемость: PULSAR против GPU",
        "h_p": "PULSAR, память на кристалле — измерено на AWS F2", "h_g": "GPU {gpu}, bf16, батч 1, другой процесс грузит GPU",
        "h_p2": "{n} токенов: {d} значение", "h_g2": "{n} шагов: от {a} до {b} мс",
        "x": "мс на токен", "share": "доля токенов",
        "s4c": "GPU bf16 в батче с другими запросами: ответ изменился в {a} из {b} прогонов.",
        "s4d": "PULSAR: {a} из {b}.", "s4e": "GPU быстрее на токен. Мы сравниваем предсказуемость.",
        "s5": "Каждый ответ можно перепроверить",
        "s5b": "чек: SHA-256 модели, токенов, логитов и такты · проверка без FPGA",
        "ok": "чек совпал · {n} токенов перепроверены", "bad": "изменён один байт весов → чек отклонён",
        "fin1": "PULSAR — открытый ИИ-ускоритель", "fin2": "с временем, известным до такта.",
        "url": "github.com/Pearlypride/pulsar-npu",
    },
    "en": {
        "title1": "A language model on my AI chip",
        "title2": "Real hardware: AWS F2 FPGA",
        "honest": "An FPGA prototype, not silicon. The GPU is faster; we sell predictability.",
        "cyc": "cycles per token", "ms_word": "{ms} ms for every word", "ms_this": "{ms} ms for this word",
        "tok": "token {i} of {n}", "strip": "cycles of each token minus the run's median", "same": "the same number {k} times in a row",
        "distinct": "distinct values: {k}",
        "real": "real speed", "slow": "slowed down {n}×", "slow2": "the same recording, slowed down {n}×", "fast": "sped up {n}×",
        "s2": "On-chip memory", "s3": "The same prompt through the DDR4",
        "s3b": "the same text: {a} of {b} tokens equal",
        "src_f2": "measured on AWS F2 (FPGA VU47P) · session s5 · {inst}",
        "s4": "Predictability: PULSAR against a GPU",
        "h_p": "PULSAR, on-chip memory — measured on AWS F2", "h_g": "GPU {gpu}, bf16, batch 1, another process loading it",
        "h_p2": "{n} tokens: {d} value", "h_g2": "{n} steps: {a} to {b} ms",
        "x": "ms per token", "share": "share of tokens",
        "s4c": "GPU bf16 batched with other requests: the answer changed in {a} of {b} runs.",
        "s4d": "PULSAR: {a} of {b}.", "s4e": "The GPU is faster per token. We compare predictability.",
        "s5": "Every answer can be checked again",
        "s5b": "a receipt: SHA-256 of the model, tokens, logits, and the cycles · checked without an FPGA",
        "ok": "the receipt matches · {n} tokens checked again", "bad": "one weight byte changed → receipt rejected",
        "fin1": "PULSAR — an open AI accelerator", "fin2": "whose time is known to the cycle.",
        "url": "github.com/Pearlypride/pulsar-npu",
    },
}


def fint(v: int, lang: str) -> str:
    s = f"{v:,}"
    return s.replace(",", " ") if lang == "ru" else s


def fdec(v: float, n: int, lang: str) -> str:
    s = f"{v:.{n}f}"
    return s.replace(".", ",") if lang == "ru" else s


# ----------------------------------------------------------------------------- terminal
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class Term:
    """A tiny terminal: printable text, \\n and \\r; wrapping at `cols`."""

    def __init__(self, cols: int):
        self.cols, self.lines = cols, [""]

    def write(self, s: str):
        s = ANSI.sub("", s)
        for ch in s:
            if ch == "\n":
                self.lines.append("")
            elif ch == "\r":
                self.lines[-1] = ""
            else:
                if len(self.lines[-1]) >= self.cols:
                    self.lines.append("")
                self.lines[-1] += ch
        return self

    def tail(self, rows: int) -> list:
        return self.lines[-rows:]


def wrap_words(text: str, cols: int) -> list:
    """Word wrap as a terminal reader sees it: spaces at a break are dropped, long words are cut."""
    out = []
    for para in text.split("\n"):
        line = ""
        for w in para.split(" "):
            cand = w if not line else line + " " + w
            if len(cand) <= cols:
                line = cand
                continue
            if line:
                out.append(line)
            while len(w) > cols:
                out.append(w[:cols])
                w = w[cols:]
            line = w
        out.append(line)
    return out


# ----------------------------------------------------------------------------- drawing
class Canvas:
    def __init__(self, W, H, F, scale=1.0):
        self.W, self.H, self.F, self.s = W, H, F, scale
        self._f = {}

    def font(self, kind, px):
        k = (kind, round(px * self.s))
        if k not in self._f:
            self._f[k] = ImageFont.truetype(str(self.F[kind]), k[1])
        return self._f[k]

    def new(self):
        self.im = Image.new("RGB", (round(self.W * self.s), round(self.H * self.s)), BG)
        self.d = ImageDraw.Draw(self.im)
        return self

    def P(self, *v):
        return [round(x * self.s) for x in v]

    def text(self, xy, s, kind, px, fill=INK, anchor="la", alpha=1.0):
        if alpha < 1:
            fill = tuple(round(BG[i] + (fill[i] - BG[i]) * alpha) for i in range(3))
        self.d.text(tuple(self.P(*xy)), s, font=self.font(kind, px), fill=fill, anchor=anchor)

    def width(self, s, kind, px):
        return self.d.textlength(s, font=self.font(kind, px)) / self.s

    def fit(self, s, kind, px, w):
        while px > 10 and self.width(s, kind, px) > w:
            px -= 1
        return px

    def rect(self, box, fill=PANEL, outline=EDGE, r=18, width=2):
        self.d.rounded_rectangle(self.P(*box), radius=round(r * self.s), fill=fill, outline=outline,
                                 width=max(1, round(width * self.s)))

    def pill(self, x, y, s, color, px=26, anchor="l"):
        w = self.width(s, "semi", px) + 36
        x0 = x if anchor == "l" else x - w
        self.rect((x0, y, x0 + w, y + px + 22), fill=tuple(c // 5 for c in color), outline=color, r=(px + 22) / 2)
        self.text((x0 + 18, y + 11), s, "semi", px, color)
        return w


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ----------------------------------------------------------------------------- the timeline
class Video:
    def __init__(self, D, N, F, fmt, lang, scale=1.0):
        self.D, self.N, self.lang, self.fmt = D, N.items, lang, fmt
        self.t = T[lang]
        W, H = (1920, 1080) if fmt == "16x9" else (1080, 1920)
        self.c = Canvas(W, H, F, scale)
        self.v = {k: x["value"] for k, x in N.items.items()}
        real = D["real"]["events"]
        self.real_dur = real[-1]["t_ns"] / 1e9
        slow = D["slow"]["events"]
        ddr = D["ddr"]["events"]
        self.cast_fast = max(1, math.ceil(D["cast_ok"]["duration"] / 3.0))
        # scenes: (name, seconds)
        self.scenes = [("title", 3.5), ("real", 0.6 + 2.0 + 0.6), ("slow", 9.0), ("ddr", 9.0), ("gpu", 7.5),
                       ("verify", 7.0), ("final", 5.0)]
        self.start = {}
        t = 0.0
        for n, d in self.scenes:
            self.start[n] = t
            t += d
        self.total = t
        self.slow_ev, self.ddr_ev = slow, ddr

    # helpers
    def fmt_ms(self, cycles):
        return fdec(cycles / (self.v["clock_mhz"] * 1e3), 3, self.lang)

    def frame(self, t: float) -> Image.Image:
        c = self.c.new()
        for n, d in self.scenes:
            if self.start[n] <= t < self.start[n] + d or n == self.scenes[-1][0]:
                local = t - self.start[n]
                getattr(self, "s_" + n)(local, d)
                a = min(ease(local / 0.35), ease((d - local) / 0.35)) if n != "final" else ease(local / 0.35)
                if a < 1:                                   # fade through the background
                    c.im = Image.blend(Image.new("RGB", c.im.size, BG), c.im, a)
                break
        return c.im

    # ------------------------------------------------------------------ layouts
    def boxes(self):
        if self.fmt == "16x9":
            return {"title": (80, 60), "term": (80, 150, 1190, 930), "count": (1240, 150, 1840, 930),
                    "label": (80, 965), "src": (1840, 990), "cols": 60, "rows": 17, "mono": 28}
        return {"title": (60, 130), "term": (50, 240, 1030, 1000), "count": (50, 1030, 1030, 1640),
                "label": (60, 1720), "src": (1030, 1830), "cols": 53, "rows": 16, "mono": 28}

    def scene_title(self, s, sub=None):
        B = self.boxes()
        x, y = B["title"]
        px = self.c.fit(s, "bold", 54 if self.fmt == "16x9" else 58, self.c.W - 2 * x)
        self.c.text((x, y), s, "bold", px, INK)
        if sub:
            self.c.text((x, y + px + 14), sub, "sans", 26, INK2)

    def terminal(self, lines, header, cursor=False, box=None, mono=None, highlight=None):
        B = self.boxes()
        x0, y0, x1, y1 = box or B["term"]
        mono = mono or B["mono"]
        c = self.c
        c.rect((x0, y0, x1, y1), fill=(10, 12, 17), outline=EDGE, r=16)
        for i, col in enumerate(((235, 93, 85), (240, 182, 60), (80, 200, 120))):
            c.d.ellipse(c.P(x0 + 24 + i * 24, y0 + 20, x0 + 38 + i * 24, y0 + 34), fill=col)
        hp = c.fit(header, "mono", 18, x1 - x0 - 120)
        c.text((x0 + 104, y0 + 18), header, "mono", hp, MUTED)
        lh = mono * 1.42
        y = y0 + 64
        for i, ln in enumerate(lines):
            col = INK
            if isinstance(ln, tuple):
                ln, col = ln
            elif ln.startswith("> ") or ln.startswith("$ "):
                col = BLUE
            if highlight:
                col = highlight(ln, col)
            c.text((x0 + 28, y), ln, "mono", mono, col)
            y += lh
        if cursor:
            last = lines[-1] if lines else ""
            last = last[0] if isinstance(last, tuple) else last
            cx = x0 + 28 + c.width(last, "mono", mono)
            c.d.rectangle(c.P(cx + 2, y - lh + 4, cx + mono * 0.58, y - lh + mono + 6), fill=INK2)

    def counter(self, cycles, ms_cycles, i, n, color, extra, box=None, row=None, note=None, this=False):
        B = self.boxes()
        x0, y0, x1, y1 = box or B["count"]
        c = self.c
        c.rect((x0, y0, x1, y1), fill=PANEL, outline=EDGE, r=22)
        cx = (x0 + x1) / 2
        big = 112 if self.fmt == "16x9" else 120
        top = y0 + (60 if self.fmt == "16x9" else 40)
        c.text((cx, top), self.t["cyc"], "semi", 32, INK2, anchor="ma")
        s = fint(cycles, self.lang) if cycles is not None else "—"
        px = c.fit(s, "monob", big, x1 - x0 - 60)
        c.text((cx, top + 60), s, "monob", px, color, anchor="ma")
        c.text((cx, top + 60 + px + 30), self.t["ms_this" if this else "ms_word"].format(ms=self.fmt_ms(ms_cycles)), "semi", 34, INK, anchor="ma")
        if n:
            c.text((cx, top + 60 + px + 100), self.t["tok"].format(i=i, n=n), "sans", 26, MUTED, anchor="ma")
        if extra:
            c.text((cx, top + 60 + px + 145), extra, "sans", 26, color, anchor="ma")
        if row is not None:
            self.strip(row, i, color, (x0 + 110, top + 60 + px + 215, x1 - 40, y1 - (110 if note else 70)))
        if note:
            c.text((cx, y1 - 56), note, "sans", 24, INK2, anchor="ma")

    def strip(self, row, k, color, box):
        """Cycles of every token so far minus the median of the run, on one scale for both memories."""
        c, L = self.c, self.lang
        x0, y0, x1, y1 = box
        cyc = row["cycles"]
        med = float(np.median(cyc))
        lim = self.v["strip_cycles"]
        ym = (y0 + y1) / 2
        for f in (-1, 0, 1):
            yy = ym - f * (y1 - y0) / 2
            c.d.line(c.P(x0, yy, x1, yy), fill=EDGE if f else MUTED, width=1)
            lab = ("+" if f > 0 else "−" if f < 0 else "") + fint(lim * abs(f), L)
            c.text((x0 - 10, yy), lab, "mono", 17, MUTED, anchor="rm")
        n = len(cyc)
        pts = [(x0 + (x1 - x0) * j / (n - 1), ym - (cyc[j] - med) / lim * (y1 - y0) / 2) for j in range(min(k, n))]
        if len(pts) > 1:
            c.d.line([tuple(c.P(*p)) for p in pts], fill=color, width=max(1, round(2 * c.s)), joint="curve")
        elif pts:
            c.d.ellipse(c.P(pts[0][0] - 3, pts[0][1] - 3, pts[0][0] + 3, pts[0][1] + 3), fill=color)
        c.text((x1, y1 + 8), self.t["strip"], "sans", 19, MUTED, anchor="ra")

    def label(self, s, color):
        x, y = self.boxes()["label"]
        self.c.pill(x, y, s, color)

    def source(self, s):
        x, y = self.boxes()["src"]
        px = self.c.fit(s, "sans", 20, self.c.W - 120)
        if self.fmt == "16x9":
            self.c.text((x, y), s, "sans", px, MUTED, anchor="ra")
        else:
            self.c.text((self.c.W / 2, y), s, "sans", px, MUTED, anchor="ma")

    # ------------------------------------------------------------------ text streams
    def stream(self, row, t_rec, header_prompt):
        """Terminal lines of one prompt at recorded time t_rec (s from its start)."""
        ev = row["events"]
        ns = t_rec * 1e9
        k = sum(1 for e in ev if e["t_ns"] <= ns)
        text = row["prompt"] + "".join(e["piece"] for e in ev[:k] if e["generated"])
        return k, text

    def stream_lines(self, prompt_line, text, done_line=None):
        B = self.boxes()
        lines = [prompt_line] + wrap_words(text, B["cols"])
        if done_line:
            col = GREEN if "(1 distinct)" in done_line else AMBER
            lines += [(x, col) for x in wrap_words(done_line, B["cols"])]
        return lines[-B["rows"]:]

    # ------------------------------------------------------------------ scenes
    def s_title(self, t, d):
        c, W, H = self.c, self.c.W, self.c.H
        a = ease(t / 0.6)
        y = H * (0.38 if self.fmt == "16x9" else 0.36)
        lines = [self.t["title1"]] if self.fmt == "16x9" else wrap_words(self.t["title1"], 16)
        px = min(c.fit(x, "bold", 84 if self.fmt == "16x9" else 100, W - 140) for x in lines)
        for j, ln in enumerate(lines):
            c.text((W / 2, y + j * (px + 16)), ln, "bold", px, INK, anchor="mm", alpha=a)
        y += (len(lines) - 1) * (px + 16)
        c.text((W / 2, y + px + 10), self.t["title2"], "semi", 44 if self.fmt == "16x9" else 50, GREEN, anchor="mm",
               alpha=ease((t - 0.5) / 0.6))
        hp = c.fit(self.t["honest"], "sans", 28, W - 140)
        c.text((W / 2, H - (110 if self.fmt == "16x9" else 220)), self.t["honest"], "sans", hp, INK2, anchor="mm",
               alpha=ease((t - 1.0) / 0.6))

    def s_real(self, t, d):
        row = self.D["real"]
        self.scene_title(self.t["s2"])
        typing = 0.6
        prompt = "> " + row["prompt"]
        if t < typing:
            n = int(len(prompt) * t / typing)
            self.terminal([prompt[:max(2, n)]], self.D["header_sram"], cursor=True)
            self.counter(None, self.v["sram_cycles"], 0, 0, GREEN, None, row=row)
            self.label(self.t["real"], GREEN)
        else:
            tr = t - typing                                     # recorded time, real speed
            k, text = self.stream(row, tr, prompt)
            ev = row["events"]
            done = None
            if k == len(ev):
                done = self.D["done_sram"][0]                   # printed by the card's host, prompt 0
            self.terminal(self.stream_lines(prompt, text, done), self.D["header_sram"], cursor=k < len(ev))
            cy = ev[k - 1]["cycles"] if k else None
            self.counter(cy, self.v["sram_cycles"], k, len(ev), GREEN,
                         self.t["same"].format(k=fint(k, self.lang)) if k else None, row=row)
            self.label(self.t["real"], GREEN)
        self.source(self.t["src_f2"].format(inst=self.v["instance"]))

    def s_slow(self, t, d):
        row = self.D["slow"]
        self.scene_title(self.t["s2"])
        prompt = "> " + row["prompt"]
        tr = t / SLOW
        k, text = self.stream(row, tr, prompt)
        ev = row["events"]
        self.terminal(self.stream_lines(prompt, text), self.D["header_sram"], cursor=True)
        cy = ev[k - 1]["cycles"] if k else None
        self.counter(cy, self.v["sram_cycles"], k, len(ev), GREEN,
                     self.t["same"].format(k=fint(k, self.lang)) if k else None, row=row)
        self.label(self.t["slow2"].format(n=SLOW), AMBER)
        self.source(self.t["src_f2"].format(inst=self.v["instance"]))

    def s_ddr(self, t, d):
        row = self.D["ddr"]
        self.scene_title(self.t["s3"])
        same = self.t["s3b"].format(a=fint(self.v["ddr_same_tokens"], self.lang),
                                    b=fint(self.v["ddr_total_tokens"], self.lang))
        prompt = "> " + row["prompt"]
        k, text = self.stream(row, t / SLOW, prompt)
        ev = row["events"]
        self.terminal(self.stream_lines(prompt, text), self.D["header_ddr"], cursor=True)
        cy = ev[k - 1]["cycles"] if k else None
        distinct = len({e["cycles"] for e in ev[:k]})
        self.counter(cy, cy or self.v["ddr_min"], k, len(ev), AMBER,
                     self.t["distinct"].format(k=fint(distinct, self.lang)) if k else None, row=row, note=same,
                     this=True)                          # each token has its own count here
        self.label(self.t["slow"].format(n=SLOW), AMBER)
        self.source(self.t["src_f2"].format(inst=self.v["instance"]))

    def s_gpu(self, t, d):
        c, v, L = self.c, self.v, self.lang
        self.scene_title(self.t["s4"])
        p_ms, g_ms = self.D["s4_ms"], self.D["gpu_ms"]
        lo = math.floor(min(p_ms.min(), g_ms.min()) * 2) / 2 - 0.5
        hi = math.ceil(max(p_ms.max(), g_ms.max()) * 2) / 2 + 0.5
        edges = np.arange(lo, hi + 1e-9, 0.1)
        hp = np.histogram(p_ms, edges)[0] / len(p_ms)
        hg = np.histogram(g_ms, edges)[0] / len(g_ms)
        grow = ease(t / 1.2)
        if self.fmt == "16x9":
            panels = [(80, 170, 940, 760), (980, 170, 1840, 760)]
        else:
            panels = [(50, 250, 1030, 760), (50, 800, 1030, 1310)]
        specs = [(hp, GREEN, self.t["h_p"], self.t["h_p2"].format(n=fint(v["s4_sram_tokens"], L), d=v["s4_sram_distinct"])),
                 (hg, ORANGE, self.t["h_g"].format(gpu=v["gpu"]),
                  self.t["h_g2"].format(n=fint(v["gpu_hist_tokens"], L), a=fdec(v["gpu_hist_min"], 2, L),
                                        b=fdec(v["gpu_hist_max"], 2, L)))]
        for (x0, y0, x1, y1), (h, col, ttl, sub) in zip(panels, specs):
            c.rect((x0, y0, x1, y1), fill=PANEL, outline=EDGE, r=18)
            c.text((x0 + 24, y0 + 18), ttl, "semi", c.fit(ttl, "semi", 26, x1 - x0 - 48), INK)
            c.text((x0 + 24, y0 + 54), sub, "sans", 24, col)
            px0, px1, py0, py1 = x0 + 70, x1 - 30, y0 + 100, y1 - 70
            for f in (0.25, 0.5, 0.75, 1.0):
                yy = py1 - (py1 - py0) * f
                c.d.line(c.P(px0, yy, px1, yy), fill=EDGE, width=1)
                c.text((px0 - 10, yy), f"{int(f * 100)}%", "sans", 18, MUTED, anchor="rm")
            bw = (px1 - px0) / len(h)
            for i, val in enumerate(h):
                if val <= 0:
                    continue
                bh = max(2.0, (py1 - py0) * val * grow)
                c.d.rectangle(c.P(px0 + i * bw + 1, py1 - bh, px0 + (i + 1) * bw - 1, py1), fill=col)
            c.d.line(c.P(px0, py1, px1, py1), fill=INK2, width=2)
            step = 1.0
            x = math.ceil(lo)
            while x <= hi:
                xx = px0 + (x - lo) / (hi - lo) * (px1 - px0)
                c.text((xx, py1 + 10), fdec(x, 0, L), "sans", 20, MUTED, anchor="ma")
                x += step
            c.text((px1, py1 + 38), self.t["x"], "sans", 20, MUTED, anchor="ra")
        a = ease((t - 1.5) / 0.6)
        y = 800 if self.fmt == "16x9" else 1370
        s1 = self.t["s4c"].format(a=v["gpu_batched_changed"], b=v["gpu_batched_runs"])
        s2 = self.t["s4d"].format(a=v["s4_changed"], b=v["s4_passes"])
        cw = c.W - (160 if self.fmt == "16x9" else 100)
        if self.fmt == "16x9":
            c.text((80, y), s1, "semi", c.fit(s1, "semi", 34, cw), ORANGE, alpha=a)
            c.text((80, y + 52), s2, "semi", 34, GREEN, alpha=ease((t - 2.2) / 0.6))
            c.text((80, y + 110), self.t["s4e"], "sans", 26, INK2, alpha=ease((t - 2.8) / 0.6))
        else:
            for j, ln in enumerate(wrap_words(s1, 44)):
                c.text((50, y + j * 50), ln, "semi", 36, ORANGE, alpha=a)
            y2 = y + 50 * len(wrap_words(s1, 44)) + 20
            c.text((50, y2), s2, "semi", 36, GREEN, alpha=ease((t - 2.2) / 0.6))
            for j, ln in enumerate(wrap_words(self.t["s4e"], 56)):
                c.text((50, y2 + 70 + j * 40), ln, "sans", 28, INK2, alpha=ease((t - 2.8) / 0.6))
        src = (f"PULSAR: benchmarks/results/f2_hw/s4 · GPU: benchmarks/results/gpu_hw/g1 ({v['gpu']}, AWS)")
        self.source(src)

    def cast_lines(self, cast, upto: float, cols: int, rows: int) -> list:
        """The recorded terminal at time `upto`: its lines, coloured, wrapped at words for the box."""
        term = Term(10 ** 6)
        term.write("$ " + cast["command"] + "\n")
        for tt, s in cast["events"]:
            if tt > upto:
                break
            term.write(s.replace("\r\n", "\n"))
        out = []
        for ln in term.lines:
            col = (BLUE if ln.startswith("$ ") else GREEN if ln.startswith("  ok") or ": OK:" in ln
                   else RED if "FAIL" in ln or "REJECTED" in ln else INK)
            ind = " " * (len(ln) - len(ln.lstrip()))
            parts = [ind + x for x in wrap_words(ln.lstrip(), cols - len(ind) - 4)] if len(ln) > cols else [ln]
            for j, part in enumerate(parts):
                out.append((ind + "    " + part.lstrip() if j else part, col))
        return out[-rows:]

    def s_verify(self, t, d):
        c, v = self.c, self.v
        self.scene_title(self.t["s5"], self.t["s5b"] if self.fmt == "16x9" else None)
        if self.fmt == "16x9":
            mono, box1, box2, y_ok, y_bad = 19, (80, 180, 1840, 600), (80, 650, 1840, 912), 610, 922
        else:
            mono, box1, box2 = 19, (40, 240, 1040, 1050), (40, 1090, 1040, 1480)
        lh = mono * 1.42
        cols = int((box1[2] - box1[0] - 56) / (mono * 0.6))
        rows1, rows2 = int((box1[3] - box1[1] - 64) / lh), int((box2[3] - box2[1] - 64) / lh)
        ok, bad = self.D["cast_ok"], self.D["cast_rejected"]
        t_ok = 3.0                                       # the check, sped up, fills the first 3 s
        rec_ok = t * self.cast_fast
        self.terminal(self.cast_lines(ok, rec_ok, cols, rows1), "pulsar verify", box=box1, mono=mono)
        tb = t - t_ok - 0.3                              # the refused check, at the real speed
        if t >= t_ok:
            self.terminal(self.cast_lines(bad, tb, cols, rows2), "pulsar verify", box=box2, mono=mono)
        self.label(self.t["fast"].format(n=self.cast_fast) if t < t_ok else self.t["real"], AMBER if t < t_ok else GREEN)
        okdone, baddone = rec_ok >= ok["duration"], t >= t_ok and tb >= bad["duration"]
        s_ok = "OK · " + self.t["ok"].format(n=fint(v["verify_runs"], self.lang))
        s_bad = "REJECTED · " + self.t["bad"]
        if self.fmt == "16x9":
            if okdone:
                c.text((c.W - 80, y_ok), s_ok, "semi", 28, GREEN, anchor="ra")
            if baddone:
                c.text((c.W - 80, y_bad), s_bad, "semi", 28, RED, anchor="ra")
        elif baddone:
            c.text((c.W / 2, 1530), "REJECTED", "bold", 64, RED, anchor="ma")
            c.text((c.W / 2, 1610), self.t["bad"], "semi", 30, RED, anchor="ma")
        elif okdone:
            c.text((c.W / 2, 1530), "OK", "bold", 64, GREEN, anchor="ma")
            c.text((c.W / 2, 1610), self.t["ok"].format(n=fint(v["verify_runs"], self.lang)), "semi", 30, GREEN,
                   anchor="ma")
        self.source("docs/evidence/receipts/s5-prompt0.json · s5-verify-ok.cast · s5-verify-rejected.cast")

    def s_final(self, t, d):
        c, W, H = self.c, self.c.W, self.c.H
        y = H * (0.36 if self.fmt == "16x9" else 0.34)
        parts = [(self.t["fin1"], INK), (self.t["fin2"], GREEN)]
        if self.fmt != "16x9":
            parts = [(x, col) for s, col in parts for x in wrap_words(s, 22)]
        px = min(c.fit(s, "bold", 76 if self.fmt == "16x9" else 80, W - 120) for s, _ in parts)
        for i, (s, col) in enumerate(parts):
            c.text((W / 2, y + i * (px + 20)), s, "bold", px, col, anchor="mm", alpha=ease((t - 0.2 * i) / 0.6))
        c.text((W / 2, y + len(parts) * (px + 20) + 60), self.t["url"], "mono", c.fit(self.t["url"], "mono", 40, W - 100),
               BLUE, anchor="mm", alpha=ease((t - 0.6) / 0.6))
        hp = c.fit(self.t["honest"], "sans", 28, W - 140)
        c.text((W / 2, H - (110 if self.fmt == "16x9" else 220)), self.t["honest"], "sans", hp, INK2, anchor="mm",
               alpha=ease((t - 1.0) / 0.6))

    # ------------------------------------------------------------------ sound points
    def cues(self) -> list:
        out = [{"t": 0.0, "event": "title"}]
        s = self.start
        out.append({"t": s["real"], "event": "scene: on-chip memory, typing"})
        typing = 0.6
        for e in self.D["real"]["events"][:1]:
            out.append({"t": round(s["real"] + typing + e["t_ns"] / 1e9, 3), "event": "first token (real speed)"})
        out.append({"t": round(s["real"] + typing + self.real_dur, 3), "event": "255 tokens done (real speed)"})
        out.append({"t": s["slow"], "event": f"scene: slowed down {SLOW}x"})
        for e in self.D["slow"]["events"]:
            tt = s["slow"] + e["t_ns"] / 1e9 * SLOW
            if tt < s["slow"] + 9.0 and e["generated"]:
                out.append({"t": round(tt, 3), "event": "token tick (on-chip, 1,741,573 cycles)"})
        out.append({"t": s["ddr"], "event": "scene: DDR4"})
        for e in self.D["ddr"]["events"]:
            tt = s["ddr"] + e["t_ns"] / 1e9 * SLOW
            if tt < s["ddr"] + 9.0 and e["generated"]:
                out.append({"t": round(tt, 3), "event": f"token tick (DDR4, {e['cycles']} cycles)"})
        out.append({"t": s["gpu"], "event": "scene: GPU comparison"})
        out.append({"t": round(s["gpu"] + 1.5, 3), "event": "line: GPU answer changed"})
        out.append({"t": s["verify"], "event": "scene: receipt"})
        out.append({"t": round(s["verify"] + self.D["cast_ok"]["duration"] / self.cast_fast, 3), "event": "OK"})
        out.append({"t": round(s["verify"] + 3.3 + self.D["cast_rejected"]["duration"], 3), "event": "REJECTED"})
        out.append({"t": s["final"], "event": "final"})
        out.append({"t": round(self.total, 3), "event": "end"})
        return out


# ----------------------------------------------------------------------------- outputs
def render(job):
    fmt, lang, stills_only, out = job
    out = Path(out)
    N = Numbers()
    D = load(N)
    F = fetch_fonts()
    v = Video(D, N, F, fmt, lang)
    name = f"pulsar_llm_{fmt}_{lang}"
    sheet = []
    for n, d in v.scenes:                               # one still per scene (the review sheet)
        tt = v.start[n] + (d * 0.8 if n not in ("real",) else 0.6 + v.real_dur + 0.2)
        sheet.append(v.frame(min(tt, v.total - 0.01)))
    w, h = sheet[0].size
    cols = 4 if fmt == "16x9" else 7
    th = (480, 270) if fmt == "16x9" else (270, 480)
    grid = Image.new("RGB", (cols * th[0], math.ceil(len(sheet) / cols) * th[1]), BG)
    for i, im in enumerate(sheet):
        grid.paste(im.resize(th, Image.LANCZOS), ((i % cols) * th[0], (i // cols) * th[1]))
    out.mkdir(parents=True, exist_ok=True)
    grid.save(out / f"sheet_{fmt}_{lang}.jpg", quality=88)
    stills = ROOT / "build" / "video" / "stills"
    stills.mkdir(parents=True, exist_ok=True)
    for (n, _), im in zip(v.scenes, sheet):
        im.save(stills / f"{name}_{n}.png")
    if stills_only:
        return name, None, None
    import imageio_ffmpeg
    import sound
    nfr = int(round(v.total * FPS))
    tmp = ROOT / "build" / "video" / "tmp" / name
    tmp.mkdir(parents=True, exist_ok=True)
    silent = tmp / "silent.mp4"
    wr = imageio_ffmpeg.write_frames(str(silent), (w, h), fps=FPS, codec="libx264", quality=None,
                                     pix_fmt_out="yuv420p", macro_block_size=8,
                                     output_params=["-crf", "20", "-preset", "medium", "-movflags", "+faststart",
                                                    "-tune", "stillimage"])
    wr.send(None)
    for i in range(nfr):
        wr.send(v.frame(i / FPS).tobytes())
    wr.close()
    track, placed = sound.mix(lang, {n: (v.start[n], v.start[n] + d) for n, d in v.scenes}, v.cues(), v.total)
    master, m = sound.master(track, tmp)
    sound.mux(silent, master, out / f"{name}.mp4")
    audio = {"voice": placed, "loudnorm_pass1": {k: m[k] for k in ("input_i", "input_tp", "input_lra")},
             **sound.measure(out / f"{name}.mp4")}
    return name, nfr, audio


def shots(F):
    """docs/img/llm/: pictures for the deck at 2× (dark, as the video)."""
    N = Numbers()
    D = load(N)
    out = ROOT / "docs" / "img" / "llm"
    out.mkdir(parents=True, exist_ok=True)
    for lang in ("ru", "en"):
        v = Video(D, N, F, "16x9", lang, scale=2.0)
        v.frame(v.start["slow"] + 6.0).save(out / f"terminal_counter.{lang}.png")
        v.frame(v.start["ddr"] + 6.0).save(out / f"terminal_ddr4.{lang}.png")
        v.frame(v.start["verify"] + 6.9).save(out / f"verify_ok_rejected.{lang}.png")
        v.frame(v.start["gpu"] + 6.0).save(out / f"pulsar_vs_gpu.{lang}.png")
    table(F, out)
    return N


def table(F, out: Path):
    """The first table of benchmarks/results/f2_llm.md as a picture at 2× (the cells read from the file)."""
    md = (ROOT / "benchmarks" / "results" / "f2_llm.md").read_text()
    lines = md.splitlines()
    i = next(k for k, ln in enumerate(lines) if re.match(r"\|\s*-", ln))
    cells = lambda ln: [x.strip().replace("**", "").replace("`", "") for x in ln.strip().strip("|").split("|")]
    head, body = cells(lines[i - 1]), []
    for ln in lines[i + 1:]:
        if not ln.startswith("|") or len(cells(ln)) != len(head):
            break
        body.append(cells(ln))
    right = [x.strip().endswith(":") for x in lines[i].strip().strip("|").split("|")]
    c = Canvas(1, 1, F, 2.0)
    c.new()
    pad = 22
    widths = [max(max(c.width(r[j], "mono", 22) for r in body), c.width(head[j], "monob", 20)) + 2 * pad
              for j in range(len(head))]
    W, H = sum(widths) + 80, 100 + 54 * (len(body) + 1) + 70
    c.W, c.H = W, H
    c.new()
    c.text((40, 30), "benchmarks/results/f2_llm.md — measured on AWS F2 (VU47P), session s4", "semi", 24, INK2)
    y = 90
    for r, row in enumerate([head] + body):
        x = 40
        if r == 0:
            c.d.rectangle(c.P(40, y - 8, W - 40, y + 40), fill=PANEL)
        for j, cell in enumerate(row):
            kind, px = ("monob", 20) if r == 0 else ("mono", 22)
            col = INK2 if r == 0 else (GREEN if row[1] == "sram" and j >= 3 else AMBER if j >= 3 else INK)
            if r and j in (3, 4):
                col = INK
            if right[j]:
                c.text((x + widths[j] - pad, y + 4), cell, kind, px, col, anchor="ra")
            else:
                c.text((x + pad, y + 4), cell, kind, px, col)
            x += widths[j]
        y += 54
        c.d.line(c.P(40, y - 10, W - 40, y - 10), fill=EDGE, width=1)
    c.text((40, y + 6), "cycles per token: min / median / max; model = the cycle model (= equal); tokens/s = 250 MHz / cycles",
           "sans", 20, MUTED)
    c.text((40, y + 36), f"source: benchmarks/results/f2_llm.md, sha256 {sha256(md.encode())[:16]}…", "sans", 20, MUTED)
    c.im.save(out / "f2_llm_table.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default="16x9-ru,16x9-en,9x16-ru,9x16-en")
    ap.add_argument("--stills", action="store_true", help="per-scene stills and sheets only, no video")
    ap.add_argument("--shots", action="store_true", help="docs/img/llm pictures")
    ap.add_argument("--out", default=str(OUT), help="where the videos, sheets, numbers and cues go")
    ap.add_argument("--jobs", type=int, default=4, help="videos rendered at the same time")
    a = ap.parse_args()
    out = Path(a.out)
    F = fetch_fonts()
    N = Numbers()
    D = load(N)
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(json.dumps(N.items, indent=1, ensure_ascii=False) + "\n")
    v = Video(D, N, F, "16x9", "en")
    cues = v.cues()
    scenes = [{"name": n, "start": round(v.start[n], 3), "end": round(v.start[n] + d, 3)} for n, d in v.scenes]
    (out / "cues.json").write_text(json.dumps({"fps": FPS, "seconds": round(v.total, 3), "scenes": scenes, "cues": cues},
                                              indent=1) + "\n")
    with open(out / "cues.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seconds", "frame", "event"])
        for x in cues:
            w.writerow([f"{x['t']:.3f}", int(round(x["t"] * FPS)), x["event"]])
    if a.shots:
        shots(F)
        print("wrote docs/img/llm/")
        return
    jobs = [(x.split("-")[0], x.split("-")[1], a.stills, str(out)) for x in a.only.split(",")]
    audio = {}
    with ProcessPoolExecutor(min(a.jobs, len(jobs))) as ex:
        for name, n, au in ex.map(render, jobs):
            print(f"{name}: {'stills' if n is None else f'{n} frames, {n / FPS:.1f} s'}"
                  + (f", {len(au['voice'])} phrases, {au['lufs']} LUFS, true peak {au['true_peak_dbtp']} dBTP" if au else ""),
                  flush=True)
            if au:
                audio[name] = au
    if audio:
        (out / "audio.json").write_text(json.dumps(audio, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
