#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 21e: the short cut of "PULSAR inside" (60-90 s, EN and RU, 16:9 and 9:16) for LinkedIn.

  media/video/deep/short.py --stills --out DIR   one still per line, per language and format (no voice needed)
  media/video/deep/short.py --out DIR            pulsar_inside_short_<16x9|9x16>_<en|ru>.mp4, .srt, timelines
  media/video/deep/short.py --sums OUT           add the short files to OUT/SHA256SUMS (the release list)

Nothing new is written or said. The cut is SHORT, eight lines of media/video/deep/script.py, in the
order problem -> the counter of one token -> DDR4 -> the GPU -> the receipt -> the link to the
full video. Each line keeps its chosen voice take (selection.json, SHA-256 checked), its numbers
(out/numbers.json) and its picture; the 16:9 pictures are the ones of the full video, the 9:16
ones are the same scenes laid out for a phone: the DDR4, GPU and receipt recordings are redrawn
from the same stage-20 data, large (the counter and the last lines of text; the two counts and
one histogram; the command, four result rows and OK / REJECTED).
The last card adds the link of the full video and the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent


def _deep_builder():
    """media/video/deep/build.py under the name "deep_build" ("build" is the stage-20 builder)."""
    m = sys.modules.get("deep_build")
    if m is None:
        spec = importlib.util.spec_from_file_location("deep_build", HERE / "build.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules["deep_build"] = m
        spec.loader.exec_module(m)
    return m


B = _deep_builder()
S, v20, data = B.S, B.v20, B.data
ease = B.ease
BG, EDGE, INK, INK2, MUTED = B.BG, B.EDGE, B.INK, B.INK2, B.MUTED
GREEN, AMBER, ORANGE, BLUE = B.GREEN, B.AMBER, B.ORANGE, B.BLUE

SHORT = ["p1", "p2", "l6", "p3", "g6", "e2", "w4", "n3"]   # lines of script.py, in this order
END_HOLD = 2.5                                             # s the last card stays after the last word
FMTS = {"16x9": (1920, 1080), "9x16": (1080, 1920)}
SUB = {"16x9": (1720, 36), "9x16": (960, 42)}              # subtitle width and size, px
RELEASE = "github.com/Pearlypride/pulsar-npu/releases/tag/video-inside-v1"
V9_CROP = (20, 100, 1060, 1860)                            # the part of a stage-20 9:16 scene that is shown
V9_BOX = (130, 1620)                                       # ... between these rows of the short
STX = {
    "en": {"full": "The full video: {d}, {n} chapters", "repo": "The repository, Apache 2.0"},
    "ru": {"full": "Полное видео: {d}, {n} {w}", "repo": "Репозиторий, Apache 2.0"},
}


def name(fmt: str, lang: str, ext: str) -> str:
    return f"pulsar_inside_short_{fmt}_{lang}.{ext}" if ext == "mp4" else f"pulsar_inside_short_{lang}.{ext}"


def full_length(lang: str) -> str:
    """m:ss of the full video, from out/audio.json (its measured length)."""
    s = json.loads((B.OUT / "audio.json").read_text())[lang]["seconds"]
    return f"{int(s) // 60}:{int(s) % 60:02d}"


# ----------------------------------------------------------------------------- the timeline
def chunks9(text: str, c, width: int, px: int) -> list:
    """Phone subtitles: sentences of at most three rows; a longer one is cut at the punctuation nearest its middle."""
    def rows(s):
        return len(B.wrap_px(c, s, "semi", px, width))

    def split(p):
        if rows(p) <= 3:
            return [p]
        w = p.split()
        mid = len(p) / 2
        cuts = [i for i in range(1, len(w)) if re.search(r"[,:;]$", w[i - 1]) or w[i] == "—"] or list(range(1, len(w)))
        k = min(cuts, key=lambda i: abs(len(" ".join(w[:i])) - mid))
        return split(" ".join(w[:k])) + split(" ".join(w[k:]))

    out = []
    for p in re.split(r"(?<=[.?!])\s+(?=\S)", text):
        for q in split(p):
            if out and rows(out[-1] + " " + q) <= 2:
                out[-1] += " " + q
            else:
                out.append(q)
    return out


def timeline(lang: str, fmt: str, c) -> dict:
    sel = B.selection()
    by = {x["line"]: x for x in S.lines() if x["lang"] == lang}
    items, t = [], 0.0
    width, px = SUB[fmt]
    for lid in SHORT:
        x = by[lid]
        vis = dict(x["visual"])
        assert vis["k"] != "same", lid
        if lid == SHORT[-1]:
            vis = {"k": "shortfinal"}
        take = sel.get(x["id"])
        voice = take["seconds"] if take else round(len(x["spoken"].split()) / (2.4 if lang == "en" else 2.1), 2)
        dur = S.LEAD + voice + S.TAIL + (END_HOLD if lid == SHORT[-1] else 0.0)
        if vis["k"] == "v20":
            dur = max(dur, B.v20_seconds(vis["scenes"]))
        it = {"kind": "line", "id": x["id"], "line": lid, "chapter": x["chapter"], "start": round(t, 3),
              "dur": round(dur, 3), "voice_start": round(t + S.LEAD, 3), "voice_seconds": voice, "vis": vis,
              "offset": 0.0, "shown": x["shown"], "template": x["template"], "take": take["file"] if take else None}
        parts = B.chunks(x["shown"], c, width, px) if fmt == "16x9" else chunks9(x["shown"], c, width, px)
        n = sum(len(p) for p in parts)
        subs, a = [], t + S.LEAD
        for p in parts:
            b = a + voice * len(p) / n
            subs.append({"start": round(a, 3), "end": round(b, 3), "text": p})
            a = b
        subs[-1]["end"] = round(min(t + dur, subs[-1]["end"] + 0.4), 3)
        it["subs"] = subs
        items.append(it)
        t += dur
    return {"lang": lang, "fmt": fmt, "seconds": round(t, 3), "fps": B.FPS, "items": items, "voice": bool(sel)}


# ----------------------------------------------------------------------------- the painters
class Short16(B.Painter):
    """The pictures of the full video; the header names the talk, not a chapter number."""

    def __init__(self, lang):
        super().__init__(lang)
        self.stx = STX[lang]

    def header(self, it):
        name_ = dict((c, (en, ru)) for c, en, ru in S.CHAPTERS)[it["chapter"]][0 if self.lang == "en" else 1]
        self.c.text((60, 34), f"{self.tx['title']}  ·  {name_}", "semi", 22, MUTED)

    def anim(self, it) -> float:
        return 1.0 if it["vis"]["k"] == "shortfinal" else super().anim(it)

    def full_line(self):
        n = len(S.CHAPTERS)
        w = S._plural_ru(n, ["глава", "главы", "глав"]) if self.lang == "ru" else ""
        return self.stx["full"].format(d=full_length(self.lang), n=n, w=w)

    def k_shortfinal(self, vis, tt, it):
        c = self.c
        W = c.W
        c.text((W / 2, 300), self.full_line(), "semi", 44, INK, anchor="mm")
        c.text((W / 2, 400), RELEASE, "monob", c.fit(RELEASE, "monob", 44, W - 160), BLUE, anchor="mm")
        c.text((W / 2, 580), self.stx["repo"], "sans", 30, INK2, anchor="mm", alpha=ease((tt - 0.4) / 0.5))
        c.text((W / 2, 650), B.REPO, "monob", 48, BLUE, anchor="mm", alpha=ease((tt - 0.4) / 0.5))


class Short9(Short16):
    """The same scenes for a 1080 x 1920 phone screen: picture 150..1560, subtitles below."""

    def __init__(self, lang):
        super().__init__(lang)
        self.c = v20.Canvas(1080, 1920, self.F)
        self.c.new()
        self._v20v = None

    def wrap(self, s, kind, px, width=960):
        return B.wrap_px(self.c, s, kind, px, width)

    def lines_at(self, y, rows, kind, px, col, gap=1.25, alpha=1.0):
        for i, r in enumerate(rows):
            self.c.text((540, y + i * px * gap), r, kind, px, col, anchor="ma", alpha=alpha)
        return y + len(rows) * px * gap

    def header(self, it):
        name_ = dict((c, (en, ru)) for c, en, ru in S.CHAPTERS)[it["chapter"]][0 if self.lang == "en" else 1]
        s = f"{self.tx['title']}  ·  {name_}"
        self.c.text((50, 40), s, "semi", self.c.fit(s, "semi", 30, 980), MUTED)

    def pills(self, labels):
        x = 50
        for lab in [k for k in B.LABELS if k in labels]:
            col, en, ru = B.LABELS[lab]
            x += self.c.pill(x, 88, en if self.lang == "en" else ru, col, px=24) + 12

    def source(self, s):
        if not s:
            return
        s = f"{self.tx['src']}: {s}"
        rows = self.wrap(s, "sans", 22, 980)
        for i, r in enumerate(rows[:2]):
            self.c.text((50, 1500 + i * 30), r, "sans", 22, MUTED)

    def subtitle(self, im, text):
        c = self.c
        c.im, c.d = im, ImageDraw.Draw(im)
        width, px = SUB["9x16"]
        rows = B.wrap_px(c, text, "semi", px, width)
        lh = round(px * 1.3)
        y0 = 1722 - len(rows) * lh / 2
        wmax = max(c.width(r, "semi", px) for r in rows)
        c.d.rounded_rectangle(c.P(540 - wmax / 2 - 24, y0 - 14, 540 + wmax / 2 + 24, y0 + len(rows) * lh + 8),
                              radius=14, fill=(6, 8, 12))
        for i, r in enumerate(rows):
            c.text((540, y0 + i * lh), r, "semi", px, INK, anchor="ma")

    def vid(self):
        if self._v20v is None:
            mod, N, D = data.stage20()
            self._v20v = (mod, mod.Video(D, N, self.F, "9x16", self.lang))
        return self._v20v

    def v20_scene(self, vis, tt):
        if vis["scenes"] in (["ddr"], ["gpu"], ["verify"]):
            return getattr(self, "v_" + vis["scenes"][0])(tt)
        mod, v = self.vid()
        d = dict([("real", 3.2), ("slow", 9.0), ("ddr", 9.0), ("gpu", 7.5), ("verify", 7.0)])
        scenes = vis["scenes"]
        t0, name_, local = 0.0, scenes[-1], None
        for s in scenes:
            if tt < t0 + d[s] or s == scenes[-1]:
                name_, local = s, tt - t0
                break
            t0 += d[s]
        if name_ in ("real", "gpu", "verify"):
            local = min(local, d[name_] - 0.01)
        v.c.new()
        getattr(v, "s_" + name_)(local, d[name_])
        x0, y0, x1, y1 = V9_CROP
        k = (V9_BOX[1] - V9_BOX[0]) / (y1 - y0)
        im = v.c.im.crop(V9_CROP).resize((round((x1 - x0) * k), V9_BOX[1] - V9_BOX[0]), Image.LANCZOS)
        x = round((1080 - im.width) / 2)
        self.c.im.paste(im, (x, V9_BOX[0]))
        self.c.d = ImageDraw.Draw(self.c.im)
        self.c.d.rectangle(self.c.P(x, V9_BOX[0], x + im.width, V9_BOX[1]), outline=EDGE)

    # the stage-20 recordings, laid out large for a phone -------------------------------------
    def title9(self, s, y=150):
        px = self.c.fit(s, "bold", 54, 980)
        self.c.text((540, y), s, "bold", px, INK, anchor="ma")

    def term9(self, rows, y0, mono, header):
        """A terminal box from y0 with the given (text, colour) rows; returns its bottom."""
        c = self.c
        rows = [r if len(r) == 3 else (r[0], r[1], mono) for r in rows]
        y1 = y0 + 62 + sum(r[2] * 1.42 for r in rows) + 14
        c.rect((40, y0, 1040, y1), fill=(10, 12, 17), outline=EDGE, r=16)
        for i, col in enumerate(((235, 93, 85), (240, 182, 60), (80, 200, 120))):
            c.d.ellipse(c.P(64 + i * 24, y0 + 20, 78 + i * 24, y0 + 34), fill=col)
        c.text((144, y0 + 16), header, "mono", 20, MUTED)
        y = y0 + 62
        for r, col, px in rows:
            c.text((64, y), r, "mono", px, col)
            y += px * 1.42
        return y1

    def cols(self, mono):
        return int((1000 - 48) / (mono * 0.6))

    def v_ddr(self, tt):
        mod, v = self.vid()
        c, L, row = self.c, self.lang, v.D["ddr"]
        self.title9(v.t["s3"])
        c.pill(50, 232, v.t["slow"].format(n=mod.SLOW), AMBER, px=26)
        prompt = "> " + row["prompt"]
        k, text = v.stream(row, tt / mod.SLOW, prompt)
        ev = row["events"]
        cy = ev[k - 1]["cycles"] if k else None
        c.text((540, 360), v.t["cyc"], "semi", 42, INK2, anchor="ma")
        s = mod.fint(cy, L) if cy is not None else "—"
        c.text((540, 420), s, "monob", c.fit(s, "monob", 170, 980), AMBER, anchor="ma")
        c.text((540, 640), v.t["ms_this"].format(ms=v.fmt_ms(cy or v.v["ddr_min"])), "semi", 54, INK, anchor="ma")
        if k:
            c.text((540, 730), v.t["tok"].format(i=k, n=len(ev)), "sans", 38, MUTED, anchor="ma")
            dist = len({e["cycles"] for e in ev[:k]})
            c.text((540, 790), v.t["distinct"].format(k=mod.fint(dist, L)), "semi", 44, AMBER, anchor="ma")
        mono = 42
        lines = mod.wrap_words(text, self.cols(mono))[-4:]
        rows = [(ln, BLUE if ln.startswith("> ") else INK) for ln in lines]
        rows += [("", INK)] * (4 - len(rows))
        y = self.term9(rows, 900, mono, v.D["header_ddr"][:70])
        same = v.t["s3b"].format(a=mod.fint(v.v["ddr_same_tokens"], L), b=mod.fint(v.v["ddr_total_tokens"], L))
        c.text((540, y + 40), same, "semi", 40, GREEN, anchor="ma")
        self.source(v.t["src_f2"].format(inst=v.v["instance"]))

    def v_gpu(self, tt):
        mod, v = self.vid()
        c, L, val = self.c, self.lang, v.v
        self.title9(v.t["s4"])
        s1 = v.t["s4c"].format(a=val["gpu_batched_changed"], b=val["gpu_batched_runs"])
        s2 = v.t["s4d"].format(a=val["s4_changed"], b=val["s4_passes"])
        y = self.lines_at(250, self.wrap(s1, "semi", 54), "semi", 54, ORANGE, alpha=ease((tt - 0.1) / 0.5))
        y = self.lines_at(y + 16, [s2], "semi", 54, GREEN, alpha=ease((tt - 0.7) / 0.5))
        p_ms, g_ms = v.D["s4_ms"], v.D["gpu_ms"]
        lo = mod.math.floor(min(p_ms.min(), g_ms.min()) * 2) / 2 - 0.5
        hi = mod.math.ceil(max(p_ms.max(), g_ms.max()) * 2) / 2 + 0.5
        edges = mod.np.arange(lo, hi + 1e-9, 0.1)
        hp = mod.np.histogram(p_ms, edges)[0] / len(p_ms)
        hg = mod.np.histogram(g_ms, edges)[0] / len(g_ms)
        x0, y0, x1, y1 = 40, y + 50, 1040, 1300
        c.rect((x0, y0, x1, y1), fill=B.PANEL, outline=EDGE, r=18)
        ly = y0 + 22
        for col, a_, b_ in ((GREEN, v.t["h_p"], v.t["h_p2"].format(n=mod.fint(val["s4_sram_tokens"], L),
                                                                     d=val["s4_sram_distinct"])),
                            (ORANGE, v.t["h_g"].format(gpu=val["gpu"]),
                             v.t["h_g2"].format(n=mod.fint(val["gpu_hist_tokens"], L), a=mod.fdec(val["gpu_hist_min"], 2, L),
                                                b=mod.fdec(val["gpu_hist_max"], 2, L)))):
            c.d.rectangle(c.P(x0 + 24, ly + 6, x0 + 46, ly + 28), fill=col)
            for r in self.wrap(f"{a_}: {b_}", "sans", 28, 900):
                c.text((x0 + 60, ly), r, "sans", 28, INK2)
                ly += 36
            ly += 8
        px0, px1, py0, py1 = x0 + 80, x1 - 30, ly + 20, y1 - 80
        grow = ease((tt - 1.0) / 1.2)
        for f in (0.25, 0.5, 0.75, 1.0):
            yy = py1 - (py1 - py0) * f
            c.d.line(c.P(px0, yy, px1, yy), fill=EDGE, width=1)
            c.text((px0 - 10, yy), f"{int(f * 100)}%", "sans", 24, MUTED, anchor="rm")
        bw = (px1 - px0) / len(hp)
        for h, col in ((hg, ORANGE), (hp, GREEN)):
            for i, x in enumerate(h):
                if x > 0:
                    bh = max(2.0, (py1 - py0) * x * grow)
                    c.d.rectangle(c.P(px0 + i * bw, py1 - bh, px0 + (i + 1) * bw - 1, py1), fill=col)
        c.d.line(c.P(px0, py1, px1, py1), fill=INK2, width=2)
        x = mod.math.ceil(lo)
        while x <= hi:
            c.text((px0 + (x - lo) / (hi - lo) * (px1 - px0), py1 + 10), mod.fdec(x, 0, L), "sans", 26, MUTED,
                   anchor="ma")
            x += 1.0
        c.text((px1, py1 + 44), v.t["x"], "sans", 26, MUTED, anchor="ra")
        self.lines_at(1340, self.wrap(v.t["s4e"], "sans", 36), "sans", 36, INK2, alpha=ease((tt - 2.4) / 0.6))
        self.source(f"PULSAR: benchmarks/results/f2_hw/s4 · GPU: benchmarks/results/gpu_hw/g1 ({val['gpu']}, AWS)")

    def cast_rows(self, cast, keys, mono):
        """The command and the named result rows of a recorded check, as printed, wrapped at words."""
        mod, v = self.vid()
        out = [(r, BLUE, 28) for r in mod.wrap_words("$ " + cast["command"], self.cols(28))]
        text = "".join(s_ for _, s_ in cast["events"]).replace("\r\n", "\n")
        rows = []
        for ln in text.split("\n"):
            w = ln.split()
            if len(w) > 1 and w[0] in ("ok", "FAIL") and w[1] in keys:
                ln = " ".join(w)
                col = GREEN if w[0] == "ok" else B.RED
                rows += [(r, col) for r in mod.wrap_words(ln, self.cols(mono))]
        return out, rows

    def v_verify(self, tt):
        mod, v = self.vid()
        c, L, D = self.c, self.lang, v.D
        self.title9(v.t["s5"], 140)
        mono = 34
        cmd, rows = self.cast_rows(D["cast_ok"], ("image", "tokens", "logits", "cycles"), mono)
        show = rows[:max(0, int((tt - 0.4) / 0.25))]
        box = cmd + [(r, col) for r, col in show] + [("", INK)] * (len(rows) - len(show))
        y = self.term9(box, 215, mono, "pulsar verify")
        if tt >= 2.4:
            c.text((540, y + 22), "OK", "bold", 96, GREEN, anchor="ma")
            c.text((540, y + 130), v.t["ok"].format(n=mod.fint(v.v["verify_runs"], L)), "semi", 32, GREEN, anchor="ma")
        if tt >= 4.2:
            cmd2, rows2 = self.cast_rows(D["cast_rejected"], ("image",), mono)
            y2 = self.term9(cmd2 + rows2, y + 190, mono, "pulsar verify")
            c.text((540, y2 + 22), "REJECTED", "bold", 96, B.RED, anchor="ma")
            c.text((540, y2 + 130), v.t["bad"], "semi", 32, B.RED, anchor="ma")
        self.source("docs/evidence/receipts/s5-prompt0.json · s5-verify-ok.cast · s5-verify-rejected.cast")

    # the scenes of the short, laid out for 9:16 --------------------------------------------
    def k_questions(self, vis, tt, it):
        y = 520
        for i, (q, col) in enumerate(((self.tx["q1"], AMBER), (self.tx["q2"], GREEN))):
            a = max(ease((tt - 0.3 - i * 1.4) / 0.5), 0.0)
            y = self.lines_at(y, self.wrap(q, "bold", 76), "bold", 76, col, alpha=a) + 110

    def k_bigcounter(self, vis, tt, it):
        c, tx = self.c, self.tx
        val = round(self.v["sram_cycles"] * ease(tt / 1.2))
        s = v20.fint(val, self.lang).replace(" ", " ")
        c.text((540, 640), s, "monob", c.fit(s, "monob", 150, 980), GREEN, anchor="mm")
        y = self.lines_at(780, self.wrap(tx["cyc_tok"], "semi", 50), "semi", 50, INK)
        y = self.lines_at(y + 10, [f"{self.n('sram_ms')} {tx['ms']}"], "semi", 50, INK)
        s4 = tx["s4_one"].format(n=self.n("s4_sram_tokens"), d=self.n("s4_sram_distinct"))
        self.lines_at(y + 60, self.wrap(s4, "sans", 36), "sans", 36, INK2)

    def k_gpubig(self, vis, tt, it):
        c, tx = self.c, self.tx
        c.text((540, 620), f"{self.n('gpu_batched_changed')} / {self.n('gpu_batched_runs')}", "monob", 150, ORANGE,
               anchor="mm", alpha=ease(tt / 0.6))
        y = self.lines_at(760, self.wrap(tx["gpu_changed"], "semi", 48), "semi", 48, INK)
        y = self.lines_at(y + 20, self.wrap(tx["gpu_sub"], "sans", 34), "sans", 34, INK2)
        pc = tx["pulsar_changed"].format(a=self.n("s4_changed"), b=self.n("s4_passes"))
        self.lines_at(y + 90, self.wrap(pc, "semi", 42), "semi", 42, GREEN, alpha=ease((tt - 0.6) / 0.5))

    def k_statement(self, vis, tt, it):
        rows = [r.strip() for r in self.tx["statement"].replace(". ", ".\n").split("\n")]
        self.lines_at(700, rows, "bold", self.c.fit(max(rows, key=len), "bold", 96, 960), INK, gap=1.4)

    def k_shortfinal(self, vis, tt, it):
        c = self.c
        y = self.lines_at(470, self.wrap(self.full_line(), "semi", 52), "semi", 52, INK) + 30
        a, b = RELEASE.split("/releases/")
        y = self.lines_at(y, [a, "releases/" + b], "monob", c.fit("releases/" + b, "monob", 48, 980), BLUE)
        al = ease((tt - 0.4) / 0.5)
        y = self.lines_at(y + 140, [self.stx["repo"]], "sans", 38, INK2, alpha=al)
        self.lines_at(y + 10, [B.REPO], "monob", c.fit(B.REPO, "monob", 48, 980), BLUE, alpha=al)


PAINTER = {"16x9": Short16, "9x16": Short9}


# ----------------------------------------------------------------------------- outputs
def render_piece(job):
    lang, fmt, a, b, path, tl = job
    import imageio_ffmpeg
    p = PAINTER[fmt](lang)
    wr = imageio_ffmpeg.write_frames(path, FMTS[fmt], fps=B.FPS, codec="libx264", quality=None,
                                     pix_fmt_out="yuv420p", macro_block_size=8,
                                     output_params=["-crf", "20", "-preset", "medium", "-tune", "stillimage",
                                                    "-g", "60", "-bf", "0"])
    wr.send(None)
    last, buf = None, None
    for f in range(a, b):
        key, im = p.frame(tl, f / B.FPS)
        if key != last:
            buf = im.tobytes()
            last = key
        wr.send(buf)
    wr.close()
    return path, b - a


def stills(langs, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        for fmt in FMTS:
            p = PAINTER[fmt](lang)
            tl = timeline(lang, fmt, p.c)
            for it in tl["items"]:
                t = it["start"] + min(it["dur"] - 0.05, max(1.6, it["dur"] * 0.6))
                p.frame(tl, t)[1].save(out / f"{fmt}_{it['id']}.png")
            print(lang, fmt, tl["seconds"], "s")


def sums(out: Path) -> None:
    """OUT/SHA256SUMS keeps its other lines; the short files present in OUT are (re)hashed into it."""
    p = out / "SHA256SUMS"
    mine = sorted(f for f in os.listdir(out) if f.startswith("pulsar_inside_short_") and f.endswith((".mp4", ".srt")))
    keep = [ln for ln in (p.read_text().splitlines() if p.exists() else [])
            if ln.strip() and ln.split()[1] not in mine]
    new = [f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}" for f in mine]
    p.write_text("".join(x + "\n" for x in sorted(keep + new, key=lambda s: s.split()[1])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(B.OUT))
    ap.add_argument("--langs", default="en,ru")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--sums", action="store_true")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    out = Path(a.out)
    langs = a.langs.split(",")
    if a.sums:
        sums(out)
        return
    data.write()
    if a.stills:
        stills(langs, out)
        return
    import sound
    out.mkdir(parents=True, exist_ok=True)
    tls = {}
    for lang in langs:
        for fmt in FMTS:
            tl = timeline(lang, fmt, PAINTER[fmt](lang).c)
            assert tl["voice"], "no voice: run media/video/deep/script.py select first"
            assert all(it["take"] for it in tl["items"]), "a line of the short has no chosen take"
            tls[(lang, fmt)] = tl
    tmp = B.ROOT / "build" / "video" / "deep" / "tmp_short"
    tmp.mkdir(parents=True, exist_ok=True)
    per = max(1, a.jobs // len(tls))
    jobs = []
    for (lang, fmt), tl in tls.items():
        for i, (x, y) in enumerate(B.segments(tl, per)):
            jobs.append((lang, fmt, x, y, str(tmp / f"{fmt}_{lang}_{i:03d}.mp4"), tl))
    with ProcessPoolExecutor(a.jobs) as ex:
        done = list(ex.map(render_piece, jobs))
    report = {}
    for lang in langs:
        track, placed = B.voice_track(tls[(lang, "16x9")])
        master, _ = sound.master(track, tmp / lang)
        (out / name("", lang, "srt")).write_text(B.srt(tls[(lang, "16x9")]))
        for fmt in FMTS:
            tl = tls[(lang, fmt)]
            assert [it["voice_start"] for it in tl["items"]] == [it["voice_start"] for it in tls[(lang, "16x9")]["items"]]
            parts = sorted(pth for pth, _ in done if Path(pth).name.startswith(f"{fmt}_{lang}_"))
            lst = tmp / f"{fmt}_{lang}.txt"
            lst.write_text("".join(f"file '{x}'\n" for x in parts))
            silent = tmp / f"{fmt}_{lang}_silent.mp4"
            subprocess.run([sound.ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                            "-c", "copy", str(silent)], check=True)
            mp4 = out / name(fmt, lang, "mp4")
            sound.mux(silent, master, mp4)
            (out / f"timeline_short_{fmt}_{lang}.json").write_text(json.dumps(tl, ensure_ascii=False, indent=1) + "\n")
            report[f"{fmt}_{lang}"] = {"seconds": tl["seconds"], "frames": int(round(tl["seconds"] * B.FPS)),
                                       "size": list(FMTS[fmt]), "lines": [it["line"] for it in tl["items"]],
                                       "takes": [it["take"] for it in tl["items"]], "phrases": len(placed),
                                       **sound.measure(mp4)}
            print(fmt, lang, report[f"{fmt}_{lang}"], flush=True)
    (out / "short.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
