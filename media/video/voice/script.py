#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 20: the voice-over of the video. Text, takes on Modal, choice of takes, check of the finished videos.

  script.py render        -> script.en.md, script.ru.md, build/video/voice/lines.json
  script.py gen           -> build/video/voice/full/jobs.json: every line, TAKES_PER_LINE takes (modal_tts.py)
  script.py regen RUN SEED0 N ID...  -> build/video/voice/full/jobs_RUN.json: N more takes of the lines ID...
  script.py select        -> takes/*.flac, takes/selection.json, takes/SHA256SUMS (from full/results*.json, full/wav)
  script.py phone         -> build/video/voice/check/: the voice of the finished videos (out/*_16x9_*.mp4), cut
                             per phrase, for modal_tts.py --score-only (full band and a phone band 300 Hz - 7 kHz)
  script.py phone-read    -> takes/phone_check.json: word error rate of those clips
  script.py trial / trial-read  -> the trial round of 9 models that chose the voice (build/video/voice/trial)

The numbers in the text are read from media/video/out/numbers.json (made by build.py from the
evidence files); the spoken text has them in words (num2words), the scripts show them as
digits. A phrase belongs to one scene (media/video/out/cues.json, "scenes") and must fit in
it: it starts LEAD s after the scene starts and ends TAIL s before it ends, sped up by at most
5 %. Each scene has one or more variants, longest first; `select` takes the first variant that
has a take Whisper hears without an error (WER <= WER_MAX) and that fits.
"""
from __future__ import annotations

import hashlib
import math
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
NUMBERS = ROOT / "media" / "video" / "out" / "numbers.json"
CUES = ROOT / "media" / "video" / "out" / "cues.json"
LINES = ROOT / "build" / "video" / "voice" / "lines.json"
TAKES = HERE / "takes"
LEAD, TAIL, MAX_TEMPO = 0.25, 0.25, 1.05
SR = 48000
ENGINE, SPEAKER = "libra", "jon"     # Libra TTS (Apache-2.0), its built-in voice jon in both languages; no cloning
TAKES_PER_LINE = 3
WER_MAX = 0.0
MAX_PAUSE = 0.30                     # s; a longer silence inside a take is cut to this (the voice is not sped up)
EDGE = (0.05, 0.10)                  # s of silence kept before the first and after the last sound
FULL = ROOT / "build" / "video" / "voice" / "full"
CHECK = ROOT / "build" / "video" / "voice" / "check"

# {num:key[:case]} a number of numbers.json; {plural:key:one|few|many} a Russian noun agreeing with it;
# {say:shown|spoken} a word shown one way and spoken another.
TEXT = {
    "en": {
        "title": ["A language model, running on my own AI chip.",
                  "A language model on my own AI chip."],
        "real": ["Real hardware, real speed."],
        "slow": ["Slowed down: every word takes exactly {num:sram_cycles} cycles. The same number, every time.",
                 "Every word takes exactly {num:sram_cycles} cycles. Every time."],
        "ddr": ["Through ordinary DDR4 memory, the text stays the same, but the time drifts from word to word.",
                "Through DDR4 memory, the text is the same, but the time drifts."],
        "gpu": ["A GPU is faster. But batched with other requests, its answer changed in "
                "{num:gpu_batched_changed} of {num:gpu_batched_runs} runs.",
                "A GPU is faster, but batched with other requests, its answer changed "
                "{num:gpu_batched_changed} times in {num:gpu_batched_runs}.",
                "The GPU is faster, but its answer changed in {num:gpu_batched_changed} of "
                "{num:gpu_batched_runs} batched runs."],
        "verify": ["Every answer comes with a receipt anyone can check. Change one byte, and it is rejected.",
                   "Every answer has a receipt. Change one byte, and it is rejected."],
        "final": ["PULSAR is open. An FPGA prototype, not silicon. The code is on GitHub.",
                  "PULSAR is open: an FPGA prototype. The code is on GitHub.",
                  "PULSAR is an open FPGA prototype on GitHub."],
    },
    "ru": {
        "title": ["Языковая модель на моём собственном ИИ-чипе.",
                  "Языковая модель на моём ИИ-чипе."],
        "real": ["Реальное железо, реальная скорость."],
        "slow": ["Каждое слово — ровно {num:sram_cycles} {plural:sram_cycles:такт|такта|тактов}. "
                 "Одно и то же число, каждый раз.",
                 "Каждое слово — ровно {num:sram_cycles} {plural:sram_cycles:такт|такта|тактов}. Всегда."],
        "ddr": ["Через обычную внешнюю память текст тот же, но время плавает от слова к слову.",
                "Через внешнюю память текст тот же, а время плавает."],
        "gpu": ["Видеокарта быстрее. Но в пакете с чужими запросами её ответ изменился в "
                "{num:gpu_batched_changed:prepositional} из {num:gpu_batched_runs:genitive} прогонов.",
                "Видеокарта быстрее, но с чужими запросами её ответ изменился в "
                "{num:gpu_batched_changed:prepositional} из {num:gpu_batched_runs:genitive}.",
                "Видеокарта быстрее, но в общем пакете ответ менялся в "
                "{num:gpu_batched_changed:prepositional} из {num:gpu_batched_runs:genitive}."],
        "verify": ["У каждого ответа есть чек, проверить его может любой. Изменишь один байт — чек отклонён.",
                   "У каждого ответа есть чек. Изменишь один байт — он отклонён."],
        "final": ["{say:PULSAR|Пульсар} открыт. Это прототип на ПЛИС, не кремний. Код — на {say:GitHub|Гитхабе}.",
                  "{say:PULSAR|Пульсар} открыт: прототип на ПЛИС. Код — на {say:GitHub|Гитхабе}."],
    },
}
SCENE_NOTE = {
    "title": ("title, honesty line", "титр, честная плашка"),
    "real": ("on-chip memory, real speed", "память на кристалле, реальная скорость"),
    "slow": ("the same recording slowed 20x, the counter never changes", "та же запись, замедлено в 20 раз, счётчик не меняется"),
    "ddr": ("the same prompt through the DDR4", "тот же промпт через DDR4"),
    "gpu": ("histograms, PULSAR vs GPU", "гистограммы, PULSAR против GPU"),
    "verify": ("pulsar verify: OK, then REJECTED", "pulsar verify: OK, затем REJECTED"),
    "final": ("final card, link", "финальный титр, ссылка"),
}


def numbers() -> dict:
    return {k: x["value"] for k, x in json.loads(NUMBERS.read_text()).items()}


def scenes() -> dict:
    return {s["name"]: s for s in json.loads(CUES.read_text())["scenes"]}


def _plural_ru(n: int, forms: list) -> str:
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return forms[0]
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return forms[1]
    return forms[2]


def fill(template: str, lang: str, v: dict, spoken: bool, cases: bool = True) -> str:
    from num2words import num2words

    def rep(m):
        kind, arg = m.group(1), m.group(2)
        if kind == "num":
            key, *case = arg.split(":")
            n = v[key]
            if spoken:
                kw = {"case": case[0]} if case and cases and lang == "ru" else {}
                w = num2words(n, lang=lang, **kw)
                return w.replace(" and ", " ") if lang == "en" else w      # American reading
            return f"{n:,}".replace(",", " " if lang == "ru" else ",")
        if kind == "plural":
            key, forms = arg.split(":", 1)
            return _plural_ru(v[key], forms.split("|"))
        shown, said = arg.split("|")
        return said if spoken else shown
    return re.sub(r"\{(num|plural|say):([^}]+)\}", rep, template)


def lines(v: dict) -> list:
    out = []
    for lang, sc in TEXT.items():
        for scene, variants in sc.items():
            for i, t in enumerate(variants):
                out.append({"id": f"{lang}_{scene}_v{i}", "lang": lang, "scene": scene, "variant": i,
                            "shown": fill(t, lang, v, False), "spoken": fill(t, lang, v, True),
                            "spoken_nominative": fill(t, lang, v, True, cases=False)})
    return out


# ----------------------------------------------------------------------------- word error rate
ALIAS = {"пульсар": "pulsar", "пульсара": "pulsar", "гитхабе": "github", "гитхаб": "github", "git hub": "github",
}


def norm(text: str, lang: str) -> list:
    from num2words import num2words
    t = text.lower().replace("ё", "е").replace("—", " ").replace("-", " ")
    t = re.sub(r"(?<=[a-zа-я])(?=\d)|(?<=\d)(?=[a-zа-я])", " ", t)
    t = re.sub(r"(\d)[,  ](?=\d{3}\b)", r"\1", t)

    def num(m):
        try:
            return " " + num2words(int(m.group(0)), lang=lang).replace("-", " ").replace(",", "") + " "
        except Exception:
            return m.group(0)
    t = re.sub(r"\d+", num, t)
    t = re.sub(r"[^\w\s]", " ", t)
    words = t.split()
    return [ALIAS.get(w, w) for w in words if w not in ("and",)]


def wer_line(line: dict, hyp: str) -> float:
    """Whisper writes a number as digits, so the case a Russian number was read in cannot be seen: the
    reference with the numbers in the nominative counts as well."""
    return min(wer(line["spoken"], hyp, line["lang"]), wer(line["spoken_nominative"], hyp, line["lang"]))


def wer(ref: str, hyp: str, lang: str) -> float:
    r, h = norm(ref, lang), norm(hyp, lang)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


# ----------------------------------------------------------------------------- render
def render() -> None:
    v = numbers()
    sc = scenes()
    ls = lines(v)
    LINES.parent.mkdir(parents=True, exist_ok=True)
    nh = hashlib.sha256(NUMBERS.read_bytes()).hexdigest()
    LINES.write_text(json.dumps({"numbers_sha256": nh, "lines": ls}, ensure_ascii=False, indent=1) + "\n")
    for lang, (title, head) in (("en", ("Voice-over script (EN, main)", ("scene", "seconds", "text", "shorter variant"))),
                                ("ru", ("Текст озвучки (RU)", ("сцена", "секунды", "текст", "короткий вариант")))):
        rows = [f"# {title}", "",
                ("Generated by `media/video/voice/script.py render` from the templates in that file; numbers from "
                 if lang == "en" else
                 "Сделано `media/video/voice/script.py render` из шаблонов в этом файле; числа — из ")
                + f"`media/video/out/numbers.json` (sha256 {nh[:16]}…), " +
                ("scene windows from `media/video/out/cues.json`. The take actually used: `takes/selection.json`."
                 if lang == "en" else
                 "окна сцен — из `media/video/out/cues.json`. Какой дубль взят: `takes/selection.json`."),
                "", "| " + " | ".join(head) + " |", "|---|---|---|---|"]
        for scene, variants in TEXT[lang].items():
            s = sc[scene]
            note = SCENE_NOTE[scene][0 if lang == "en" else 1]
            shown = [fill(t, lang, v, False) for t in variants]
            t = f"{s['start']:.1f}–{s['end']:.1f}"
            rows.append(f"| {scene}: {note} | {t if lang == 'en' else t.replace('.', ',')} | {shown[0]} | "
                        f"{shown[1] if len(shown) > 1 else '—'} |")
        (HERE / f"script.{lang}.md").write_text("\n".join(rows) + "\n")
    print(f"{len(ls)} lines; wrote script.en.md, script.ru.md, {LINES}")


# ----------------------------------------------------------------------------- select
def ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _jobs(ls: list, seeds: list, run: str, ids=None) -> list:
    return [{"id": f"{x['id']}_s{sd}", "line": x["id"], "engine": ENGINE, "voice": SPEAKER, "lang": x["lang"],
             "scene": x["scene"], "variant": x["variant"], "take": k, "seed": sd, "text": x["spoken"],
             "shown": x["shown"], "design": "", "run": run}
            for x in ls if ids is None or x["id"] in ids for k, sd in enumerate(seeds)]


def gen() -> None:
    FULL.mkdir(parents=True, exist_ok=True)
    jobs = _jobs(lines(numbers()), [1000 + k for k in range(TAKES_PER_LINE)], "full")
    (FULL / "jobs.json").write_text(json.dumps({"run": "full", "jobs": jobs}, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(jobs)} takes -> {FULL / 'jobs.json'}")


def regen(run: str, seed0: int, n: int, ids: list) -> None:
    ls = lines(numbers())
    bad = set(ids) - {x["id"] for x in ls}
    if bad:
        raise SystemExit(f"no such lines: {sorted(bad)}")
    jobs = _jobs(ls, [seed0 + k for k in range(n)], run, set(ids))
    (FULL / f"jobs_{run}.json").write_text(json.dumps({"run": run, "jobs": jobs}, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(jobs)} takes -> {FULL / f'jobs_{run}.json'}")


def _results(d: Path) -> tuple:
    """All takes of d/results*.json with their check, and the jobs they came from."""
    jobs, takes, scores, cost = {}, {}, {}, []
    for f in sorted(d.glob("jobs*.json")):
        jobs.update({j["id"]: j for j in json.loads(f.read_text())["jobs"]})
    for f in sorted(d.glob("results*.json")):
        x = json.loads(f.read_text())
        takes.update({t["id"]: t for t in x["takes"]})
        scores.update({c["id"]: c for c in x["scores"]})
        cost.append({"file": f.name, "engines": x["engines"], "score_gpu": x["score_gpu"],
                     "gpu_busy_seconds": x["gpu_busy_seconds"], "failed": x["failed"]})
    ls = {x["id"]: x for x in lines(numbers())}
    out = []
    for i, t in takes.items():
        j, c = jobs[i], scores[i]
        ln = ls[j["line"]]
        out.append({**t, "line": j["line"], "lang": j["lang"], "scene": j["scene"], "variant": j["variant"],
                    "seed": j["seed"], "run": j.get("run", "full"),
                    "wer": round(wer_line(ln, c["full"]), 4), "wer_phone": round(wer_line(ln, c["phone"]), 4),
                    "utmos": c["utmos"], "transcript": c["full"], "transcript_phone": c["phone"]})
    return out, cost


def _read(path: Path):
    import numpy as np
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


def tighten(w):
    """Trim the silence at the ends to EDGE and cut every silence inside longer than MAX_PAUSE to MAX_PAUSE,
    with 10 ms fades at the cuts. Silence: 10 ms frames 40 dB below the loudest frame."""
    import numpy as np
    n = SR // 100
    e = np.sqrt(np.mean(w[:len(w) // n * n].reshape(-1, n) ** 2, axis=1)) + 1e-9
    act = np.flatnonzero(20 * np.log10(e / e.max()) > -40)
    keep, cuts = [], 0
    start = max(0, act[0] * n - int(EDGE[0] * SR))
    f = n                                              # 10 ms fade
    for a, b in zip(act[:-1], act[1:]):
        if (b - a - 1) * n > MAX_PAUSE * SR:
            end = (a + 1) * n + int(MAX_PAUSE * SR / 2)
            keep.append(w[start:end].copy())
            start = b * n - int(MAX_PAUSE * SR / 2)
            cuts += 1
    keep.append(w[start:min(len(w), (act[-1] + 1) * n + int(EDGE[1] * SR))].copy())
    for k in keep:
        k[:f] *= np.linspace(0, 1, f, dtype=np.float32)[:len(k[:f])]
        k[-f:] *= np.linspace(1, 0, f, dtype=np.float32)[-len(k[-f:]):]
    return np.concatenate(keep), cuts


def select() -> None:
    import numpy as np
    takes, runs = _results(FULL)
    for t in takes:                      # the length that counts is the one after tighten()
        t["raw_seconds"] = t["seconds"]
        t["seconds"] = round(len(tighten(_read(FULL / "wav" / t["run"] / f"{t['id']}.wav"))[0]) / SR, 3)
    by = {}
    for t in takes:
        by.setdefault((t["lang"], t["scene"]), {}).setdefault(t["variant"], []).append(t)
    sc, ls = scenes(), {x["id"]: x for x in lines(numbers())}
    TAKES.mkdir(parents=True, exist_ok=True)
    for f in TAKES.glob("*.flac"):
        f.unlink()
    chosen, problems = [], []
    for (lang, scene), variants in sorted(by.items()):
        s = sc[scene]
        room = s["end"] - s["start"] - LEAD - TAIL
        pick = None
        for vi in sorted(variants):
            ok = [t for t in variants[vi] if t["seconds"] / MAX_TEMPO <= room and t["wer"] <= WER_MAX]
            if ok:
                pick = (vi, min(ok, key=lambda t: (t["wer_phone"], t["seconds"] > room, -t["utmos"])))
                break
        if pick is None:
            problems.append(f"{lang} {scene}: no take with WER <= {WER_MAX} fits {room:.2f} s: " + "; ".join(
                f"v{vi} " + ", ".join(f"{t['seconds']:.2f} s WER {t['wer']:.3f}" for t in ts)
                for vi, ts in sorted(variants.items())))
            continue
        vi, t = pick
        tempo = max(1.0, math.ceil(t["seconds"] / room * 1000) / 1000)      # rounded up: the take must fit
        name = f"{lang}_{scene}.flac"
        w, cuts = tighten(_read(FULL / "wav" / t["run"] / f"{t['id']}.wav"))
        pcm = (np.clip(w, -1, 1) * 32767).astype("<i2").tobytes()
        subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-",
                        "-compression_level", "8", str(TAKES / name)], input=pcm, check=True)
        ln = ls[t["line"]]
        chosen.append({"lang": lang, "scene": scene, "variant": vi, "take": t["id"], "seed": t["seed"], "file": name,
                       "seconds": round(t["seconds"], 3), "raw_seconds": t["raw_seconds"], "pauses_cut": cuts,
                       "tempo": tempo, "wer": t["wer"], "wer_phone": t["wer_phone"],
                       "utmos": t["utmos"], "text": ln["shown"], "spoken": ln["spoken"], "transcript": t["transcript"],
                       "window": [s["start"], s["end"]],
                       "takes_wer": sorted(x["wer"] for x in variants[vi])})
    env = {"engine": "Libra TTS", "model": "Ekam/Libra-TTS", "revision": _modal_const("LIBRA_REVISION"),
           "package": "libra-tts @ github.com/ekambrar100/Libra-TTS 700cd130", "style": _modal_const("LIBRA_STYLE"),
           "voice": SPEAKER, "asr": "openai-whisper large-v3", "naturalness": "UTMOS utmos22_strong (SpeechMOS v1.2.0)",
           "runs": runs}
    sel = {"env": env, "speaker": SPEAKER, "lead_s": LEAD, "tail_s": TAIL, "max_tempo": MAX_TEMPO, "wer_max": WER_MAX,
           "edit": f"silence at the ends trimmed to {EDGE[0]}/{EDGE[1]} s, pauses inside cut to {MAX_PAUSE} s "
                   "(10 ms fades); the voice itself is not sped up beyond the tempo",
           "chosen": chosen,
           "all_takes": sorted(({k: t[k] for k in ("id", "lang", "scene", "variant", "seed", "seconds", "raw_seconds", "wer",
                                                   "wer_phone", "utmos", "transcript")} for t in takes),
                               key=lambda t: t["id"])}
    (TAKES / "selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1) + "\n")
    (TAKES / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((TAKES / c['file']).read_bytes()).hexdigest()}  "
                                              f"{c['file']}\n" for c in chosen))
    for c in chosen:
        print(f"{c['lang']} {c['scene']:7s} v{c['variant']} seed {c['seed']} {c['seconds']:5.2f} s tempo {c['tempo']:.3f} "
              f"WER {c['wer']:.3f} phone {c['wer_phone']:.3f} UTMOS {c['utmos']:.2f} | {c['transcript']}")
    if problems:
        print("\n".join(problems))
        sys.exit(1)


def _modal_const(name: str):
    import ast
    for n in ast.parse((HERE / "modal_tts.py").read_text()).body:
        if isinstance(n, ast.Assign):
            for tgt in n.targets:
                names = [e.id for e in getattr(tgt, "elts", [tgt]) if isinstance(e, ast.Name)]
                if name in names:
                    v = ast.literal_eval(n.value)
                    return v[names.index(name)] if isinstance(v, tuple) else v
    raise SystemExit(f"{name} not found in modal_tts.py")


# ----------------------------------------------------------------------------- trial of the models
TRIAL = ROOT / "build" / "video" / "voice" / "trial"
SAMPLES = HERE / "samples"
TRIAL_SCENES = ("slow", "verify")          # a long number, and plain prose
TRIAL_TAKES = 2
# engine -> lang -> voices. Built-in voices only; design_* are voices made from a text description
# (modal_tts.DESIGN), no recording of anybody. Licence of weights / code, from the model cards.
TRIAL_VOICES = {
    "qwen_cv": {"en": ["Aiden", "Ryan"], "ru": ["Aiden"]},
    "qwen_vd": {"en": ["design_m"], "ru": ["design_m", "design_f"]},
    "voxcpm2": {"en": ["design_m"], "ru": ["design_m", "design_f"]},
    "chatterbox_v3": {"en": ["default"], "ru": ["default"]},
    "libra": {"en": ["jon", "bob"], "ru": ["jon", "nina"]},
    "kokoro": {"en": ["am_michael", "bm_george", "af_heart"]},
    "canora": {"ru": ["vera"]},
    "kokoro_ru": {"ru": ["dima", "sveta", "masha"]},
    "supertonic3": {"en": ["M1", "F1"], "ru": ["M1", "F1"]},
}
ENGINE_INFO = {
    "qwen_cv": ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "Apache-2.0"),
    "qwen_vd": ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "Apache-2.0"),
    "voxcpm2": ("openbmb/VoxCPM2", "Apache-2.0"),
    "chatterbox_v3": ("ResembleAI/chatterbox (Multilingual V3)", "MIT"),
    "libra": ("Ekam/Libra-TTS", "Apache-2.0"),
    "kokoro": ("hexgrad/Kokoro-82M", "Apache-2.0"),
    "canora": ("empiriolabsai/canora-russian", "Apache-2.0"),
    "kokoro_ru": ("zaakirio/kokoro-ru", "OpenRAIL (weights), Apache-2.0 (code)"),
    "supertonic3": ("Supertone/supertonic-3", "OpenRAIL-M (weights), MIT (code)"),
}


def trial() -> None:
    design = _design()
    ls = {(x["lang"], x["scene"]): x for x in lines(numbers()) if x["variant"] == 0}
    jobs = []
    for eng, by_lang in TRIAL_VOICES.items():
        for lang, voices in by_lang.items():
            for voice in voices:
                for scene in TRIAL_SCENES:
                    for k in range(TRIAL_TAKES):
                        jobs.append({"id": f"{lang}_{eng}_{voice}_{scene}_t{k}", "engine": eng, "voice": voice,
                                     "lang": lang, "scene": scene, "take": k, "seed": 1000 + k,
                                     "text": ls[(lang, scene)]["spoken"], "shown": ls[(lang, scene)]["shown"],
                                     "design": design.get(lang, {}).get(voice, "")})
    TRIAL.mkdir(parents=True, exist_ok=True)
    (TRIAL / "jobs.json").write_text(json.dumps({"run": "trial", "jobs": jobs}, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(jobs)} takes -> {TRIAL / 'jobs.json'}")


def _design() -> dict:
    return _modal_const("DESIGN")


def trial_read() -> None:
    r = {"engines": {}, "failed": {}, "takes": [], "scores": [], "gpu_busy_seconds": 0.0, "estimate_usd_h100": 0.0}
    for f in sorted(TRIAL.glob("results*.json")):          # results.json, then the reruns of failed engines
        x = json.loads(f.read_text())
        for k in ("engines", "failed"):
            r[k].update(x[k])
        r["takes"] += x["takes"]; r["scores"] += x["scores"]
        r["gpu_busy_seconds"] += x["gpu_busy_seconds"]; r["estimate_usd_h100"] += x["estimate_usd_h100"]
    ok = {t["id"] for t in r["takes"]}
    r["failed"] = {k: v for k, v in r["failed"].items() if k not in ok and k not in r["engines"]}
    jobs = {j["id"]: j for j in json.loads((TRIAL / "jobs.json").read_text())["jobs"]}
    takes = {t["id"]: t for t in r["takes"]}
    rows = {}
    for sc in r["scores"]:
        j, t = jobs[sc["id"]], takes[sc["id"]]
        key = (j["lang"], j["engine"], j["voice"])
        x = rows.setdefault(key, {"lang": j["lang"], "engine": j["engine"], "voice": j["voice"], "clips": []})
        x["clips"].append({"id": sc["id"], "scene": j["scene"], "take": j["take"], "seconds": t["seconds"],
                           "rtf": round(t["gen_seconds"] / t["seconds"], 3),
                           "wer": round(wer(j["text"], sc["full"], j["lang"]), 4),
                           "wer_phone": round(wer(j["text"], sc["phone"], j["lang"]), 4),
                           "utmos": sc["utmos"], "lang_prob": sc["lang_prob"],
                           "full": sc["full"], "phone": sc["phone"]})
    avg = lambda xs: round(sum(xs) / len(xs), 4)
    table = []
    for x in rows.values():
        c = x["clips"]
        x.update(wer=avg([y["wer"] for y in c]), wer_phone=avg([y["wer_phone"] for y in c]),
                 wer_max=max(y["wer"] for y in c), utmos=avg([y["utmos"] for y in c]),
                 lang_prob=avg([y["lang_prob"] for y in c]), rtf=avg([y["rtf"] for y in c]),
                 model=ENGINE_INFO[x["engine"]][0], license=ENGINE_INFO[x["engine"]][1])
        table.append(x)
    table.sort(key=lambda x: (x["lang"], x["wer"] + x["wer_phone"] > 0.1, -x["utmos"]))
    (TRIAL / "metrics.json").write_text(json.dumps({"engines": r["engines"], "failed": r["failed"],
                                                     "gpu_busy_seconds": r["gpu_busy_seconds"],
                                                     "estimate_usd_h100": r["estimate_usd_h100"], "voices": table},
                                                    ensure_ascii=False, indent=1) + "\n")
    md = ["| lang | engine | voice | WER | WER phone | worst WER | UTMOS | P(lang) | RTF | licence |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for x in table:
        md.append(f"| {x['lang']} | {x['engine']} | {x['voice']} | {x['wer']:.3f} | {x['wer_phone']:.3f} | "
                  f"{x['wer_max']:.3f} | {x['utmos']:.2f} | {x['lang_prob']:.3f} | {x['rtf']:.3f} | {x['license']} |")
    (TRIAL / "metrics.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    SAMPLES.mkdir(exist_ok=True)
    for x in table:
        for c in x["clips"]:
            if c["take"] == 0:
                subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(TRIAL / "wav" / f"{c['id']}.wav"),
                                "-c:a", "libmp3lame", "-b:a", "128k", str(SAMPLES / f"{c['id']}.mp3")], check=True)
    if r["failed"]:
        print("FAILED:", json.dumps(r["failed"], indent=1)[:3000])


# ----------------------------------------------------------------------------- phone check
def phone() -> None:
    audio = json.loads((ROOT / "media" / "video" / "out" / "audio.json").read_text())
    (CHECK / "wav").mkdir(parents=True, exist_ok=True)
    jobs = []
    for lang in ("en", "ru"):
        mp4 = ROOT / "media" / "video" / "out" / f"pulsar_llm_16x9_{lang}.mp4"
        for ph in audio[f"pulsar_llm_16x9_{lang}"]["voice"]:
            i = f"{lang}_{ph['scene']}"
            subprocess.run([ffmpeg(), "-v", "error", "-y", "-ss", f"{max(0.0, ph['start'] - 0.2):.3f}",
                            "-to", f"{ph['end'] + 0.2:.3f}", "-i", str(mp4), "-vn", "-ac", "1",
                            str(CHECK / "wav" / f"{i}.wav")], check=True)
            jobs.append({"id": i, "lang": lang, "scene": ph["scene"], "start": ph["start"], "end": ph["end"]})
    (CHECK / "jobs.json").write_text(json.dumps({"run": "check", "jobs": jobs}, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(jobs)} clips of the finished mix -> {CHECK / 'wav'}")


def phone_read() -> None:
    r = json.loads((CHECK / "results.json").read_text())
    jobs = {j["id"]: j for j in json.loads((CHECK / "jobs.json").read_text())["jobs"]}
    sel = {(c["lang"], c["scene"]): c for c in json.loads((TAKES / "selection.json").read_text())["chosen"]}
    ls = {(x["lang"], x["scene"], x["variant"]): x for x in lines(numbers())}
    out = []
    for c in r["scores"]:
        j = jobs[c["id"]]
        ch = sel[(j["lang"], j["scene"])]
        ln = ls[(j["lang"], j["scene"], ch["variant"])]
        out.append({**j, "spoken": ch["spoken"], "transcript": c["full"], "transcript_phone": c["phone"],
                    "wer": round(wer_line(ln, c["full"]), 4), "wer_phone": round(wer_line(ln, c["phone"]), 4),
                    "utmos": c["utmos"]})
        print(f"{j['lang']} {j['scene']:7s} WER {out[-1]['wer']:.3f} phone {out[-1]['wer_phone']:.3f} | {c['phone']}")
    (TAKES / "phone_check.json").write_text(json.dumps(
        {"source": "out/pulsar_llm_16x9_{en,ru}.mp4, each phrase cut at its place +-0.2 s",
         "band": "full, and 300 Hz - 7 kHz (4th-order Butterworth) for a phone speaker", "asr": "whisper large-v3",
         "gpu": r["gpu"], "clips": out}, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "render"
    if cmd == "render":
        render()
    elif cmd == "gen":
        gen()
    elif cmd == "regen":
        regen(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
    elif cmd == "select":
        select()
    elif cmd == "phone":
        phone()
    elif cmd == "phone-read":
        phone_read()
    elif cmd == "trial":
        trial()
    elif cmd == "trial-read":
        trial_read()
    else:
        sys.exit(__doc__)
