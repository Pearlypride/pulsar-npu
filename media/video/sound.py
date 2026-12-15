# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 20: the sound track of the video: the voice-over takes and quiet token ticks.

The voice is the takes chosen by media/video/voice/script.py select (Qwen3-TTS, built-in
voice), checked against takes/SHA256SUMS, each placed LEAD s after its scene starts (sped up by
the tempo recorded in selection.json, at most 5 %). Ticks: one short click per token shown in
the slowed-down scenes, at the times of cues.json (on-chip memory: even; DDR4: the recorded
uneven times), 12 dB lower while the voice speaks. No music. Then: high-pass at 80 Hz (phone
speakers), two-pass EBU R128 loudness normalisation to -16 LUFS integrated with true peaks
at most -1.5 dBTP (ffmpeg loudnorm, linear), AAC 192 kb/s.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

SR = 48000
VOICE = Path(__file__).resolve().parent / "voice" / "takes"
LUFS, TP, LRA = -16.0, -1.5, 11.0


def ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode(path: Path, tempo: float = 1.0) -> np.ndarray:
    af = ["-af", f"atempo={tempo:.4f}"] if tempo > 1.0 else []
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", str(path), *af, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def takes(lang: str) -> list:
    sel = VOICE / "selection.json"
    if not sel.exists():
        return []
    sums = dict(reversed(x.split()) for x in (VOICE / "SHA256SUMS").read_text().splitlines() if x.strip())
    out = []
    for c in json.loads(sel.read_text())["chosen"]:
        if c["lang"] != lang:
            continue
        b = (VOICE / c["file"]).read_bytes()
        assert hashlib.sha256(b).hexdigest() == sums[c["file"]], f"{c['file']}: SHA-256 differs from takes/SHA256SUMS"
        out.append(c)
    return out


def tick(seconds: float = 0.03, hz: float = 1800.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (np.sin(2 * np.pi * hz * t) * np.exp(-t / 0.006)).astype(np.float32)


def mix(lang: str, scenes: dict, cues: list, total: float) -> tuple[np.ndarray, list]:
    """The voice and the ticks on one track; the placement of every phrase for the report."""
    n = int(round(total * SR))
    voice = np.zeros(n, np.float32)
    placed = []
    chosen = takes(lang)
    lead = json.loads((VOICE / "selection.json").read_text())["lead_s"] if chosen else 0.0
    for c in chosen:
        s0, s1 = scenes[c["scene"]]
        assert [round(s0, 3), round(s1, 3)] == [round(x, 3) for x in c["window"]], \
            f"{lang} {c['scene']}: the scene moved since the takes were chosen; run voice/script.py select again"
        w = decode(VOICE / c["file"], c["tempo"])
        a = int(round((s0 + lead) * SR))
        voice[a:a + len(w)] += w[:max(0, n - a)]
        end = s0 + lead + len(w) / SR
        assert end <= s1, f"{lang} {c['scene']}: the phrase ends at {end:.2f} s, after its scene ({s1:.2f} s)"
        placed.append({"scene": c["scene"], "start": round(s0 + lead, 3), "end": round(end, 3),
                       "scene_end": s1, "tempo": c["tempo"], "wer": c["wer"], "text": c["text"]})
    ticks = np.zeros(n, np.float32)
    k = tick()
    for x in cues:
        if x["event"].startswith("token tick"):
            a = int(round(x["t"] * SR))
            ticks[a:a + len(k)] += k[:max(0, n - a)]
    env = np.convolve(np.abs(voice), np.ones(SR // 20) / (SR // 20), mode="same")      # 50 ms
    duck = np.where(env > 0.01, 10 ** (-12 / 20), 1.0).astype(np.float32)
    duck = np.convolve(duck, np.ones(SR // 25) / (SR // 25), mode="same").astype(np.float32)   # no clicks
    tick_gain = 10 ** (-24 / 20) if placed else 10 ** (-18 / 20)
    return voice + ticks * duck * tick_gain, placed


def _loudnorm(src: Path, extra: str = "") -> dict:
    p = subprocess.run([ffmpeg(), "-hide_banner", "-nostats", "-i", str(src), "-af",
                        f"highpass=f=80,loudnorm=I={LUFS}:TP={TP}:LRA={LRA}{extra}:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True, check=True).stderr
    return json.loads(re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p, re.S).group(0))


def master(track: np.ndarray, tmp: Path) -> tuple[Path, dict]:
    tmp.mkdir(parents=True, exist_ok=True)
    raw = tmp / "mix.f32"
    raw.write_bytes(track.astype(np.float32).tobytes())
    src = tmp / "mix.wav"
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", str(raw), str(src)],
                   check=True)
    m = _loudnorm(src)
    out = tmp / "master.wav"
    lin = (f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
           f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(src), "-af",
                    f"highpass=f=80,loudnorm=I={LUFS}:TP={TP}:LRA={LRA}{lin},aresample={SR}", "-ar", str(SR),
                    "-c:a", "pcm_s24le", str(out)], check=True)
    return out, m


def measure(media: Path) -> dict:
    """Integrated loudness and true peak of the finished file (ebur128, true peak 4x)."""
    p = subprocess.run([ffmpeg(), "-hide_banner", "-nostats", "-i", str(media), "-map", "0:a", "-af",
                        "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True, check=True).stderr
    tail = p[p.rfind("Summary:"):]
    return {"lufs": float(re.search(r"I:\s+(-?[\d.]+) LUFS", tail).group(1)),
            "true_peak_dbtp": float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", tail).group(1)),
            "lra": float(re.search(r"LRA:\s+(-?[\d.]+) LU", tail).group(1))}


def mux(video: Path, audio: Path, out: Path) -> None:
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(video), "-i", str(audio), "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-shortest",
                    "-movflags", "+faststart", str(out)], check=True)
