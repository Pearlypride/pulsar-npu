# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 20: voice-over takes on Modal (one GPU function per TTS engine) and their check.

    modal run media/video/voice/modal_tts.py --jobs build/video/voice/trial/jobs.json \
        --out build/video/voice/trial/results.json

The jobs file is written by `media/video/voice/script.py trial` (or `full`): one entry per take,
{id, engine, voice, lang, scene, take, seed, text, design}. Every engine runs in its own image on
an H100 (A100-80GB if no H100 is free); the weights are cached in the volume pulsar-tts-cache,
the takes go to the volume pulsar-voice-work under <run>/ as wav at the engine's own rate. A last
function transcribes every take with Whisper large-v3 twice (full band, and a phone-speaker band
300 Hz - 7 kHz), asks Whisper how sure it is of the language, and scores naturalness with UTMOS
(utmos22_strong; trained on English speech, so for Russian a rough guide only).

Only built-in voices of the models, or voices made from a text description (`design`): no
reference recording of anybody is given to any model. This file imports only modal at the top,
so it runs from the modal client's own Python.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

APP = "pulsar-voice"
GPU = ["H100", "A100-80GB"]
TIMEOUT = 45 * 60
H100_PER_S = 0.001192            # modal.com/pricing, read 2026-12-15 (A100-80GB: 0.000747)
_T0 = time.time()                # in a container: when it started (model loading included)

app = modal.App(APP)
cache = modal.Volume.from_name("pulsar-tts-cache", create_if_missing=True)
work = modal.Volume.from_name("pulsar-voice-work", create_if_missing=True)
VOLS = {"/cache": cache, "/work": work}
ENV = {"HF_HOME": "/cache/hf", "TORCH_HOME": "/cache/torch", "HF_HUB_ENABLE_HF_TRANSFER": "0",
       "TOKENIZERS_PARALLELISM": "false"}

base = (modal.Image.debian_slim(python_version="3.11")
        .apt_install("ffmpeg", "espeak-ng", "git", "libsndfile1")
        .pip_install("soundfile==0.13.1", "numpy<2.3", "scipy", "huggingface_hub")
        .env(ENV))
img = {
    "qwen": base.pip_install("qwen-tts==0.1.1"),
    "voxcpm2": base.pip_install("voxcpm==2.0.3"),
    # Multilingual V3 is on GitHub, not yet on PyPI (0.1.7); pinned commit of 2026-11-04
    "chatterbox": base.pip_install("chatterbox-tts @ https://github.com/resemble-ai/chatterbox/archive/"
                                   "ab55923c2775.zip"),
    # the voice of the video: Libra TTS, package at commit 700cd130 (2026-12-13), weights at LIBRA_REVISION
    "libra": base.pip_install("torch", "safetensors", "transformers",
                              "libra-tts @ https://github.com/ekambrar100/Libra-TTS/archive/"
                              "700cd13010f71a99f0ae8e84910351fcafff9fe7.zip"),
    "kokoro": base.pip_install("kokoro==0.9.4", "misaki[en]",
                               "ruaccent @ https://github.com/Den4ikAI/ruaccent/archive/"
                               "3ac0ad5f6508f6c1a4a604220042232c70a7baf9.zip"),
    "supertonic": base.pip_install("supertonic==1.3.1"),
    "score": base.pip_install("torch", "torchaudio", "openai-whisper==20250625"),
}

DESIGN = {
    "en": {"design_m": "An American man in his thirties with a calm, confident, warm voice, a clear "
                       "technology documentary narrator, medium-low pitch, measured pace, no hype."},
    "ru": {"design_m": "A native Russian man in his thirties, a calm and confident documentary narrator "
                       "with standard Moscow pronunciation, medium-low pitch, measured pace, no hype.",
           "design_f": "A native Russian woman in her thirties, a calm and confident documentary narrator "
                       "with standard Moscow pronunciation, clear and warm, measured pace, no hype."},
}
LIBRA_REPO, LIBRA_REVISION = "Ekam/Libra-TTS", "a29b9e64155bffd08966f180502ca412cb358c92"
LIBRA_STYLE = "documentary"
QWEN_INSTRUCT = "Calm, confident, measured narration. Clear articulation. No hype."


def _save(run: str, job: dict, wav, sr: int, gen_s: float) -> dict:
    import numpy as np
    import soundfile as sf
    w = np.asarray(wav, dtype=np.float32).reshape(-1)
    p = Path("/work") / run / f"{job['id']}.wav"
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(p, w, int(sr), subtype="PCM_16")
    return {"id": job["id"], "sr": int(sr), "seconds": round(len(w) / sr, 3), "gen_seconds": round(gen_s, 3)}


def _run(run: str, jobs: list, synth) -> dict:
    """synth(job) -> (wave, sr). The first job of each engine and voice is also run once untimed, to warm
    the GPU up. A job that fails is recorded and the others go on."""
    import random
    import numpy as np
    try:
        import torch
    except ImportError:
        torch = None
    out, errors, warm = [], {}, set()
    for j in jobs:
        try:
            if (j["engine"], j["voice"]) not in warm:
                synth(j)
                warm.add((j["engine"], j["voice"]))
            random.seed(j["seed"]); np.random.seed(j["seed"])
            if torch is not None:
                torch.manual_seed(j["seed"])
            t = time.time()
            wav, sr = synth(j)
            out.append(_save(run, j, wav, sr, time.time() - t))
            print(j["id"], out[-1]["seconds"], "s", flush=True)
        except Exception as e:
            errors[j["id"]] = repr(e)[:1500]
            print("job failed", j["id"], repr(e)[:400], flush=True)
    work.commit()
    gpu = torch.cuda.get_device_name(0) if torch is not None and torch.cuda.is_available() else "onnx/cpu"
    return {"takes": out, "errors": errors, "gpu": gpu, "busy_seconds": round(time.time() - _T0, 1)}


def _fn(image_key: str):
    return app.function(image=img[image_key], gpu=GPU, volumes=VOLS, timeout=TIMEOUT)


# ----------------------------------------------------------------------------- engines
@_fn("qwen")
def gen_qwen_cv(run: str, jobs: list) -> dict:
    import torch
    from qwen_tts import Qwen3TTSModel
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", device_map="cuda:0",
                                      dtype=torch.bfloat16, attn_implementation="sdpa")
    lang = {"en": "English", "ru": "Russian"}

    def synth(j):
        w, sr = m.generate_custom_voice(text=j["text"], language=lang[j["lang"]], speaker=j["voice"],
                                        instruct=QWEN_INSTRUCT, max_new_tokens=1400)
        return w[0], sr
    return _run(run, jobs, synth)


@_fn("qwen")
def gen_qwen_vd(run: str, jobs: list) -> dict:
    import torch
    from qwen_tts import Qwen3TTSModel
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cuda:0",
                                      dtype=torch.bfloat16, attn_implementation="sdpa")
    lang = {"en": "English", "ru": "Russian"}

    def synth(j):
        w, sr = m.generate_voice_design(text=j["text"], language=lang[j["lang"]], instruct=j["design"],
                                        max_new_tokens=1400)
        return w[0], sr
    return _run(run, jobs, synth)


@_fn("voxcpm2")
def gen_voxcpm2(run: str, jobs: list) -> dict:
    from voxcpm import VoxCPM
    m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)

    def synth(j):
        w = m.generate(text=f"({j['design']}){j['text']}", cfg_value=2.0, inference_timesteps=10)
        return w, m.tts_model.sample_rate
    return _run(run, jobs, synth)


@_fn("chatterbox")
def gen_chatterbox(run: str, jobs: list) -> dict:
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    m = ChatterboxMultilingualTTS.from_pretrained(device="cuda", t3_model="v3")

    def synth(j):
        w = m.generate(j["text"], language_id=j["lang"])
        return w.squeeze(0).cpu().numpy(), m.sr
    return _run(run, jobs, synth)


@_fn("libra")
def gen_libra(run: str, jobs: list) -> dict:
    from huggingface_hub import snapshot_download
    from libra_tts import LibraTTS
    d = snapshot_download(LIBRA_REPO, revision=LIBRA_REVISION, local_dir=f"/cache/libra-{LIBRA_REVISION[:12]}",
                          allow_patterns=["config.json", "tokenizer.json", "frontend/*", "*.safetensors"])
    m = LibraTTS(model=d, backend="cuda", compile=False)

    def synth(j):      # Libra draws its own noise from `seed` (default 0): the take's seed goes in here
        return m.synthesize(j["text"], voice=j["voice"], lang=j["lang"], style=LIBRA_STYLE, seed=j["seed"]), \
            m.sample_rate
    return _run(run, jobs, synth)


@_fn("kokoro")
def gen_kokoro(run: str, jobs: list) -> dict:
    """Kokoro-82M (English), Canora Russian (vera) and kokoro-ru (dima, sveta, masha): one package."""
    import importlib
    import sys
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from kokoro import KModel, KPipeline

    pipes, models, packs, g2p = {}, {}, {}, {}

    def synth(j):
        v, e = j["voice"], j["engine"]
        if e == "kokoro":
            code = "b" if v.startswith("b") else "a"
            if code not in pipes:
                pipes[code] = KPipeline(lang_code=code, repo_id="hexgrad/Kokoro-82M", device="cuda")
            parts = [a for _, _, a in pipes[code](j["text"], voice=v, speed=1.0)]
            return torch.cat([torch.as_tensor(p) for p in parts]).cpu().numpy(), 24000
        if e == "canora":
            repo = "empiriolabsai/canora-russian"
            if e not in models:
                sys.path.insert(0, str(Path(hf_hub_download(repo, "g2p_ru.py")).parent))
                g2p[e] = importlib.import_module("g2p_ru").RussianG2P()
                models[e] = KModel(repo_id=repo, config=hf_hub_download(repo, "config.json"),
                                   model=hf_hub_download(repo, "canora-russian.pth")).to("cuda").eval()
            if v not in packs:
                packs[v] = torch.load(hf_hub_download(repo, f"voices/{v}.pt"), weights_only=True)
            ph, _ = g2p[e](j["text"])
            with torch.no_grad():
                a = models[e](ph, packs[v][len(ph) - 1].to("cuda"), 1.0)
            return np.asarray(a.cpu()), 24000
        if e == "kokoro_ru":
            repo = "zaakirio/kokoro-ru"
            d = snapshot_download(repo, local_dir="/cache/kokoro-ru")       # real files: ru_g2p finds espeak-data/
            if d not in sys.path:
                sys.path.insert(0, d)
                g2p[e] = importlib.import_module("ru_g2p").RuG2P()
            ck = "kokoro-ru-v2-dima.pth" if v == "dima" else "kokoro-ru-v2-base.pth"
            if ck not in models:
                models[ck] = KModel(repo_id=repo, model=f"{d}/{ck}").to("cuda").eval()
            if v not in packs:
                packs[v] = torch.load(f"{d}/voices/{v}.pt", map_location="cpu", weights_only=False)
            ipa, oov = g2p[e](j["text"])
            if oov:
                print("kokoro_ru out of vocabulary:", oov, flush=True)
            with torch.no_grad():
                a = models[ck](ipa, packs[v][len(ipa) - 1].to("cuda"), 1.0, return_output=True).audio
            return a.cpu().numpy(), 24000
        raise ValueError(e)
    return _run(run, jobs, synth)


@_fn("supertonic")
def gen_supertonic(run: str, jobs: list) -> dict:
    import numpy as np
    from supertonic import TTS
    m = TTS(auto_download=True)
    print("supertonic:", {k: str(v)[:80] for k, v in vars(m).items() if isinstance(v, (str, int, float))},
          flush=True)
    styles = {}

    def synth(j):
        if j["voice"] not in styles:
            styles[j["voice"]] = m.get_voice_style(voice_name=j["voice"])
        w, _ = m.synthesize(j["text"], voice_style=styles[j["voice"]], lang=j["lang"])
        return np.asarray(w).reshape(-1), m.sample_rate
    return _run(run, jobs, synth)


FUNCS = {"qwen_cv": gen_qwen_cv, "qwen_vd": gen_qwen_vd, "voxcpm2": gen_voxcpm2, "chatterbox": gen_chatterbox,
         "libra": gen_libra, "kokoro": gen_kokoro, "supertonic": gen_supertonic}
ENGINES = {"qwen_cv": "qwen_cv", "qwen_vd": "qwen_vd", "voxcpm2": "voxcpm2", "chatterbox_v3": "chatterbox",
           "libra": "libra", "kokoro": "kokoro", "canora": "kokoro", "kokoro_ru": "kokoro",
           "supertonic3": "supertonic"}


# ----------------------------------------------------------------------------- check
@_fn("score")
def score(run: str, items: list) -> dict:
    import numpy as np
    import soundfile as sf
    import torch
    import whisper
    from scipy.signal import butter, resample_poly, sosfiltfilt
    from math import gcd
    work.reload()
    asr = whisper.load_model("large-v3", device="cuda", download_root="/cache/whisper")
    mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to("cuda").eval()
    band = butter(4, [300, 7000], btype="bandpass", fs=16000, output="sos")
    out = []
    for it in items:
        w, sr = sf.read(f"/work/{run}/{it['id']}.wav", dtype="float32")
        g = gcd(16000, sr)
        w16 = resample_poly(w, 16000 // g, sr // g).astype(np.float32)
        phone = sosfiltfilt(band, w16).astype(np.float32)
        r = {"id": it["id"]}
        for key, x in (("full", w16), ("phone", phone)):
            r[key] = asr.transcribe(x, language=it["lang"], temperature=0.0, fp16=True)["text"].strip()
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(w16), n_mels=128).to("cuda")
        _, probs = asr.detect_language(mel)
        r["lang_prob"] = round(float(probs[it["lang"]]), 4)
        with torch.no_grad():
            r["utmos"] = round(float(mos(torch.from_numpy(w16)[None].to("cuda"), 16000).item()), 3)
        out.append(r)
        print(it["id"], r["utmos"], "|", r["full"], flush=True)
    return {"scores": out, "gpu": torch.cuda.get_device_name(0), "busy_seconds": round(time.time() - _T0, 1)}


@app.local_entrypoint()
def main(jobs: str, out: str, only: str = "", score_only: bool = False):
    """score_only: the wav files are already in the volume under <run>/ (modal volume put), only check them."""
    spec = json.loads(Path(jobs).read_text())
    run, items = spec["run"], spec["jobs"]
    if score_only:
        sc = score.remote(run, [{"id": j["id"], "lang": j["lang"]} for j in items])
        Path(out).write_text(json.dumps({"run": run, "scores": sc["scores"], "gpu": sc["gpu"],
                                         "gpu_busy_seconds": sc["busy_seconds"]}, ensure_ascii=False, indent=1) + "\n")
        print(f"{len(sc['scores'])} checked, GPU busy {sc['busy_seconds']:.0f} s")
        return
    want = set(only.split(",")) if only else None
    by_fn = {}
    for j in items:
        if want and j["engine"] not in want:
            continue
        by_fn.setdefault(ENGINES[j["engine"]], []).append(j)
    calls = {name: FUNCS[name].spawn(run, js) for name, js in by_fn.items()}
    res = {"run": run, "engines": {}, "takes": [], "failed": {}}
    for name, call in calls.items():
        try:
            r = call.get()
            res["takes"] += r["takes"]
            res["failed"].update(r.get("errors", {}))
            res["engines"][name] = {"gpu": r["gpu"], "busy_seconds": r["busy_seconds"], "takes": len(r["takes"])}
        except Exception as e:      # one engine failing must not lose the others
            res["failed"][name] = repr(e)[:2000]
            print("FAILED", name, repr(e)[:400])
    done = {t["id"] for t in res["takes"]}
    sc = score.remote(run, [{"id": j["id"], "lang": j["lang"]} for j in items if j["id"] in done])
    res["scores"], res["score_gpu"], res["score_busy_seconds"] = sc["scores"], sc["gpu"], sc["busy_seconds"]
    busy = sum(e["busy_seconds"] for e in res["engines"].values()) + sc["busy_seconds"]
    res["gpu_busy_seconds"] = round(busy, 1)
    res["estimate_usd_h100"] = round(busy * H100_PER_S, 2)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(res['takes'])} takes, failed: {list(res['failed'])}, GPU busy {busy:.0f} s "
          f"(about ${res['estimate_usd_h100']} at the H100 rate, without boot and image builds)")
