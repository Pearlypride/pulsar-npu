# The video "a language model on the PULSAR chip" (stage 20)

[Русская версия](README.ru.md)

One command rebuilds everything from the evidence files:

```bash
make video        # cloud worker: 4 videos (16:9 and 9:16, RU and EN), sheets, numbers.json, cues
make video-shots  # docs/img/llm: the deck pictures at 2× (the two Lab blocks need `make lab` running)
```

| file | what |
|---|---|
| [build.py](build.py) | the builder: reads the evidence files, checks each against its hash list, draws the frames with Pillow, encodes H.264 30 fps with the ffmpeg of `imageio-ffmpeg` |
| [scenario.md](scenario.md) / [scenario.ru.md](scenario.ru.md) | the scenes, their timing, and which file every number on screen comes from |
| `out/pulsar_llm_16x9_en.mp4`, `_ru`, `out/pulsar_llm_9x16_en.mp4`, `_ru` | the videos with the voice-over (EN voice in `_en`, RU voice in `_ru`) |
| `out/numbers.json` | every number shown, with its source file, SHA-256 and how it is computed |
| `out/cues.json`, `out/cues.csv` | points for sound: time, frame and event (scene changes, every token tick, OK, REJECTED) |
| `out/sheet_*.jpg` | one still per scene, for review |

## Rules the builder keeps

- **No number is typed by hand.** Each one is read from a raw file after its SHA-256 equals
  the one in the hash list made where the data was measured: `docs/evidence/s5/SHA256SUMS`
  (made on the F2 instance), `benchmarks/results/f2_hw/s4/SHA256SUMS`,
  `benchmarks/results/gpu_hw/g1/SHA256SUMS.instance` (made on the GPU instance). The build
  stops if a hash differs. The only constant is the nominal 250 MHz clock of the n16t
  configuration, which turns cycles into milliseconds (measured in s4: 249.998 MHz).
- **Time on screen is recorded time.** The text appears at the host times recorded in
  session s5, either at the real speed or multiplied by an integer the screen names
  ("slowed down 20×"). The check of the receipt is sped up, and the screen says so.
- **The terminal is the real one.** Its header and summary lines come from the asciinema
  recordings of s5; `pulsar verify` is shown from its own recordings.
- **No logos.** NVIDIA, AMD and AWS are named in text only.
- Fonts: Inter 4.1 and JetBrains Mono 2.304 (SIL Open Font License 1.1), downloaded by URL
  with a pinned SHA-256 into `build/video/fonts`, licence files next to them.

## Sound

| | |
|---|---|
| voice model | **Libra TTS** [`Ekam/Libra-TTS`](https://huggingface.co/Ekam/Libra-TTS), weights at revision `a29b9e64155bffd08966f180502ca412cb358c92` (2026-11-28); package `libra-tts` from [github.com/ekambrar100/Libra-TTS](https://github.com/ekambrar100/Libra-TTS) at commit `700cd13010f71a99f0ae8e84910351fcafff9fe7` (2026-12-13). Licence of weights and code: **Apache-2.0** ([model card](https://huggingface.co/Ekam/Libra-TTS#license), [LICENSE](https://github.com/ekambrar100/Libra-TTS/blob/main/LICENSE)), commercial use allowed. It is distilled from Qwen3-TTS 1.7B (Apache-2.0) |
| voice | the model's built-in speaker **`jon`**, style `documentary`, in both languages. Nobody's voice is cloned: no reference recording is given to the model |
| why this one | a trial round of 9 open models and 26 built-in or described voices (Qwen3-TTS CustomVoice and VoiceDesign, VoxCPM2, Chatterbox Multilingual V3, Libra, Kokoro-82M, Canora Russian, kokoro-ru, Supertonic 3), 2 phrases x 2 takes each, checked with Whisper large-v3 and UTMOS: [voice/trial/metrics.md](voice/trial/metrics.md). Models with a non-commercial licence (F5-TTS, XTTS-v2, Fish, Higgs TTS 3, OmniVoice) were not tried. The voice was chosen by listening |
| where | [voice/modal_tts.py](voice/modal_tts.py) on Modal, NVIDIA H100 80GB: one function per engine, weights cached in the volume `pulsar-tts-cache`; `make video-voice-gen` |
| takes | every line of [voice/script.en.md](voice/script.en.md) and [voice/script.ru.md](voice/script.ru.md) (with shorter variants), 3 takes each (seeds 1000-1002), 6 more for the Russian title. Each take transcribed by Whisper large-v3 (MIT) on the full band and on a phone-speaker band (300 Hz - 7 kHz); naturalness by UTMOS (utmos22_strong; trained on English, a rough guide for Russian) |
| choice | `make video-voice-select`: per scene the longest variant that has a take Whisper hears with no word wrong (WER 0, full band) and that fits its scene: it starts 0.25 s after the scene starts, ends 0.25 s before it ends, sped up by at most 5 %. Silence at the ends trimmed, pauses inside cut to 0.3 s; the voice itself is not sped up beyond that. All takes and their WER: `voice/takes/selection.json` |
| mix | [sound.py](sound.py): the voice at its scene; a quiet click per token shown in the slowed scenes at the recorded times, 12 dB lower under the voice; no music; high-pass 80 Hz; two-pass loudnorm to −16 LUFS, true peak ≤ −1.5 dBTP; AAC 192 kb/s. Measured on the finished files: `out/audio.json` |
| check of the finished videos | `make video-voice-check`: the voice cut from each finished 16:9 video, Whisper on the full band and the phone band: `voice/takes/phone_check.json` |

The chosen takes (FLAC, 48 kHz, 16 bit, in git; the raw takes are not), sha256:

| file | sha256 |
|---|---|
| `en_ddr.flac` | `c5c04d1cb006c0f11f7cebf668b55c3d3c212c32920591962395a63e1d43bfbf` |
| `en_final.flac` | `7245f2b721860a03b7f87cdd5ad9fec75f8a8e817546935878faa608f61667b1` |
| `en_gpu.flac` | `fd7f2ec91fd7e13483a34609f280a4e173ddfa04f1ded8713355170128e5332c` |
| `en_real.flac` | `dde2ffd337f2aeedc72e281728688b16bfe190524417c044f5e3a9071b23fc18` |
| `en_slow.flac` | `6af0201b870113875399278352faf1b97fb928824f4b07432ec9e337c920069a` |
| `en_title.flac` | `587b37d5bd0dd8d834c035c58159ec3a810af1e91e7d5e5828f9fd8f409dcbd1` |
| `en_verify.flac` | `363d3e1bd72399a39325b9584f8a89813aefd109c9b653e43fa4e741f9c291c4` |
| `ru_ddr.flac` | `570480c2ea0d58107ae1860f9a135bcff2c7f6be3f7360f751e020e3512a8b4a` |
| `ru_final.flac` | `d1c66a5f1579ab9042c9007af3caa4505477d57469849c9562609cb85744d3c6` |
| `ru_gpu.flac` | `3b984d07a2e8d0d3807ed0ded69a8b59fc5974640687d837253d61577ddceaea` |
| `ru_real.flac` | `75ae96e86eafb5350197bf9b31e55bd480fc7fa923cf598ece96b059d69e0b10` |
| `ru_slow.flac` | `3e0905132b22109648979952c086ef8f8adddef79d374203ac4da195a8c82256` |
| `ru_title.flac` | `965167d22691405043bacd7395de1cef405453a6364d26161c4691086c3b4203` |
| `ru_verify.flac` | `7c75d4abeb82764caefee909e77471385598a48cab1f849c63cea60d2459c7d7` |
