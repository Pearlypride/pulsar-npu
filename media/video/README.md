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
| `out/pulsar_llm_16x9_en.mp4`, `_ru`, `out/pulsar_llm_9x16_en.mp4`, `_ru` | the videos, without sound |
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
