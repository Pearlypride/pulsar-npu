# Trial round of the voice models (stage 20), 2026-12-15

Modal, H100. 2 phrases (`slow`, `verify`) x 2 takes per voice (Libra then got no seed of its own; its two takes still differ, the GPU is not deterministic). WER: Whisper large-v3 against the text, full band and phone band (300 Hz - 7 kHz); UTMOS: utmos22_strong (trained on English); P(lang): Whisper language probability; RTF: generation time / audio length. Made by `media/video/voice/script.py trial-read`. Most Russian errors of 0.036-0.071 are Whisper losing «К» at the start of «К каждому ответу…»; the line was changed to «У каждого ответа…» after this round.

| lang | engine | voice | WER | WER phone | worst WER | UTMOS | P(lang) | RTF | licence |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| en | kokoro | af_heart | 0.000 | 0.000 | 0.000 | 4.54 | 0.994 | 0.011 | Apache-2.0 |
| en | supertonic3 | F1 | 0.000 | 0.000 | 0.000 | 4.51 | 0.983 | 0.397 | OpenRAIL-M (weights), MIT (code) |
| en | supertonic3 | M1 | 0.011 | 0.011 | 0.043 | 4.51 | 0.998 | 0.401 | OpenRAIL-M (weights), MIT (code) |
| en | qwen_cv | Aiden | 0.022 | 0.022 | 0.043 | 4.49 | 0.998 | 0.983 | Apache-2.0 |
| en | libra | jon | 0.000 | 0.000 | 0.000 | 4.49 | 0.997 | 0.114 | Apache-2.0 |
| en | qwen_vd | design_m | 0.000 | 0.000 | 0.000 | 4.48 | 0.993 | 1.922 | Apache-2.0 |
| en | chatterbox_v3 | default | 0.000 | 0.000 | 0.000 | 4.43 | 0.999 | 0.423 | MIT |
| en | kokoro | am_michael | 0.000 | 0.033 | 0.000 | 4.40 | 0.996 | 0.009 | Apache-2.0 |
| en | kokoro | bm_george | 0.000 | 0.000 | 0.000 | 4.36 | 0.998 | 0.009 | Apache-2.0 |
| en | libra | bob | 0.000 | 0.017 | 0.000 | 4.23 | 0.995 | 0.086 | Apache-2.0 |
| en | voxcpm2 | design_m | 0.000 | 0.000 | 0.000 | 4.19 | 0.990 | 0.131 | Apache-2.0 |
| en | qwen_cv | Ryan | 0.022 | 0.028 | 0.043 | 4.19 | 0.995 | 1.014 | Apache-2.0 |
| ru | supertonic3 | F1 | 0.000 | 0.000 | 0.000 | 4.23 | 0.999 | 0.402 | OpenRAIL-M (weights), MIT (code) |
| ru | qwen_vd | design_f | 0.036 | 0.036 | 0.071 | 4.18 | 1.000 | 1.845 | Apache-2.0 |
| ru | libra | jon | 0.036 | 0.048 | 0.071 | 4.13 | 1.000 | 0.090 | Apache-2.0 |
| ru | qwen_vd | design_m | 0.036 | 0.036 | 0.071 | 4.10 | 0.998 | 1.853 | Apache-2.0 |
| ru | supertonic3 | M1 | 0.018 | 0.018 | 0.071 | 4.00 | 0.999 | 0.393 | OpenRAIL-M (weights), MIT (code) |
| ru | libra | nina | 0.036 | 0.036 | 0.071 | 3.96 | 0.996 | 0.086 | Apache-2.0 |
| ru | kokoro_ru | sveta | 0.000 | 0.000 | 0.000 | 3.94 | 1.000 | 0.195 | OpenRAIL (weights), Apache-2.0 (code) |
| ru | chatterbox_v3 | default | 0.018 | 0.018 | 0.071 | 3.93 | 0.998 | 0.409 | MIT |
| ru | qwen_cv | Aiden | 0.036 | 0.018 | 0.071 | 3.89 | 1.000 | 1.037 | Apache-2.0 |
| ru | kokoro_ru | dima | 0.050 | 0.050 | 0.100 | 3.83 | 0.999 | 0.210 | OpenRAIL (weights), Apache-2.0 (code) |
| ru | kokoro_ru | masha | 0.000 | 0.000 | 0.000 | 3.67 | 0.999 | 0.200 | OpenRAIL (weights), Apache-2.0 (code) |
| ru | voxcpm2 | design_f | 0.013 | 0.013 | 0.050 | 3.35 | 0.996 | 0.133 | Apache-2.0 |
| ru | voxcpm2 | design_m | 0.036 | 0.030 | 0.071 | 3.07 | 0.996 | 0.134 | Apache-2.0 |
| ru | canora | vera | 0.048 | 0.061 | 0.071 | 4.10 | 0.998 | 0.022 | Apache-2.0 |
