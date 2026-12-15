# Ролик «Языковая модель на чипе PULSAR» (этап 20)

[English version](README.md)

Всё пересобирается одной командой из файлов доказательств:

```bash
make video        # облачный воркер: 4 ролика (16:9 и 9:16, RU и EN), листы кадров, numbers.json, точки для звука
make video-shots  # docs/img/llm: картинки для презентации в 2× (для двух блоков Lab нужен запущенный `make lab`)
```

| файл | что |
|---|---|
| [build.py](build.py) | сборщик: читает файлы доказательств, сверяет каждый со списком хэшей, рисует кадры Pillow, кодирует H.264 30 fps через ffmpeg из `imageio-ffmpeg` |
| [scenario.ru.md](scenario.ru.md) / [scenario.md](scenario.md) | сцены, их время и из какого файла каждое число на экране |
| `out/pulsar_llm_16x9_ru.mp4`, `_en`, `out/pulsar_llm_9x16_ru.mp4`, `_en` | ролики с озвучкой (`_en` — английский голос, `_ru` — русский) |
| `out/numbers.json` | каждое показанное число: файл-источник, SHA-256 и как посчитано |
| `out/cues.json`, `out/cues.csv` | точки для звука: время, кадр, событие (смена сцен, каждый токен, OK, REJECTED) |
| `out/sheet_*.jpg` | по одному стоп-кадру на сцену, для проверки |

## Правила сборщика

- **Ни одно число не набрано руками.** Каждое читается из сырого файла после того, как его
  SHA-256 совпал со списком хэшей, сделанным там, где шло измерение:
  `docs/evidence/s5/SHA256SUMS` (сделан на инстансе F2),
  `benchmarks/results/f2_hw/s4/SHA256SUMS`, `benchmarks/results/gpu_hw/g1/SHA256SUMS.instance`
  (сделан на инстансе с GPU). Если хэш не совпал, сборка останавливается. Единственная
  константа — номинальная частота 250 МГц конфигурации n16t, она переводит такты в
  миллисекунды (в s4 измерено 249,998 МГц).
- **Время на экране — записанное время.** Текст появляется в моменты, записанные хостом в
  сессии s5: либо в реальной скорости, либо умноженные на целое число, которое написано на
  экране («замедлено в 20 раз»). Проверка чека ускорена, и это тоже написано.
- **Терминал настоящий.** Его заголовок и итоговые строки взяты из записей asciinema сессии
  s5; `pulsar verify` показан по его собственным записям.
- **Без логотипов.** NVIDIA, AMD и AWS — только текстом.
- Шрифты: Inter 4.1 и JetBrains Mono 2.304 (SIL Open Font License 1.1), скачиваются по URL с
  закреплённым SHA-256 в `build/video/fonts`, файлы лицензий рядом.

## Звук

| | |
|---|---|
| модель голоса | **Libra TTS** [`Ekam/Libra-TTS`](https://huggingface.co/Ekam/Libra-TTS), веса — ревизия `a29b9e64155bffd08966f180502ca412cb358c92` (2026-11-28); пакет `libra-tts` из [github.com/ekambrar100/Libra-TTS](https://github.com/ekambrar100/Libra-TTS), коммит `700cd13010f71a99f0ae8e84910351fcafff9fe7` (2026-12-13). Лицензия весов и кода: **Apache-2.0** ([карточка модели](https://huggingface.co/Ekam/Libra-TTS#license), [LICENSE](https://github.com/ekambrar100/Libra-TTS/blob/main/LICENSE)), коммерческое использование разрешено. Модель — дистилляция Qwen3-TTS 1.7B (Apache-2.0) |
| голос | встроенный диктор модели **`jon`**, стиль `documentary`, в обоих языках. Ничей голос не клонирован: никакой записи модели не давали |
| почему он | пробный раунд 9 открытых моделей и 26 встроенных или описанных голосов (Qwen3-TTS CustomVoice и VoiceDesign, VoxCPM2, Chatterbox Multilingual V3, Libra, Kokoro-82M, Canora Russian, kokoro-ru, Supertonic 3), по 2 фразы × 2 дубля, проверка Whisper large-v3 и UTMOS: [voice/trial/metrics.md](voice/trial/metrics.md). Модели с некоммерческой лицензией (F5-TTS, XTTS-v2, Fish, Higgs TTS 3, OmniVoice) не пробовались. Голос выбран на слух |
| где | [voice/modal_tts.py](voice/modal_tts.py) на Modal, NVIDIA H100 80GB: по функции на движок, веса кэшируются в томе `pulsar-tts-cache`; `make video-voice-gen` |
| дубли | каждая фраза из [voice/script.ru.md](voice/script.ru.md) и [voice/script.en.md](voice/script.en.md) (с короткими вариантами), по 3 дубля (seed 1000–1002), для русского титра ещё 6. Каждый дубль распознан Whisper large-v3 (MIT) в полной полосе и в полосе телефонного динамика (300 Гц – 7 кГц); естественность — UTMOS (utmos22_strong; обучен на английском, для русского — грубый ориентир) |
| выбор | `make video-voice-select`: для каждой сцены самый длинный вариант, у которого есть дубль без единой ошибки Whisper (WER 0, полная полоса) и который влезает в сцену: начинается через 0,25 с после начала сцены, кончается за 0,25 с до её конца, ускорение не больше 5 %. Тишина по краям обрезана, паузы внутри укорочены до 0,3 с; сам голос сверх этого не ускорен. Все дубли и их WER: `voice/takes/selection.json` |
| сведение | [sound.py](sound.py): голос в своей сцене; тихий щелчок на каждый показанный токен в замедленных сценах в записанные моменты, под голосом на 12 дБ тише; без музыки; срез ниже 80 Гц; двухпроходный loudnorm до −16 LUFS, истинный пик ≤ −1,5 dBTP; AAC 192 кбит/с. Замер на готовых файлах: `out/audio.json` |
| проверка готовых роликов | `make video-voice-check`: голос, вырезанный из каждого готового ролика 16:9, Whisper в полной и в телефонной полосе: `voice/takes/phone_check.json` |

Выбранные дубли (FLAC, 48 кГц, 16 бит, в git; сырые дубли — нет), sha256:

| файл | sha256 |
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
