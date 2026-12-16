# PULSAR inside / PULSAR изнутри (stage 21)

An 8–10-minute engineering talk about the PULSAR accelerator in English and Russian, built from the files of this
repository. The videos (1920 × 1080, 30 fps, H.264, −16 LUFS) and their subtitles are on the GitHub release
[video-inside-v1](https://github.com/Pearlypride/pulsar-npu/releases/tag/video-inside-v1). They are not in git.
Their SHA-256 are in [out/SHA256SUMS](out/SHA256SUMS) and the YouTube chapters are in [out/chapters.txt](out/chapters.txt).

| file | what it does |
|---|---|
| [storyboard.md](storyboard.md) | the approved script and storyboard (step 1) and the decisions A–L about numbers |
| [data.py](data.py) | every number of the video, read from the evidence files, with its source, SHA-256 and label → `out/numbers.json` |
| [script.py](script.py) | the 58 lines per language as templates (`{n:key}` numbers, `{t:shown\|spoken}` terms), the voice jobs, the take selection |
| [script.en.md](script.en.md), [script.ru.md](script.ru.md) | the text as it is shown and said |
| [build.py](build.py) | the pictures, subtitles (burned in and `.srt`), chapters, the sound and the video |
| [clean_log.py](clean_log.py), [record_cast.py](record_cast.py) | the cleaned `make ci` log and the `make evidence-check` recording in [evidence/](evidence/) |
| [selection.json](selection.json), [takes.SHA256SUMS](takes.SHA256SUMS) | the chosen voice takes with their Whisper transcripts and WER (the FLAC files themselves are not published; `make deep-voice-gen deep-voice-select` makes them again from the same seeds) |

Rules the builder and `sw/tests/test_deep_video.py` hold:

- A number in the voice-over or on screen comes from `out/numbers.json` and carries a label: *measured*, *simulation*,
  *Vivado report*, *estimate*, *public* or *plan*. The label is shown as a pill and is said in the line.
- Code, reports and JSON on screen are rendered from the file lines named on screen. `out/excerpts.json` keeps their
  SHA-256 and the test reads them again.
- Stage 22 added lines above two excerpts: `sw/pulsar/llm/compile.py` 301–324 of the released video is now
  347–370 and `rtl/tfm/pulsar_tfm.sv` 371–382 is now 374–385, the same text and SHA-256
  (`out/excerpts.json`); the video still shows the old numbers. The s4 record of
  `docs/evidence/sessions.json` (133–149 in the video) is now at 145–161.
- AWS screenshots are only the masked PNGs of [docs/img/aws](../../../docs/img/aws/README.md), made by
  `scripts/aws_shots.py`. They hide the IAM user name, the keys, the buckets, the account alias and the IPs. Vivado
  reports and the CI log are cleaned excerpts that name the SHA-256 of the full file.
- Voice: Libra TTS, built-in voice `jon` (no cloning), on Modal. Per line the take with the lowest Whisper WER is
  used. Silences are trimmed and nothing is sped up.

Rebuild: `make deep-voice-gen deep-voice-select` (Modal), then `make deep-video` (AWS cloud worker).
To preview the frames without the voice, run `make deep-stills`.

### The short cut (LinkedIn)

[short.py](short.py) cuts 60–90 s from the same talk, in 16:9 and 9:16, EN and RU: the problem → the counter of one
token → DDR4 → the GPU, 66 of 88 → the receipt, OK / REJECTED → the link to the full video. It uses eight lines of
the script with the same `jon` takes and pictures, and no new phrase. The 9:16 version shows the same scenes laid out
for a phone. The mp4 files are on the same release, and their SHA-256 are in `out/SHA256SUMS`. Lengths and loudness
are in [out/short.json](out/short.json). Rebuild: `make deep-short` (cloud worker); stills: `make deep-short-stills`.

## RU

Инженерный разбор ускорителя PULSAR на 8–10 минут, на английском и русском. Он собран из файлов этого репозитория.
Видео и субтитры выложены в релизе GitHub [video-inside-v1](https://github.com/Pearlypride/pulsar-npu/releases/tag/video-inside-v1),
в git их нет. Хэши лежат в `out/SHA256SUMS`, главы для YouTube — в `out/chapters.txt`.

У каждого числа в озвучке и на экране есть источник в `out/numbers.json` и пометка:
- измерено;
- симуляция;
- отчёт Vivado;
- оценка;
- публично;
- план.

Пометка видна на экране и звучит в тексте.

Код и отчёты на экране отрисованы из строк файлов, путь к которым показан в кадре. Тест сверяет их хэши.

Скриншоты AWS используются только замазанные, из `docs/img/aws`. Лог CI и отчёты Vivado показаны очищенными выдержками
с SHA-256 полного файла.

Голос — Libra TTS, встроенный диктор `jon`, без клонирования. Для каждой строки взят дубль с наименьшим WER по Whisper,
ускорения нет.

Короткая нарезка на 60–90 с для LinkedIn собирается скриптом `short.py`. Она есть в двух форматах, 16:9 и 9:16, на
английском и русском. Порядок такой: проблема → счётчик одного токена → DDR4 → видеокарта, 66 из 88 → чек OK /
REJECTED → ссылка на полное видео. В нарезке восемь строк того же сценария с теми же дублями `jon`, новых фраз нет.
Файлы mp4 лежат в том же релизе, их хэши — в `out/SHA256SUMS`, длительности — в `out/short.json`.
Сборка: `make deep-short`.
