#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 21: the voice-over of "PULSAR inside" (EN, RU), one take per line, and what is on screen.

  media/video/deep/script.py render        -> script.en.md, script.ru.md, build/video/deep/voice/lines.json
  media/video/deep/script.py gen           -> build/video/deep/voice/jobs.json (3 takes a line, Libra TTS jon)
  media/video/deep/script.py regen RUN SEED0 N ID,ID   -> more takes of some lines
  media/video/deep/script.py select        -> media/video/deep/takes/ (FLAC, not in git) + selection.json, SHA256SUMS

Templates: {n:key[:mod...]} a number of numbers.json (mods: abs, a Russian case such as genitive),
{p:key:one|few|many} a Russian plural form, {t:shown|spoken} a term written one way and read
another. No digit is typed in a template outside a {n:...} (sw/tests/test_deep_video.py), except
the names in NAMES. The voice and the stage-20 selection rule: media/video/voice/ (Libra TTS
jon, pinned), WER 0 against the text on screen, pauses inside cut to 0.3 s, no speed-up.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def voice20():
    """media/video/voice/script.py of stage 20 (engine, speaker, tighten, _read), loaded under its own name."""
    import importlib.util
    if "voice20" not in sys.modules:
        spec = importlib.util.spec_from_file_location("voice20", ROOT / "media" / "video" / "voice" / "script.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules["voice20"] = m
        spec.loader.exec_module(m)
    return sys.modules["voice20"]

WORK = ROOT / "build" / "video" / "deep" / "voice"
TAKES = HERE / "takes"
NUMBERS = HERE / "out" / "numbers.json"
TAKES_PER_LINE = 3
SR = 48000
LEAD, TAIL = 0.20, 0.35                 # s of picture before and after each line's voice
CHAPTER_CARD = 1.8                      # s, the chapter title before its first line

# Names that carry digits and are not quantities: written as they are, read by the {t:} that
# wraps them. The test allows these and nothing else outside {n:}.
NAMES = ["ResNet-18", "ResNet-50", "stories15M", "AF4", "DDR4", "VU47P", "F2", "EC2", "A10G", "fp32", "bf16", "int8",
         "INT8", "INT32", "s3", "s4", "s5", "f2.6xlarge", "Apache 2.0", "UltraScale+", "Qwen3-8B", "v3.1", "top-1"]

CHAPTERS = [
    ("problem", "The problem", "Проблема"),
    ("what", "What PULSAR is", "Что такое PULSAR"),
    ("arch", "Architecture", "Архитектура"),
    ("compiler", "The compiler", "Компилятор"),
    ("check", "How we check", "Как мы проверяем"),
    ("hw", "The road to hardware", "Дорога к железу"),
    ("cnn", "Results on CNNs", "Результаты на CNN"),
    ("llm", "The language model", "Языковая модель"),
    ("gpu", "Against a GPU", "Сравнение с GPU"),
    ("receipt", "The receipt", "Чек"),
    ("limits", "Limits", "Ограничения"),
    ("next", "What next", "Что дальше"),
]

# Terms: shown | spoken (EN), shown | spoken (RU). In the templates: {t:EN shown|EN spoken}.
P = "{t:PULSAR|Pulsar}"
PR = "{t:PULSAR|Пульсар}"
FPGA_RU = "{t:FPGA|эф-пи-джи-эй}"

# Each line: id, chapter, EN, RU, visual. A visual "same" continues the one before (its time runs on).
LINES = [
    # 1 -------------------------------------------------------------------------------- the problem
    ("p1", "problem",
     "An accelerator runs a neural network. Two questions: how long will the answer take, and will it be the "
     "same answer next time?",
     "Ускоритель исполняет нейросеть. Два вопроса: сколько займёт ответ — и будет ли он тем же в следующий раз?",
     {"k": "questions"}),
    ("p2", "problem",
     f"On the {P} accelerator, one token of a language model takes {{n:sram_cycles}} cycles. Every token, every run, "
     "and the number is known before the run. Measured on the card.",
     f"На ускорителе {PR} один токен языковой модели занимает {{n:sram_cycles}} {{p:sram_cycles:такт|такта|тактов}}. "
     "Каждый токен, каждый прогон, и это число известно до запуска. Измерено на карте.",
     {"k": "bigcounter", "pill": ("measured", "AWS F2 · s4, s5"),
      "src": "docs/evidence/s5/demo_sram.json · benchmarks/results/f2_hw/s4/"}),
    ("p3", "problem",
     "A {t:GPU|G P U} with the same model, batched with other requests, changed its text in "
     "{n:gpu_batched_changed} of {n:gpu_batched_runs} runs.",
     "Видеокарта с той же моделью, в пакете с чужими запросами, изменила текст в "
     "{n:gpu_batched_changed:prepositional} из {n:gpu_batched_runs:genitive} прогонов.",
     {"k": "gpubig", "pill": ("measured", "NVIDIA A10G · g1"), "src": "benchmarks/results/gpu_hw/g1/bf16.json.gz"}),
    ("p4", "problem",
     "This talk is about that difference, and about its price.",
     "Этот разбор — о том, откуда эта разница и чего она стоит.",
     {"k": "agenda"}),
    # 2 -------------------------------------------------------------------------------- what PULSAR is
    ("w1", "what",
     f"{P} is an open inference accelerator. The {{t:RTL|R T L}}, the cycle model, the compiler and the tests are in "
     "one repository, under {t:Apache 2.0|Apache two point oh}.",
     f"{PR} — открытый ускоритель инференса. {{t:RTL|Эр-тэ-эл}}, потактовая модель, компилятор и тесты лежат в "
     "одном репозитории, под лицензией {t:Apache 2.0|Апач два ноль}.",
     {"k": "code", "path": "README.md", "a": 1, "b": 8, "hl": [5, 6]}),
    ("w2", "what",
     "The idea is narrow. The network, its weights and its activations live in memory on the chip, with no external "
     "memory in the loop.",
     "Идея узкая. Сеть, её веса и активации лежат в памяти на кристалле, внешней памяти в цикле нет.",
     {"k": "onchip", "src": "docs/decisions/0028-sram-only-mode-f2.md · 0029-sram-16mib-f2.md"}),
    ("w3", "what",
     "Then every instruction has a fixed cost, and the time of a run is computed before it starts: exactly from "
     "on-chip memory, and through external memory as an upper bound, a {t:WCET|W C E T}, that no run has crossed.",
     "Тогда у каждой инструкции фиксированная цена, и время прогона считается до запуска: из памяти на кристалле — "
     "точно, через внешнюю память — как верхняя граница, {t:WCET|худшее время}, которую не превысил ни один прогон.",
     {"k": "exactbound", "src": "docs/decisions/0011-deterministic-latency.md · 0012-ddr-model-and-wcet.md"}),
    ("w4", "what",
     "We do not sell speed. We sell predictability.",
     "Мы продаём не скорость, а предсказуемость.",
     {"k": "statement"}),
    # 3 -------------------------------------------------------------------------------- architecture
    ("a1", "arch",
     "The core is a {n:array_n} by {n:array_n} systolic array: {n:macs} {t:INT|int }{n:in_bits} multipliers, "
     "weight-stationary, with {t:INT|int }{n:acc_bits} accumulation.",
     "Ядро — систолический массив {n:array_n} на {n:array_n}: {n:macs} {p:macs:умножитель|умножителя|умножителей} "
     "{t:INT|инт }{n:in_bits}, веса стоят на месте, накопление в {n:acc_bits} {p:acc_bits:бит|бита|бит}.",
     {"k": "blocks", "src": "README.md:121-143 · docs/architecture.md"}),
    ("a2", "arch",
     "This is one processing element in the {t:RTL|R T L}: multiply, add the partial sum from the element above, "
     "pass it on.",
     "Вот один процессорный элемент в {t:RTL|эр-тэ-эл}: умножить, прибавить частичную сумму от соседа сверху, "
     "передать дальше.",
     {"k": "code", "path": "rtl/pe/pulsar_pe.sv", "a": 86, "b": 97, "hl": [95, 96]}),
    ("a3", "arch",
     "The array is {n:macs} of them, wired by one generate loop.",
     "Массив — {n:macs} таких элементов, их соединяет один цикл generate.",
     {"k": "code", "path": "rtl/array/pulsar_systolic_array.sv", "a": 134, "b": 157, "hl": [134, 135], "grid": True}),
    ("a4", "arch",
     "Weights arrive packed. In the {t:AF4|A F four} format a weight is {n:af4_bits} bits.",
     "Веса приходят упакованными. В формате {t:AF4|А-эф четыре} вес — {n:af4_bits} {p:af4_bits:бит|бита|бит}.",
     {"k": "code", "path": "sw/pulsar/wfmt/affine.py", "a": 4, "b": 16, "hl": [8]}),
    ("a5", "arch",
     "The decoder in front of the array turns each code into an {t:INT|int }{n:in_bits} weight: the code minus a "
     "zero point, times a multiplier, per lane. Its latency is fixed, the same for every format and every value.",
     "Декодер перед массивом превращает каждый код в вес {t:INT|инт }{n:in_bits}: код минус нулевая точка, умноженный "
     "на множитель, по каждой дорожке. Задержка у него постоянная — одна для любого формата и любого значения.",
     {"k": "code", "path": "rtl/wdec/pulsar_wcodebook.sv", "a": 87, "b": 107, "hl": [96, 97, 98]}),
    ("a6", "arch",
     "On the {t:F2|F two} card the memory is {n:banks} banks of {n:bank_mib} mebibyte of {t:UltraRAM|Ultra RAM}. "
     "The read latency is longer than a single bank's, but it is always the same.",
     "На карте {t:F2|эф два} память — {n:banks} {p:banks:банк|банка|банков} {t:UltraRAM|ультра-рам} по "
     "{n:bank_mib:dative} мебибайту. Задержка чтения больше, чем у одного банка, но всегда одна и та же.",
     {"k": "code", "path": "fpga/aws_f2/pulsar_f2_sram.sv", "a": 101, "b": 110, "hl": [104, 105], "banks": True}),
    ("a7", "arch",
     "A small instruction set drives it all: load, store, matrix multiply, convolution, pooling, activation, a vector "
     "unit for the transformer, and synchronisation. One instruction is {n:insn_bytes} bytes.",
     "Всем управляет небольшой набор инструкций: загрузка, выгрузка, умножение матриц, свёртка, пулинг, активация, "
     "векторный блок для трансформера и синхронизация. Одна инструкция — {n:insn_bytes} "
     "{p:insn_bytes:байт|байта|байт}.",
     {"k": "code", "path": "sw/pulsar/isa/encoding.py", "a": 69, "b": 79, "hl": [79]}),
    ("a8", "arch",
     "And one register counts cycles from {t:START|start} to {t:DONE|done}. That counter is the number in every "
     "chart of this talk.",
     "И один регистр считает такты от {t:START|старта} до {t:DONE|готовности}. Этот счётчик — число на каждом "
     "графике этого разбора.",
     {"k": "code", "path": "rtl/ctrl/pulsar_csr.sv", "a": 138, "b": 143, "hl": [141]}),
    # 4 -------------------------------------------------------------------------------- compiler
    ("c1", "compiler",
     "The compiler takes a quantized {t:ONNX|onyx} network. It picks the {n:af4_bits}-bit codes with "
     "{t:GPTQ|G P T Q}, on calibration data, layer by layer.",
     "Компилятор берёт квантованную сеть в формате {t:ONNX|оникс}. Коды по {n:af4_bits} {p:af4_bits:биту|бита|бит} "
     "он подбирает методом {t:GPTQ|джи-пи-ти-кью} на калибровочных данных, слой за слоем.",
     {"k": "pipeline", "src": "docs/compiler.md · sw/pulsar/wfmt/affine.py"}),
    ("c2", "compiler",
     "Then it schedules every tile, and writes one program and one memory image.",
     "Потом расписывает каждый тайл и пишет одну программу и один образ памяти.",
     {"k": "code", "path": "docs/compiler.md", "a": 9, "b": 13, "hl": [10]}),
    ("c3", "compiler",
     "This is its real output for the language model: {n:llm_insns} instructions, an image of "
     "{n:llm_image_bytes} bytes, in {n:sram_mib} mebibytes of memory.",
     "Вот его настоящий вывод для языковой модели: {n:llm_insns} {p:llm_insns:инструкция|инструкции|инструкций}, "
     "образ в {n:llm_image_bytes} {p:llm_image_bytes:байт|байта|байт} на {n:sram_mib} мебибайт памяти.",
     {"k": "code", "path": "benchmarks/results/llm_f2_stories15M.json", "a": 170, "b": 177, "hl": [171, 174],
      "pill": ("simulation", "compiler output"), "fill": ("llm_image_bytes", "sram_mib")}),
    ("c4", "compiler",
     "For {t:ResNet-18|ResNet eighteen} with {t:AF4|A F four} weights: {n:r18_insns} instructions.",
     "Для {t:ResNet-18|Резнет восемнадцать} с весами {t:AF4|А-эф четыре} — {n:r18_insns} "
     "{p:r18_insns:инструкция|инструкции|инструкций}.",
     {"k": "code", "path": "benchmarks/results/f2_det16.json", "a": 2060, "b": 2069, "hl": [2068],
      "pill": ("simulation", "compiler output")}),
    ("c5", "compiler",
     "What do {n:af4_bits} bits cost? In simulation, on {t:Imagewoof|Image woof}, ImageNet classes the calibration "
     "never saw, {t:top-1|top one} accuracy drops {n:af4_woof_pp:abs} points against {t:INT|int }{n:in_bits}.",
     "Чего стоят {n:af4_bits} {p:af4_bits:бит|бита|бита}? В симуляции, на {t:Imagewoof|Имидж-вуф} — классах "
     "ImageNet, которых калибровка не видела, — точность {t:top-1|топ один} ниже, чем у {t:INT|инт }{n:in_bits}, "
     "на {n:af4_woof_pp:abs} пункта.",
     {"k": "accuracy", "which": "woof", "pill": ("simulation", "bit-exact integer model"),
      "src": "benchmarks/results/wfmt_imagenette.json · wfmt.md"}),
    ("c6", "compiler",
     "For the language model, perplexity is {n:ppl_ratio} times the float one. Also in simulation.",
     "У языковой модели перплексия в {n:ppl_ratio} раза выше, чем у float. Тоже в симуляции.",
     {"k": "accuracy", "which": "ppl", "pill": ("simulation", "integer reference"),
      "src": "benchmarks/results/llm_f2_stories15M.json"}),
    # 5 -------------------------------------------------------------------------------- how we check
    ("v1", "check",
     "Four levels must give one answer. A {t:NumPy|num pie} reference computes the network directly. The golden "
     f"machine executes the {P} program bit for bit.",
     "Четыре уровня должны дать один ответ. Эталон на {t:NumPy|нампай} считает сеть напрямую. Золотая машина "
     f"исполняет программу {PR} бит в бит.",
     {"k": "ladder", "upto": 2}),
    ("v2", "check",
     "The cycle model predicts every counter. And the {t:RTL|R T L} runs in Verilator, under {t:cocotb|coco T B}.",
     "Потактовая модель предсказывает каждый счётчик. А {t:RTL|эр-тэ-эл} работает в {t:Verilator|Верилаторе} под "
     "{t:cocotb|кокотб}.",
     {"k": "ladder", "upto": 4}),
    ("v3", "check",
     "The test does not ask whether they are close. It asserts they are equal: the memory byte for byte, every "
     "output, every counter, every queue event.",
     "Тест не спрашивает, близки ли они. Он требует равенства: память байт в байт, каждый выход, каждый счётчик, "
     "каждое событие очередей.",
     {"k": "code", "path": "sim/top/test_top.py", "a": 183, "b": 198, "hl": [194, 195, 196], "pill": ("simulation", "")}),
    ("v4", "check",
     "This is a real run of {t:make ci|make C I} from this stage: {n:ci_py} Python tests and {n:ci_rtl} "
     "{t:RTL|R T L} tests passed, and {n:ci_seeds} random initial states.",
     "Это настоящий прогон {t:make ci|мейк си-ай} этого этапа: прошли {n:ci_py} "
     "{p:ci_py:тест|теста|тестов} на {t:Python|Пайтоне} и {n:ci_rtl} {p:ci_rtl:тест|теста|тестов} "
     "{t:RTL|эр-тэ-эл}, и {n:ci_seeds} {p:ci_seeds:случайное|случайных|случайных} "
     "{p:ci_seeds:начальное состояние|начальных состояния|начальных состояний}.",
     {"k": "cilog", "pill": ("simulation", "make ci, cloud worker"), "src": "media/video/deep/evidence/ci.log"}),
    ("v5", "check",
     "The RTL equals the model before anything touches hardware.",
     "{t:RTL|Эр-тэ-эл} равен модели ещё до того, как что-то попадёт на железо.",
     {"k": "same"}),
    # 6 -------------------------------------------------------------------------------- the road to hardware
    ("h1", "hw",
     "The hardware is an {t:AWS|A W S} {t:EC2|E C two} {t:F2|F two} instance: an AMD Virtex "
     "{t:UltraScale+|UltraScale plus} {t:VU47P|V U forty-seven P} {t:FPGA|F P G A}, behind the "
     "{t:AWS|A W S} shell.",
     "Железо — машина {t:AWS|эй-дабл-ю-эс} {t:EC2|и-си-два} {t:F2|эф два}: " + FPGA_RU +
     " AMD Virtex {t:UltraScale+|ультра-скейл плюс} {t:VU47P|вэ-у сорок семь пэ} за оболочкой "
     "{t:AWS|эй-дабл-ю-эс}.",
     {"k": "hostpath", "src": "docs/f2-bringup.md · docs/decisions/0021-aws-f2-port.md"}),
    ("h2", "hw",
     "Vivado builds the design at {n:clock_mhz} megahertz. The language-model build closed timing with a slack of "
     "plus {n:wns_llm} nanoseconds.",
     "{t:Vivado|Вивадо} собирает проект на {n:clock_mhz} мегагерц. Сборка с языковой моделью закрыла тайминг с "
     "запасом плюс {n:wns_llm} наносекунды.",
     {"k": "code", "path": "media/video/deep/evidence/n16t_timing.txt", "a": 18, "b": 33, "find": ["Slack (MET)", "Requirement:"], "pill": ("vivado", "post-route, n16t")}),
    ("h3", "hw",
     "That is small: {n:wns_llm_ps} picoseconds on a {n:period_ns}-nanosecond clock. The {t:ResNet-18|ResNet "
     "eighteen} build had plus {n:wns_r18}. Both work as measured, but the next change will need timing work.",
     "Это мало: {n:wns_llm_ps} {p:wns_llm_ps:пикосекунда|пикосекунды|пикосекунд} на такт в {n:period_ns} "
     "{p:period_ns:наносекунду|наносекунды|наносекунд}. У сборки для {t:ResNet-18|Резнет восемнадцать} было плюс "
     "{n:wns_r18}. Обе работают, это измерено, но следующее изменение потребует работы над таймингом.",
     {"k": "slack", "pill": ("vivado", "n16t · n16v3"),
      "src": "media/video/deep/evidence/n16t_timing.txt · n16v3_timing.txt"}),
    ("h4", "hw",
     "The build becomes an Amazon {t:FPGA|F P G A} image, an {t:AFI|A F I}.",
     "Сборка становится образом " + FPGA_RU + " в Amazon — {t:AFI|эй-эф-ай}.",
     {"k": "image", "path": "docs/img/aws/s4_afi_create.png", "zoom": (200, 120, 1440, 520)}),
    ("h5", "hw",
     "{t:CloudTrail|Cloud Trail} keeps the record: every image created, the instance launched, and terminated about "
     "{n:s4_minutes} minutes later.",
     "{t:CloudTrail|Клауд-трейл} хранит запись: каждый созданный образ, машина запущена и примерно через "
     "{n:s4_minutes:f} {p:s4_minutes:минуту|минуты|минут} остановлена.",
     {"k": "images", "paths": ["docs/img/aws/afi_history.png", "docs/img/aws/s4_cloudtrail_run_terminate.png",
                               "docs/img/aws/s4_runinstances_f2.png"],
      "zooms": [(190, 130, 1470, 450), (190, 130, 1470, 360), (220, 380, 900, 760)]}),
    ("h6", "hw",
     "The quota for {t:F|F} instances, and the bill: {n:bill_hours} hours of {t:f2.6xlarge|F two six x large}, "
     "{n:bill_usd} dollars {n:bill_cents} before credits, for the first three sessions.",
     "Квота на машины {t:F|эф} и счёт: {n:bill_hours} часа {t:f2.6xlarge|эф два шесть икс лардж}, {n:bill_usd} "
     "{p:bill_usd:доллар|доллара|долларов} {n:bill_cents} {p:bill_cents:цент|цента|центов} до кредитов — за первые "
     "три сессии.",
     {"k": "images", "paths": ["docs/img/aws/f2_quota.png", "docs/img/aws/billing_dec.png"],
      "pill": ("measured", "AWS bill")}),
    ("h7", "hw",
     "The language-model session cost {n:s4_cents} cents.",
     "Сессия с языковой моделью стоила {n:s4_cents} {p:s4_cents:цент|цента|центов}.",
     {"k": "code", "path": "docs/evidence/sessions.json", "a": 158, "b": 174, "hl": [159, 173, 174], "pill": ("measured", "AWS, session s4")}),
    # 7 -------------------------------------------------------------------------------- CNN results
    ("r1", "cnn",
     "First, convolutional networks. In three sessions the card made {n:cnn_runs} network runs, and every output "
     "was bit-exact with the golden model.",
     "Сначала свёрточные сети. За три сессии карта сделала {n:cnn_runs} {p:cnn_runs:прогон|прогона|прогонов} сетей, "
     "и каждый выход совпал с золотой моделью бит в бит.",
     {"k": "cnnruns", "pill": ("measured", "AWS F2 · s1, s2, s3"),
      "src": "benchmarks/results/f2_hw.json · f2_det.json · f2_det16.json"}),
    ("r2", "cnn",
     "{t:ResNet-18|ResNet eighteen} with {t:AF4|A F four} weights, from on-chip memory: {n:r18_runs} runs, one cycle "
     "count, {n:r18_cycles}. That is {n:r18_ms} milliseconds, the number the model gave before the session.",
     "{t:ResNet-18|Резнет восемнадцать} с весами {t:AF4|А-эф четыре} из памяти на кристалле: {n:r18_runs} "
     "{p:r18_runs:прогон|прогона|прогонов}, одно число тактов — {n:r18_cycles}. Это {n:r18_ms} миллисекунды, то самое "
     "число, которое модель дала до сессии.",
     {"k": "r18hist", "stage": 1, "pill": ("measured", "AWS F2 · s3"), "src": "benchmarks/results/f2_det16.json"}),
    ("r3", "cnn",
     "The same bitstream, with the network behind the {t:DDR4|D D R four} controller: {n:r18_ddr_runs} runs and "
     "{n:r18_ddr_distinct} different counts. No run crossed the bound, but the time is no longer a constant.",
     "Тот же битстрим, сеть за контроллером {t:DDR4|дэ-дэ-эр четыре}: {n:r18_ddr_runs} "
     "{p:r18_ddr_runs:прогон|прогона|прогонов} и {n:r18_ddr_distinct} {p:r18_ddr_distinct:разное|разных|разных} "
     "{p:r18_ddr_distinct:число|числа|чисел}. Граница не превышена ни разу, но время уже не константа.",
     {"k": "r18hist", "stage": 2, "pill": ("measured", "AWS F2 · s3"), "src": "benchmarks/results/f2_det16.json"}),
    # 8 -------------------------------------------------------------------------------- the language model
    ("l1", "llm",
     "Now a transformer. {t:stories15M|Stories fifteen M}: {n:llm_params_m} million weights, {n:llm_layers} layers, "
     "context {n:llm_ctx}. With {t:AF4|A F four} weights the whole model lives on the chip.",
     "Теперь трансформер. {t:stories15M|Сторис пятнадцать эм}: {n:llm_params_m} миллиона весов, {n:llm_layers} "
     "{p:llm_layers:слой|слоя|слоёв}, контекст {n:llm_ctx}. С весами {t:AF4|А-эф четыре} вся модель помещается на "
     "кристалле.",
     {"k": "modelcard", "src": "benchmarks/results/llm_f2_stories15M.json · docs/llm-f2.md"}),
    ("l2", "llm",
     "A transformer unit next to the array does normalisation, rotary positions, attention and the {t:MLP|M L P}. "
     "Every operation takes a fixed number of cycles.",
     "Блок трансформера рядом с массивом делает нормализацию, поворотные позиции, внимание и {t:MLP|эм-эл-пэ}. "
     "Каждая операция — фиксированное число тактов.",
     {"k": "code", "path": "sw/pulsar/llm/compile.py", "a": 359, "b": 382, "hl": [361, 366, 369, 379]}),
    ("l3", "llm",
     "The {t:KV|K V} cache sits in the unit's own on-chip memory, {n:kv_bytes} bytes. Attention always walks all "
     "{n:llm_ctx} positions, so the time does not depend on the place in the text.",
     "{t:KV|Кей-вэ}-кэш лежит в собственной памяти блока на кристалле: {n:kv_bytes} "
     "{p:kv_bytes:байт|байта|байт}. Внимание всегда проходит все {n:llm_ctx} "
     "{p:llm_ctx:позицию|позиции|позиций}, поэтому время не зависит от места в тексте.",
     {"k": "code", "path": "rtl/tfm/pulsar_tfm.sv", "a": 375, "b": 386, "hl": [377, 379]}),
    ("l4", "llm",
     "This is the card, recorded. Every token: {n:sram_cycles} cycles, {n:sram_ms} milliseconds.",
     "Это запись с карты. Каждый токен — {n:sram_cycles} {p:sram_cycles:такт|такта|тактов}, {n:sram_ms} "
     "миллисекунды.",
     {"k": "v20", "scenes": ["real", "slow"]}),
    ("l5", "llm",
     "In session {t:s4|S four}, {n:s4_sram_tokens} token runs gave one count, equal to the model, and every token "
     "equal to the reference.",
     "В сессии {t:s4|эс четыре} {n:s4_sram_tokens} {p:s4_sram_tokens:прогон|прогона|прогонов} токена дали одно "
     "число, равное модели, и каждый токен совпал с эталоном.",
     {"k": "same", "note": "s4"}),
    ("l6", "llm",
     "The same program through {t:DDR4|D D R four}: the same text, but {n:ddr_distinct} different counts in "
     "{n:ddr_runs} tokens.",
     "Та же программа через {t:DDR4|дэ-дэ-эр четыре}: текст тот же, но {n:ddr_distinct} "
     "{p:ddr_distinct:разное|разных|разных} {p:ddr_distinct:число|числа|чисел} на {n:ddr_runs} "
     "{p:ddr_runs:токен|токена|токенов}.",
     {"k": "v20", "scenes": ["ddr"]}),
    # 9 -------------------------------------------------------------------------------- against a GPU
    ("g1", "gpu",
     "How does this compare with a {t:GPU|G P U}? The same model and the same weights, in PyTorch, on an "
     "{t:NVIDIA A10G|NVIDIA A ten G}.",
     "Как это выглядит рядом с видеокартой? Та же модель, те же веса, {t:PyTorch|Пайторч} на "
     "{t:NVIDIA A10G|Энвидиа А-десять-джи}.",
     {"k": "code", "path": "docs/gpu-vs-pulsar.md", "ru_path": "docs/gpu-vs-pulsar.ru.md", "a": 17, "b": 22, "hl": [17, 18], "wrap": True}),
    ("g2", "gpu",
     "To be clear, the {t:GPU|G P U} is faster. In {t:fp32|F P thirty-two} at batch one it is {n:gpu_speedup} times "
     "faster per token, and it serves {n:gpu_serve} sequences in about the same step time.",
     "Сразу скажем: видеокарта быстрее. В {t:fp32|эф-пэ тридцать два} при пакете из одного запроса она в "
     "{n:gpu_speedup} раза быстрее на токен и обслуживает {n:gpu_serve} "
     "{p:gpu_serve:последовательность|последовательности|последовательностей} примерно за то же время шага.",
     {"k": "code", "path": "docs/gpu-vs-pulsar.md", "ru_path": "docs/gpu-vs-pulsar.ru.md", "a": 49, "b": 56, "hl": [51, 53], "pill": ("measured", "A10G · F2")}),
    ("g3", "gpu",
     "At batch one it is also deterministic, even under load. The difference appears when requests share a batch.",
     "При пакете из одного запроса она ещё и детерминирована, даже под нагрузкой. Разница появляется, когда запросы "
     "делят пакет.",
     {"k": "code", "path": "docs/gpu-vs-pulsar.md", "ru_path": "docs/gpu-vs-pulsar.ru.md", "a": 30, "b": 37, "hl": [32, 34, 36], "pill": ("measured", "A10G · g1")}),
    ("g4", "gpu",
     "In {t:bf16|B F sixteen} the text changed in {n:gpu_batched_changed} of {n:gpu_batched_runs} batched runs. In "
     "{t:int8|int eight} it changed in all of them.",
     "В {t:bf16|бэ-эф шестнадцать} текст изменился в {n:gpu_batched_changed:prepositional} из "
     "{n:gpu_batched_runs:genitive} пакетных прогонов. В {t:int8|инт восемь} — во всех.",
     {"k": "code", "path": "docs/gpu-vs-pulsar.md", "ru_path": "docs/gpu-vs-pulsar.ru.md", "a": 30, "b": 37, "hl": [35, 37], "pill": ("measured", "A10G · g1")}),
    ("g5", "gpu",
     "{t:GPU|G P U}s can be made batch-invariant. Public work from Thinking Machines shows such kernels in "
     "{t:vLLM|V L L M}, at a cost in speed: {n:tm_invariant_s} seconds against {n:tm_default_s} on their test.",
     "Видеокарту можно сделать независимой от пакета. Публичная работа {t:Thinking Machines|Синкинг Машинс} "
     "показывает такие ядра в {t:vLLM|ви-эл-эл-эм} — ценой скорости: {n:tm_invariant_s:f} "
     "{p:tm_invariant_s:секунда|секунды|секунд} против {n:tm_default_s:genitive:f} на их тесте.",
     {"k": "public", "pill": ("public", "Thinking Machines Lab, 2025"),
      "src": "thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference"}),
    ("g6", "gpu",
     f"On {P} the determinism is in the hardware: the answer depends on the input only.",
     f"У ускорителя {PR} детерминизм заложен в железе: ответ зависит только от входа.",
     {"k": "v20", "scenes": ["gpu"]}),
    # 10 ------------------------------------------------------------------------------- the receipt
    ("e1", "receipt",
     "Every answer comes with a receipt: hashes of the model image, the programs, the logits of every step, and the "
     "cycle count. {t:pulsar verify|Pulsar verify} recomputes it on the golden machine.",
     "У каждого ответа есть чек: хэши образа модели, программ, логитов каждого шага и число тактов. "
     "{t:pulsar verify|Пульсар верифай} пересчитывает его на золотой машине.",
     {"k": "code", "path": "docs/evidence/receipts/s5-prompt0.json", "a": 548, "b": 556, "hl": [551, 552]}),
    ("e2", "receipt",
     "Here it is on the {t:s5|S five} receipt: {n:verify_runs} tokens, {t:OK|okay}. Change one byte of the model "
     "image: {t:REJECTED|rejected}.",
     "Вот чек сессии {t:s5|эс пять}: {n:verify_runs} {p:verify_runs:токен|токена|токенов} — {t:OK|окей}. Меняем один "
     "байт в образе модели — {t:REJECTED|отклонено}.",
     {"k": "v20", "scenes": ["verify"]}),
    ("e3", "receipt",
     "A receipt does not prove which card made the answer; nothing on the card signs. It proves that the answer "
     "follows from this model and this input.",
     "Чек не доказывает, какая карта дала ответ: на карте ничто не подписывает. Он доказывает, что ответ следует из "
     "этой модели и этого входа.",
     {"k": "code", "path": "docs/gpu-vs-pulsar.md", "ru_path": "docs/gpu-vs-pulsar.ru.md", "a": 67, "b": 71, "hl": [70, 71], "wrap": True}),
    # 11 ------------------------------------------------------------------------------- limits
    ("x1", "limits",
     "Now the limits. This is an {t:FPGA|F P G A} prototype, not silicon. The language model is small: "
     "{n:llm_params_m} million weights.",
     "Теперь ограничения. Это прототип на " + FPGA_RU + ", а не кремний. Языковая модель маленькая: "
     "{n:llm_params_m} миллиона весов.",
     {"k": "limits", "upto": 2}),
    ("x2", "limits",
     f"In absolute speed {P} is far behind, and the networks differ: {{t:ResNet-18|ResNet eighteen}} takes "
     "{n:r18_ms_int} milliseconds here, while in public {t:MLPerf|M L perf} results a Jetson {t:AGX|A G X} Orin runs "
     "the heavier {t:ResNet-50|ResNet fifty} in {n:orin_r50_ms} milliseconds.",
     f"По абсолютной скорости {PR} далеко позади, и сети разные: {{t:ResNet-18|Резнет восемнадцать}} здесь идёт "
     "{n:r18_ms_int} {p:r18_ms_int:миллисекунду|миллисекунды|миллисекунд}, а в публичных результатах "
     "{t:MLPerf|эм-эл-перф} Джетсон {t:AGX|эй-джи-икс} Орин выполняет более тяжёлую {t:ResNet-50|Резнет пятьдесят} "
     "за {n:orin_r50_ms} миллисекунды.",
     {"k": "limits", "upto": 3}),
    ("x3", "limits",
     "{t:TOPS|Tops} per watt is only an estimate, {n:tops_w_lo} to {n:tops_w_hi}, because power was not read during "
     "the runs. And the timing slack is small.",
     "{t:TOPS|Топс} на ватт — только оценка: нижняя граница {n:tops_w_lo}, верхняя {n:tops_w_hi}. Мощность во время "
     "прогонов не снималась. И запас по таймингу маленький.",
     {"k": "limits", "upto": 5}),
    # 12 ------------------------------------------------------------------------------- what next
    ("n1", "next",
     "Next: two {t:FPGA|F P G A}s and a larger model, then a test chip. These are plans, and their timing depends on "
     "funding.",
     "Дальше — две " + FPGA_RU + " и модель крупнее, затем тестовый кристалл. Это планы, сроки зависят от "
     "финансирования.",
     {"k": "roadmap", "pill": ("plan", ""), "src": "docs/decisions/0030-llm-on-chip-f2.md · 0026-llm-path.md · docs/asic.md"}),
    ("n2", "next",
     "Everything shown here can be checked: {t:make evidence-check|make evidence check} verifies the hashes of the "
     "raw files of every session.",
     "Всё показанное можно проверить: {t:make evidence-check|мейк эвиденс-чек} сверяет хэши сырых файлов каждой "
     "сессии.",
     {"k": "cast", "path": "media/video/deep/evidence/evidence_check.cast"}),
    ("n3", "next",
     "The repository is on {t:GitHub|GitHub}; the link is on the screen and in the description.",
     "Репозиторий — на {t:GitHub|гитхабе}; ссылка на экране и в описании.",
     {"k": "final"}),
]


# ----------------------------------------------------------------------------- numbers in words
def numbers() -> dict:
    return json.loads(NUMBERS.read_text())


def _plural_ru(n, forms: list) -> str:
    if isinstance(n, float) and not n.is_integer():
        return forms[1]                              # a fraction takes the genitive singular
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return forms[0]
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return forms[1]
    return forms[2]


DEN_RU = {1: ("десятая", "десятых"), 2: ("сотая", "сотых"), 3: ("тысячная", "тысячных"),
          4: ("десятитысячная", "десятитысячных"), 5: ("стотысячная", "стотысячных"), 6: ("миллионная", "миллионных")}


def ru_decimal(v: float, places: int) -> str:
    from num2words import num2words
    neg = v < 0
    v = abs(v)
    whole = int(v)
    frac = int(round((v - whole) * 10 ** places))
    w = num2words(whole, lang="ru", gender="f") if whole else "ноль"
    w += " " + ("целая" if whole % 10 == 1 and whole % 100 != 11 else "целых")
    f = num2words(frac, lang="ru", gender="f")
    den = DEN_RU[places][0 if frac % 10 == 1 and frac % 100 != 11 else 1]
    return ("минус " if neg else "") + f"{w} {f} {den}"


def show_number(x: dict, lang: str, absolute=False) -> str:
    v = x["value"]
    if absolute:
        v = abs(v)
    if x.get("places"):
        s = f"{v:.{x['places']}f}"
        return s.replace(".", ",") if lang == "ru" else s
    if isinstance(v, (int,)) or (isinstance(v, float) and v.is_integer()):
        s = f"{int(v):,}"
        return s.replace(",", "\u00a0") if lang == "ru" else s
    return str(v)


def say_number(x: dict, lang: str, absolute=False, case=None, fem=False) -> str:
    from num2words import num2words
    v = x["value"]
    if absolute:
        v = abs(v)
    if x.get("places"):
        if lang == "ru":
            return ru_decimal(float(v), x["places"])
        whole, frac = f"{v:.{x['places']}f}".split(".")
        return num2words(int(whole), lang="en") + " point " + " ".join(num2words(int(d), lang="en") for d in frac)
    kw = {"case": case} if (case and lang == "ru") else {}
    if fem and lang == "ru":
        kw["gender"] = "f"
    w = num2words(int(v), lang=lang, **kw)
    return w.replace(" and ", " ").replace(",", "") if lang == "en" else w


TOKEN = re.compile(r"\{(n|p|t):([^}]+)\}")


def fill(template: str, lang: str, v: dict, mode: str) -> str:
    """mode: shown (subtitles), spoken (to the voice), nominative (the WER reference with plain numbers)."""
    def rep(m):
        kind, arg = m.group(1), m.group(2)
        if kind == "n":
            key, *mods = arg.split(":")
            x = v[key]
            ab = "abs" in mods
            case = next((c for c in mods if c not in ("abs", "f")), None)
            fem = "f" in mods
            if mode == "shown":
                return show_number(x, lang, ab)
            return say_number(x, lang, ab, case if mode == "spoken" else None, fem)
        if kind == "p":
            key, forms = arg.split(":", 1)
            return _plural_ru(v[key]["value"], forms.split("|"))
        shown, said = arg.split("|")
        return said if mode == "spoken" else shown
    return TOKEN.sub(rep, template)


def lines(v: dict | None = None) -> list:
    v = v or numbers()
    out = []
    for lid, ch, en, ru, vis in LINES:
        for lang, t in (("en", en), ("ru", ru)):
            out.append({"id": f"{lang}_{lid}", "line": lid, "lang": lang, "chapter": ch, "template": t,
                        "shown": fill(t, lang, v, "shown"), "spoken": fill(t, lang, v, "spoken"),
                        "spoken_nominative": fill(t, lang, v, "nominative"), "visual": vis})
    return out


def aliases() -> dict:
    """Spoken forms of the terms (and what Whisper may write for them) -> the shown form, for WER."""
    out = {}
    for _, _, en, ru, _ in LINES:
        for t in (en, ru):
            for m in TOKEN.finditer(t):
                if m.group(1) == "t":
                    shown, said = m.group(2).split("|")
                    if said.strip() and said.strip().lower() != shown.strip().lower():
                        out[said.strip().lower()] = shown.strip().lower()
    return out


# ----------------------------------------------------------------------------- render the script
def render() -> None:
    v = numbers()
    ls = lines(v)
    WORK.mkdir(parents=True, exist_ok=True)
    nh = hashlib.sha256(NUMBERS.read_bytes()).hexdigest()
    (WORK / "lines.json").write_text(json.dumps({"numbers_sha256": nh, "lines": ls}, ensure_ascii=False, indent=1) + "\n")
    names = {c: (en, ru) for c, en, ru in CHAPTERS}
    for lang, title in (("en", "PULSAR inside — voice-over (EN)"), ("ru", "PULSAR изнутри — текст озвучки (RU)")):
        rows = [f"# {title}", "",
                ("Generated by `media/video/deep/script.py render` from the templates in that file; numbers from "
                 "`media/video/deep/out/numbers.json` " if lang == "en" else
                 "Сделано `media/video/deep/script.py render` из шаблонов этого файла; числа — из "
                 "`media/video/deep/out/numbers.json` ") + f"(sha256 {nh[:16]}…).", ""]
        last = None
        for x in ls:
            if x["lang"] != lang:
                continue
            if x["chapter"] != last:
                i = [c for c, _, _ in CHAPTERS].index(x["chapter"]) + 1
                rows += ["", f"## {i}. {names[x['chapter']][0 if lang == 'en' else 1]}", ""]
                last = x["chapter"]
            rows += [f"- `{x['line']}` {x['shown']}"]
        (HERE / f"script.{lang}.md").write_text("\n".join(rows) + "\n")
    print(f"{len(ls)} lines; wrote script.en.md, script.ru.md, {WORK / 'lines.json'}")


# ----------------------------------------------------------------------------- word error rate
def norm(text: str, lang: str) -> list:
    from num2words import num2words
    t = " " + text.lower().replace("ё", "е") + " "
    for said, shown in sorted(aliases().items(), key=lambda kv: -len(kv[0])):
        t = t.replace(said.replace("ё", "е"), " " + shown + " ")
    t = t.replace("—", " ").replace("–", " ").replace("‑", " ")
    t = re.sub(r"(\d)[, \u00a0\u202f](?=\d{3}\b)", r"\1", t)

    def dec(m):
        a, b = m.group(1), m.group(2)
        val = float(f"{a}.{b}")
        if lang == "ru":
            return " " + ru_decimal(val, len(b)) + " "
        return " " + num2words(int(a), lang="en") + " point " + " ".join(num2words(int(d), lang="en") for d in b) + " "
    t = re.sub(r"(\d+)[.,](\d{1,6})(?!\d)", dec, t)

    def num(m):
        return " " + num2words(int(m.group(0)), lang=lang).replace(",", "") + " "
    t = re.sub(r"(?<=[a-zа-я])(?=\d)|(?<=\d)(?=[a-zа-я])", " ", t)
    t = re.sub(r"\d+", num, t)
    t = t.replace("-", " ")
    t = re.sub(r"[^\w\s]", " ", t)
    return [w for w in t.split() if w not in ("and", "the", "a", "an")]


def wer(ref: str, hyp: str, lang: str) -> float:
    r, h = norm(ref, lang), norm(hyp, lang)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def wer_line(x: dict, hyp: str) -> float:
    return min(wer(x["shown"], hyp, x["lang"]), wer(x["spoken"], hyp, x["lang"]),
               wer(x["spoken_nominative"], hyp, x["lang"]))


# ----------------------------------------------------------------------------- takes
def _jobs(ls: list, seeds: list, run: str, ids=None) -> list:
    v20s = voice20()
    return [{"id": f"{x['id']}_s{sd}", "line": x["id"], "engine": v20s.ENGINE, "voice": v20s.SPEAKER,
             "lang": x["lang"], "scene": x["line"], "variant": 0, "take": k, "seed": sd, "text": x["spoken"],
             "shown": x["shown"], "design": "", "run": run}
            for x in ls if ids is None or x["id"] in ids for k, sd in enumerate(seeds)]


def gen() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    jobs = _jobs(lines(), [1000 + k for k in range(TAKES_PER_LINE)], "deep")
    (WORK / "jobs.json").write_text(json.dumps({"run": "deep", "jobs": jobs}, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(jobs)} takes -> {WORK / 'jobs.json'}")


def regen(run: str, seed0: int, n: int, ids: list) -> None:
    ls = lines()
    bad = set(ids) - {x["id"] for x in ls}
    if bad:
        raise SystemExit(f"no such lines: {sorted(bad)}")
    jobs = _jobs(ls, [seed0 + k for k in range(n)], run, set(ids))
    (WORK / f"jobs_{run}.json").write_text(json.dumps({"run": run, "jobs": jobs}, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(jobs)} takes -> {WORK / f'jobs_{run}.json'}")


def results() -> tuple[list, list]:
    jobs, takes, scores, cost = {}, {}, {}, []
    for f in sorted(WORK.glob("jobs*.json")):
        jobs.update({j["id"]: j for j in json.loads(f.read_text())["jobs"]})
    for f in sorted(WORK.glob("results*.json")):
        x = json.loads(f.read_text())
        takes.update({t["id"]: {**t, "run": x["run"]} for t in x["takes"]})
        scores.update({c["id"]: c for c in x["scores"]})
        cost.append({"file": f.name, "engines": x["engines"], "score_gpu": x["score_gpu"],
                     "gpu_busy_seconds": x["gpu_busy_seconds"], "failed": x["failed"]})
    ls = {x["id"]: x for x in lines()}
    out = []
    for i, t in takes.items():
        j, c = jobs[i], scores.get(i)
        if c is None:
            continue
        ln = ls[j["line"]]
        out.append({**t, "line": j["line"], "lang": j["lang"], "seed": j["seed"],
                    "wer": round(wer_line(ln, c["full"]), 4), "wer_phone": round(wer_line(ln, c["phone"]), 4),
                    "utmos": c["utmos"], "transcript": c["full"], "transcript_phone": c["phone"]})
    return out, cost


def ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def select() -> None:
    """Per line: the take with the lowest WER (full band, then phone band), then the shortest. Edges trimmed and
    inner pauses cut as in stage 20; no speed-up. A line whose best take has WER > 0 is listed for review."""
    import numpy as np
    v20s = voice20()
    takes, cost = results()
    ls = lines()
    TAKES.mkdir(parents=True, exist_ok=True)
    review = json.loads((HERE / "voice_review.json").read_text()) if (HERE / "voice_review.json").exists() else {}
    chosen, missing, flagged = [], [], []
    for x in ls:
        cand = [t for t in takes if t["line"] == x["id"]]
        if not cand:
            missing.append(x["id"])
            continue
        best = min(cand, key=lambda t: (t["wer"], t["wer_phone"], t["seconds"]))
        if best["wer"] > 0 and x["id"] not in review:
            flagged.append((x["id"], best["wer"], best["transcript"]))
        wav = WORK / "wav" / best["run"] / f"{best['id']}.wav"
        w = v20s._read(wav)
        w, cuts = v20s.tighten(w)
        name = f"{x['id']}.flac"
        tmp = TAKES / (name + ".f32")
        tmp.write_bytes(w.astype(np.float32).tobytes())
        subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", str(tmp),
                        "-c:a", "flac", "-sample_fmt", "s16", str(TAKES / name)], check=True)
        tmp.unlink()
        chosen.append({"line": x["id"], "lang": x["lang"], "file": name, "seconds": round(len(w) / SR, 3),
                       "take": best["id"], "seed": best["seed"], "wer": best["wer"], "wer_phone": best["wer_phone"],
                       "utmos": best["utmos"], "pauses_cut": cuts, "text": x["shown"], "transcript": best["transcript"],
                       "review": review.get(x["id"])})
    sums = "".join(f"{hashlib.sha256((TAKES / c['file']).read_bytes()).hexdigest()}  {c['file']}\n" for c in chosen)
    (HERE / "takes.SHA256SUMS").write_text(sums)
    env = json.loads((ROOT / "media" / "video" / "voice" / "takes" / "selection.json").read_text())["env"]
    sel = {"env": {k: env[k] for k in ("engine", "model", "revision", "package", "style", "voice", "asr", "naturalness")},
           "runs": cost, "edit": "silence at the ends trimmed to 0.05/0.1 s, pauses inside cut to 0.3 s (10 ms fades); "
           "no speed-up", "rule": "lowest WER (full band, then phone band), then the shortest take",
           "chosen": chosen, "all_takes": sorted(({k: t[k] for k in ("id", "line", "seed", "seconds", "wer", "wer_phone",
                                                                    "utmos", "transcript")} for t in takes),
                                                 key=lambda t: t["id"])}
    (HERE / "selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1) + "\n")
    tot = {lang: sum(c["seconds"] for c in chosen if c["lang"] == lang) for lang in ("en", "ru")}
    print(f"{len(chosen)} takes chosen; voice {tot['en']:.0f} s EN, {tot['ru']:.0f} s RU; missing {missing}")
    for f in flagged:
        print("WER > 0, needs a look:", f)


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "render"
    if cmd == "render":
        render()
    elif cmd == "gen":
        gen()
    elif cmd == "regen":
        regen(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(","))
    elif cmd == "select":
        select()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
