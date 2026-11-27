# PULSAR NPU

[English](README.md) · **Русский**

PULSAR — открытый ускоритель инференса нейросетей в INT8 для edge-устройств:
систолический массив с неподвижными весами (weight-stationary), on-chip
scratchpad-память, блок постобработки и компактный ISA — плюс всё вокруг:
RTL, симулятор, компилятор и бенчмарки в одном открытом репозитории.

> Статус: **Этап 4 — компилятор ONNX с детерминированной задержкой.** Квантованные ONNX-модели
> компилируются в одну программу PULSAR; MNIST-CNN работает с точностью 98,20 % (как ONNX
> Runtime INT8) за 26 557 тактов на картинку, и статическое предсказание компилятора совпадает
> с измерением в RTL до такта для каждого слоя (ADR-0011). Свёртки ResNet-18 выполняются по
> слоям. Фокус — CNN на Kria KV260; LLM на KV260 — направление v2.

## Цели

1. **Производительность на ватт на edge-инференсе** — CNN и небольшие
   трансформеры, INT8 веса/активации, INT32 аккумуляция. Мы не пытаемся
   обогнать серверные GPU по абсолютной пропускной способности.
2. **Полностью открытый стек**: RTL → cycle-accurate симуляция → компилятор
   ONNX → воспроизводимые бенчмарки. Любую опубликованную цифру можно пересобрать.
3. **Бит-в-бит верификация**: каждый аппаратный блок сверяется с golden-моделью
   на NumPy; компилятор — с ONNX Runtime.
4. **Портируемость**: вендор-нейтральный RTL под AMD/Xilinx и Lattice
   (плата пока не выбрана), в перспективе — ASIC.
5. **Честные бенчмарки**: каждая цифра помечена как *измерено*, *оценка* или
   *цитата* (см. [benchmarks/README.md](benchmarks/README.md)).

### Что не входит в MVP

Обучение, плавающая точка, разреженность, мультичип, тейпаут ASIC.

## Архитектура (MVP)

Схема и описание блоков — в [README.md](README.md#architecture-mvp) и
[docs/architecture.ru.md](docs/architecture.ru.md). ISA (черновик):
[docs/isa.ru.md](docs/isa.ru.md). Архитектурные решения: [docs/decisions/](docs/decisions/).

## План

| этап | результат                                                                | статус |
|------|--------------------------------------------------------------------------|--------|
| 0    | Каркас репо, Makefile, CI (линт, тесты, отчёт по ресурсам), документация | готово |
| 1    | Processing element (PE) + тесты                                          | готово |
| 2    | Систолический массив N×N, GEMM против NumPy (случайные + крайние INT8)   | готово |
| 3    | Scratchpad, DMA, контроллер, постобработка; исполнение программ ISA      | готово |
| 4    | Python-компилятор: квантованный ONNX → бинарник PULSAR (MNIST-CNN, затем ResNet-18) | готово |
| 5    | Cycle-accurate отчёт (такты, утилизация массива, трафик памяти), оценка мощности | — |
| 6    | `benchmarks/REPORT.md`: TOPS/W против Jetson Orin Nano и Coral Edge TPU  | —      |

Каждый этап заканчивается зелёными тестами и коммитом; следующий этап не
начинается, пока текущий не покрыт тестами.

## Структура репозитория

```
.
├── rtl/            синтезируемый SystemVerilog (pulsar.f — список файлов)
├── sim/            тестбенчи cocotb + Verilator, по каталогу на блок
├── sw/pulsar/      Python-пакет
│   ├── golden/       бит-точные эталонные модели на NumPy
│   ├── isa/          кодирование / декодирование / ассемблер
│   ├── compiler/     ONNX → PULSAR
│   └── perf/         отчёты по тактам, утилизации, мощности
├── sw/tests/       тесты чистого Python
├── syn/            синтез Yosys + отчёт по ресурсам
├── fpga/           вендор-специфичные потоки (Xilinx, Lattice) — позже
├── benchmarks/     модели, скрипты, REPORT.md (этап 6)
├── docs/           архитектура, ISA, ADR (EN + RU)
├── scripts/        установка / проверка инструментов
└── .github/        CI
```

## Быстрый старт

Нужны: Python ≥ 3.10, Verilator ≥ 5.036, Yosys, Verible, GNU Make.

```bash
make venv          # .venv с numpy, pytest, cocotb
make check-tools   # проверить тулчейн
make test          # Python- и RTL-тесты
make lint          # линт Verible
make synth         # оценка ресурсов Yosys
make help          # все цели
```

Установка тулчейна (версии зафиксированы в `scripts/versions.env`, те же, что в CI):

```bash
scripts/install_oss_cad_suite.sh   # Verilator, Yosys, nextpnr -> ~/tools/oss-cad-suite (~3 ГБ)
scripts/install_verible.sh         # Verible -> ~/.local/opt/verible
source scripts/env.sh              # опционально: инструменты + .venv в интерактивной оболочке
```

Makefile сам подхватывает `~/tools/oss-cad-suite` и `~/.local/bin`.
Пакеты дистрибутивов обычно слишком старые (cocotb 2.x нужен Verilator ≥ 5.036).

## Лицензия

[Apache License 2.0](LICENSE). Каждый исходный файл содержит заголовок
`SPDX-License-Identifier: Apache-2.0` (проверяется `make spdx-check`).
