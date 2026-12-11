# PULSAR NPU

[English](README.md) · **Русский**

PULSAR — открытый ускоритель инференса нейросетей в INT8 для edge-устройств:
систолический массив с неподвижными весами (weight-stationary), on-chip
scratchpad-память, блок постобработки и компактный ISA — плюс всё вокруг:
RTL, симулятор, компилятор и бенчмарки в одном открытом репозитории.

> Статус: **Этап 7 — ResNet-18 целиком на PULSAR, DDR3 (фаза B) в симуляции, джиттер
> задержки.** MaxPool и средний пулинг (новая инструкция POOL) и сложение остаточной связи
> (два GEMM с диагональными весами, без нового железа) выполняются на PULSAR, поэтому
> ResNet-18 — одна программа: 10 027 683 такта при N = 16, предсказание = RTL до такта
> (ADR-0017). Фаза B платы QMTECH XC7A100T держит сеть в DDR3 за контроллером LiteDRAM;
> тракт памяти LiteDRAM смоделирован по регистрам, и предсказание совпадает с RTL всей
> платы до такта по всем счётчикам (ADR-0018 / 0019). Джиттер против ONNX Runtime на CPU / GPU:
> [benchmarks/results/jitter.md](benchmarks/results/jitter.md). Как запускать плату:
> [docs/board-bringup.md](docs/board-bringup.md). **План по железу:** плату QMTECH не заказываем;
> фаза A остаётся поддерживаемой open-source целью, фаза B (DDR3) заморожена в симуляции
> (ADR-0018). **Первое железо:** AWS EC2 F2 (VU47P), N = 16 на 250 МГц, этап 13: выходы бит
> в бит в 1 088 705 прогонах; цифры и то, чего модель пока не описывает, — в
> [benchmarks/results/f2_hw.md](benchmarks/results/f2_hw.md). Дальше: AMD KV260.

## Цели

1. **Производительность на ватт на edge-инференсе** — CNN и небольшие
   трансформеры, INT8 веса/активации, INT32 аккумуляция. Мы не пытаемся
   обогнать серверные GPU по абсолютной пропускной способности.
2. **Полностью открытый стек**: RTL → cycle-accurate симуляция → компилятор
   ONNX → воспроизводимые бенчмарки. Любую опубликованную цифру можно пересобрать.
3. **Бит-в-бит верификация**: каждый аппаратный блок сверяется с golden-моделью
   на NumPy; компилятор — с ONNX Runtime.
4. **Портируемость**: вендор-нейтральный RTL под AMD/Xilinx и Lattice
   (KV260, QMTECH XC7A100T, платы на ECP5), в перспективе — ASIC.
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
| 5    | Cycle-accurate отчёт (такты, утилизация массива, трафик памяти), оценка мощности | готово |
| 6    | Порт на QMTECH XC7A100T: openXC7, UART-загрузчик, встроенная память (фаза A); план DDR3 (фаза B) | готово (на плате ещё не запускалось) |
| 7    | ResNet-18 целиком на PULSAR (POOL, Add, компилятор графов); фаза B: DDR3 через LiteDRAM в симуляции, потактовая модель памяти; бенчмарк джиттера против CPU / GPU | готово в симуляции (QMTECH заморожен) |
| 8    | AWS EC2 F2 (VU47P): PULSAR за оболочкой AWS, DDR4 / HBM, сборка в Vivado, первый запуск на железе | часть A готова (CL, симуляция всей CL, хост-софт, скрипты сборки; ADR-0021, [docs/f2-bringup.ru.md](docs/f2-bringup.ru.md)); часть B: AFI собран и просимулирован с настоящим контроллером DDR4 (этап 8c), первый запуск на карте — этап 13 |
| 9    | Форматы весов ниже 8 бит (INT4 / INT3 / INT2, кодовые книги), распаковка перед массивом (`W_PACK`), автоматический выбор по слоям в компиляторе | готово в симуляции (ADR-0024, [docs/weight-formats.ru.md](docs/weight-formats.ru.md), [benchmarks/results/wfmt.md](benchmarks/results/wfmt.md)) |
| 10   | GPTQ в компиляторе: коды весов выбираются по калибровочным данным, форматы и железо те же; анализ пути к LLM | готово в симуляции (ADR-0025, ADR-0026, [benchmarks/results/wfmt.md](benchmarks/results/wfmt.md)) |
| 11   | Маленькая языковая модель (SmolLM2-135M) через путь весов, в софте: целочисленный эталон, GPTQ с последовательными гессианами, perplexity и ARC-Easy; для чего верна точность этапа 10 | готово в софте, железа нет ([docs/llm.ru.md](docs/llm.ru.md), ADR-0026, [benchmarks/results/llm.md](benchmarks/results/llm.md)) |
| 12   | Распаковка весов v2: 4-битный множитель и нулевая точка на дорожку (`W_AFF`, `W_ZP`), AF4 / AF3; масштаб строки выбирается под сеть; точность CNN на классах калибровки и за их пределами | готово в симуляции (ADR-0027, [benchmarks/results/wfmt.md](benchmarks/results/wfmt.md), [benchmarks/results/llm.md](benchmarks/results/llm.md)) |
| 13   | Первый запуск на AWS F2 (VU47P): самотест, MNIST и ResNet-18 на карте, аппаратные счётчики против модели, калибровка модели DDR4 по микропрограммам, прогон на стабильность 32 минуты | **измерено на AWS F2 (VU47P)**, N = 16, 250 МГц: 1 088 705 прогонов, каждый выход бит в бит; медиана MNIST 26 894 такта (107,6 мкс), ResNet-18 10 291 802 такта (41,2 мс). Число тактов на карте не повторяется; откалиброванная модель отличается от медиан на 3,1 % / 1,0 % / 0,02 % (самотест / MNIST / ResNet-18), все прогоны ниже границы ([benchmarks/results/f2_hw.md](benchmarks/results/f2_hw.md), ADR-0021) |
| 14   | `benchmarks/REPORT.md`: TOPS/W против Jetson Orin Nano и Coral Edge TPU (измерено на F2 / KV260) | —      |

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
│   ├── perf/         отчёты по тактам, утилизации, мощности
│   ├── board/        CLI pulsar-board (протокол UART, сценарии работы с платой)
│   └── lab/          pulsar-lab: живой мониторинг сборок, тестов, метрик (docs/lab.ru.md)
├── sw/tests/       тесты чистого Python
├── syn/            синтез Yosys + отчёт по ресурсам
├── fpga/           обёртки плат: common/ (UART-загрузчик, AXI-BRAM, мост Wishbone),
│                   xilinx/, sim/, qmtech_xc7a100t/ (top, XDC, списки файлов),
│                   litedram/ (генератор ядра DDR3 LiteDRAM, фаза B),
│                   aws_f2/ (Custom Logic для AWS F2, floorplan, скрипты сборки HDK)
├── benchmarks/     модели, скрипты, results/ (MNIST, ResNet-18, джиттер), REPORT.md
├── asic/           конфигурации OpenLane 2 (sky130), asic/run.sh (docs/asic.ru.md)
├── docs/           архитектура, ISA, ADR (EN + RU)
├── scripts/        установка / проверка инструментов
└── .github/        CI
```

## Лаборатория (живой мониторинг)

`make lab` → http://127.0.0.1:8770: сборки (nextpnr / Yosys, карта кристалла), тесты, модель
против RTL, локальный CI, метрики с историей, лента действий Claude Code, коммиты и ADR,
сборки Vivado (F2), прогоны OpenLane и вкладка «Чип 3D» (в том числе Live: разработка на
3D-чипе) — вживую из файлов на диске. Витринный вид с режимом инженера, глубокий зум GDS до
отдельных проводов и презентация в одну кнопку (`?present=1`). [docs/lab.ru.md](docs/lab.ru.md).

## Облачный воркер

Тяжёлые прогоны (`make ci`, `test-rtl`, `test-random-init`, `latency`, `bench`, `asic`) уходят на
одноразовую spot-машину AWS (`scripts/cloud.sh`, c7a.4xlarge), если есть AWS-профиль `pulsar`;
`CLOUD=0` запускает их здесь. Через 20 минут простоя машина выключается сама. ADR-0023,
[docs/cloud.ru.md](docs/cloud.ru.md).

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

Плата ПЛИС (QMTECH XC7A100T, подробно — [docs/board-bringup.md](docs/board-bringup.md)):

```bash
scripts/install_openxc7.sh            # openXC7 из исходников в ~/tools/openxc7, без sudo
scripts/build_qmtech.sh pulsar        # битстрим (также: blink, bridge)
scripts/flash_qmtech.sh sram build/fpga/pulsar/pulsar_qmtech_top.bit
pulsar-board selftest                 # выход и счётчики тактов против предсказания
pulsar-board run mnist --image 0
# фаза B (DDR3, ResNet-18): собрать ddr3, затем
pulsar-board --ddr3 build/fpga/ddr3-litedram-SSTL15/csr.json ddr3-init
pulsar-board --ddr3 build/fpga/ddr3-litedram-SSTL15/csr.json run resnet18 --image synthetic:0
```

## Лицензия

[Apache License 2.0](LICENSE). Каждый исходный файл содержит заголовок
`SPDX-License-Identifier: Apache-2.0` (проверяется `make spdx-check`).
