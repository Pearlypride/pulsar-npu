# ADR-0012: DDR model, bursts in flight, guaranteed latency bound

- Status: Accepted
- Date: 2026-11-28
- Stage: 5

## Context

With an ideal memory PULSAR's latency is predicted to the cycle (ADR-0011). Real DDR
adds row misses, bank state and refresh, and an accelerator for small LLMs (v2) is
limited by DDR bandwidth. Requirements: a DRAM model with latency and several bursts in
flight in RTL *and* in the predictor; DDR bandwidth utilization as a metric; for each
network an ideal-memory prediction plus a **guaranteed upper bound** (WCET), checked
against RTL runs.

## Decisions

1. **DMA with up to `MAX_OUT` bursts in flight per direction** (RTL parameter
   `DMA_MAX_OUT`, default 4): an address generator issues AR/AW ahead of the data; LOAD
   beats are consumed as they arrive (in order), STORE beats stream behind their AW,
   write responses are collected in the background. Mirrored in `cyclesim.py`.
2. **DDR timing model** (`pulsar.perf.axi_mem`, shared by testbench and predictor):
   in-order service, read latency, a row-miss penalty per bank with 2 KiB rows, and
   periodic refresh windows during which no beat moves. `KV260_DDR` holds *assumed*
   DDR4-2400 values at a 250 MHz accelerator clock: latency 32, row miss +8, 16 banks,
   tREFI 1950, tRFC 88 cycles.
3. **Latency report per network** (`compiler/predict.py::latency_bound`):
   - *ideal*: DDR effects removed;
   - *exact*: for a known refresh phase (used by the tests to check RTL to the cycle);
   - *bound (exhaustive)*: maximum over all `tREFI` refresh phases with **every** burst
     missing its row — the refresh phase is the model's only free variable, and
     all-miss covers unknown bank state and other masters on the DDR;
   - *bound (fast)*: one run of `MemTiming.wcet()` (all-miss, +tRFC on every burst,
     refresh windows kept) for layers too large for the exhaustive search.
4. The bound is **validated, not proven**: it assumes PULSAR's timing is monotonic in
   memory delays. Stage 5 found a counter-example to monotonicity in another dimension
   (more bursts in flight can be *slower*, below), so every RTL run on the DDR model
   asserts `measured ≤ bound`; a proof is an open question.

## Evidence

- RTL = model to the cycle on the DDR model at random refresh phases (`ddr_wcet`,
  `mnist_latency` tests), and `measured ≤ bound` in every run.
- Random 6-layer net (N = 4): ideal 11 062, measured 11 508–11 697 over refresh
  phases, exhaustive bound 12 646 (1.08× the worst run), fast bound 26 031 (2.2×).
- MNIST, 1000 images measured in RTL (KV260, N = 16): 26 099 – 26 325 cycles (spread
  0.87 %), ideal 25 576, exhaustive bound **26 565 (1.009× the worst run)**, fast bound
  32 338 (1.23×); see [benchmarks/results/mnist_latency.md](../../benchmarks/results/mnist_latency.md).
  Re-measured in stage 6 after the extra post-processing pipeline stage (latency 5 → 6):
  26 106 – 26 326, ideal 25 583, exhaustive bound 26 572 (still 1.009×), fast 32 339.

## DDR bandwidth (the v2 metric)

Batch-1 FC 1024 × 1024 (1 MB of weights streamed once), KV260 config, `KV260_DDR`.
Measured in RTL for 1 and 4 bursts in flight, the other rows predicted by the same
(cycle-exact) model:

| bursts in flight | cycles | DDR utilization (beats / cycle) |
|---:|---:|---:|
| 1 | 154 846 | 46.8 % |
| 2 | 92 601 | 78.3 % |
| **4** | **90 231** | **80.3 %** |
| 8 | 93 801 | 77.3 % |

Two findings: (a) one burst in flight halves the bandwidth at 32 cycles of latency;
(b) beyond 4 it gets *worse* — the in-order DDR serves the instruction fetch behind
every DMA burst in flight, and a batch-1 GEMV consumes one 16-byte instruction per 16
cycles. A deeper prefetch buffer (32 instructions, bursts of 8) cut the loss from 30 % to
7 % of cycles at 4 bursts; the rest is an open v2 question (QoS / separate instruction
path / compressed GEMV instructions).

---

## Кратко (RU)

DMA теперь держит до `MAX_OUT` пакетов в полёте (по умолчанию 4), в RTL и в модели.
Модель DDR: задержка, промахи строк по банкам, периодическая регенерация; параметры
KV260 — допущения для DDR4-2400 на 250 МГц. Компилятор выдаёт для сети: время при
идеальной памяти, точное время для известной фазы регенерации и **гарантированную
верхнюю границу** — максимум по всем фазам при промахах во всех пакетах (быстрый вариант —
один прогон с худшими таймингами). Граница проверена на каждом прогоне RTL, но не доказана
формально (нужна монотонность времени). Пропускная способность DDR для FC 1024×1024 при
батче 1: 46,8 % при одном пакете в полёте, **80,3 %** при четырёх; больше 4 — хуже, потому
что выборка команд стоит в очереди DDR за пакетами DMA.
