# ADR-0011: Deterministic latency — static cycle prediction checked against RTL

- Status: Accepted
- Date: 2026-11-28
- Stage: 4

## Context

PULSAR's distinguishing property is deterministic latency: a static schedule and a
processing time known to the cycle before the run (later compared with the jitter of
GPU systems in stage 6). This must be a tested contract, not a claim.

## Options

| | approach | exact? | cost |
|---|---|---|---|
| A | analytical formula per instruction | no — overlaps between DMA, fetch and compute are hard to capture | low |
| B | run the RTL simulation to "predict" | exact, but it is measurement, not prediction | slow, needs the RTL |
| C | **cycle-exact model of the control path in the compiler** | exact by construction, verified against RTL | a Python mirror of every control FSM (~400 lines) |

## Decision

**C.** `sw/pulsar/perf/cyclesim.py` mirrors, register by register, the fetch and
prefetch buffer, read arbiter, DMA queue executor, DMA engine, semaphores, compute
front-end / slot / A-sequencer, array latency (2N−1), write-back and post-processing
pipeline (5). Data never influences timing in PULSAR (no caches, no speculation, no
data-dependent control), so the control path alone determines every cycle.

Memory is the only external timing source. Both the testbench and the model use the
same **deterministic AXI memory model** (`sw/pulsar/perf/axi_mem.py`: read latency,
minimum gap between beats, write-response latency). The contract:

> for every program and memory timing, all 10 CSR performance counters and the cycle
> at which every instruction leaves its queue are identical in RTL and in the model.

`compiler/predict.py` turns this into per-layer latency (a layer ends when its last
STORE is retired, i.e. its write response arrived) and total latency.

## Evidence (stage 4, all in CI except where the model files are local)

- Every top-level test program (GEMM, conv single/double buffered, ACT, 4 KiB DMA,
  20-cycle read latency, 25 % throughput, compiled networks) checks the contract.
- Changing one constant of the model by one cycle (post-processing latency 5 → 6)
  makes the tests fail — the comparison is not vacuous.
- MNIST-CNN on RTL (KV260 config): predicted 26 557 cycles per image, measured
  26 557 on each image; every layer equal. Three ResNet-18 convolutions: 40 980,
  474 304 and 342 565 cycles, predicted = measured.
- Run-to-run jitter of the accelerator itself is zero: the same program takes the
  same number of cycles for every input.

## Consequences and limits

- Any RTL change to control timing must be mirrored in `cyclesim.py`; the top-level
  tests catch a missed update immediately.
- With a real DDR controller (refresh, bank conflicts, other masters) latency is no
  longer constant. The model then gives an exact result for a *given* memory timing;
  plugging in worst-case values gives an upper bound. Stage 5 adds latency and several
  outstanding bursts to both the RTL and the model, and measures how much slack the
  double buffering leaves before DDR jitter reaches the array.
- Prediction speed: ~10⁵ cycles/s in Python (ResNet-18 convolutions, 10⁷ cycles, in ~100 s).

---

## Кратко (RU)

Детерминированная задержка — главное свойство PULSAR, поэтому это проверяемый контракт.
Компилятор содержит потактовую модель управляющей части (`cyclesim.py`): выборка,
арбитр, очередь и движок DMA, семафоры, вычислительный движок, задержки массива и
постобработки. Данные на время не влияют (нет кэшей, спекуляции и управления,
зависящего от данных), поэтому одной управляющей части достаточно.

Единственный внешний источник времени — память: тестбенч и модель используют одну и ту же
детерминированную модель AXI-памяти. Контракт: все 10 счётчиков и момент снятия каждой
инструкции с очереди в RTL и в модели совпадают. Проверено на всех тестовых программах,
MNIST (26 557 тактов: предсказано = измерено на каждой картинке, по каждому слою) и трёх
слоях ResNet-18; сдвиг модели на один такт ловится. С реальной DDR время перестанет быть
постоянным: модель даст точный ответ для заданных таймингов и верхнюю оценку для худших —
это этап 5.
