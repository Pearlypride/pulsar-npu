# ADR-0006: ISA encoding and execution model

- Status: Accepted
- Date: 2026-11-28
- Stage: 3

## Context

Stage 3 executes programs. Open questions from the ISA draft: instruction width,
how the DMA and the compute engine overlap, how they synchronize, and whether the
activation function is a separate pass. The workload is CNN inference (KV260),
where a layer is hundreds to thousands of coarse instructions.

## Options and decisions

### 1. Encoding: fixed 128-bit (chosen) vs fixed 64-bit vs variable length
A CONV needs ~120 bits of operands (2-D activation addressing, ACC address, weight
tile, parameter set, flags). 64-bit would need 2–3 instructions per CONV plus
decoder state; variable length complicates prefetch. Fetch bandwidth is irrelevant
here: one CONV runs for `max(M, N)` ≥ 16 cycles and is 16 bytes. **Fixed 128 bit**,
all fields at fixed positions shared between formats (one decoder).

### 2. Concurrency: two in-order queues (chosen) vs single in-order stream vs VTA-style three modules
A single in-order stream cannot overlap the load of tile t+1 with the compute of t.
VTA splits load / compute / store into three modules with four dependency queues.
We use **two queues** (DMA: LOAD+STORE, compute) fed in program order by one fetch
unit; it is enough for double buffering because the program generator orders the
DMA instructions so that `STORE(t)` and `LOAD(t+2)` follow `LOAD(t+1)`
(measured: 0 % steady-state data wait, ADR-0009). Splitting LOAD and STORE into
separate engines remains an option if stage 5 shows STORE blocking prefetches.

### 3. Synchronization: counting semaphores with channels (chosen)
First design: one counter per direction. It is **wrong** for a double-buffered conv:
the compute queue's 2nd `wait` means "output buffer free" while the DMA's 2nd
`signal` means "next input tile loaded" — the counter passes on the wrong event
(race found while writing the conv generator, before any RTL). Fix: **4 channels per
direction**; each channel carries one kind of event and is consumed FIFO-style by
both sides. Cost: 8 × 8-bit counters.

### 4. Activation: fused into the last CONV of a K loop (`act` flag), plus standalone ACT
A separate ACT pass costs M cycles per output tile while the array idles — 50 % for
a 1×1 conv with one K tile. The fused path routes the final sum through the
post-processing unit into OBUF instead of ACC. Standalone `ACT` is kept (reads ACC
through the same write-back path after a drain) for cases where the compiler cannot
fuse. Consecutive act-enabled instructions with different parameter sets serialize
(params are latched once, ~2N cycles drain): negligible for 3×3 convs.

### 5. END, prefetch, errors
`END` completes when both queues are empty and both engines idle. The fetch unit
prefetches bursts of 4 instructions into an 8-entry buffer and has priority on the
shared AXI read channel. The first version fetched one instruction at a time; at 25 %
DRAM throughput the compute queue then ran dry 30 % of the time (N = 16) because the
fetch waited behind 256-beat DMA bursts — fixed by prefetch + priority + 32-beat DMA
bursts (starvation 30.4 % → 3.3 %). An unknown opcode stops the program with `ERROR`.

## Consequences

- The Python assembler (`sw/pulsar/isa/encoding.py`) and `rtl/common/pulsar_isa_pkg.sv`
  must agree; every top-level test runs assembler-encoded programs on the RTL.
- Program generators must give each event type its own semaphore channel and keep
  WAIT/SIGNAL counts balanced per channel (unit-tested for the conv generator).

---

## Кратко (RU)

1. **Фиксированные 128 бит**: CONV нужно ~120 бит операндов; 64 бита потребовали бы 2–3
   инструкции на CONV. Пропускная способность выборки не важна: CONV длится ≥ 16 тактов.
2. **Две очереди по порядку** (DMA: LOAD+STORE; вычисления), одна выборка. Хватает для
   двойной буферизации (измерено: 0 % ожидания данных в установившемся режиме).
3. **Семафоры с каналами** (4 на направление). Один счётчик на направление даёт гонку в
   свёртке с двойной буферизацией (найдено при написании генератора, до RTL).
4. **Постобработка сливается** с последним CONV цикла по K (флаг `act`); отдельный `ACT`
   сохранён. Отдельный проход стоил бы до 50 % для свёртки 1×1.
5. **Выборка пакетами по 4 с приоритетом** в канале чтения: первая версия (по одной
   инструкции) давала 30 % голодания очереди при DRAM на 25 %; после исправления 3,3 %.
