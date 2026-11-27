# ADR-0009: Memory system, DMA and double buffering

- Status: Accepted
- Date: 2026-11-28
- Stage: 3

## Context

Requirement (2026-11-28): scratchpads and DMA are designed for convolutions;
activation buffering must let the load of the next tile overlap the compute of the
current one, and the report must state the share of cycles in which the array waits
for data. Target board: Kria KV260 (N = 16), portable to Artix-7 / ECP5.

## Decisions

### 1. Scratchpads: one fixed writer + one fixed reader each (simple dual-port RAM)
Alternatives: true dual-port banks with arbitration between DMA and compute, or
explicit ping-pong banks with a bank-select register. Chosen: **every buffer has
exactly one producer port and one consumer port** (WBUF/ABUF/PBUF/LUT: DMA → compute;
ACC: write-back ↔ write-back; OBUF: post-processing → DMA). There is no arbitration
and no structural hazard; **double buffering is purely addresses + SYNC tokens**: the
program puts tile t in one half of ABUF/ACC and tile t+1 in the other (any split —
also triple buffering — is possible without hardware changes).
ACC read-modify-write is safe without forwarding: a row is revisited at the earliest
one tile period (≥ N ≥ 2 cycles) later, the write happens 1 cycle after the read.

### 2. Sizes (KV260 default, N = 16)
WBUF 1024 rows (16 KB, 64 weight tiles), ABUF 4096 rows (64 KB), ACC 1024 rows
(64 KB INT32) + OBUF 1024 rows (16 KB), PBUF 192 rows (64 parameter sets), LUT 256 B
per lane. Yosys estimate for the whole `pulsar_top`: 90 BRAM18 = **31 % of the K26**;
LUT 23 %, DSP 26 % (see the synthesis report). Sizes are parameters; the compiler reads
them from `PulsarConfig`.

### 3. AXI data width = power of two ≥ N·8, one scratchpad row per beat
Simplest DMA: no packing/unpacking across beats. For N = 16 the 128-bit bus carries
exactly one row. Cost for N = 12 (96-bit rows on a 128-bit bus): 25 % of DRAM
bandwidth and footprint is padding — acceptable since N = 12 targets were deprioritized;
a packing DMA is a stage-5 option. Parameter rows (N × 32 bit) take N·32/AXI beats.

### 4. DMA: 2-D strided transfers, one outstanding burst, ≤ 32-beat bursts, 4 KiB-safe
`seg_count × seg_rows` rows with a DRAM stride covers input tiles (rows of the padded
image), output tiles (interior of the next layer's padded tensor), weights and
parameters. One burst in flight keeps the engine small; it is enough with the
idealized RAM used here but **will cost bandwidth with real DDR latency** — several
outstanding bursts are a stage-5 item once a latency model exists. Bursts are capped at
32 beats so the instruction fetch (which has priority on the shared read channel) gets
in quickly; a protocol monitor in the testbench checks that no burst crosses 4 KiB
(a test with segments straddling 4 KiB boundaries kills the mutant that ignores it).

## Measurement: how often does the array wait for data?

**Measured in RTL simulation** (`sim/top/test_top.py::perf_conv`, Verilator, commit of
this ADR). Layer: 3×3 conv, stride 1, pad 1, 16×16×32 → 32 (N = 16), 4 row tiles,
whole layer from START to DONE incl. loading all weights. DRAM: cocotbext-axi AxiRam,
**no latency**, throughput limited by pausing the R and W channels to 100 / 50 / 25 %
of one beat per cycle (100 % = 16 B/cycle). "Wait data" = cycles in which no
activation row enters the array and the compute queue is blocked on a DMA→compute token;
"steady" = the part after the first row; "prologue" = cycles before the first row.

| DRAM | buffers | cycles | array busy | wait data | of it steady | prologue | drain | starve | MAC/cycle (of 256) |
|---|---|---|---|---|---|---|---|---|---|
| 100 % | 1 | 12130 | 76.0 % | 19.2 % | 11.8 % | 928 (7.7 %) | 2.5 % | 0.9 % | 195 |
| 100 % | **2** | 10700 | 86.1 % | 8.4 % | **0.0 %** | 930 (8.7 %) | 2.8 % | 1.0 % | 220 |
| 50 % | 1 | 14088 | 65.4 % | 29.5 % | 17.7 % | 1759 (12.5 %) | 2.2 % | 1.7 % | 167 |
| 50 % | **2** | 11592 | 79.5 % | 14.3 % | **0.0 %** | 1761 (15.2 %) | 2.6 % | 2.1 % | 204 |
| 25 % | 1 | 17940 | 51.4 % | 43.5 % | 25.6 % | 3391 (18.9 %) | 1.7 % | 2.4 % | 132 |
| 25 % | **2** | 13354 | 69.0 % | 24.1 % | **0.0 %** | 3401 (25.5 %) | 2.3 % | 3.3 % | 177 |

N = 8 and N = 4 (same layer shape scaled to 2 channel blocks) show the same pattern:
steady-state wait 12–28 % with single buffering, 0.0 % with double buffering.

Reading the table:
- Double buffering removes the steady-state data wait completely, down to 25 % DRAM
  throughput, and makes the layer 1.13–1.34× faster.
- What remains is the **prologue** — loading the layer's weights (576 rows) and the
  first input tile before anything can start (8.7–25.5 % on this small layer). In a
  network the compiler can prefetch the next layer's weights during the current layer
  (stage 4); here it is reported, not hidden.
- "Starve" (compute queue empty) was 30.4 % at 25 % DRAM before the fetch fixes of
  ADR-0006 (one-instruction fetch behind 256-beat DMA bursts); now ≤ 3.3 %.

Limitations: no DRAM latency, no refresh / bank effects, single clock domain; the
numbers are cycle counts, not time — Fmax and power come in stage 5.

---

## Кратко (RU)

1. **У каждого scratchpad один фиксированный писатель и один читатель** (простая
   двухпортовая RAM): нет арбитража и структурных конфликтов; двойная буферизация —
   только адреса и токены SYNC.
2. **Размеры для KV260 (N = 16)**: WBUF 16 КБ, ABUF 64 КБ, ACC 64 КБ + OBUF 16 КБ, PBUF 192
   строки; весь `pulsar_top` — 90 BRAM18 = 31 % K26 (оценка Yosys).
3. **Ширина AXI = степень двойки ≥ N·8**, одна строка на такт; при N = 12 четверть полосы —
   выравнивание.
4. **DMA**: двумерные передачи, один пакет в полёте, пакеты ≤ 32 тактов, без пересечения
   4 КБ (проверяет монитор протокола в тестбенче).

**Метрика ожидания данных** (RTL-симуляция, свёртка 3×3 16×16×32→32, N = 16, DRAM без
задержки, пропускная способность 100/50/25 %): с одинарной буферизацией массив ждёт данные
в установившемся режиме 11,8 / 17,7 / 25,6 % тактов, **с двойной — 0,0 %** во всех трёх
случаях; слой быстрее в 1,13–1,34 раза. Остаётся пролог — загрузка весов слоя и первого
тайла (8,7–25,5 % на этом небольшом слое); его уберёт предвыборка весов следующего слоя
в компиляторе (этап 4). Ограничения: DRAM без задержки, один пакет в полёте — на реальной
DDR это будет стоить полосы (этап 5).
