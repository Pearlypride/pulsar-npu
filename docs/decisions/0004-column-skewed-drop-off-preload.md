# ADR-0004: Column-skewed drop-off weight preload

- Status: Accepted (amends the preload path of [ADR-0003](0003-pe-weight-double-buffering.md))
- Date: 2026-11-28
- Stage: 2

## Context

The target workload is edge inference with batch 1. Fully-connected layers and
transformer projections then stream very few activation rows per weight tile
(M = 1 for a single token, M = sequence length for prefill). In a weight-stationary
array each tile of N×N weights is used for only M rows, so the tile period is set
by how fast the *next* tile can be loaded without disturbing the current one.

With the stage-1 preload (one shift chain per column, a global `w_shift`, reverse
row order) a PE's shadow register changes on every shift cycle. Tile T+1 could only
start loading once tile T's flip token reached PE(N−1, N−1), giving a period of
`max(M, 3N − 2)` (ADR-0003). At N = 16 and M = 1 that is 1 useful cycle in 46.

## Options

Steady-state tile period for back-to-back tiles of M rows:

| | scheme | period | extra cost per PE |
|---|---|---|---|
| A | broadcast shift chain (stage 1) | `max(M, 3N − 2)` | — |
| B | column-skewed shift chain: column c shifts c cycles later | `max(M, 2N − 1)` | — (skew lanes at the array edge) |
| C | **column-skewed drop-off**: separate transport register; each PE captures the *first* weight of a burst that reaches it, forwards the rest; `w_last` re-arms | `max(M, N)` | +1×IN_W transport FF, 3 control FF, ~5 LUT |

Why B only reaches `2N − 1`: in a shift chain the shadow registers *are* the
transport, so every row's shadow changes during the whole N-cycle load window;
column skew aligns the window with the diagonal flip wavefront but cannot shorten it.

Why C reaches `N`: a shadow register changes exactly once per burst. Value j of a
burst issued at cycle `b_j` is captured by row j of column c at `b_j + j + c`, while
tile i's flip reaches PE(j, c) at `t_i + j + c`. Both terms move with the same
diagonal, so the whole legality condition collapses to one rule per tile:

> **every beat of the burst for tile i is issued in cycles `[t_{i−1}, t_i − 1]`**

(`t_i` = cycle the flip row of tile i enters the array). With a gap-free burst this
is `e_i ≥ t_{i−1}` and `t_i ≥ e_i + N`, i.e. period `max(M, N)`. `N` is a hard floor
for any design that ingests N weights per cycle: a tile has N² weights.

## Decision

**C.** Implemented in `rtl/pe/pulsar_pe.sv` (transport + drop-off) and
`rtl/array/pulsar_systolic_array.sv` (column skew lanes). The golden model
(`sw/pulsar/golden/array.py`) checks the rule above on every cycle and flags
`overwrite` (shadow captured again before it was flipped in) and `stale_flip`
(flip without a newly captured weight); tests prove both detectors fire when a
schedule is shifted by one cycle and stay silent on legal schedules.

Bursts must have exactly N beats (pad short K tiles with zero rows); rows are sent
in natural order (row 0 first), which also removes the reverse-order rule of ADR-0003.

## Utilization: before / after

Steady-state values are **analytical** (`M / period`). "Measured" values are
**measured in RTL simulation** (Verilator, `sim/array/test_array.py::back_to_back_util`):
16 back-to-back random tiles, from the first weight beat to the last result row,
so they include the initial N-cycle preload and the `2N − 1` drain; every result
row was checked bit-exactly against NumPy.

**N = 16** (default array)

| M | A: broadcast (stage 1) | B: column-skew only | C: drop-off, steady | C: drop-off, measured |
|---:|---:|---:|---:|---:|
| 1  | 2.2 % | 3.2 % | 6.3 %  | 5.6 %  |
| 4  | 8.7 % | 12.9 % | 25.0 % | 22.1 % |
| 16 | 34.8 % | 51.6 % | 100 % | 84.8 % |
| 64 | 100 % | 100 % | 100 % | 95.7 % |

**N = 12** (fits ECP5-85F / Arty A7-100T)

| M | A | B | C steady | C measured |
|---:|---:|---:|---:|---:|
| 1  | 2.9 % | 4.3 % | 8.3 %  | 7.4 %  |
| 4  | 11.8 % | 17.4 % | 33.3 % | 29.4 % |
| 16 | 47.1 % | 69.6 % | 100 % | 88.3 % |
| 64 | 100 % | 100 % | 100 % | 96.8 % |

**N = 8**

| M | A | B | C steady | C measured |
|---:|---:|---:|---:|---:|
| 1  | 4.5 % | 6.7 % | 12.5 % | 11.2 % |
| 4  | 18.2 % | 26.7 % | 50.0 % | 43.8 % |
| 16 | 72.7 % | 100 % | 100 % | 92.1 % |
| 64 | 100 % | 100 % | 100 % | 97.9 % |

Gain of C over A at N = 16: ×2.9 for every M < 3N − 2 (here M ∈ {1, 4, 16}); none for
M ≥ 3N − 2 = 46.

## Cost

Per PE (Yosys estimate, IN_W = 8, ACC_W = 32): xc7 17 → 22 LUT, 26 → 37 FF;
ECP5 17 → 21 LUT4, 58 → 69 FF. At N = 16: about +1.3 k LUT and +2.8 k FF
(≈ 2 % of the FFs of an XC7A100T). The weight skew lanes add `N(N−1)/2 × IN_W`
datapath bits (mapped to SRL16E on Xilinx) plus `N(N−1)` control FFs.

## Consequences and limits

- **Batch 1 is still weight-ingest bound.** At M = 1 the array does one useful row
  per N cycles: 6.3 % at N = 16, 12.5 % at N = 8. This is inherent to a
  weight-stationary array fed N weights per cycle; going further needs either more
  rows per tile (batching tokens, prefill, convolution) or a wider weight ingest
  (two rows per beat halves the period at the cost of a second transport chain),
  or a GEMV-oriented mode. These are candidates for a later ADR once stage 5 shows
  whether DRAM bandwidth, rather than the array, is the real batch-1 limit (at M = 1
  the array consumes N bytes of weights per cycle).
- Smaller arrays are relatively better at small M (N = 8: 2× the utilization of
  N = 16 at M ≤ 8), which matters for the cheap boards (N = 12 is the largest that
  fits Arty A7-100T / ECP5-85F, see the synthesis report).
- The controller (stage 3) must implement the single scheduling rule above;
  `pulsar.golden.array.build_schedule` is its executable reference.

---

## Кратко (RU)

Целевой сценарий — edge-инференс с батчем 1: у FC-слоёв и трансформеров на тайл весов
приходится мало строк активаций (M = 1 для одного токена). Схема предзагрузки этапа 1
(общий сдвиг по столбцам) давала период тайла `max(M, 3N − 2)` — при N = 16, M = 1
это 2,2 % утилизации.

Варианты: (A) общий сдвиг — `max(M, 3N−2)`; (B) сдвиг с задержкой по столбцам —
`max(M, 2N−1)`: теневые регистры остаются транспортом и меняются всё окно загрузки;
(C) **сдвиг с задержкой по столбцам + drop-off**: отдельный транспортный регистр,
каждый PE забирает *первое* дошедшее значение пакета, `w_last` взводит его заново —
`max(M, N)`. N — нижняя граница при подаче N весов за такт.

**Выбрано C.** Правило для контроллера одно: все такты пакета весов тайла i лежат в
`[t_{i−1}, t_i − 1]`. Golden-модель проверяет его каждый такт (детекторы `overwrite`
и `stale_flip`, тесты доказывают, что они срабатывают при сдвиге на 1 такт).

Утилизация при N = 16 (аналитика → измерено в RTL на 16 тайлах): M = 1: 2,2 % → 6,3 %
(изм. 5,6 %); M = 4: 8,7 % → 25 % (22,1 %); M = 16: 34,8 % → 100 % (84,8 %);
M = 64: 100 % (95,7 %). Таблицы для N = 8 и 12 — выше.

Цена: +5 LUT и +11 FF на PE (xc7), около +1,3 k LUT и +2,8 k FF при N = 16.
Ограничение: при M = 1 массив всё равно упирается в подачу весов (6,3 % при N = 16);
дальше — батчинг токенов, двойная ширина подачи весов или режим GEMV, решение после
этапа 5, когда станет ясно, не упирается ли батч 1 раньше в пропускную способность DRAM.
