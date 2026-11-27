# ADR-0013: Time-multiplexed requantization (`RQ_LANES`) and width tiling

- Status: Accepted (implements option E of [ADR-0008](0008-requantization.md))
- Date: 2026-11-28
- Stage: 5

## Context

On the cheap ECP5 boards the 4 multipliers per output channel of the requantization
decide the maximum array size (ADR-0008: N = 2 on Colorlight 5A-75B, N = 6 on i9).
Goal for stage 5: the whole MNIST-CNN on the Colorlight i9 configuration with N = 8.

## Decision

`RQ_LANES` (RTL parameter, `PulsarConfig.rq_lanes`): number of post-processing lanes.
`RQ_LANES = N` keeps the per-channel unit of stage 3 (same timing to the cycle).
`RQ_LANES < N`:
- act rows are written into a requantization buffer (RQB, an ACC-sized SRAM) and their
  address into a FIFO, the array never stalls;
- a small engine reads one row and feeds it to the shared unit group by group
  (N / RQ_LANES cycles per row); the group index travels down the pipeline and selects
  the channels' parameters; OBUF is written per group (byte-lane enables);
- the next parameter load waits until the engine is idle (it uses the parameters).

Width tiling (compiler): when a band of full-width input rows does not fit half of ABUF,
output tiles are also split by columns with a (kw − 1)-column input halo. Needed for
MNIST and ResNet-18 on small buffers.

## Cost / benefit (measured: Yosys ECP5 resources; cycles predicted by the cycle-exact
model, which was checked against RTL for RQ_LANES = N and RQ_LANES = 1)

Colorlight i9 configuration (N = 8, AXI 64, WBUF 512, ABUF 2048, ACC 256 rows):

| RQ_LANES | MULT18X18D | LUT4 | fits LFE5U-45F (72 DSP) | MNIST cycles (ideal memory) | vs separate |
|---:|---:|---:|---|---:|---:|
| 8 (separate) | 99 | 11 557 | no (138 %) | 59 096 | — |
| 4 | — | — | — | 61 498 | +4.1 % |
| 2 | 75 | 6 640 | no (104 %) | 66 526 | +12.6 % |
| **1** | **71** | **5 286** | **yes (99 %)** | **76 726** | **+29.8 %** |

Colorlight 5A-75B (N = 4, small buffers): 35 → **23 DSP** with one lane, fits LFE5U-25F (82 %).

MNIST runs completely on the i9 configuration in RTL (predicted = measured). The
slowdown comes from layers where requantization cannot hide behind compute — few K
tiles per output tile (the first conv with 1 input channel, the FC layers' last tiles),
where the next act instruction waits for the engine.

## Consequences

- One parameter trades DSPs/LUTs for latency; KV260 keeps `RQ_LANES = N`.
- RQB doubles the accumulator storage in shared mode (BRAM 20 → 29 blocks on i9).

---

## Кратко (RU)

Параметр `RQ_LANES`: при `RQ_LANES = N` всё как раньше; при меньшем значении строки для
постобработки складываются в отдельный буфер, а общий блок с `RQ_LANES` линиями
обрабатывает их по группам каналов (N/RQ_LANES тактов на строку), не останавливая массив.
Плюс тайлинг по ширине в компиляторе. Итог: на Colorlight i9 при N = 8 с одной линией —
71 из 72 DSP (влезает), MNIST целиком в RTL за 76 726 тактов против 59 096 с отдельной
реквантизацией (+29,8 %); на Colorlight 5A-75B при N = 4 — 23 из 28 DSP.
