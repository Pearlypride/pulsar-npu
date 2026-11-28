# ADR-0016: DDR3 on the QMTECH board (phase B): LiteDRAM plan and timing model

- Status: Superseded by [ADR-0018](0018-qmtech-ddr3-litedram.md) (stage 7: implemented in simulation; the 100 MHz / 24-cycle assumptions below were replaced by measured values)
- Date: 2026-11-28
- Stage: 6

## Context

Phase A (ADR-0015) keeps the whole network in 320 KiB of block RAM. That is enough
for MNIST (284 KB) but not for anything larger, and v2 (small INT4 LLMs) needs the
board's 256 MB DDR3. Stage 6 asked for DDR3 through LiteDRAM, or a plan + ADR if
there was no time; the board has not arrived yet, so the DDR3 controller cannot be
brought up or calibrated anyway. This ADR is the plan.

## Facts (official ChinaQMTECH material)

- One Micron MT41K128M16JT-125:K (2 Gb DDR3L, x16, 8 banks, 14 row address bits,
  2 KiB pages), user manual 2.2.8; pins in the vendor's `DDR3.ucf`: all 47 signals
  (`ddr3_addr[0..13]`, `ba[0..2]`, `dq[0..15]`, 2 × DQS / DM, `ck`, `odt`, `cke`,
  `ras/cas/we_n`, `reset_n`) are in **bank 16** (checked against prjxray-db
  `package_pins.csv`).
- **Discrepancy to resolve on the board:** the vendor UCF uses `SSTL135` /
  `DIFF_SSTL135` (1.35 V), the DDR3 page of the user manual shows the memory's
  VDD / VDDQ on `1V35`, but the core-board schematic connects VCCO_16 (A21, B18, C25,
  D22, E19, F16) to a rail named `1V5`, and the manual's power sequence says 1.5 V.
  The FPGA IO standard must match the bank voltage: **measure VCCO of bank 16 before
  choosing SSTL15 or SSTL135.**

## Decision (plan)

1. **Controller: LiteDRAM** (BSD-2, Python-generated Verilog) with the 7-series PHY
   (`A7DDRPHY`, ISERDESE2 / OSERDESE2 / IDELAYE2), 4:1 ratio, DDR3-800 at a 100 MHz
   system clock: 16 bit × 800 MT/s = 1.6 GB/s = exactly one 128-bit beat per cycle at
   100 MHz, matching PULSAR's AXI width. The core is generated standalone
   (`litedram_gen` with a YAML for this board) and wrapped by an AXI4 port
   (`LiteDRAMAXI2Native`); PULSAR keeps its 1-bit IDs and in-order DMA.
2. **Toolchain risk:** the PHY needs IDELAYCTRL, IDELAYE2, ISERDESE2, OSERDESE2 and an
   MMCM/PLL with several phases in openXC7. Before any PULSAR integration, a
   LiteX + LiteDRAM memtest SoC for this board is built with openXC7 and run on the
   board. If one of these primitives is not supported, fall back to a slower PHY
   configuration or keep phase A and record it here.
3. **Determinism on DDR3:** LiteDRAM is not cycle-deterministic in absolute terms
   (refresh timer phase, bank state, calibration), exactly like the KV260 DDR. We keep
   the method of ADR-0012: `MemTiming` model + exhaustive bound over refresh phases.
   The model parameters are **calibrated on the board**: with PULSAR's exact counters,
   a GEMV sweep (sequential reads) gives the read latency, a strided sweep the row-miss
   penalty, back-to-back runs the refresh behaviour; then the bound is checked on every
   run (`measured ≤ bound`).
4. Initial model, `pulsar.perf.axi_mem.QMTECH_DDR3` (100 MHz):

   | parameter | value | source |
   |---|---:|---|
   | tREFI | 780 cycles (7.8 µs) | MT41K128M16 datasheet |
   | tRFC | 16 cycles (160 ns, 2 Gb) | datasheet |
   | row miss (tRP + tRCD) | 3 cycles (27.5 ns, -125 grade) | datasheet |
   | banks / row size | 8 / 2 KiB | datasheet |
   | read latency | 24 cycles | **assumption** (LiteDRAM + PHY, to calibrate) |
   | write response | 12 cycles | **assumption** |

5. Compiler: no change — DDR regions use the default 4 KiB alignment (the 256-byte
   alignment of phase A only saves block RAM).

## Predicted consequence (model, not measured)

MNIST, cycles predicted by the cycle-exact model (board configurations of ADR-0015):

| memory | N = 8 (default bitstream) | N = 12, 4 requant lanes |
|---|---:|---:|
| phase A: block RAM (RD_LAT = 2) — what the board runs now | 58 372 | 50 191 |
| phase B: `QMTECH_DDR3` without DDR effects | 61 430 | 51 968 |
| phase B: guaranteed bound (exhaustive over 780 refresh phases, all-miss) | 62 530 | 52 653 |

MNIST is compute-bound with these arrays, so DDR3 costs ~4–7 % in this model; the
latency assumptions dominate the uncertainty until they are calibrated.

## Steps when the board is here

1. Phase A bring-up (docs/board-bringup.md).
2. Measure the DDR bank VCCO; LiteX memtest SoC with openXC7 on this board.
3. Generate the standalone LiteDRAM core, wrap it as `fpga/qmtech_xc7a100t/
   pulsar_qmtech_ddr3_top.sv` (same loader, memory = LiteDRAM), simulate with
   LiteDRAM's DDR3 model.
4. Calibrate `QMTECH_DDR3` with PULSAR's counters; check `measured ≤ bound` on
   1000 MNIST runs as on the KV260 model (ADR-0012).

---

## Кратко (RU)

Фаза B (DDR3) в этапе 6 — только план: платы ещё нет, а контроллер DDR без платы не
откалибровать. План: LiteDRAM (DDR3-800, 4:1, 100 МГц системной частоты — ровно одно
128-битное слово за такт), AXI-порт LiteDRAM, сначала отдельный тест памяти LiteX на
openXC7 (риск: поддержка IDELAY/ISERDES/OSERDES в openXC7). Модель `QMTECH_DDR3`:
регенерация, промахи строк, банки — по даташиту MT41K128M16; задержка чтения 24 и записи
12 тактов — **допущения**, их откалибруем по точным счётчикам PULSAR на плате. Прогноз
модели для MNIST (N = 8): 61 430 тактов без эффектов DDR и гарантированная граница 62 530
против 58 372 в фазе A. Найдено расхождение: в UCF от производителя стоит SSTL135 (1,35 В), а на
схеме питание банка 16 (VCCO_16, к нему подключена вся DDR3) подписано 1V5, а в руководстве
у самой памяти — 1V35. Перед фазой B нужно измерить напряжение мультиметром.
