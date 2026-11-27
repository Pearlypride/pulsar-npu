# ADR-0014: How Fmax, TOPS and TOPS/W are estimated (stage 5)

- Status: Accepted
- Date: 2026-11-28
- Stage: 5

## Context

Stage 5 must report Fmax and power for the KV260 and derive TOPS and TOPS/W, labelled as
estimates. Constraints: no Vivado / XPE in the flow yet (no open-source P&R or power
model for UltraScale+), and the project rule "measured or explicitly an estimate".

## Decisions

1. **Fmax**
   - ECP5: real place & route with nextpnr (`syn/run_nextpnr.py`, out-of-context). This
     is a *measurement by the tool's timing model*, for the Colorlight i9 configuration.
   - KV260: **not measured**. Results are given for assumed clocks (150 / 250 / 300 MHz).
     The ECP5 result shows that the current RTL has long *control* paths (queue head →
     decode → multiplier → compare), so the assumed KV260 clocks need timing closure in
     Vivado before they can be trusted (stage 6).
2. **TOPS** = 2 · useful MACs / time, time = predicted cycles (DDR model) / assumed clock.
3. **Energy / TOPS/W** — activity-based (`pulsar.perf.energy`): exact event counts of the
   compiled program (MACs, scratchpad row accesses by width, DRAM bytes) times published
   per-event energies (Horowitz, ISSCC 2014, 45 nm), on-chip part multiplied by the
   FPGA/ASIC dynamic-power gap (Kuon & Rose, IEEE TCAD 2007: 7.1× with hard blocks,
   14× soft logic). Two cases bracket the result (optimistic / pessimistic). No node
   scaling to 16 nm (pessimistic for UltraScale+); static, PS and board power excluded.

## Results (see benchmarks/results/efficiency.md)

- ECP5-45F, i9 configuration (N = 8, one requantization lane), nextpnr P&R: the design
  fits (MULT18X18D 71 / 72, DP16KD 29 / 108, LUT4 11 115 / 43 848). Fmax **40.9 MHz**
  first; limiting path compute-queue head (LUTRAM read) → decode → MULT18X18D → 24-bit
  compare → pop. After registering the ACT row count (no cycle changes): **46.8 MHz**,
  now limited by the post-processing multiply (parameter mux by group → 32×24 product
  over 4 MULT18X18D + carry chains in one stage). Next step: a second pipeline stage
  in the multiply (+1 cycle of post-processing latency), stage 6.
- KV260, N = 16: peak 0.128 TOPS at an assumed 250 MHz; ResNet-18 convolutions
  0.091 effective TOPS (DDR model); estimated dynamic efficiency 0.05 – 0.15 TOPS/W.
- Insight from the event counts: most on-chip energy is the INT32 accumulator
  read-modify-write per K tile, not the multiplies — the first energy optimization
  target (accumulate across K tiles inside the array or keep partial sums in registers).

## Consequences

- Stage 6 replaces these estimates with Vivado timing/power reports and a measured board
  power (watt-meter), and must close timing on the control paths first.

---

## Кратко (RU)

Fmax для ECP5 — настоящий P&R в nextpnr (конфигурация Colorlight i9, проект размещается:
71/72 DSP): **40,9 МГц** до исправления критического пути, **46,8 МГц** после; дальше
ограничивает умножение в постобработке (этап 6 — ещё одна ступень конвейера). Для KV260 Fmax **не измерена** (нет
открытого P&R для UltraScale+): результаты даны для предполагаемых частот 150/250/300 МГц.
Энергия — оценка по активности: точные счётчики событий × опубликованные энергии на
событие (Horowitz 2014, 45 нм) × разрыв ПЛИС/ASIC (Kuon & Rose 2007); только динамическая.
KV260, N = 16: пик 0,128 TOPS при 250 МГц, свёртки ResNet-18 — 0,091 TOPS, 0,05–0,15 TOPS/W
(оценка). Больше всего энергии уходит на чтение-запись аккумуляторов INT32, а не на умножения.
