# ADR-0005: Skew and de-skew inside the array

- Status: Accepted
- Date: 2026-11-28
- Stage: 2

## Context

A systolic array needs its inputs skewed (activation row r delayed by r cycles,
weight column c by c cycles) and produces outputs skewed by column (column c
finishes c cycles after column 0). Somebody has to insert and remove these skews:
the array itself, the memories around it, or the controller.

## Options

### A. Skew and de-skew inside the array (chosen)
The array accepts and returns whole aligned rows; latency is a constant `2N − 1`.
+ Simplest interface for the scratchpads, accumulator and controller; one place to
verify; schedule rule (ADR-0004) is stated in array-input cycles.
− Delay lines: input `N(N−1)/2 × IN_W` bits for activations and as many for weights,
output `N(N−1)/2 × ACC_W` bits. They have no reset, so Xilinx maps them to SRL16E:
Yosys reports 611 SRL16E for the whole array at N = 16 on xc7 (≈ 1 % of an
XC7A100T's LUTs). On ECP5 (no SRL inference in Yosys) they are flip-flops.

### B. De-skew in the accumulator write path
Write column c of the result to a column-banked accumulator c cycles later, delaying
the *address* instead of the data.
+ Saves the ACC_W-wide output delay lines (address is ~10 bits).
− Requires a column-banked accumulator with per-column write timing — a stage-3
design decision we should not force now; latency differs per column, every consumer
of array output has to know it.

### C. Expose the skewed interface; the controller/scratchpad generates skewed reads
+ No delay lines at all if the scratchpad is banked per row/column.
− Spreads the systolic timing over the whole design; harder to test and to change N.

## Decision

**A.** Generic `pulsar_delay` lanes at the array edges, reset only on the valid/flag
lanes. Revisit B in stage 3 if the accumulator ends up column-banked anyway and the
ECP5 flip-flop budget becomes the binding resource.

## Consequences

- `pulsar_systolic_array` interface: aligned `w_row_i`, `a_row_i`, `out_row_o`;
  `out_valid_o` / `out_flip_o` mark rows; fixed latency `2N − 1`.
- The skew lanes are part of the array's resource numbers in the synthesis report.

---

## Кратко (RU)

Систолическому массиву нужен перекос входов (строка активаций r задержана на r тактов,
столбец весов c — на c) и выравнивание выходов по столбцам. Варианты: (A) всё внутри
массива — выровненные строки на входе и выходе, постоянная задержка `2N − 1`;
(B) выравнивание при записи в банкованный по столбцам буфер аккумуляторов (задерживается
адрес, а не данные); (C) отдать перекос наружу контроллеру и scratchpad.

**Выбрано A**: простейший интерфейс и одна точка верификации. Цена — линии задержки без
сброса, на Xilinx они ложатся в SRL16E (611 штук при N = 16, ≈ 1 % LUT XC7A100T), на
ECP5 — триггеры. К варианту B вернёмся на этапе 3, если буфер аккумуляторов всё равно
окажется банкованным по столбцам и на ECP5 будут поджимать триггеры.
