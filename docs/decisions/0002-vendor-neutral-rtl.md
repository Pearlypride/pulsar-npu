# ADR-0002: Vendor-neutral RTL — SV subset, reset style, memories

- Status: Accepted
- Date: 2026-11-27
- Stage: 0

## Context

The target board is not chosen; the RTL must synthesize unchanged on
AMD/Xilinx (Vivado), Lattice (Radiant, and Yosys/nextpnr for ECP5/Nexus/iCE40)
and be simulated by Verilator. These tools disagree on SystemVerilog coverage,
reset handling and how memories are inferred.

## Decisions and options considered

### 1. Language subset

- A. Full SV-2017 (interfaces, structs on ports) + `sv2v` for Yosys.
- B. Full SV + the `yosys-slang` frontend.
- C. **Conservative subset** that every tool reads natively: packages
  (parameters, typedefs, functions), `enum`, packed structs/arrays,
  `always_ff`/`always_comb`, `generate`. No interfaces, classes, unpacked
  structs on ports.

**Chosen: C.** The design is datapath-heavy with few bus bundles; interfaces
buy little and are the most common source of tool incompatibility. If Yosys'
native frontend falls short, B is the fallback (documented in `syn/`), not a
reason to widen the subset.

### 2. Reset

- A. Asynchronous active-low (`rst_ni`) — ASIC habit.
- B. **Synchronous active-high (`rst_i`)**.

**Chosen: B.** Xilinx DSP48 and BRAM output registers only support synchronous
resets; async resets block their inference and cost routing. Lattice
FFs support both. Datapath pipeline registers carry **no reset** (smaller
fanout, enables SRL/DSP packing); control and valid bits are always reset.
For an ASIC port the reset can be switched with one package parameter.

### 3. Memories

- A. Instantiate vendor primitives (RAMB36E1, DP16KD, ...) directly.
- B. **Behavioural wrappers** `pulsar_sram_sp` / `pulsar_sram_tdp` written in
  the inference templates that Vivado, Radiant and Yosys all recognise;
  optional vendor overrides under `fpga/<vendor>/` selected by filelist.

**Chosen: B.** Keeps `rtl/` portable and simulatable; overrides only if
inference proves insufficient on the chosen part.

### 4. Arithmetic

Multipliers are written as plain `*` on signed operands so tools map them to
DSP48 / MULT18X18D / MULT9X9 / SB_MAC16. INT8×INT8 may be packed two per DSP
on Xilinx later — an optimization, not a portability requirement.

## Consequences

- Every RTL file must pass Verible lint, Yosys `read_verilog -sv` and
  Verilator `--lint-only -Wall`. The first two are in CI from stage 0; the
  Verilator lint target is added together with the first RTL in stage 1.
- Resource numbers from Yosys are trend indicators; final numbers come from the
  vendor tool for the chosen board.
- Found while implementing (stages 2–3), now part of the subset: Yosys' native
  frontend rejects `import pkg::*` (in the module header and in the body) — use
  `pkg::NAME`; it cannot size 2-D packed arrays declared inside generate blocks — use
  flat vectors there; unpacked arrays on ports are avoided (packed arrays instead).
  The fallback (`yosys-slang`) was not needed.

---

## Кратко (RU)

Плата не выбрана, RTL должен без изменений синтезироваться в Vivado, Radiant и
Yosys и симулироваться в Verilator. Решения:

1. **Консервативное подмножество SV** (пакеты, enum, packed-структуры,
   `always_ff/always_comb`, generate; без interface/class/unpacked-структур на
   портах). Запасной вариант — фронтенд `yosys-slang`, а не расширение подмножества.
2. **Синхронный сброс с активной единицей (`rst_i`)**: DSP48 и выходные
   регистры BRAM у Xilinx поддерживают только синхронный сброс. Регистры
   конвейера тракта данных — без сброса; управляющие и valid — со сбросом.
3. **Память через поведенческие обёртки** `pulsar_sram_*` по шаблонам
   инференса всех трёх инструментов; вендорные примитивы — только как
   опциональная подмена в `fpga/<vendor>/`.
4. Умножители — обычный `*` над signed-операндами; упаковка двух INT8 в один
   DSP — будущая оптимизация.
