# ADR-0032: Tokens per second on one FPGA without losing determinism — the plan of stage 22

- Status: Proposed. Steps 0 to 2 are done (this ADR, the profile, the options); the owner
  chooses the options before any RTL is written.
- Date: 2026-12-16
- Stage: 22

## Context

- Measured on the card (session s4, ADR-0030): `stories15M` from the on-chip memory takes
  1,741,573 cycles per token, every token, equal to the cycle model: 6.966 ms, 143.5 tokens/s
  at 250 MHz. The build `n16t` closed timing with +0.013 ns.
- Measured in g1 (ADR-0031): an NVIDIA A10G at batch 1 in fp32 is 1.42 times faster per token.
- The owner's aim: 3 to 4 times the tokens per second on the same f2.6xlarge. What must stay:
  one number of cycles for every token, equal to the model, and every token bit-exact with
  the reference.

## Rule of the stage

Determinism before speed. An optimization is allowed only if the length of every instruction
still depends on the program and the shape of the model alone. Anything that makes a token's
time depend on the data (skipping zeros, early exit of the arg-max, walking only the filled
part of the context, a cache that can miss) is out.

## Steps

| step | what | done when |
|---|---|---|
| 0 | this ADR | — |
| 1 | profile of one token in the cycle model, no hardware | a table and a chart that add up to 1,741,573 cycles |
| 2 | the options, each as a run of the cycle model with a `whatif` switch (no RTL) | a table: cycles, timing risk, work. **Stop: the owner chooses.** |
| 3 | the chosen options: bit-exact model → cycle model → RTL → cocotb "RTL = model" → Vivado | timing met at 250 MHz, or a lower clock, said so, with tokens per second recomputed |
| 4 | F2 session s6 (limit $30, auto-stop) | stories15M bit-exact, one cycle count per token equal to the model; DDR4 for contrast; ResNet-18 and MNIST as controls; evidence with CloudTrail and receipts |
| 5 | the GPU comparison again with the g1 data | new tokens per second against the A10G, as they are |

## Step 1: where the cycles go (simulation)

`benchmarks/llm_speed.py` (`make llm-speed`) runs the cycle model the RTL is verified against
on the token program of the bundle that ran on the card, and sorts every cycle by the state
of the compute engine. Table and chart: [llm_speed.md](../../benchmarks/results/llm_speed.md).

| where | cycles | share |
|---|---:|---:|
| weights into the array, 16 beats per tile | 949,536 | 54.5 % |
| waiting for the DMA | 389,781 | 22.4 % |
| decoder set-up, 2 cycles per tile | 118,692 | 6.8 % |
| the transformer unit (attention 81,798; arg-max 53,344; the rest 45,280) | 180,422 | 10.4 % |
| instruction overhead and drains | 103,142 | 5.9 % |

What the profile says:

- **The multipliers are not the bottleneck.** The array takes an activation row in 59,616
  cycles, 3.4 % of the token. Generation has one activation row per layer (M = 1), so a
  16 × 16 tile is used for one cycle and then needs 256 new weights. They enter from the
  north edge, 16 per cycle: 16 cycles of loading for one cycle of computing.
- **The weight path is narrow twice.** The on-chip memory reads 512 bits per cycle; PULSAR's
  port takes 128, and the array 16 weights (64 bits of AF4) per cycle.
- **The double buffering of the program does not overlap.** The compiler loads step k + 1
  into the other half of the buffers while step k computes. But the fetch unit dispatches in
  program order and the compute queue holds 8 instructions, so the LOADs of step k + 1 reach
  the DMA when step k is 8 tiles from its end. 22.4 % of the token is that wait.

## Step 2: the options (the reorder is a simulation of today's RTL; the rest are estimates)

| | option | cycles per token | against today | timing risk at 250 MHz | work |
|---|---|---:|---:|---|---|
| A | compiler: the LOADs of step k + 1 before the GEMMs of step k | 1,353,362 | 1.29× | none: no RTL, the AFI of s4 runs it | small: compiler, golden check, a new bundle |
| B | A + no decoder set-up cycles per tile | 1,293,229 | 1.35× | low: control of the compute front | small RTL |
| C2 | A + B + two weight rows per cycle (128-bit port) | 846,322 | 2.06× | medium | array, decoder × 2 |
| C4 | A + B + four rows per cycle (256-bit port) | 610,350 | 2.85× | medium | as C8 |
| C8 | A + B + eight rows per cycle (512-bit port, the memory's own width) | 490,361 | 3.55× | medium to high | large: DMA, WBUF, decoder × 8, array, compiler, CL path |
| D | C8 + arg-max over 16 logits per cycle | 466,498 | 3.73× | low | small, in the transformer unit |
| E | D + a key / value row holds a whole head (48 bytes) | 429,634 | 4.05× | medium: 48-lane products | medium, in the transformer unit |
| — | N = 32 array (1,024 multipliers) with A, 256-bit port, by arithmetic | 745,223 | 2.34× | high: never built in Vivado | large: the transformer unit is written for 16 lanes |

- **32 × 32.** The DSPs are enough: 1,024 multipliers against 9,024 DSP48E2 on the VU47P (public
  figure, ADR-0021), and `n16t` uses 47 DSPs and about 94,000 LUTs in synthesis. The memory is
  enough too (a 256-bit port is half of its width). But the gain comes only from the wider
  north edge, 32 weights per cycle instead of 16; three quarters of the new multipliers would
  wait as today's do. C4 gives more with the 256 multipliers that exist.
- **Overlap of loading and computing** exists in the program and is lost in the dispatch
  order: option A.
- **Compiler.** A is the compiler option. Merging the steps of the output table four by
  four was tried in the model and was slower, so it is not proposed.
- **A wider memory-to-array bus** is C2 / C4 / C8. With C8 a tile costs about 4.6 cycles
  instead of 19, and the transformer unit becomes the larger half of what is left: hence D
  and E.
- **Timing.** The worst path of `n16t` is a 3.0 ns route from a register into an UltraRAM
  across the device, not logic. None of the options adds logic to that path, and all new
  stages can be registered at a fixed latency. But the slack is 13 ps and every rebuild
  moves the placement, so any new AFI may need a lower clock. Tokens per second at a lower
  clock, for C8 + D: 536 at 250 MHz, 429 at 200 MHz, 375 at 175 MHz; the A10G does 204.
- **Determinism.** In every option the cycles of a token are a function of the program
  alone; the cycle model gives one number per option.

## Recommendation (for the owner to decide)

1. **A now**, on the AFI that exists: 1.29× with no RTL and no timing risk, measurable in a
   short session.
2. **B + C8 + D** as the RTL work of step 3: 3.73× in the model, 2.6 times the A10G at 250 MHz.
3. **E** only if step 3 closes timing with room, for 4.05×.
4. Not N = 32.

## Risks

- The estimates of B to E are the cycle model with switches, not a design: the real pipeline
  of an eight-row weight path may add cycles per tile.
- C8 changes the weight path every network uses. ResNet-18 and MNIST must give their
  outputs and their own (new) cycle counts on the same build; INT8 tiles carry four weight
  rows in 512 bits, not eight.
- A new bundle and a new AFI mean new evidence; the s4 and s5 numbers stay as they are.

**Кратко (RU).** План этапа 22 и результаты шагов 0–2. Правило: детерминизм важнее скорости,
длина каждой команды зависит только от программы и формы модели. Профиль (симуляция,
потактовая модель, сумма равна 1 741 573): массив принимает строку активаций в 3,4 % тактов;
54,5 % токена уходит на подачу весов в массив по 16 в такт, 22,4 % — на ожидание DMA, потому
что команды раздаются по порядку и загрузка следующего шага начинается лишь в конце текущего.
Варианты (оценки, кроме A): A — перестановка команд в компиляторе, ×1,29 без RTL; C8 — тракт
весов шириной 512 бит, восемь строк весов за такт, с A и B ×3,55; с быстрым arg-max ×3,73;
с широкими строками KV ×4,05. Массив 32×32 по оценке даёт ×2,34: DSP хватает, но узкое место —
подача весов, а не число умножителей. Запас по таймингу 13 пс, поэтому новая сборка может
потребовать меньшей частоты; тогда токены в секунду пересчитываются честно. Реализация — после
выбора владельца.
