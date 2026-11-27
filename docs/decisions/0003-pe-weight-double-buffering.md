# ADR-0003: PE weight double-buffering with a flip token

- Status: Accepted; preload path amended by [ADR-0004](0004-column-skewed-drop-off-preload.md)
  (the shift chain and the `M ≥ 3N − 2` rule below are superseded; the flip token stays)
- Date: 2026-11-27
- Stage: 1

## Context

In a weight-stationary array every PE holds one weight of the current N×N
tile. Loading a new tile takes N cycles (weights shift down the columns). If
compute stops during that time, utilization for a tile of M streamed rows is
at most `M / (M + N)` on top of the fill/drain loss — e.g. ≤ 75 % at M = 3N.
Activations enter row r with a skew of r cycles, so PE(r, c) sees the first
activation of a tile at `t0 + r + c`: there is no single cycle at which the
whole array can switch weights.

## Options

### A. Single weight register, stall during preload
+ Smallest PE (one 8-bit register). − Preload never overlaps compute.

### B. Shadow register + global `swap` signal
+ Overlaps preload with compute. − A global swap is wrong for a skewed
wavefront: the swap would have to be delayed per PE by `r + c` cycles, i.e. a
diagonal delay network outside the PEs; high-fanout control net.

### C. Shadow register + flip token travelling with the activation (chosen)
The activation stream carries a 1-bit `a_flip` flag on the first row of a new
tile. A PE that receives `a_valid & a_flip` copies shadow → active **and uses
the shadow value for that same activation**. The token is registered and
forwarded east with the activation, so the swap follows the wavefront exactly.
+ Overlaps preload with compute; purely local control, no global swap net;
the array needs no extra delay logic. − One extra 8-bit register, an 8-bit
2:1 mux before the multiplier, one flag FF per PE.

## Decision

**C.** Per PE: `w_shadow_q` (shift chain north → south, enabled by
`w_shift_i`), `w_active_q`, flip token alongside `a_valid`. The multiplier
takes `flip ? w_shadow_q : w_active_q`.

Related PE choices made at the same time:

- **Single-cycle MAC** (`psum_o <= psum_i + a·w`, no product register). On
  Xilinx Yosys packs it into one DSP48E1 with the accumulator in the P register;
  on ECP5 the multiplier maps to MULT18X18D and the adder to CCU2C carry
  logic; on Nexus to MULTADDSUB18X18. A product register (DSP MREG) for higher
  Fmax can be added later as a parameter; it changes the array skew and is
  therefore a separate decision.
- **Gate the activation, not the product**: `a_eff = a_valid ? a : 0` (8 LUTs)
  keeps the DSP inference intact; an invalid cycle passes `psum_i` through.
- **Accumulator wraps** modulo `2**ACC_W` (no saturation): see the overflow
  bound in `architecture.md` §3.

## Consequences

- Preload order: after N shift cycles PE row r holds the value injected at
  shift N−1−r, so the feeder injects weight rows in **reverse** order.
- Timing rule for the controller (array level): if the flip token of tile T
  enters PE(0,0) at `t0`, it reaches PE(N−1,N−1) at `t0 + 2(N−1)`. Shadow
  registers may be overwritten only from then on, so preload of tile T+1 may
  start at `s ≥ t0 + 2(N−1)` and tile T+1 may start at `≥ s + N`. Full overlap
  therefore needs `M ≥ 3N − 2` rows per tile (46 at N = 16); smaller M stalls.
  Stage 2 may reduce this with a column-skewed `w_shift` (not needed for
  correctness).
- PE cost (Yosys, IN_W = 8, ACC_W = 32): 1 DSP, 17 LUT, 26–58 FF depending on
  whether the target absorbs the accumulator register into the DSP.

---

## Кратко (RU)

Загрузка нового тайла весов занимает N тактов; без перекрытия с вычислениями
утилизация падает. Из-за перекоса активаций PE(r, c) переходит на новый тайл в
такт `t0 + r + c`, поэтому глобального момента переключения нет.

Варианты: (A) один регистр и простой на время загрузки; (B) теневой регистр и
глобальный `swap` — требует диагональной сети задержек; (C) **теневой регистр и
токен `flip`, который идёт вместе с активацией** — PE, получивший
`a_valid & a_flip`, копирует shadow → active и сразу использует новый вес.

**Выбрано C**: локальное управление, без глобальных сигналов, цена — 8-битный
регистр, мультиплексор и один флаг на PE. Заодно: MAC за один такт (в Xilinx
целиком ложится в DSP48E1), гейтирование активации, а не произведения;
аккумулятор переполняется по модулю `2**ACC_W`.

Последствия: веса подаются в обратном порядке строк; загрузку тайла T+1 можно
начинать не раньше `t0 + 2(N−1)`, полное перекрытие требует `M ≥ 3N − 2`
строк на тайл (46 при N = 16). На этапе 2 это можно улучшить сдвигом `w_shift`
с перекосом по столбцам.
