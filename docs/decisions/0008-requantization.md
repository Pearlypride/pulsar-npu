# ADR-0008: Requantization arithmetic

- Status: Accepted; option E implemented in [ADR-0013](0013-shared-requantization.md)
- Date: 2026-11-28
- Stage: 3

## Context

Every output channel needs `y = clamp(round((acc + bias)·scale) + zp_out)` with a real
`scale = s_a·s_w / s_y` (per channel for per-channel weights). ONNX Runtime evaluates
this in float32 with round-half-to-even. Hardware needs integers, and the result must
be bit-exact with our golden model; agreement with ONNX Runtime is measured in stage 4.

## Options

| | multiplier | rounding | cost per lane (xc7) |
|---|---|---|---|
| A | float32 multiply | half-even | FP unit — too large |
| B | 32-bit fixed point (gemmlowp / TFLite style, saturating doubling high mul) | half-away | ~4 DSP48E1 + extra logic |
| C | **24-bit unsigned multiplier + shift 0..63** | **half up** (add 2^(shift−1), arithmetic shift) | ~4 DSP48E1 (32×25 product) |
| D | 16-bit multiplier | half up | 2 DSP48E1, precision 2^-16 |

## Decision

**C.** `s = wrap32(acc + bias)`, `p = s·mult` (exact, 57 bits),
`r = (p + 2^(shift−1)) >> shift`, `y = clamp(r + zp, −128, 127)`, then ReLU
(`max(y, zp)`) or a 256-entry LUT (GELU and other INT8→INT8 functions).
`mult` is normalized to `[2^23, 2^24)` by the compiler (`quantize_multiplier`): the
same precision as a float32 mantissa, so the only systematic difference to ONNX Runtime
is the tie-breaking rule on exact halves (and float32 rounding of the scale product);
stage 4 reports the mismatch rate on real models instead of assuming it is zero.

The adder is wrap-around (like the accumulator), the shifter is 65 bits wide so that
`shift = 63` with its rounding constant is exact.
Scales below ~2^-40 (seen in ResNet-18: a channel with near-zero weights, scale
3.5·10^-14) would need `shift > 63`; the compiler then uses `shift = 63` and a
denormalized multiplier `round(scale·2^63)` — the result is 0 + zp either way.

## Option E (deferred to stage 5): one time-multiplexed requantization unit

Measured on ECP5 with Yosys (stage 4): `DSP = N² (array) + 4N (requantization,
4 MULT18X18D per lane) + 2`. The 4N term decides the small boards:

| board | MULT18X18D | max N today (4N lanes) | max N with L = 1 shared lane |
|---|---|---|---|
| Colorlight 5A-75B (LFE5U-25F) | 28 | **2** (N = 4 needs 34) | **4** (16 + 4 + 2 = 22) |
| Colorlight i9 (LFE5U-45F) | 72 | **6** (N = 8 needs 98) | **8** (64 + 4 + 2 = 70, 97 %) |

Idea: the array produces a result row only for the last K tile of each output tile, so
the post-processing rate needed is far below one row per cycle. A unit with L lanes
(L < N) would post-process the finished ACC bank while the array already works on the
next tile (ACC is double-buffered by the program anyway).

Estimate (not implemented): requantization work per output tile is `M·N/L` cycles,
compute is `K_t·max(M, N)` cycles (`K_t` = K tiles). It is hidden when
`N/L ≤ K_t` (for M ≥ N):
- 3×3 conv: `K_t = 9·CB ≥ 9` → L = 1 hides it for every N ≤ 9;
- FC layer (M = 1): `N/L ≤ K_t·N` always → hidden;
- 1×1 conv with `C_in ≤ N` (`K_t = 1`): slowdown up to `N/L` on that layer (×4 at N = 4).
Cost: a second ACC read port (≈ one more copy of ACC: +8 DP16KD at N = 4) and a small
sequencer; the 2 auxiliary multipliers (address products) can become counters.
Decision deferred to stage 5 together with the 16-bit multiplier (option D).

## Consequences

- Cost (Yosys, xc7, N = 16): the post-processing multipliers take 66 DSP48E1 on top of
  the array's 256. Option D (16-bit multiplier) would halve that; candidate for stage 5
  together with INT8 DSP packing if the DSP budget becomes binding (Arty A7-100T).
- Per-lane shift requires a 65-bit barrel shifter per lane (LUT cost visible in the
  synthesis report); a per-tensor shift would remove it.
- Bit-exact reference: `sw/pulsar/golden/postproc.py`, tested exhaustively on corners
  (shift 0/63, mult 0/max, INT32 extremes, saturation, ReLU at zp) in `sim/post`.

---

## Кратко (RU)

Реквантизация `y = clamp(round((acc + bias)·scale) + zp)`. Варианты: float32 (дорого),
32-битная фиксированная точка в стиле gemmlowp, **24-битный множитель + сдвиг 0..63 с
округлением половины вверх** (выбрано), 16-битный множитель (дешевле, точность 2^-16).

Множитель нормирован в `[2^23, 2^24)` — точность как у мантиссы float32; единственное
систематическое отличие от ONNX Runtime — правило округления ровных половин, долю
расхождений измерим на этапе 4. Цена при N = 16: 66 DSP48E1 сверх 256 в массиве;
16-битный множитель — кандидат на этап 5 вместе с упаковкой INT8 в DSP.
