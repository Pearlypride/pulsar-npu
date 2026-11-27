# ADR-0008: Requantization arithmetic

- Status: Accepted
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
