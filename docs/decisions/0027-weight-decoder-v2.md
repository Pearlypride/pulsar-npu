# ADR-0027: Weight decoder v2 — a 4-bit multiplier and a zero point per lane and tile group

- Status: Accepted
- Date: 2026-12-10
- Stage: 12

## Context

Stage 11 (ADR-0026, amendment) measured on SmolLM2-135M, weights only, 4 bits, GPTQ:
the format of ADR-0024 (a scale per output channel and a power-of-two shift per 16 × 16
tile) costs 1.51 × the float perplexity once the compiler stops clipping the row scale; an
integer multiplier 1 … 15 per tile gives 1.39 ×, an arbitrary scale per row and 128 inputs
1.37 ×, the GPTQ paper's grid (a scale and a zero point per row and 128 inputs) 1.25 ×. The
owner asked for the multiplier and the zero point in the hardware, both as build
parameters, the old modes unchanged.

## Decisions

1. **One new weight format code, `w_fmt = 7` ("affine").** A weight of output channel
   (lane) c is

       w = (code - z[c]) * m[c]      modulo 2**8

   with `code` unsigned, 4 bits, or 3 bits when `w_shift[2] = 1`; `m` a 4-bit unsigned
   multiplier, `z` a 4-bit zero point. The INT8 weight goes to the array as before; the
   per-channel scale of the real weight is the requantization multiplier the hardware
   already has. Formats 0 … 6 are unchanged.

2. **(m, z) per lane and group of G tiles, from the parameter row the decoder already
   loads.** One byte per lane, `m << 4 | z`. A PBUF row has 32 bits per lane, so it holds the
   bytes of four groups; `w_shift[1:0]` picks one. The row is PBUF row `p_addr + 3`, loaded
   in the two front cycles F_CB0 / F_CB1 before the burst exactly like a codebook table
   (ADR-0024): no new memory port, no new state. A tile of the affine format therefore
   costs the same two cycles as a codebook tile, and the timing still does not depend on
   any data.
   - A group is G consecutive tiles of a K loop (input channels first, then kernel
     positions); G is a compiler choice per layer. G = 1 is a byte per lane and tile, G = 8
     a byte per lane and 128 inputs (N = 16). Memory: 8 / (G · N) bits per weight.
   - Parameter set of an output block: `[P0, P1, P2, S_last, S_0, S_1, …]`. Only the last
     tile of a K loop (act = 1) reads the requantization rows P0..P2, so the last side row
     sits at offset 3 and every other tile points `p_addr` three rows before its own side
     row. No address arithmetic in the hardware.

3. **Build parameters** `W_AFF` (affine formats, needs `W_PACK`) and `W_ZP` (zero point,
   needs `W_AFF`). Without `W_ZP` the zero-point register does not exist and z is fixed at
   2**(b−1): a symmetric grid with a per-lane multiplier. `W_PACK = 0` builds are not
   touched (the decoder is not instantiated); `W_PACK = 1, W_AFF = 0` is decoder v1.

4. **Latency unchanged: 3 cycles** iss → array, every format. The multiplier is a 5 × 4-bit
   signed product per lane in the same pipeline stage as the shift and the table lookup.
   The cycle model needs no change beyond counting the parameter-row load of format 7
   (it already keys on `w_fmt[2]`).

5. **The compiler never relies on the wrap.** Codes are limited per element to the range
   where `(code − z) · m` fits INT8; padding positions hold `z` (decode to 0); padded
   lanes get m = 1, z = 2**(b−1).

6. **Quantizer** (`pulsar.wfmt.affine`): per lane and group the step comes from the
   group's min / max (no clipping; the stage-11 finding), the zero point from its minimum;
   the row scale s[c] is searched over `max_step / k`, k = 4 … 15, and m = round(step / s).
   GPTQ then chooses the codes on that grid (sequential Hessians for language models) and
   the row scale is refitted on the layer output.

7. **Row scale of the integer formats.** For language models the compiler no longer clips
   the row scale (`build.quantize(row_clip=False)` is the default). For CNNs the choice
   clipped / not clipped is made per format on held-out training images, like the bias
   correction.

## Measurements

Hardware (`make test-rtl`, `make latency-wfmt`, `make rtl-gptq`, `make synth-wfmt`):

- RTL = golden machine = cycle model on the v2 builds N = 8 (`W_AFF`) and N = 16 (`W_AFF`,
  `W_ZP`): every format of v1 and v2 with random side bytes (m = 0 and 15, z = 0 and 15
  included), compiled AF4 / AF3 / mixed networks, GPTQ networks with the cycles of the
  rounded ones.
- MNIST, 300 RTL runs each on the KV260 DDR model: AF4 + GPTQ 24,128 – 24,408 cycles, bound
  27,662; AF3 + GPTQ 25,096 – 25,381, bound 28,889; every run under its bound. AF4 costs the
  cycles of CB4 (both load a parameter row per tile).
- Real ResNet-18 layers with GPTQ weights on the RTL: AF4 `layer2.1/conv1` 465,706 cycles
  (bound 473,049), AF3 `layer3.0/conv1` 237,582 (bound 240,892), equal to the model.
- Logic (Yosys, xcup, estimates): v2 with multiplier and zero point is +787 LUT / +130 FF
  over v1 at N = 16 (+2,836 LUT, +10.4 % over no decoder) and +1,520 LUT / +258 FF at N = 32;
  no DSP. Multiplier only: +668 LUT at N = 16.
- `W_PACK = 0` and decoder-v1 images are byte-identical to stage 11 (compared on three
  networks at N = 16 / 32 and a mixed packed network).

Accuracy, ResNet-18, GPTQ, points against INT8 on Imagenette (calibration classes) /
Imagewoof (ten other classes):

| weights | of INT8 bytes | Imagenette | Imagewoof |
|---|---:|---:|---:|
| INT4, v1 | 50.0 % | +1.32 | −4.43 |
| AF4, G = 8 | 50.9 % | +0.08 | −0.97 |
| AF4, G = 1 | 56.3 % | +0.66 | −0.71 |
| INT3, v1 | 37.5 % | −0.59 | −11.33 |
| AF3, G = 8 | 38.4 % | −0.51 | −2.93 |

The decoder-v2 formats are the only ones that keep 4-bit accuracy outside the calibration
classes. Language models: `benchmarks/results/llm.md` (stage 12 section) and ADR-0026.

## Alternatives considered

- **A multiplier per tile in the instruction** (4 bits instead of the 3-bit `w_shift`):
  no free bits in the CONV word, and stage 11 measured it below a per-lane scale (1.39 ×
  against 1.37 × / 1.25 ×). A per-lane multiplier with all lanes equal is the same thing.
- **Side bytes in the WBUF tile stream** (one extra row per tile): +1 burst beat per tile
  and no sharing between tiles (0.5 bit per weight at N = 16 always).
- **Saturation instead of the wrap**: more logic per lane for a case the compiler excludes.
- **2-bit affine**: not added; 2-bit weights did not hold accuracy in stages 9 – 11.

## Consequences

- One PBUF row per four groups per output block. With G = 1 a 3 × 3 convolution of 512
  input channels needs 72 side rows per output block; the compiler refuses a layer whose
  parameter set does not fit half of PBUF (use a larger G).
- Every affine tile pays the 2-cycle parameter-row load (as codebook tiles do).
