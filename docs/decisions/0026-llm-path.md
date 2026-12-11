# ADR-0026: The way to a transformer / LLM — what GPTQ and the packed weights already cover and what the hardware lacks

- Status: Proposed. The analysis below is of stage 10 (nothing measured); the amendment of
  stage 11 at the end replaces its estimates with software measurements where it says so.
  No transformer hardware exists.
- Date: 2026-12-03
- Stage: 10

## Context

Stage 9 gave PULSAR weights below 8 bits, stage 10 gave the compiler GPTQ (ADR-0025).
Both were built on convolutional networks. The owner's next target class is a small
transformer language model. This ADR records, before any hardware is designed, how the
existing path maps onto a decoder-only transformer and where it stops.

Every number below is an **estimate** from layer shapes and bytes per beat. No
transformer has been compiled, simulated or measured.

## What a decoder block needs, operation by operation

| operation | operands | on PULSAR today | weights from GPTQ |
|---|---|---|---|
| Q / K / V / output projections of attention | activation × static weight | GEMM, as is | yes: the case GPTQ was made for |
| MLP `fc1`, `fc2` | activation × static weight | GEMM, as is | yes |
| `lm_head` (d_model × vocabulary) | activation × static weight | GEMM, as is; only the arg-max / top-k of the output is needed | yes; usually tied to the embedding, then it must be one table for both |
| token + position embedding | table lookup by token id | **missing**: every `LOAD` address is fixed in the program | no Hessian (a lookup is not a product): rounding or a per-row codebook |
| attention scores `Q · Kᵀ`, mixing `P · V` | activation × activation | **missing as a direct path**: the array is weight-stationary, its "weights" come from WBUF. Today K would have to go `STORE` → DRAM → `LOAD` into WBUF | none (no static weights) |
| softmax over the scores | exp, row sum, division | **missing**: post-processing has ReLU and a 256-entry table (used for GELU), no row normalization | — |
| LayerNorm / RMSNorm | mean, variance, 1/sqrt per token | **missing** | the gain / bias fold into the next linear layer where the graph allows |
| GELU / SiLU | per-element function | the existing table (`ACT` with the LUT) | — |
| residual add | activation + activation | two GEMMs with diagonal weights (ADR-0017), INT8 | — |
| KV cache | K and V of every earlier token, per layer | `STORE` / `LOAD` to DRAM; the address grows with the position, so it needs the same indirect addressing as the embedding | — |

## Where INT8 activations are not enough

- **The residual stream.** It is the sum of every block's output and is read by every
  block. Integer-only transformers in the literature (I-BERT, Kim et al. 2021) keep it
  wider than 8 bits; INT8 here loses the small updates of late blocks. Need: INT16 in
  ABUF / OBUF for this tensor and a real adder instead of the two-GEMM trick.
- **Normalization.** Its input is the residual stream (INT16) and it computes a sum of
  squares (INT32 or wider) and a reciprocal square root.
- **Attention scores before softmax.** A softmax is sharp: the difference between the
  largest scores decides the result, so the scores need more than 8 bits (INT16), while
  the probabilities after it fit INT8 (unsigned).
- **The product inputs can stay INT8.** The output of a normalization is bounded, so the
  linear layers after it can run INT8 activations × packed weights on the existing array.
  This is the W4A8 arrangement that GPTQ is normally evaluated in.

The accumulators are INT32 already; no change there.

## How GPTQ carries over

- **Same code path.** A linear layer is a 1 × 1 convolution for `wfmt.gptq`: the Hessian
  is d_in × d_in (768 … 4096 for small models), within what stage 10 already factorizes
  (4,608 for ResNet-18).
- **Calibration order must change.** Stage 10 takes every layer's Hessian on the INT8
  network's activations (each layer independent of the others). For a deep stack of
  blocks the published procedure is sequential — block k is calibrated on the output of
  the already quantized blocks before it — because errors add up in the residual stream.
  `collect_hessians` needs that mode; it is a compiler change only.
- **Grid.** Our integer formats are symmetric with a power-of-two shift per tile; the
  codebooks give a free 16-entry grid per block of N output channels. LLM weights are
  close to symmetric, so INT4 is expected to work; 3 bits and below will lean on the
  codebooks, as on ResNet-18.
- **Embedding and `lm_head`.** GPTQ does not apply to a lookup. If the two are tied, the
  table is quantized once by rounding / codebook and `lm_head` inherits it.
- **Bias correction** as in stage 9 has no direct counterpart where a layer has no bias
  (most LLM linear layers); the correction would go into the normalization that follows.

## Why the packed weights matter more here than on ResNet-18

Token-by-token generation with a KV cache gives every linear layer **one activation row
per step** (M = 1). A weight-stationary array then spends its time loading weights: each
tile is fetched for one row of products, the case where the burst, not the array, sets
the tile period (stage 9: the MNIST fully connected layer). The cost per token is close
to the weight bytes that cross the memory bus.

Estimate for a GPT-2-small-sized model (12 blocks, d = 768, vocabulary 50,257): 85 M
weights in the blocks' linear layers and 38.6 M in `lm_head`, all read once per token.
At 16 bytes per bus beat (N = 16) that is at least 7.7 M beats per token at INT8 and
3.9 M at INT4, before any gap, refresh or decoder cycle. The halving from INT4 is a
halving of the token time, not only of the memory. It also says that this architecture
suits prompt processing and batched inference (M = many tokens per weight tile) better
than single-stream generation; for the latter a different dataflow (weights streaming
past stationary activations) is the alternative to evaluate.

The 2 decoder cycles per tile (ADR-0024) are paid in full in this regime, and must stay
in the bound.

## What the hardware would need, in order of dependence

1. **Indirect addressing for `LOAD` / `STORE`**: base address plus a register written by
   the host or by the program (token id for the embedding, position for the KV cache).
   Timing stays data-independent: the address changes, the number of beats does not.
2. **INT16 activation tensors** for the residual stream and the scores: ABUF / OBUF
   width or a two-row packing, a saturating adder, requantization to and from INT8.
3. **A normalization unit**: sum of squares over a token, reciprocal square root from a
   table plus one Newton step, multiply. Fixed latency per token of d_model elements.
4. **A softmax unit**: exp from a table, row sum, reciprocal, multiply, with a fixed
   latency for a fixed row length (the causal mask sets masked scores to the minimum
   instead of shortening the row, so the time does not depend on the position).
5. **Activation → WBUF path** for `Q · Kᵀ` and `P · V` without the DRAM round trip.
6. **Arg-max / top-k** on the `lm_head` output (a small comparator tree in
   post-processing), so the logits need not leave the chip.

Latency stays predictable to the cycle if the context length is fixed (padded) per
program; the bound is then a function of the context length, computed as today.

## Decision

- The compiler path of stages 9 and 10 (packed formats, GPTQ, automatic bit choice) is
  the weight path for a transformer; it needs the sequential calibration mode and a
  table quantizer for embeddings, nothing else.
- No transformer hardware is designed in stage 10. The list above is the scope to
  estimate and decide on before that work starts.
- Before hardware: quantize one small open model (tens of millions of weights) in
  software with this compiler path, W4A8 with INT16 residual, and measure perplexity
  against FP32. That number decides whether items 2–4 are specified as above.

## Risks

- The INT16 / INT8 split is taken from the literature, not from our measurement.
- Single-stream generation may be bus-bound to a degree that makes the array itself
  irrelevant; the estimate above ignores everything but weight bytes.
- Model sizes: 124 M weights are 62 MB at 4 bits — DDR, not on-chip SRAM. The product
  goal "the model lives in SRAM" holds only for models of a few million weights.

## Amendment, 2026-12-04 (stage 11): measured in software on SmolLM2-135M

Stage 11 did what the decision asked: one small open model through the compiler path in
software, with an integer reference of the whole block (`sw/pulsar/llm`, docs/llm.md).
Model: SmolLM2-135M (Apache-2.0; 30 blocks, width 576, 134.5 M weights). All numbers:
`benchmarks/results/llm.md`. "Measured" below means measured on that integer reference in
Python; there is still no hardware and no RTL number.

### What the model needs that the analysis above did not list

The analysis assumed a GPT-2-like block. A current small model is of the Llama family:

- **Rotary positions** instead of a position table: two multiplies per pair of q / k
  elements with a sine / cosine table (14 bits were used). A new small unit; no position
  embedding.
- **A gated MLP**: `down(SiLU(gate(x)) · up(x))`. An element-by-element product of two
  activations, which the array cannot do and post-processing does not have.
- **Grouped-query attention** (9 query heads on 3 key / value heads): no new operation,
  less KV cache.
- No biases anywhere, RMSNorm only (no mean subtraction).

### Number formats: what was measured

Perplexity on held-out training text, weights INT8 (float model: 16.32):

| formats | perplexity |
|---|---:|
| everything 16 / 32 bit ("wide") | 16.45 |
| activations INT8, residual INT16 per dimension | 22.58 |
| the same without per-channel scales of the norm outputs | 34.60 |
| the same with one scale for the inputs of `o_proj` / `down_proj` | 31.02 |
| + the gated product INT16 | 19.62 |
| + the whole MLP inner path INT16 (gate, up, SiLU, product) | 17.90 |
| + norm outputs INT16 | 16.97 |
| + q / k / v / mix INT16, or probabilities 16 bit, or residual INT32 | 17.78 … 18.10 (no gain) |

- **The residual stream cannot have one scale.** Its values reach about 20,000 in a few
  dimensions while the typical value is about 2: INT16 with one scale leaves two or three
  levels for the typical dimension. INT16 **with a static exponent per dimension** is
  enough (INT32 gives nothing more). This replaces "INT16 for the residual stream" above.
- **Per-channel scales are required, not optional**, for the norm outputs and for the
  inputs of `o_proj` and `down_proj`. They cost nothing in hardware (the multipliers of the
  norm and of the requantization are per channel) and are folded into the weight columns
  by the compiler.
- **INT8 is not enough inside the gated MLP.** With INT8 there the perplexity on the test
  split is 29.20 against 20.81 for the float model; with the MLP inner path INT16 it is
  23.17 (ARC-Easy: 56.6 % / 62.0 % / float 64.4 %). So `down_proj` reads INT16
  activations: two INT8 rows through the array and a shift-add of the two results, or
  16 × 8 multipliers; its accumulator needs 34 bits. The SiLU table has 64 K entries (or a
  piecewise form).
- INT8 is enough for q, k, v, the attention mix and the probabilities (unsigned 8 bit);
  the softmax works with a 64-entry exponent table and 6 fraction bits. The scores did not
  need INT16 as an activation format (they are accumulators); this corrects the list above.

### Weights or activations (measured)

Test split, WikiText-2 perplexity (ratio to the float model) / ARC-Easy. The first column
quantizes only the weights and keeps float activations (`benchmarks/llm_grid.py`); the
other two are the integer reference.

| weights | activations float | INT8, MLP inner path INT16 | all INT8 |
|---|---:|---:|---:|
| float | 20.81 / 64.4 % | | |
| INT8 | 20.92 (1.01×) / 64.4 % | 23.17 (1.11×) / 62.0 % | 29.20 (1.40×) / 56.6 % |
| INT4, GPTQ, stage-9 quantizer | 43.45 (2.09×) / 53.1 % | 42.56 (2.04×) / 44.7 % | 53.41 (2.57×) / 43.8 % |
| INT4, GPTQ, row scale without clipping | 31.40 (1.51×) / 54.3 % | 33.90 (1.63×) / 52.3 % | 43.61 (2.10×) / 48.5 % |

- **INT8: the loss is the activations.** INT8 weights alone cost 0.5 %; the 11 % of the
  integer INT8 model come from the integer activations.
- **INT4: the loss is the weights.** The integer activations add nothing on top of it.
- The per-channel scale folding used for the activations is SmoothQuant. Without it the
  all-INT8 model has 34.60 on held-out text, with strength 0.5 (used everywhere) 22.58, with
  0.75 21.27 (0.25: 34.97). 0.75 was not carried to the test split.

### The weight grid (measured, weights only, float activations)

The PULSAR format gives a weight a scale per output row and a power-of-two shift per
16 × 16 tile. `pulsar.llm.grid` compares that with other group scales; GPTQ sequential,
4 bits, test perplexity as a ratio to the float model (SmolLM2-135M / SmolLM2-360M):

| group scale on top of the row scale | 135 M | 360 M |
|---|---:|---:|
| none | 2.08× | |
| shift per tile, row scale by the stage-9 clipping search (**what stages 9 – 11 used**) | 2.09× | 1.54× |
| the same without act-order | 2.70× | |
| shift per tile, **row scale = the row's largest weight** (same format) | 1.51× | |
| power of two per tile in both directions | 1.46× | |
| integer multiplier 1 … 15 per tile, unclipped row scale (weights stay INT8) | 1.39× | |
| integer multiplier 1 … 15 per tile, clipped row scale | 2.02× | 1.70× |
| arbitrary multiplier per tile | 1.34× | 1.27× |
| shift per row and 128 inputs | 2.05× | |
| arbitrary scale per row and 128 inputs | 1.37× | |
| the same without act-order | 1.53× | |
| min / max with a zero point per row and 128 inputs (the GPTQ paper's grid) | 1.25× | 1.13× |
| the same, the table left in float (what that paper quantizes) | 1.19× | 1.10× |

- **Most of the 4-bit loss was our quantizer, not the format.** The stage-9 search clips
  every weight row to the range that minimizes its squared error; a language model's rows
  have a few large weights, and clipping them costs far more than a coarser grid. With the
  row scale taken from the largest weight the *same* format goes from 2.09× to 1.51×. The
  shift then does its job (tiles of small weights get a finer grid). This is a compiler
  change: `quantize_int(clip_grid=(1.0,))`, `build.quantize(row_clip=False)`.
- **Shift against multiplier**: with the unclipped row scale an arbitrary multiplier per
  tile gives 1.34× against 1.51× for the shift, an integer multiplier 1 … 15 gives 1.39×.
  That is the hardware consequence: a 4 × 4 multiplier in the weight decoder in place of
  the shifter (4 bits per tile instead of 3; the decoded weights stay INT8). Worth about a
  tenth of the perplexity; it does not decide whether 4 bits work.
- **Group shape does not matter**: a 16 × 16 tile and 128 inputs per row give the same
  result with the same kind of scale. The tile grouping can stay.
- **Act-order matters** (2.09× → 2.70× without it). It was on from stage 10.
- **The reference grid of the GPTQ paper** (asymmetric, per row and 128 inputs) is the best
  of the rows: 1.25×, and 1.19× when the table is not quantized. The GPTQ paper reports
  about 1.1× for a model of this size (OPT-125M, 4 bits; cited, not measured here), so our
  GPTQ solver is sound; the gap of the PULSAR rows is the grid. A zero point per group is not expressible in the
  decoder today.
- **A smaller model compresses worse**, measured: every grid costs more on 135 M weights
  than on 360 M (2.09× / 1.54×, 1.34× / 1.27×, 1.25× / 1.13×). Published results for models
  of billions of weights are better still; nothing here is evidence about them either way.

### Weights on the integer reference (measured)

Test split, activations INT8 with the MLP inner path INT16:

| weights | bits per weight | perplexity | ARC-Easy |
|---|---:|---:|---:|
| float | | 20.81 | 64.4 % |
| INT8 | 8 | 23.17 | 62.0 % |
| INT4 GPTQ, row scale without clipping, the table INT8 | 4.84 | 30.53 | 54.7 % |
| INT4 GPTQ, row scale without clipping | 4 | 33.90 | 52.3 % |
| INT4 GPTQ, stage-9 quantizer, the table INT8 | 4.84 | 33.98 | 49.7 % |
| INT4 GPTQ, stage-9 quantizer (sequential / local Hessians) | 4 | 42.56 / 48.56 | 44.7 % / 44.5 % |
| INT4 by rounding | 4 | 501.73 | 40.3 % |
| INT3 GPTQ, row scale without clipping | 3 | 95.81 | 37.6 % |
| INT3 GPTQ, stage-9 quantizer | 3 | 208.26 | 29.7 % |
| automatic INT8 / INT4 / INT3 at 4 bit (stage-9 quantizer) | 4 | 44.90 | 45.5 % |

- **4 bits on this 135 M model: 1.47× – 1.63× the perplexity and about 10 points of
  ARC-Easy** with the format as it is and the corrected row scale. Usable as a
  demonstration, not as a product; 3 bits are not usable.
- **Sequential Hessians help** (42.56 against 48.56) and are implemented.
- **The tied table is the most sensitive layer**: alone in INT4 it costs more (22.65 on
  held-out text, INT8 everywhere: 17.90) than all attention layers in INT4 together
  (20.45). Keeping it INT8 costs 0.84 bits per weight on average.
- Four times the calibration text gains little (33.98 → 32.39 with the stage-9 quantizer).
- **The automatic choice did not help** (44.90 at the memory of uniform INT4, which gives
  42.56 with the same quantizer). Single-layer sensitivities do not add up over 30 blocks.
  It was not repeated with the corrected row scale.
- Codebooks were **not measured**: the codebook GPTQ of `wfmt` is too slow for a
  49,152 × 576 table as written.
- Stage 10's ResNet-18 numbers used the clipping search and were not re-measured without it.

### On-chip memory (estimate; `benchmarks/llm_capacity.py`)

One F2 FPGA (VU47P) has 2,016 block RAMs and 960 UltraRAMs: 44.7 MB. After the AWS shell
(88 %, applied flat), our logic and the packing of 128-bit rows into 144-bit words about
34.6 MB hold weights: **69 M weights at 4 bits per FPGA, 554 M on the eight FPGAs of an
f2.48xlarge**. SmolLM2-135M needs 2 FPGAs at 4 bits (3 with the table INT8); one FPGA would
hold it at 2.06 bits per weight, which the measurements above rule out. The risk recorded
above stands: "the model lives in SRAM" on one FPGA means a model of well under 70 M weights.

### Cycles per token (model simulation of the linear layers only; estimate)

`benchmarks/llm_cycles.py` compiles every linear layer of the model for today's array
(N = 16, weight decoder) with one activation row and runs the cycle-exact timing model.
Norm, softmax, rotary positions, the gated product, the attention products, adds and the
embedding are **not included** (no hardware): a floor, not a token time.

| weights | F2 DDR4 path | on-chip memory (idealized, an assumption) |
|---|---:|---:|
| INT8 | 17.7 M cycles | 15.7 M |
| INT4 | 10.9 M | 10.3 M |
| INT4, table INT8 | 12.6 M | 11.7 M |
| INT3 | 11.1 M | 10.6 M |

- At 250 MHz one array gives about **23 tokens / s** for the linear layers at INT4
  (20 with the table INT8). Estimate.
- **INT4 does not halve the token time** as the analysis above said: 0.61 × of INT8, and
  INT3 is no faster than INT4. With one activation row a tile costs about 24 cycles of
  which 8 are weight beats; the rest is the array's fixed tile overhead.
- For the same reason **on-chip memory alone gains about 5 %** over the DDR4 path. Memory
  is not the bottleneck of token-by-token generation on this array; the tile protocol is.
- **Eight FPGAs** (estimate, nothing built; the FPGAs are not wired to each other). A
  single stream passes all layers in order, so splitting the model over FPGAs does not
  shorten its token time: still about 23 tokens / s, less the host hops. The eight FPGAs
  give throughput: four copies of the model at 4 bits (2 FPGAs each), about 4 × 23 tokens / s
  over four streams.
- More speed for one stream needs **several arrays working on different tiles of one
  layer**, each reading its own block of on-chip memory (that is what SRAM offers and DDR
  does not). One array with its control is about 80 K LUTs of about 1.15 M usable: of the
  order of ten per FPGA by LUT count alone (estimate; routing and timing unknown).

### Hardware, in the order the measurements suggest

1. **A tile path without the fixed overhead for one activation row**, and several arrays
   per layer reading on-chip memory in parallel. This, not the memory type or the weight
   format, sets the token time.
2. **Per-dimension exponents for an INT16 residual stream** and a saturating adder
   (replaces item 2 above).
3. **The normalization unit** as specified in the integer reference: block normalization,
   integer square root, one division per token, a per-channel multiplier and shift.
4. **The MLP inner path at INT16**: 16-bit element-by-element multiplier, SiLU on 16 bits,
   INT16 activation rows into the array for `down_proj`.
5. **Softmax** (64-entry table, one reciprocal per row) and the **rotary unit**.
6. Indirect addressing (embedding, KV cache), the activation → WBUF path and arg-max as
   listed above; not exercised by stage 11.

7. **A multiplier in place of the shifter in the weight decoder** (4 × 4 bits per tile).
   Measured gain in software: 1.51× → 1.39× of the float perplexity at 4 bits. Small, cheap,
   and independent of the rest.

Before any of it: the weight side still has to reach a 4-bit model worth running. What
is known now: the format is not what stands in the way (1.5× with it, 1.25× with the
reference grid); the remaining distance is the zero point and the table, then
quantization-aware fine-tuning or a larger model (360 M loses 1.13× – 1.54× where 135 M
loses 1.25× – 2.09×).

## Amendment, 2026-12-11 (stage 12): decoder v2 on the language model

Decoder v2 (ADR-0027) puts a 4-bit multiplier m and zero point z per output channel and
group of G tiles of 16 inputs into the hardware. Integer reference of stage 11 (activations
INT8, MLP inner path INT16, residual INT16 per dimension), GPTQ sequential, row scale not
clipped. SmolLM2-135M, WikiText-2 test perplexity (float 20.81) / ARC-Easy (float 64.4 %);
bits per weight include the (m, z) bytes:

| weights | bits per weight | perplexity | against float | ARC-Easy |
|---|---:|---:|---:|---:|
| INT8 | 8 | 23.17 | 1.11× | 62.0 % |
| INT4, shift per tile (v1), row scale clipped (stage 11 default) | 4 | 42.56 | 2.04× | 44.7 % |
| INT4, shift per tile (v1) | 4 | 33.90 | 1.63× | 52.3 % |
| AF4, G = 8 (128 inputs) | 4.06 | 29.52 | 1.42× | 55.3 % |
| AF4, G = 2 (32 inputs) | 4.25 | 26.01 | 1.25× | 57.5 % |
| **AF4, G = 1 (16 inputs)** — chosen on held-out text | 4.50 | 25.44 | **1.22×** | 59.2 % |
| AF4, G = 1, no zero point (`W_ZP = 0`) | 4.50 | 26.38 | 1.27× | 59.0 % |
| AF4, G = 8, no zero point | 4.06 | 34.72 | 1.67× | 51.8 % |
| AF4, G = 1, table INT8 | 5.24 | 24.46 | 1.18× | 61.0 % |
| AF3, G = 1 | 3.50 | 34.43 | 1.65× | 49.7 % |

Where the remaining distance is (held-out and test agree):

- The weights alone (every activation wide): AF4, G = 1 gives 24.39 (1.17×). The INT8
  activations add the rest (25.44); INT16 norm outputs would take back half of it (25.00).
- INT8 alone costs 1.11×, so 4-bit AF4 with G = 1 is 1.10× of the INT8 model.
- The zero point matters at coarse groups (G = 8: 1.42× with, 1.67× without) and little at
  G = 1 (1.22× / 1.27×).
- 3 bits are still far (1.65×).

Target of stage 12, "about 1.2× of float at 4 bits on 135 M": **1.22× at 4.5 stored bits**
(4 + one byte per 16 inputs); at 4.06 bits (G = 8) it is 1.42×. Not reached at a strict 4.0.

SmolLM2-360M (361.8 M weights; float 15.29 / 70.4 %), the same protocol, six rows:
INT8 17.07 (1.12×, 69.4 %); INT4 v1 23.20 (1.52×, 60.5 %); AF4 G = 8 19.94 (1.30×, 63.2 %);
**AF4 G = 1 18.28 (1.20×, 67.5 %)**; AF4 G = 1 with the table INT8 (4.96 bits) 17.94 (1.17×,
68.8 %); AF3 G = 1 22.31 (1.46×, 61.4 %). The larger model loses less in every row; nothing
here says how models of billions of weights behave.

For the hardware: the zero point and a fine group are what the language model needs; the
multiplier alone (no zero point) at G = 8 is no better than the v1 shift. The weight decoder
of ADR-0027 supports G = 1 at 0.5 bit per weight of side bytes.
