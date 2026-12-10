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

### Weights: what GPTQ gives on this model

Test split (WikiText-2 perplexity / ARC-Easy), activations INT8 with the MLP inner path INT16:

| weights | bits per weight | perplexity | ARC-Easy |
|---|---:|---:|---:|
| float | | 20.81 | 64.4 % |
| INT8 | 8 | 23.17 | 62.0 % |
| INT4, GPTQ sequential | 4 | 42.56 | 44.7 % |
| INT4, GPTQ local Hessians (the stage-10 mode) | 4 | 48.56 | 44.5 % |
| INT4 by rounding | 4 | 501.73 | 40.3 % |
| INT4 GPTQ, the table INT8 | 4.84 | 33.98 | 49.7 % |
| the same, 4 × the calibration text | 4.84 | 32.39 | 52.7 % |
| INT3, GPTQ sequential | 3 | 208.26 | 29.7 % |
| automatic INT8 / INT4 / INT3 at 4 bit | 4 | 44.90 | 45.5 % |

- **Uniform 4 bits do not work on this model** with our grid and GPTQ: perplexity doubles
  and ARC-Easy loses 20 points. 3 bits are unusable. This is not the activations: with wide
  activations INT4 + GPTQ is no better (44.09 against 35.10 on held-out text).
- **Sequential Hessians help** (42.56 against 48.56) and are implemented
  (`build.quantize(sequential=True)`); the requirement stated above is met in the compiler.
- **The tied table is the most sensitive layer**: alone in INT4 it costs more (22.65 on
  held-out text, INT8 everywhere: 17.90) than all attention layers in INT4 together
  (20.45) and about as much as the whole MLP (22.85). Keeping it INT8 (4.84 bits on
  average) brings 33.98 on the test split.
- **The automatic choice did not help** (44.90 at the memory of uniform INT4, which gives
  42.56). Single-layer sensitivities do not add up over 30 blocks.
- The expectation above ("INT4 is expected to work; 3 bits will lean on the codebooks")
  did not hold for INT4. Codebooks were **not measured**: the codebook GPTQ of `wfmt` is
  too slow for a 49,152 × 576 table as written.
- What a 135 M model tolerates is known to be less than what a 7 B model does; these
  numbers say nothing about larger models. They do say that a 4-bit small model needs
  more than post-training GPTQ on a symmetric grid: a better grid, quantization-aware
  fine-tuning, or more bits.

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

Before any of it: the weight side has to reach a usable 4-bit model in software (a better
grid or quantization-aware fine-tuning; 360 M and larger models), because items 1–5 are
only worth building for a model that is worth running.
