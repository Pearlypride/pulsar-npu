# ADR-0026: The way to a transformer / LLM — what GPTQ and the packed weights already cover and what the hardware lacks

- Status: Proposed (analysis only; nothing in this ADR is implemented or measured)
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
