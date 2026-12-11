# A small language model through the weight path (stage 11)

[Русская версия](llm.ru.md)

**Software only.** Stage 11 takes a small open language model through the compiler path of
stages 9 and 10 (packed weight formats, GPTQ) and through an integer model of everything
else a transformer block needs. There is no transformer hardware in PULSAR; nothing on this
page was run on RTL. Decisions and the hardware list: [ADR-0026](decisions/0026-llm-path.md).
Numbers: [`benchmarks/results/llm.md`](../benchmarks/results/llm.md) (generated).

## What exists

| part | where |
|---|---|
| float model of a Llama-family decoder (the baseline, the source of calibration data) | `sw/pulsar/llm/model.py` |
| integer reference: every tensor an integer, every operation defined to the bit | `sw/pulsar/llm/intref.py` |
| calibration and quantization (GPTQ with sequential Hessians) | `sw/pulsar/llm/build.py` |
| weight grids compared with float activations (weights only) | `sw/pulsar/llm/grid.py`, `benchmarks/llm_grid.py`, `make bench-llm-grid` |
| measurements | `benchmarks/llm_eval.py`, `make bench-llm` (cloud worker) |
| on-chip memory estimate, cycle estimate | `benchmarks/llm_capacity.py`, `benchmarks/llm_cycles.py` |
| report | `benchmarks/llm_report.py` → `benchmarks/results/llm.md` |
| tests (a small random model, no download) | `sw/tests/test_llm.py` |

## The model

SmolLM2-135M (`HuggingFaceTB/SmolLM2-135M`, Apache-2.0): 30 blocks, width 576, 9 heads with
3 key / value heads, a gated SiLU MLP of 1536, RMSNorm, rotary positions, vocabulary 49,152,
the output table tied to the embedding; **134.5 M weights**. Models of this size lose more
to quantization than larger ones (measured here against SmolLM2-360M, 361.8 M weights);
nothing on this page is a statement about models of billions of weights. Chosen because the license is
permissive, it is the smallest current model of a family with larger siblings of the same
architecture (360M, 1.7B), and at 4 bits it is the size of two F2 FPGAs' on-chip memory.

## The integer reference

Every value is an integer; products are exact (they are computed through BLAS in float32 /
float64 only where every partial sum is below 2^24 / 2^53, and a test compares with pure
integer arithmetic). Requantization is the same everywhere: a 15-bit multiplier, a shift,
round half up, saturate.

| tensor | format |
|---|---|
| residual stream | INT16 per dimension, value = x · 2^e[dim]: a static exponent per dimension |
| norm output | INT8, one static scale per channel |
| q, k, v, attention mix | INT8 (the mix: one scale per channel) |
| attention probabilities | unsigned 8 bit |
| gate, up, SiLU, their product | INT16 in the main rows ("MLP inner path INT16"), INT8 in the "all A8" rows |
| weights | INT8 as the PULSAR decoder produces them from INT8 / INT4 / INT3 codes; a scale per output channel |
| accumulators | INT32 (with INT16 inputs `down_proj` can exceed 32 bits: up to 34) |

Operations that have no counterpart in today's hardware:

- **RMSNorm**: per token, align the dimensions to a common exponent, normalize the block to
  18 bits, sum of squares, exact integer square root, one division, then a multiply-shift
  per element with a per-channel multiplier.
- **Softmax**: scores to log2 units with 6 fraction bits, `exp` as a 64-entry table and a
  shift, one reciprocal per row. Masked positions count as zero, so a row always takes the
  same time.
- **Rotary positions**: two multiplies per pair of q / k elements with a 14-bit sine /
  cosine table.
- **Gated MLP**: SiLU as a table over every input code, then an element-by-element product
  of two activations.
- **Embedding**: a lookup in the same table the output layer uses, times a multiplier per
  row and one per dimension.

## Calibration and quantization

- Scales come from one float pass over WikiText-2 training text: the exponent of every
  residual dimension, the clipping that minimizes the squared error of every tensor.
- **Per-channel scales** of the norm outputs and of the inputs of `o_proj` / `down_proj`
  are folded into the columns of the weights that read them (as in SmoothQuant). In
  hardware this is free: those multipliers are per channel anyway.
- **GPTQ, sequential**: the tied table first (on the float model's final hidden states),
  then block by block, q / k / v → o → gate / up → down; every Hessian is taken on the
  integer model built so far. The formats and the solver are those of `pulsar.wfmt`; a
  linear layer is a 1 × 1 convolution. Hessians are not centred (the layers have no bias).
- **Automatic mix**: every layer alone in INT4 and in INT3 (the others INT8) on held-out
  training text; then steps INT8 → INT4 → INT3 in the order of loss per bit saved until the
  average is 4 bits; the mix is built with sequential GPTQ.
- Deterministic: the same model and text give the same integers.

## What the measurements say

Numbers and tables: `benchmarks/results/llm.md`; decisions: ADR-0026, the stage-11 amendment.

- **INT8 weights are free, INT8 activations are not.** INT8 weights with float activations:
  1.01 × the float perplexity. The integer INT8 model: 1.11 × with the MLP inner path INT16,
  1.40 × with every activation INT8. The per-channel scale folding (SmoothQuant) is what makes
  INT8 activations work at all.
- **At 4 bits the loss is the weights**, and most of it was the compiler's choice of the row
  scale, not the format. The stage-9 quantizer clips every weight row to the range with the
  least squared error; a language model's rows have a few large weights that must not be
  clipped. `quantize(row_clip=False)` takes the row scale from the largest weight: the same
  hardware format goes from 2.09 × to 1.51 × (weights only), 2.04 × to 1.63 × on the integer
  reference.
- **Shift or multiplier**: an integer multiplier 1 … 15 per tile instead of the shift gives
  1.39 ×, an arbitrary one 1.34 ×; the GPTQ paper's grid (zero point per row and 128 inputs)
  1.25 ×. The shape of the group (16 × 16 tile or 128 inputs per row) makes no difference;
  act-order does (2.09 × → 2.70 × without it).
- **Smaller models compress worse**: the same grids cost 1.54 × / 1.27 × / 1.13 × on
  SmolLM2-360M where they cost 2.09 × / 1.34 × / 1.25 × on SmolLM2-135M.

## Decoder v2 (stage 12, ADR-0027)

The weight formats AF4 / AF3 of decoder v2 (a 4-bit multiplier and zero point per output
channel and group of G tiles of 16 inputs) are measured by `benchmarks/llm_v2.py`
(`make bench-llm-v2`); the integer reference is the one above, the row scale is not clipped.
WikiText-2 test perplexity against the float model:

| weights | bits per weight | SmolLM2-135M | SmolLM2-360M |
|---|---:|---:|---:|
| INT8 | 8 | 1.11× | 1.12× |
| INT4, shift per tile (v1) | 4 | 1.63× | 1.52× |
| AF4, G = 8 (128 inputs) | 4.06 | 1.42× | 1.30× |
| **AF4, G = 1 (16 inputs)** | 4.50 | **1.22×** | **1.20×** |
| AF3, G = 1 | 3.50 | 1.65× | 1.46× |

ARC-Easy with AF4, G = 1: 59.2 % (135M; float 64.4 %) and 67.5 % (360M; float 70.4 %).
Of the 1.22× on 135M, the weights alone (wide activations) are 1.17×.

## Methodology

- Calibration: WikiText-2 *train*. Every choice (number formats, layer sensitivities, the
  automatic mix): other *train* windows. Final numbers: WikiText-2 *test* and the ARC-Easy
  *test* questions, used for nothing else.
- ARC-Easy is not the calibration distribution; after the stage-11 finding on ResNet-18
  ([weight-formats.md](weight-formats.md)) a number on the calibration distribution alone
  is not taken as the accuracy of a quantized network.
- The first look at the activation formats (the gated product needs more than one INT8
  scale) was made on six *test* windows during development, before the held-out set
  existed; the decision was then repeated on held-out training text, which is what the
  report shows.

## How to run

```bash
make bench-llm                  # cloud worker: downloads the model and the data, ~1 h on 32 cores
make bench-llm LLM_ARGS=--quick # a smoke test
make bench-llm-grid             # weights only, float activations: the weight grids (~1 h)
make bench-llm-grid LLM_ARGS="--model SmolLM2-360M --subset"
python benchmarks/llm_capacity.py && python benchmarks/llm_cycles.py && python benchmarks/llm_report.py
```
