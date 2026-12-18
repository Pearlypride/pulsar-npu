# A language model whole on the chip of AWS F2 (stage 18)

Russian: [llm-f2.ru.md](llm-f2.ru.md). Plan and amendments:
[ADR-0030](decisions/0030-llm-on-chip-f2.md). Measured numbers:
[benchmarks/results/f2_llm.md](../benchmarks/results/f2_llm.md). Evidence of the session:
[evidence/](evidence/README.md) (s4).

## What was done

| step | what | status |
|---|---|---|
| model | `stories15M` (llama2.c, MIT): d = 288, 6 layers, 6 heads, MLP 768, vocabulary 32,000, context 256; 15.2 M weights | chosen in ADR-0030 |
| integer reference | AF4 GPTQ, G = 1, every activation INT8, residual INT16 | software: test perplexity 5.579 against 5.103 float (1.093×), 65,280 tokens |
| hardware | transformer unit `rtl/tfm/pulsar_tfm.sv`, instruction VEC, LOAD indexed by the token and the position | RTL = bit-exact model = cycle model in simulation |
| compiler | `pulsar.llm.compile`: an init program and a per-token program, 67,518 instructions, image 11,403,408 bytes of 16 MiB | golden machine = integer reference |
| AFI | configuration `n16t` = `n16v3` + the unit, `agfi-05420aa03c5406733` | post-route WNS +0.013 ns at 250 MHz, the frequency was not lowered |
| card | session s4, 22 minutes, $0.71 | **measured on AWS F2 (VU47P)**, below |

## Measured on AWS F2 (VU47P)

One START .. DONE per token: the host writes the token and the position into two registers,
starts the program, reads the next token. Eight prompts, each continued to the full context
(255 token runs a prompt).

| memory | token runs | wrong | different cycle counts | cycles per token | ms per token | tokens/s |
|---|---:|---:|---:|---|---:|---:|
| on-chip | 26,520 | 0 | 1 | 1,741,573 | 6.966 | 143.5 |
| DDR4 | 22,440 | 0 | 2,586 | 1,849,633 … 1,853,935 (median 1,850,832) | 7.398 … 7.416 | 135.1 |

- On-chip: the cycle model gave 1,741,573 before the session; every run equals it in all ten
  hardware counters. The number is the same for every token, every position and every
  prompt, in the first pass, in ten more and again after the DDR4 runs. The DDR4 port saw
  no request in these runs (2,040 runs with port probes).
- DDR4: the same bitstream, image and programs, the memory switched by a register. Every
  token is right; the time of a token moves in a window of 4,302 cycles (17 µs).
- tokens/s is card time between START and DONE at the nominal 250 MHz (the clock measured
  against the host clock in this session: 249.998 MHz). With the host's register traffic the
  loop on the instance made 141.6 to 142.5 tokens per second from the on-chip memory.
- Control on the same bitstream, on-chip memory: self-test 3,755 cycles (2,000 runs), MNIST
  AF4 23,864 (2,000), ResNet-18 AF4 10,016,402 (300): the numbers of stage 15, all outputs
  bit-exact.

## Stage 22: the same model, 3.70× the tokens per second

**Measured on AWS F2 (VU47P)**, [ADR-0032](decisions/0032-llm-speed-one-fpga.md). The same quantized
model, the same answers; only the order of the program and the weight path changed.

| session | configuration, AFI | token runs | wrong | different cycle counts | cycles per token | ms per token | tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|
| s4 | `n16t`, `agfi-05420aa03c5406733` | 26,520 | 0 | 1 | 1,741,573 | 6.966 | 143.5 |
| s6a | the same AFI; the LOADs of the next step before the compute of this one | 26,520 | 0 | 1 | 1,353,362 | 5.413 | 184.7 |
| s6b | `n16w`, `agfi-04d732518d1753a12`: 512-bit weight path, eight weight rows per cycle, arg-max over 16 logits | 26,520 | 0 | 1 | 471,198 | 1.885 | 530.6 |

All from the on-chip memory, every run equal to the cycle model in all ten counters. Through the
DDR4 in s6b: 22,440 runs, no wrong token, 708,585 – 711,882 cycles. Post-route slack of `n16w` at
250 MHz: +0.001 ns. On `n16w` ResNet-18 does not fit the on-chip memory (image 27.8 MB) and runs
through the DDR4; the language model's image is 13.9 MB. Summaries:
[f2_llm_s6a.md](../benchmarks/results/f2_llm_s6a.md), [f2_llm_s6b.md](../benchmarks/results/f2_llm_s6b.md).

**Stage 23, measured on AWS F2 (VU47P)**, [ADR-0033](decisions/0033-llm-two-fpga.md): a larger model
on one card. Configuration `n16x`, `agfi-0ff647d70d8be5bcb`, session s8.

| model | token runs | wrong | different cycle counts | cycles per token | ms per token | tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| stories42M (42 M weights, 8 layers) | 26,520 | 0 | 1 | 1,228,951 | 4.916 | 203.4 |
| stories15M on the same bitstream (control) | 6,120 | 0 | 1 | 471,198 | 1.885 | 530.6 |

Both from the on-chip memory (28 MiB: 25 banks of UltraRAM, 3 of block RAM), every run equal to the
cycle model. stories42M through the DDR4: 22,440 runs, no wrong token, 1,788,433 – 1,793,222 cycles.
Post-route slack at 250 MHz: +0.128 ns on the main clock, +0.041 ns on the DDR4 controller's clock.
Summary: [f2_llm_s8.md](../benchmarks/results/f2_llm_s8.md); against a GPU:
[gpu_vs_pulsar_s8.md](../benchmarks/results/gpu_vs_pulsar_s8.md).

## How a token runs

1. LOAD with an index: the embedding rows of the token (the output table is tied to the
   embedding and stored as AF4 blocks; the compiler keeps a per-token copy of its multiplier
   row) and the sine / cosine words of the position.
2. Per layer: NORM, the Q / K / V tiles on the systolic array, ROPE (the key row goes to the
   KV memory), ATTN over the whole context with the positions after POS masked, the output
   tiles, RQ into the INT16 residual; NORM, the two MLP input matrices on the array, MLP
   (the gated product through a 256-entry SiLU table), the output matrix, RQ.
3. Final NORM, the 32,000 × 288 head on the array in blocks, ARGMAX; the result is in
   register NEXT.

Why the time does not depend on data: every VEC length comes from the instruction and the
shape registers; attention always walks all 256 positions; an indexed LOAD costs two fixed
cycles and its block sits on a burst boundary whatever the index. So the per-token program
is the same instruction stream with the same bus beats for every token and position, and
from the on-chip memory (constant read latency) the cycle model is one number. Cycle
formulas: [isa.md](isa.md), `pulsar.perf.tfm`.

## Memory

| what | bytes | where |
|---|---:|---|
| weights (AF4 codes, side rows) and unit parameters | 10,323,040 | 16 MiB UltraRAM (the DMA memory) |
| programs (init and per token) | 1,080,368 | the same |
| image in all | 11,403,408 of 16,777,216 | the same |
| KV cache: 6 layers × 256 positions × (key + value) × 288 bytes | 884,736 | the unit's own UltraRAM (65,536 rows of 128 bits) |
| activations | – | the existing scratchpads and the unit's row memories |

## What is not done or not measured

- The tokenizer runs on the host (the Llama 2 sentencepiece vocabulary shipped with
  llama2.c); the card takes and returns token ids. The licence of that vocabulary file is
  not settled for commercial use; the model weights are MIT.
- Decoding is greedy only. Sampling would need a random source and is not in the unit.
- The HDK XSIM run with the encrypted DDR4 controller was not made for `n16t` (it was for
  `n16v3`); the DDR4 path of `n16t` was checked in the Verilator CL simulation and on the card.
- No DDR4 cycle range from the model: the DDR4 column of the bundle is one number at refresh
  phase 0, and the card's runs are below it.
- A model of the 30–60 M guide (`stories42M`) needs about 28 MiB on the chip; it does not fit
  the 16 MiB built so far (ADR-0030).

## How to run

```bash
make bench-llm-f2        # cloud worker: integer reference, image, bundle, cycle model
make test-rtl PYTEST_ARGS="-k 'test_tfm or test_top_llm or test_cl_n16t'"
scripts/f2_run.sh up --minutes 90 --session s4 && scripts/f2_run.sh setup    # PAID
scripts/f2_llm_session.sh agfi-05420aa03c5406733 10 s4
scripts/f2_run.sh pull && scripts/f2_run.sh down
benchmarks/f2_llm.py pack build/f2/hw/s4 && make f2-llm
```
