# PULSAR against a GPU (stage 19)

Русский: [gpu-vs-pulsar.ru.md](gpu-vs-pulsar.ru.md). Decision and method:
[ADR-0031](decisions/0031-pulsar-vs-gpu.md). Full report:
[benchmarks/results/gpu_vs_pulsar.md](../benchmarks/results/gpu_vs_pulsar.md). Evidence of the
session: [evidence/](evidence/README.md), section 1.1. Receipts: [receipts.md](receipts.md).

**This compares predictability, not speed.** In stage 19 (PULSAR session s4, below) the GPU was
1.42× faster per token at batch 1. After stage 22 ([ADR-0032](decisions/0032-llm-speed-one-fpga.md),
session s6b, the same GPU data): **on stories15M at batch 1 PULSAR takes 1.885 ms per token against
4.903 ms for the A10G in fp32, 2.60× faster; in batch mode the GPU's total throughput is higher**
(12,703 tokens per second at batch 64 against 530.6 for PULSAR, which runs one sequence at a time).
Report: [gpu_vs_pulsar_s6b.md](../benchmarks/results/gpu_vs_pulsar_s6b.md).

## What was done

The same stories15M (same weights, SHA-256 checked) in PyTorch on AWS g5.xlarge — **measured
on GPU NVIDIA A10G** (session g1; g6.xlarge with an L4 was the plan, but AWS had no capacity in
any zone). Modes fp32 (TF32 off), bf16, int8 (bitsandbytes). The 8 prompts of s4, greedy to 256
positions. Every prompt at batch 1 and inside batches of 4, 16, 64 with random neighbours,
3 repeats each, and batch 1 and 16 again while another process loads the GPU. At every step:
the token and the SHA-256 of all 32,000 logits, compared with batch 1.

PULSAR — **measured on AWS F2 (VU47P)**, session s4: 26,520 token runs, every token equal to
the reference; the logits are integers, bit-exact with the golden machine (simulation), named
in the receipts (8 of 8 checked in full).

## One answer under any load

| | runs | tokens = batch 1 | logits = batch 1 bit for bit |
|---|---:|---:|---:|
| GPU fp32, batch 1 repeated (with and without load) | 32 | 32 | **32** |
| GPU fp32, batch 4/16/64 | 88 | 88 | **0** |
| GPU bf16, batch 1 repeated | 32 | 32 | **32** |
| GPU bf16, batch 4/16/64 | 88 | 22 | **0** |
| GPU int8, batch 1 repeated | 32 | 32 | **32** |
| GPU int8, batch 4/16/64 | 88 | 0 | **0** |

- **At batch 1 the GPU is deterministic** in all three modes, also under the background load.
- **The batch changes the answer.** fp32: other logits from the first step (up to 3.6·10⁻⁵),
  the same tokens. bf16: 66 of 88 texts change, the first other token at position 16. int8:
  all change.
- **What it depends on:** fp32 and bf16 — only the batch size (neighbours, row and load change
  nothing); int8 — also the neighbours: batched runs of the same prompt never agreed.
- **The background load changes the time, not the numbers.**

## Time per token

| | p50, ms | p99, ms | p99.9, ms | max, ms |
|---|---:|---:|---:|---:|
| PULSAR, on-chip memory | 6.966 | 6.966 | 6.966 | 6.966 |
| PULSAR, through the DDR4 | 7.403 | 7.408 | 7.410 | 7.416 |
| GPU fp32, batch 1 | 4.903 | 5.080 | 5.515 | 6.070 |
| GPU fp32, batch 1 under load | 5.554 | 5.992 | 7.852 | 8.223 |
| GPU fp32, batch 16 under load | 5.706 | 6.236 | 40.640 | 40.731 |
| GPU int8, batch 1 under load | 140.987 | 162.493 | 166.408 | 167.295 |

![histograms](../benchmarks/results/gpu_vs_pulsar.svg)

In this table (session s4) the GPU in fp32 at batch 1 is 1.42× faster per token than PULSAR and
serves 64 sequences in about the same step time; with the configuration of stage 22 PULSAR's token
takes 1.885 ms (see the top of this page), and the GPU's batch throughput stays far higher. PULSAR's token time has no spread at all and its answer depends on
the input only. Not explained, written as measured: under load some GPU steps were faster than
without it (the GPU clock was not recorded), and at batch 16 under load the first step of every
run took 38–43 ms.

## Limits

One GPU model (A10G), one driver, PyTorch eager without CUDA graphs. A server with a fixed
batch size would make fp32 / bf16 repeatable on this GPU, but not equal to batch 1. A PULSAR
receipt does not prove which card produced the answer (nothing on the card signs).
