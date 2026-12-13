# PULSAR benchmark report (stage 16)

Russian: [REPORT.ru.md](REPORT.ru.md). Raw data and how to check them:
[docs/evidence/](../docs/evidence/README.md).

Every number on this page carries one of four labels: **measured on AWS F2 (VU47P)**,
**measured on the laptop** (stage 7), **public** (with its source), **estimate**. Nothing
else is mixed in.

## 1. What was measured: latency and determinism on the card

One PULSAR configuration (N = 16, 16 × 16 INT8 array, 250 MHz, measured 250.0010 MHz) on an
AWS F2 FPGA. Cycles are PULSAR's own counter from START to DONE: the time the accelerator
needs for one inference, **without** the host program, PCIe transfers of the input and output,
and the operating system. 1 cycle = 4 ns.

### ResNet-18, 4-bit weights (AF4), one image (session s3, 2026-12-13)

| memory | runs | distinct cycle counts | min / median / max, cycles | median, ms | p99 − p50 | (max − min) / median | model |
|---|---:|---:|---|---:|---:|---:|---|
| on-chip (16 MiB UltraRAM) | 2,000 + 1,000 + 5,206 | **1** | 10,016,402 | **40.066** | **0** | **0** | 10,016,402: equal in every run |
| DDR4 (AWS shell controller) | 2,000 | 1,314 | 10,117,954 / 10,118,917 / 10,121,446 | 40.476 | 1,981 cycles (7.9 µs) | 3.5 × 10⁻⁴ | bound 11,036,903 (44.15 ms), no run above |

### MNIST CNN, INT8, one image (sessions s2, s3)

| memory | runs | distinct cycle counts | min / median / max, cycles | median, ms | (max − min) / median | model |
|---|---:|---:|---|---:|---:|---|
| on-chip, 1 MiB (s2) | 5,000 + 588,554 + 1,000 | **1** | 25,212 | 0.1008 | **0** | equal in every run |
| on-chip, 16 MiB (s3) | 5,000 | **1** | 25,351 | 0.1014 | **0** | equal in every run |
| DDR4 (s3) | 5,000 | 461 | 26,850 / 27,027 / 27,338 | 0.1081 | 1.8 × 10⁻² | bound 37,435, no run above |
| DDR4 (s1, 32-minute soak and series) | 985,675 | — | 26,624 / 26,894 / 27,174 | 0.1076 | 2.0 × 10⁻² | bound 37,322, no run above |

In all, 628,760 runs from on-chip memory in 12 series over two bitstreams (self-test, MNIST
INT8 and AF4, a second compiler layout, ResNet-18 AF4, two 5-minute soaks): every series one
cycle count, the one the cycle model computed before the session.
Every output of every session is bit-exact with the golden model. Sources:
[f2_det16.md](results/f2_det16.md), [f2_det.md](results/f2_det.md),
[f2_hw.md](results/f2_hw.md).

**What "deterministic" means here, exactly.** The accelerator's own time is a constant. The
time a user sees also contains the host: in the session the full `bench` loop (input load
through PCIe, start, wait, output read, comparison with the golden model) took 57 ms per
ResNet-18 run on average, measured with the host's clock and not analysed further. Making that
part deterministic is a question of the host system (a real-time OS, polling, pinned memory),
not of the accelerator, and it is not measured here.

## 2. Next to public numbers: latency and spread

**These are not the same measurement.** PULSAR's numbers are the accelerator's own counter
(START to DONE). MLPerf SingleStream measures from LoadGen issuing a query to its completion,
so it includes the host software and the transfers. Coral's table counts model execution
without preprocessing. The networks differ too: ResNet-18 here, ResNet-50 v1.5 at 224 × 224
in MLPerf, ResNet-50 at 299 × 299 on Coral; PULSAR is a 256-MAC array, the others are far
larger. Read the table for the *shape* of the distribution, not for who is faster.

| device | network, conditions | min | median | p99 | max | p99 − median | (max − min) / median | label, source |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PULSAR, on-chip memory (F2, 250 MHz) | ResNet-18 AF4, 1 image, 8,206 runs | 40.066 ms | 40.066 ms | 40.066 ms | 40.066 ms | **0** | **0** | measured on AWS F2 (VU47P) |
| PULSAR, DDR4 (F2, 250 MHz) | ResNet-18 AF4, 1 image, 2,000 runs | 40.472 ms | 40.476 ms | 40.484 ms | 40.486 ms | 7.9 µs | 3.5 × 10⁻⁴ | measured on AWS F2 (VU47P) |
| Jetson AGX Orin 64 GB | ResNet-50 v1.5 INT8, TensorRT 8.5.2, SingleStream, 600 s | 0.623 ms | 0.636 ms | 0.644 ms | 1.079 ms | 7.6 µs | 0.72 | public: MLPerf Inference v3.1 Edge Closed, [`Orin_TRT` log](https://github.com/mlcommons/inference_results_v3.1/blob/main/closed/NVIDIA/results/Orin_TRT/resnet50/SingleStream/performance/run_1/mlperf_log_summary.txt) (Sep 2023) |
| Jetson Orin NX 16 GB | same | 1.067 ms | 1.078 ms | 1.086 ms | 1.608 ms | 7.7 µs | 0.50 | public: [`Orin_NX_TRT` log](https://github.com/mlcommons/inference_results_v3.1/blob/main/closed/NVIDIA/results/Orin_NX_TRT/resnet50/SingleStream/performance/run_1/mlperf_log_summary.txt) |
| NVIDIA L4 (datacenter GPU) | same | 0.333 ms | 0.346 ms | 0.354 ms | 0.597 ms | 8.6 µs | 0.76 | public: [`L4x1_TRT` log](https://github.com/mlcommons/inference_results_v3.1/blob/main/closed/NVIDIA/results/L4x1_TRT/resnet50/SingleStream/performance/run_1/mlperf_log_summary.txt) |
| Coral Edge TPU, USB Accelerator + Xeon Gold 6154 | ResNet-50 V1 299 × 299, TFLite | — | 49 ms (time per inference) | — | — | not published | not published | public: [coral.ai benchmarks, Table 1](https://coral.ai/docs/edgetpu/benchmarks/) (no date) |
| Coral Dev Board | same | — | 56 ms | — | — | not published | not published | same |
| RTX 4050 Laptop GPU, ONNX Runtime | ResNet-18 INT8 QDQ, batch 1, wall clock | — | 5.709 ms | 12.737 ms | 16.168 ms | 7.0 ms | 2.33 | measured on the laptop, stage 7 ([jitter.md](results/jitter.md)) |
| i5-13420H, one shielded core, ONNX Runtime | same | — | 33.697 ms | 38.483 ms | 41.867 ms | 4.8 ms | 0.30 | measured on the laptop, stage 7 |

Medians and percentiles of the MLPerf rows are taken from the raw LoadGen logs (MLPerf's
headline is the 90th percentile: 0.640 / 1.082 / 0.349 ms); the ratios are computed here. In
the power-limited MLPerf submissions the tails are longer (AGX Orin MaxQ: max 122 ms against a
median of 1.31 ms, [`Orin_TRT_MaxQ` log](https://github.com/mlcommons/inference_results_v3.1/blob/main/closed/NVIDIA/results/Orin_TRT_MaxQ/resnet50/SingleStream/performance/run_1/mlperf_log_summary.txt)).
Two papers explain where such variation comes from on Jetson: Liu et al. analyse DNN
inference time variation from data, I/O, model, runtime and hardware
([arXiv:2209.05487](https://arxiv.org/abs/2209.05487), 2022), and a 2026 preprint shows that
Orin latency depends on the memory-clock state that the compute governor does not see
([arXiv:2606.16106](https://arxiv.org/abs/2606.16106)). Their tables were not checked for this
report, so no number is quoted from them. For the Edge TPU no repeated-run spread was found.

What the comparison does show: in absolute terms the bulk of every distribution is narrow
(p99 − median about 8 µs for the Jetsons, the L4 and PULSAR through DDR4), which for a 0.6 ms
inference is 1.2 % and for PULSAR's 40 ms is 0.02 %. The difference is in the tails (the
MLPerf maxima lie 0.5 – 0.8 of a median above the minimum) and, above all, in the on-chip mode, where there is no
distribution at all and the number is known before the run. A GPU with a cycle model and a
proven bound is not something public data offer.

## 3. TOPS and TOPS/W

| | value | label |
|---|---:|---|
| PULSAR peak, 2 · N² · f = 2 · 256 · 250 MHz | 0.128 TOPS | computed |
| PULSAR effective on ResNet-18 (3.628 G operations ¹ in 40.066 ms) | 0.091 TOPS (71 % of peak) | from measured cycles |
| FPGA core power reported by the card (`fpga-describe-local-image -M`, Vccint, whole FPGA: AWS shell + PULSAR, 1 W steps) | 8 W (max 9 W) after the AFI load; 6 W after the session | read on the card, **not during the runs** |
| PULSAR TOPS/W on ResNet-18, 0.091 TOPS / 6 – 9 W | **0.010 – 0.015 TOPS/W** | **estimate** |
| the same, stage-5 model: dynamic energy of the accelerator and its DRAM traffic only (KV260) | 0.05 – 0.15 TOPS/W | estimate ([efficiency.md](results/efficiency.md)) |
| Coral Edge TPU: 4 TOPS INT8 at 2 W | 2 TOPS/W (peak) | public: [USB Accelerator datasheet](https://gweb-coral-full.uc.r.appspot.com/static/files/Coral-USB-Accelerator-datasheet.pdf) v1.4 |
| Jetson Orin Nano 8 GB: 20 TOPS INT8 dense (40 sparse) at 15 W | 1.3 TOPS/W dense (peak) | public: [NVIDIA, JetPack 6.2 blog](https://developer.nvidia.com/blog/nvidia-jetpack-6-2-brings-super-mode-to-nvidia-jetson-orin-nano-and-jetson-orin-nx-modules), Table 2, Jan 2025 |
| Jetson Orin Nano 8 GB Super: 33 dense (67 sparse) at 25 W | 1.3 TOPS/W dense (peak) | same |

¹ 2 operations per MAC, 1.814 G MAC in the 21 convolution layers (stage 5); the final fully
connected layer adds 0.03 %.

Why the PULSAR line is an estimate and why it is not comparable with the others:

- **Energy was not measured during inference.** The card reports the FPGA core rail in whole
  watts; we read it twice, at the load and after the session, never while PULSAR was running.
  The figure includes the AWS shell (PCIe, DMA, the DDR4 controller), which is most of the
  design, and excludes the other rails (DDR4 memory, I/O). Reading the metric every second
  during a long run, against an idle reading, would give PULSAR's own share; it is not done.
- **FPGA against ASIC.** An FPGA implements the same logic with programmable lookup tables
  and routing. Kuon and Rose (IEEE TCAD 26(2), 2007, 90 nm) measured the gap for logic
  without hard blocks at about 35 × area, 3 – 4 × delay and about 14 × dynamic power, smaller
  when hard blocks (DSP, RAM) are used ([paper](https://www.eecg.utoronto.ca/~jayar/pubs/kuon/kuontcad06.pdf)).
  Coral and Jetson are ASICs. Dividing our number by such a factor would be guessing; the
  ratios show only that the gap is large and depends on the design.
- **Peak against measured.** The Coral and Jetson figures are the vendors' peak numbers per
  module power mode. PULSAR's 0.091 TOPS is what a real network achieved.
- **Size.** PULSAR here is 256 multipliers; the compared chips have thousands. TOPS/W of a
  small array is dominated by fixed costs (shell, clocks, memory interface).

The project's claim is not efficiency. It is that the latency of a network is a known
constant, and that is the claim this page measures on the card (for the accelerator's own
time; section 1).

## 4. Limitations

- **FPGA, not our own chip.** Every hardware number is PULSAR as FPGA logic on an AWS F2 card,
  behind the AWS shell. The ASIC path of the project (OpenLane, sky130) is synthesis and
  simulation only; no silicon exists.
- **Network size.** The on-chip mode holds 16 MiB: ResNet-18 with 4-bit weights (13.5 MiB)
  fits, ResNet-18 with INT8 weights does not, nor does anything larger. Larger networks run
  through DDR4, where the latency is bounded but not constant.
- **Timing at the limit.** The 16 MiB build met 250 MHz with +0.002 ns of slack. It works, as
  measured, but the next change to this design will need timing work, and a slower clock
  would be the fallback.
- **The DDR4 model is not exact for ResNet-18.** Neither of the two DDR4 models puts a single
  ResNet-18 run inside its predicted range: the median is 0.16 % above the range of the
  stage-13 model and 0.09 % below the range of the command-path model.
  The guaranteed bound holds (no run above it, 9 % margin). For MNIST the command-path model
  holds 92 % of runs.
- **Small scale of the sessions.** Three sessions, one instance type, one zone (us-east-1a),
  on 2026-12-11 and 2026-12-13; whether they ran on the same physical card is not known, and
  no temperature or supply condition was varied.
- **Host time is not deterministic and not measured as latency** (section 1).
- **Batch 1 only, INT8 / AF4 only, image classification only.** The LLM path of the project
  has not run on hardware.
- **s1 and s2 have weaker evidence than s3** (no hashes made on the instance; see
  [docs/evidence/](../docs/evidence/README.md)).
