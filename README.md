# PULSAR NPU

**English** · [Русский](README.ru.md)

PULSAR is an open INT8 neural-network inference accelerator for the edge: a
weight-stationary systolic array with on-chip scratchpads, a post-processing
unit and a small ISA, plus everything around it — RTL, simulator, compiler and
benchmarks — in one open repository.

> Status: **Stage 7 — whole ResNet-18 on PULSAR, DDR3 (phase B) in simulation, latency
> jitter.** MaxPool / average pooling (new POOL instruction) and the residual Add (two
> GEMMs with diagonal weights, no new hardware) run on PULSAR, so ResNet-18 is one
> program: 10,027,683 cycles at N = 16, predicted = RTL to the cycle (ADR-0017). Phase B
> of the QMTECH XC7A100T board keeps the network in DDR3 behind LiteDRAM; the LiteDRAM
> memory path is modelled register by register, and the prediction equals the board-top
> RTL to the cycle in every counter (ADR-0018 / 0019). Jitter against ONNX Runtime on
> CPU / GPU: [benchmarks/results/jitter.md](benchmarks/results/jitter.md). Bring-up guide:
> [docs/board-bringup.md](docs/board-bringup.md) (RU). **Hardware plan:** the QMTECH board is
> not ordered; phase A stays the supported open-source target, phase B (DDR3) is frozen
> in simulation (ADR-0018). **First hardware:** AWS EC2 F2 (VU47P), N = 16 at 250 MHz, stage 13:
> outputs bit-exact in 1,088,705 runs, numbers and what the model does not yet describe in
> [benchmarks/results/f2_hw.md](benchmarks/results/f2_hw.md). **Stage 14:** with the network in
> the memory on the chip (SRAM-only) every run on the card takes the same number of cycles,
> equal to the model (below). Next: AMD KV260.

## Determinism on hardware

![MNIST on AWS F2: cycles per inference through DDR4 and from the on-chip memory](docs/img/f2_determinism.en.svg)

**Measured on AWS F2 (VU47P)**, stage 14. One bitstream (AFI `agfi-09c0233d5eaca2723`, N = 16,
250 MHz), one network (MNIST-CNN, INT8), the memory chosen by a register:

| memory | runs | different cycle counts | min / median / max, cycles | cycle model |
|---|---:|---:|---|---|
| on the chip (SRAM-only, 1 MiB of UltraRAM) | 5,000 | **1** | 25,212 / 25,212 / 25,212 | 25,212: **equal in every run** |
| DDR4 (the shell's controller) | 5,000 | 464 | 26,849 / 27,040 / 27,333 | a range over stall phases, 26,898 – 27,341 (93 % of the runs inside); bound 37,435, no run above |

From the on-chip memory the session made 605,554 runs in 6 series (self-test, MNIST INT8,
MNIST with 4-bit weights AF4, another compiler layout, 5 minutes back to back, and again
after the DDR4 runs): each series gave one cycle count, the one the model computed before
the session. In the 17,000 runs that recorded them, all 10 hardware counters and all 16
registers of the memory port equal the model too, and the DDR4 port saw no request. Every
output is bit-exact. The policy "no
external memory in the loop — latency known to the cycle" now holds on a real device, for
networks that fit 1 MiB. All numbers: [benchmarks/results/f2_det.md](benchmarks/results/f2_det.md);
the design: [ADR-0028](docs/decisions/0028-sram-only-mode-f2.md).

![ResNet-18 on AWS F2: cycles per run through DDR4 and from the on-chip memory](docs/img/f2_determinism_resnet18.en.svg)

**Measured on AWS F2 (VU47P)**, stage 15: the same on a real network. ResNet-18 with 4-bit AF4
weights (13.5 MiB with the program and the activations) lies entirely in 16 MiB of UltraRAM on
the chip. One bitstream (AFI `agfi-00861003f9dd3d63a`, N = 16, 250 MHz):

| memory | runs | different cycle counts | min / median / max, cycles | time of a run | cycle model |
|---|---:|---:|---|---|---|
| on-chip (SRAM-only, 16 MiB of UltraRAM) | 2,000 | **1** | 10,016,402 / 10,016,402 / 10,016,402 | **40.066 ms**, always | 10,016,402: **equal in every run** |
| DDR4 (the AWS shell's controller) | 2,000 | 1,314 | 10,117,954 / 10,118,917 / 10,121,446 | 40.472 – 40.486 ms | the model's ranges do not hold the runs; bound 11,036,903, no run above it |

In all, ResNet-18 ran from the on-chip memory 8,206 times in three series (2,000, another
1,000 after the DDR4 runs, and 5,206 in five minutes): 10,016,402 cycles every time, the number
the model gave before the session; all 10 counters and 16 memory-port registers equal the
model too in each of the 3,000 runs that recorded them. The control on the same bitstream:
self-test 3,755, MNIST 25,351, MNIST AF4 23,864 cycles, 5,000 runs each, all equal to the
model. Every output is bit-exact. Timing met 250 MHz with +0.002 ns of slack; the frequency
was not lowered. The session comes with evidence: the instance's metadata, the AFI as the
card reports it, and SHA-256 of the raw files. All numbers:
[benchmarks/results/f2_det16.md](benchmarks/results/f2_det16.md); the memory:
[ADR-0029](docs/decisions/0029-sram-16mib-f2.md).

Next to public Jetson, Coral and GPU numbers, with every limitation spelled out:
[benchmarks/REPORT.md](benchmarks/REPORT.md). Raw data of every session, their hashes and how
to check them yourself: [docs/evidence/](docs/evidence/README.md).

## A language model on the chip

**Measured on AWS F2 (VU47P)**, stage 18. `stories15M` (llama2.c, MIT; 15.2 M weights, 6 layers,
context 256) with 4-bit AF4 weights lies whole in the 16 MiB of UltraRAM on the chip: image
11.40 MB with the program, KV cache in its own on-chip memory. One bitstream (AFI
`agfi-05420aa03c5406733`, N = 16, 250 MHz, post-route slack +0.013 ns), one program run per
token, greedy decoding on the card:

| memory | token runs | wrong tokens | different cycle counts | cycles per token | tokens/s (card time) | cycle model |
|---|---:|---:|---:|---|---:|---|
| on-chip (SRAM-only) | 26,520 | 0 | **1** | **1,741,573**, at every position 0 … 254 | 143.5 | 1,741,573: **equal in every run**, all ten counters |
| DDR4 (the AWS shell's controller) | 22,440 | 0 | 2,586 | 1,849,633 … 1,853,935 | 135.1 | no exact number (1,854,907 at refresh phase 0) |

Eight prompts were continued to the full context (2,040 tokens a pass, 13 passes from the
on-chip memory); every token equals the integer reference in software. A sample from the card:

> **Once upon a time**, there was a little girl named Lily. She loved to play outside and
> explore the world around her. One day, she went on a walk with her mom and saw a big,
> scary dog. Lily was scared and didn't know what to do.

The quantized model has 1.093× the float perplexity on TinyStories (software, 65,280 tokens).
What is new in hardware: one transformer unit next to the array (normalization, rotary
positions, attention over the on-chip KV memory, gated MLP, arg-max), every operation with a
fixed number of cycles. All numbers: [benchmarks/results/f2_llm.md](benchmarks/results/f2_llm.md);
how it works: [docs/llm-f2.md](docs/llm-f2.md); the plan and its amendments:
[ADR-0030](docs/decisions/0030-llm-on-chip-f2.md).

**Stage 22, measured on AWS F2 (VU47P):** the same model at **471,198 cycles per token, 530.6 tokens
per second** (3.70× the 143.5 above), still one cycle count for all 26,520 token runs and every
token equal to the reference. A 512-bit weight path feeds eight weight rows per cycle into the array
(new AFI, configuration `n16w`, 250 MHz, post-route slack +0.001 ns; rebuilt in stage 23 with a slack
of +0.125 ns and the same cycle count, session s7). On stories15M at batch 1 that
is 2.60× the A10G of stage 19 (4.903 ms per token); in batch mode the GPU's total throughput is
higher (12,703 tokens per second at batch 64). ResNet-18 does not fit the on-chip memory of
`n16w` and runs through the DDR4 there; that is left as it is: **`n16t` is the configuration for
CNNs** (ResNet-18 from the on-chip memory, one cycle count), `n16w` the one for the language model. [ADR-0032](docs/decisions/0032-llm-speed-one-fpga.md),
[f2_llm_s6b.md](benchmarks/results/f2_llm_s6b.md).

**Stage 23, measured on AWS F2 (VU47P):** the whole of **stories42M** (42 M weights, 8 layers, 4-bit
weights) on one card: **1,228,951 cycles per token, 203.4 tokens per second**, one cycle count for all
26,520 token runs, equal to the cycle model, every token equal to the reference. Configuration `n16x`:
28 MiB of on-chip memory in UltraRAM and block RAM (802 of the region's 864 UltraRAM blocks); post-route
slack +0.128 ns on the main 250 MHz clock, +0.041 ns on the worst clock of the build (the DDR4
controller's). stories15M on the same bitstream keeps its 471,198 cycles. Through the DDR4 the same
model gives 3,094 different cycle counts. Against an A10G at batch 1 (measured on GPU NVIDIA A10G,
fp32, 6.355 ms per token) that is 1.29×; in batch mode the GPU's total throughput is higher (9,280
tokens per second at batch 64). An FPGA prototype, not silicon.
[ADR-0033](docs/decisions/0033-llm-two-fpga.md), [f2_llm_s8.md](benchmarks/results/f2_llm_s8.md),
[gpu_vs_pulsar_s8.md](benchmarks/results/gpu_vs_pulsar_s8.md).

## Goals

1. **Performance per watt on edge inference** — CNNs and small transformers,
   INT8 weights/activations, INT32 accumulation. We do not try to beat
   datacenter GPUs on raw throughput.
2. **A fully open stack**: RTL → cycle-accurate simulation → ONNX compiler →
   reproducible benchmarks. Anyone can rebuild every number we publish.
3. **Bit-exact verification**: every hardware block is checked bit-for-bit
   against a NumPy golden model; the compiler is checked against ONNX Runtime.
4. **Portability**: vendor-neutral RTL that targets AMD/Xilinx and Lattice FPGAs
   (KV260 and QMTECH XC7A100T, Lattice ECP5 boards), later possibly ASIC.
5. **Honest benchmarks**: every number is labelled *measured*, *estimate* or
   *cited* (see [benchmarks/README.md](benchmarks/README.md)).

### Non-goals (MVP)

Training, floating point, sparsity, multi-chip, ASIC tape-out.

## Architecture (MVP)

```
              AXI4-Lite (CSR)                AXI4 (data)
                   │                              │
          ┌────────▼────────┐            ┌────────▼────────┐
          │   Controller    │──commands─►│       DMA       │
          │ fetch / decode  │            └──┬──────────┬───┘
          │   sequencer     │               │          │
          └───┬─────────┬───┘        ┌──────▼───┐ ┌────▼─────┐
              │         │            │  Weight  │ │  Activ.  │  double-buffered
              │         │            │  SPAD    │ │  SPAD    │  scratchpads
              │         │            └──────┬───┘ └────┬─────┘
              │         │                   │ preload  │ stream (skewed)
              │         │            ┌──────▼──────────▼─────┐
              │         └───────────►│  N×N systolic array   │  INT8 × INT8
              │                      │  (weight-stationary)  │  → INT32
              │                      └──────────┬────────────┘
              │                      ┌──────────▼────────────┐
              │                      │ Accumulator buffer    │  INT32
              │                      └──────────┬────────────┘
              │                      ┌──────────▼────────────┐
              └─────────────────────►│ Post-proc: bias, ReLU/│  INT32 → INT8
                                     │ GELU LUT, requantize  │  → output buffer → DMA
                                     └───────────────────────┘
```

Details: [docs/architecture.md](docs/architecture.md) · ISA draft: [docs/isa.md](docs/isa.md)
· design decisions: [docs/decisions/](docs/decisions/).

## Roadmap

| stage | deliverable                                                              | status |
|-------|--------------------------------------------------------------------------|--------|
| 0     | Repo skeleton, Makefile, CI (lint, tests, resource report), docs         | done   |
| 1     | Processing element (PE) + tests                                          | done   |
| 2     | N×N systolic array, GEMM vs NumPy on random + INT8-corner matrices       | done   |
| 3     | Scratchpads, DMA, controller, post-proc; executes ISA programs           | done   |
| 4     | Python compiler: quantized ONNX → PULSAR binary (MNIST-CNN, then ResNet-18) | done |
| 5     | Cycle-accurate report (cycles, array utilization, memory traffic), power estimate | done |
| 6     | Board port: QMTECH XC7A100T with openXC7, UART loader, on-chip memory (phase A); DDR3 plan (phase B) | done (board not run yet) |
| 7     | Whole ResNet-18 on PULSAR (POOL, residual Add, DAG compiler); phase B: DDR3 via LiteDRAM in simulation, cycle-exact memory model; latency-jitter benchmark vs CPU / GPU | done in simulation (QMTECH frozen) |
| 8     | AWS EC2 F2 (VU47P): PULSAR behind the AWS shell, DDR4 / HBM, Vivado build, first run on hardware | part A done (CL, whole-CL simulation, host software, build scripts; ADR-0021, [docs/f2-bringup.md](docs/f2-bringup.md)); part B: AFI built and simulated with the real DDR4 controller (stage 8c), first run on the card in stage 13 |
| 9     | Weight formats below 8 bits (INT4 / INT3 / INT2, codebooks) decoded in front of the array (`W_PACK`), per-layer automatic choice in the compiler | done in simulation (ADR-0024, [docs/weight-formats.md](docs/weight-formats.md), [benchmarks/results/wfmt.md](benchmarks/results/wfmt.md)) |
| 10    | GPTQ in the compiler: weight codes chosen on calibration data, same formats and hardware; LLM path analysis | done in simulation (ADR-0025, ADR-0026, [benchmarks/results/wfmt.md](benchmarks/results/wfmt.md)) |
| 11    | A small language model (SmolLM2-135M) through the weight path, in software: integer reference, GPTQ with sequential Hessians, perplexity and ARC-Easy; what the stage-10 accuracy holds for | done in software, no hardware ([docs/llm.md](docs/llm.md), ADR-0026, [benchmarks/results/llm.md](benchmarks/results/llm.md)) |
| 12    | Weight decoder v2: 4-bit multiplier and zero point per lane (`W_AFF`, `W_ZP`), AF4 / AF3; row scale chosen per network; CNN accuracy measured inside and outside the calibration classes | done in simulation (ADR-0027, [benchmarks/results/wfmt.md](benchmarks/results/wfmt.md), [benchmarks/results/llm.md](benchmarks/results/llm.md)) |
| 13    | First run on AWS F2 (VU47P): self-test, MNIST and ResNet-18 on the card, hardware counters against the model, DDR4 model calibrated on micro programs, 32-minute stability run | **measured on AWS F2 (VU47P)**, N = 16, 250 MHz: 1,088,705 runs, every output bit-exact; median MNIST 26,894 cycles (107.6 µs), ResNet-18 10,291,802 cycles (41.2 ms). Cycle counts are not reproducible on the card; the calibrated model is within 3.1 % / 1.0 % / 0.02 % of the medians (self-test / MNIST / ResNet-18) and every run is below the bound ([benchmarks/results/f2_hw.md](benchmarks/results/f2_hw.md), ADR-0021) |
| 14    | SRAM-only mode on AWS F2: the network in 1 MiB of UltraRAM on the chip, chosen by a register next to the DDR4; weight decoder v2 and memory-port measurement registers in the same AFI; a model of the DDR4 controller's shared command path | **measured on AWS F2 (VU47P)**, 250 MHz (post-route WNS +0.036 ns): 605,554 runs from the on-chip memory, every series one cycle count equal to the model (MNIST 25,212; AF4 23,758), counters and port registers equal in the 17,000 runs that recorded them; through the DDR4 on the same bitstream 464 different cycle counts in 5,000 runs. The command-path model, fitted on stage-13 data only, puts 93 % of the new MNIST runs inside its range (stage-13 model: 17 %) ([benchmarks/results/f2_det.md](benchmarks/results/f2_det.md), [f2_bus.md](benchmarks/results/f2_bus.md), ADR-0028) |
| 15    | ResNet-18 in SRAM-only on AWS F2: 16 MiB of UltraRAM on the chip (16 banks, read latency 16 cycles), a new AFI; evidence collected for every session (instance metadata, the AFI as the card reports it, SHA-256 of the raw files) | **measured on AWS F2 (VU47P)**, 250 MHz (slack +0.002 ns): ResNet-18 AF4, 8,206 runs, 10,016,402 cycles (40.066 ms) in each = the model; through DDR4 1,314 different counts in 2,000 runs |
| 16    | Evidence package of the three F2 sessions (`docs/evidence/`: AFI, instance, card description, hashes, how to recompute and how to repeat) and `benchmarks/REPORT.md`: measured latency and determinism next to public Jetson / Coral / GPU numbers, TOPS/W as an estimate, limitations | **measured on AWS F2 (VU47P)** (from the stored sessions): ResNet-18 40.066 ms on-chip, spread 0; TOPS/W 0.010 – 0.015 (**estimate**, card power reading not taken during runs) |
| 17    | Investor deck on the Lab's presentation engine (13 slides, RU / EN, PDF by `make lab-pdf-investor`): measured F2 results, the stack, compression, evidence, an honest comparison, limitations, roadmap, ask; every figure checked against `benchmarks/results` and `docs/evidence` by a test ([docs/lab.md](docs/lab.md)) | done; no new measurement |
| 18    | A small language model whole on the chip of AWS F2: `stories15M` in AF4 in 16 MiB of UltraRAM, a transformer unit with fixed cycles per operation, on-chip KV cache, one program run per token | **measured on AWS F2 (VU47P)**: 26,520 token runs from the on-chip memory, every token bit-exact, 1,741,573 cycles each, equal to the cycle model; 143.5 tokens/s ([benchmarks/results/f2_llm.md](benchmarks/results/f2_llm.md), ADR-0030, [docs/llm-f2.md](docs/llm-f2.md)) |

Each stage ends with green tests and a commit; the next stage does not start
until the current one is covered by tests.

## Repository layout

```
.
├── rtl/            synthesizable SystemVerilog (pulsar.f = filelist)
├── sim/            cocotb + Verilator testbenches, one dir per block
├── sw/pulsar/      Python package
│   ├── golden/       bit-exact NumPy reference models
│   ├── isa/          encoder / decoder / assembler
│   ├── compiler/     ONNX → PULSAR
│   ├── perf/         cycle / utilization / power reports
│   ├── board/        pulsar-board CLI (UART protocol, board sessions)
│   └── lab/          pulsar-lab: live view of builds, tests, metrics (docs/lab.md)
├── sw/tests/       pure-Python tests
├── syn/            Yosys synthesis + resource report
├── fpga/           board wrappers: common/ (UART loader, AXI BRAM, Wishbone bridge),
│                   xilinx/, sim/, qmtech_xc7a100t/ (tops, XDC, filelists),
│                   litedram/ (LiteDRAM DDR3 core generator, phase B),
│                   aws_f2/ (AWS F2 Custom Logic, floorplan, HDK build scripts)
├── benchmarks/     models, scripts, results/ (MNIST, ResNet-18, jitter), REPORT.md
├── asic/           OpenLane 2 configs (sky130), asic/run.sh (docs/asic.md)
├── docs/           architecture, ISA, ADRs (EN + RU)
├── scripts/        tool installation / checks
└── .github/        CI
```

## Lab (live view)

`make lab` → http://127.0.0.1:8770: builds (nextpnr / Yosys, die map), tests, model vs RTL,
local CI, metrics with history, Claude Code actions, commits and ADRs, Vivado builds (F2),
OpenLane runs, and the "Chip 3D" tab (incl. Live: development on the 3D chip), live from files on
disk. A showcase layout with an engineer mode, a deep zoom into the GDS down to single wires,
and a one-button fullscreen presentation (`?present=1`). [docs/lab.md](docs/lab.md).

## Cloud worker

The heavy runs (`make ci`, `test-rtl`, `test-random-init`, `latency`, `bench`, `asic`) go to a
disposable AWS spot instance (`scripts/cloud.sh`, c7a.4xlarge) when the AWS profile `pulsar`
exists; `CLOUD=0` runs them here. It stops itself after 20 idle minutes. ADR-0023,
[docs/cloud.md](docs/cloud.md).

## Getting started

Requirements: Python ≥ 3.10, Verilator ≥ 5.036, Yosys, Verible, GNU Make.

```bash
make venv          # .venv with numpy, pytest, cocotb
make check-tools   # verify the toolchain
make test          # Python + RTL tests
make lint          # Verible lint
make synth         # Yosys resource estimates
make help          # all targets
```

Toolchain installation (versions pinned in `scripts/versions.env`, same as CI):

```bash
scripts/install_oss_cad_suite.sh   # Verilator, Yosys, nextpnr -> ~/tools/oss-cad-suite (~3 GB)
scripts/install_verible.sh         # Verible -> ~/.local/opt/verible
source scripts/env.sh              # optional: tools + .venv in an interactive shell
```

The Makefile picks up `~/tools/oss-cad-suite` and `~/.local/bin` by itself.

FPGA board (QMTECH XC7A100T, see [docs/board-bringup.md](docs/board-bringup.md)):

```bash
scripts/install_openxc7.sh            # openXC7 from source into ~/tools/openxc7, no sudo
scripts/build_qmtech.sh pulsar        # bitstream (also: blink, bridge)
scripts/flash_qmtech.sh sram build/fpga/pulsar/pulsar_qmtech_top.bit
pulsar-board selftest                 # output + cycle counters vs prediction
pulsar-board run mnist --image 0
# phase B (DDR3, ResNet-18): build ddr3, then
pulsar-board --ddr3 build/fpga/ddr3-litedram-SSTL15/csr.json ddr3-init
pulsar-board --ddr3 build/fpga/ddr3-litedram-SSTL15/csr.json run resnet18 --image synthetic:0
```
Distribution packages are usually too old (cocotb 2.x needs Verilator ≥ 5.036).

## License

[Apache License 2.0](LICENSE). Every source file carries an
`SPDX-License-Identifier: Apache-2.0` header (checked by `make spdx-check`).
