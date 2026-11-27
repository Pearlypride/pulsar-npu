# PULSAR NPU

**English** · [Русский](README.ru.md)

PULSAR is an open INT8 neural-network inference accelerator for the edge: a
weight-stationary systolic array with on-chip scratchpads, a post-processing
unit and a small ISA, plus everything around it — RTL, simulator, compiler and
benchmarks — in one open repository.

> Status: **Stage 5 — DDR, guaranteed latency, small boards.** A DDR model (row misses,
> refresh) with several bursts in flight runs in RTL and in the compiler's predictor; the
> compiler reports ideal latency and a guaranteed upper bound, and no RTL run exceeds it.
> Batch-1 FC (LLM-like) uses 80 % of DDR bandwidth. A time-multiplexed requantization unit
> lets the whole MNIST-CNN run on a Colorlight i9 (N = 8). Fmax/TOPS/W are estimates
> ([results](benchmarks/results/efficiency.md)).

## Goals

1. **Performance per watt on edge inference** — CNNs and small transformers,
   INT8 weights/activations, INT32 accumulation. We do not try to beat
   datacenter GPUs on raw throughput.
2. **A fully open stack**: RTL → cycle-accurate simulation → ONNX compiler →
   reproducible benchmarks. Anyone can rebuild every number we publish.
3. **Bit-exact verification**: every hardware block is checked bit-for-bit
   against a NumPy golden model; the compiler is checked against ONNX Runtime.
4. **Portability**: vendor-neutral RTL that targets AMD/Xilinx and Lattice FPGAs
   (board not chosen yet), later possibly ASIC.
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
| 6     | `benchmarks/REPORT.md`: TOPS/W vs Jetson Orin Nano and Coral Edge TPU    | —      |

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
│   └── perf/         cycle / utilization / power reports
├── sw/tests/       pure-Python tests
├── syn/            Yosys synthesis + resource report
├── fpga/           vendor-specific flows (Xilinx, Lattice) — later
├── benchmarks/     models, scripts, REPORT.md (stage 6)
├── docs/           architecture, ISA, ADRs (EN + RU)
├── scripts/        tool installation / checks
└── .github/        CI
```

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
Distribution packages are usually too old (cocotb 2.x needs Verilator ≥ 5.036).

## License

[Apache License 2.0](LICENSE). Every source file carries an
`SPDX-License-Identifier: Apache-2.0` header (checked by `make spdx-check`).
