# Architecture Decision Records / Архитектурные решения

Format: [0000-template.md](0000-template.md). One decision per file, numbered,
never deleted — a reversed decision gets a new ADR with status *Superseded by*.

Формат — [0000-template.md](0000-template.md). Одно решение на файл, нумерация
сквозная, файлы не удаляются — отменённое решение получает новый ADR и статус
*Superseded by*.

| #    | title                                                   | status   |
|------|---------------------------------------------------------|----------|
| 0001 | [Verification flow: cocotb + Verilator, shared golden models](0001-verification-flow.md) | Accepted |
| 0002 | [Vendor-neutral RTL: SV subset, reset, memories](0002-vendor-neutral-rtl.md) | Accepted |
| 0003 | [PE weight double-buffering with a flip token](0003-pe-weight-double-buffering.md) | Accepted, amended by 0004 |
| 0004 | [Column-skewed drop-off weight preload](0004-column-skewed-drop-off-preload.md) | Accepted |
| 0005 | [Skew and de-skew inside the array](0005-skew-inside-array.md) | Accepted |
| 0006 | [ISA encoding and execution model](0006-isa-and-execution-model.md) | Accepted |
| 0007 | [Implicit im2col with 2-D activation addressing](0007-implicit-im2col.md) | Accepted |
| 0008 | [Requantization arithmetic](0008-requantization.md) | Accepted |
| 0009 | [Memory system, DMA and double buffering](0009-memory-system-and-dma.md) | Accepted |
| 0010 | [Compiler architecture and v2 extension points](0010-compiler-architecture.md) | Accepted |
| 0011 | [Deterministic latency: static prediction checked against RTL](0011-deterministic-latency.md) | Accepted |
| 0012 | [DDR model, bursts in flight, guaranteed latency bound](0012-ddr-model-and-wcet.md) | Accepted |
| 0013 | [Time-multiplexed requantization and width tiling](0013-shared-requantization.md) | Accepted |
| 0014 | [How Fmax, TOPS and TOPS/W are estimated](0014-fmax-and-power-estimates.md) | Accepted |
| 0015 | [QMTECH XC7A100T, phase A: open toolchain, on-chip memory, UART loader](0015-qmtech-board-phase-a.md) | Accepted |
| 0016 | [DDR3 on the QMTECH board (phase B): LiteDRAM plan and timing model](0016-qmtech-ddr3-phase-b.md) | Superseded by 0018 |
| 0017 | [Pooling and residual Add in hardware; DAG networks](0017-pooling-and-residual-add.md) | Accepted |
| 0018 | [Phase B: LiteDRAM DDR3 core, host-side init, calibrated DDR3 bound](0018-qmtech-ddr3-litedram.md) | Frozen (board not ordered), amended by 0019 |
| 0019 | [Cycle-exact model of the LiteDRAM memory path](0019-cycle-exact-litedram-model.md) | Accepted |
| 0020 | [Open ASIC flow: OpenLane 2 + sky130 in Docker, no SRAM macros yet](0020-open-asic-flow-sky130.md) | Accepted |
| 0021 | [AWS EC2 F2: CL on the Small Shell, cycle-exact CL path, DDR4 assumptions to calibrate](0021-aws-f2-port.md) | Accepted |
| 0022 | [Reset policy: no write before reset, reviewed unreset registers, random-initial-state regression](0022-reset-policy.md) | Accepted |
| 0023 | [Cloud worker: disposable spot instance, persistent data volume, three guards](0023-cloud-worker.md) | Accepted |
| 0024 | [Weight formats below 8 bits: packed tiles, fixed-latency decoder, per-layer choice in the compiler](0024-sub-8-bit-weight-formats.md) | Accepted |
| 0025 | [GPTQ in the compiler: codes chosen on the layer output, format and hardware unchanged](0025-gptq.md) | Accepted |
| 0027 | [Weight decoder v2: a 4-bit multiplier and a zero point per lane and tile group](0027-weight-decoder-v2.md) | Accepted |
| 0028 | [SRAM-only mode on AWS F2: an on-chip memory with an exact timing contract, chosen by a register](0028-sram-only-mode-f2.md) | Accepted |
| 0029 | [16 MiB of on-chip memory on AWS F2: banks behind a register tree, a longer but still exact read latency](0029-sram-16mib-f2.md) | Accepted |
| 0030 | [A small language model whole on the chip of AWS F2: the plan of stage 18](0030-llm-on-chip-f2.md) | Accepted |
| 0031 | [PULSAR against a GPU: one answer under any load, the spread of token time, a receipt for an answer (stage 19)](0031-pulsar-vs-gpu.md) | Accepted |
| 0032 | [Tokens per second on one FPGA without losing determinism: profile, options, the 512-bit weight path (stage 22)](0032-llm-speed-one-fpga.md) | Accepted |
| 0033 | [A language model on two FPGAs of one f2.12xlarge: feasibility first (stage 23)](0033-llm-two-fpga.md) | Proposed |
| 0026 | [The way to a transformer / LLM: what GPTQ and the packed weights cover, what the hardware lacks](0026-llm-path.md) | Proposed; stage-11 amendment with software measurements |

Candidates (not written yet): GEMV / batch-1 mode and INT8 packing in DSP48E2 (stage 5),
16-bit requantization multiplier, accumulate across K tiles inside the array (energy),
Vivado timing closure on the control paths.
