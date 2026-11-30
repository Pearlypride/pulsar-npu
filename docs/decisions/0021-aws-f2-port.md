# ADR-0021: PULSAR on AWS EC2 F2 (VU47P, Small Shell)

- **Status:** accepted. Part A (no AWS) is done; part B (build, AFI, runs on F2) waits for
  the go-ahead and the F2 quota.
- **Date:** 2026-11-29

## Context

Stage 8 moves PULSAR from the QMTECH board (frozen, ADR-0018) to an AWS EC2 F2 FPGA:
- an AMD Virtex UltraScale+ VU47P, 3 SLRs, 9,024 DSP48E2;
- a 64 GB DDR4 RDIMM;
- 16 GiB of HBM.

The AWS HDK (aws-fpga, branch `f2`, HDK 2.4.0, Vivado 2024.1 – 2025.2) defines the shell
interfaces of a Custom Logic (CL). Two parts of the HDK matter here:
- **`sh_ddr`**, the DDR4 controller wrapper the CL must instantiate. It is shipped encrypted,
  in both its synthesis and its simulation version.
- **`clk_main_a0`**, which is fixed at 250 MHz in F2.

The project's promise is a latency that is measured to the cycle, or bounded with a stated
model (ADR-0011, ADR-0012). It has to survive the port.

## Decisions

1. **Small Shell; everything on `clk_main_a0` = 250 MHz.** No clock crossing in the CL:
   - the shell ports (OCL, PCIS, the `sh_ddr` AXI port) are on that clock;
   - F2 cannot change it (recipes A0–A2 all give 250 MHz);
   - `sh_ddr` crosses to the DDR4 controller clock internally.

   No AWS_CLK_GEN. An N = 32 that misses 250 MHz would need one, plus an AXI clock
   converter; that is not done and is listed under the N = 32 consequences.

2. **Our own data path, register outputs only** (`fpga/aws_f2`). PULSAR's AXI master
   (`AXI_DATA_W` bit, 1-bit IDs) goes to the 512-bit `sh_ddr` port through:
   - `pulsar_f2_upsizer`: one wide burst per narrow burst, beats unpacked and packed by lane.
   - `pulsar_f2_mux` port 0 (PULSAR); port 1 is PCIS.
   - `pulsar_f2_axi_pipe`.

   Every output of these modules is a register output (`pulsar_fifo` full / empty and
   state). That is why `pulsar.perf.f2.F2Path` can transcribe them exactly and run in
   lock-step with the RTL.

   Rejected: AMD's `axi_dwidth_converter` and SmartConnect IP. They are Vivado-only, cannot
   run in Verilator, and their internal timing cannot be transcribed, so the exact
   prediction of ADR-0011 would end at the CL boundary.

3. **One AXI ID toward the DDR4 for PULSAR's traffic.** AXI keeps responses of one ID in
   order, so the controller cannot reorder PULSAR's bursts:
   - the shell's DDR4 IP is configured with `Ordering = Normal`, which allows reordering
     inside the controller;
   - the upsizer restores PULSAR's two IDs from info FIFOs.

4. **PCIS shares the DDR4 port through an owner-per-channel mux.** Read and write channels
   each have an owner, and responses go to the owner, so the 16-bit PCIS IDs pass through
   unchanged.
   - When the other port asks, the owner gets no new requests and gives up the channel once
     its bursts are done. This bounds the host's wait, which matters because of the shell's
     8 µs PCIS timeout.
   - An idle PCIS owner parks the channel on PULSAR, so every program starts from the same
     mux state.
   - PCIS addresses are aligned down to 64 bytes. The byte lanes are in WSTRB, and the DDR4
     IP takes no narrow bursts.

5. **Host visibility of PCIS writes.** PCIe writes are posted, and the OCL path (START) does
   not wait for the PCIS path. So:
   - the CL counts PCIS write bursts in flight (CL register `0x1024`);
   - after a load, the host reads BAR4 once (a read cannot pass earlier writes on the link);
   - then it waits for the count to reach 0 before START (`session.sync_mem`).

6. **Floorplan.**
   - **SLR2:** all of PULSAR, the upsizer, the mux and the DDR pipe sit next to `sh_ddr`.
     The array is in one SLR, and the PULSAR ↔ DDR4 path never crosses an SLR.
   - **SLR1:** the first register stage of OCL and of PCIS, whose shell ports are in SLR1.
     Each link crosses between two registers (`small_shell_cl_pnr_user.xdc`; clock-region
     ranges as in the HDK's `cl_mem_perf`).

7. **Configurations** (`pulsar.f2.spec`):
   - **n16 (main):** the KV260 RTL configuration — N = 16, 128-bit port, 4:1 upsizer.
   - **n32 (second):** N = 32 with a 256-bit port (2:1). A row of 32 INT8 needs at least
     256 bits. This required the one RTL change of the stage: `pulsar_fetch` now takes AXI
     beats wider than an instruction. A beat of K instructions is unpacked one per cycle,
     and R is not accepted meanwhile. The cycle model has the same change. It is verified
     by the whole top-level suite at N = 8 with a 256-bit port: 16 tests, every count equal
     to the prediction.

8. **Host software** (`pulsar.f2`). The command sequences (probe, DDR wait, clock
   measurement, load, inference) are generators. The same code runs:
   - on an F2 instance: `device.Mmio`, BAR0 / BAR4 mmap'ed from sysfs `resource0` /
     `resource4(_wc)`;
   - in the RTL simulation of the whole CL (`sim/aws_f2/test_cl.py`, through OCL / PCIS bus
     models);
   - against `device.ModelCard`, a Python model of the card.

   The CLI is `pulsar-f2`.

## What the simulation covers, and what it cannot

**Covered in Verilator / cocotb:** `pulsar_cl_core`, i.e. everything we wrote. The shell is
replaced by models at the CL ports: OCL and PCIS bus masters, and a DDR4 model at the
`sh_ddr` AXI port.

**Lock-step of the memory path** (`test_f2_path`) against the model, with random traffic on
both mux ports:
- NW = 128, 256 and 512, 20,000 cycles each;
- a 300,000-cycle soak with 2,274 read and 3,370 write owner changes;
- every RTL output equal to the model's every cycle, read data correct, final memory as
  written.

**Whole CL** (`test_cl`), with outputs bit-exact against the golden model and all ten PULSAR
counters equal to `F2Path` for the refresh phase the program started in:
- CL registers and PCIS;
- the random self-test network (2 inputs);
- MNIST (2 inputs: 26,725 and 26,628 cycles);
- ResNet-18: 10,289,073 cycles, a 37-minute simulation.

**Not covered** (needs Vivado, i.e. part B):
- **`sh_ddr` itself:** its clock crossing, the DDR4 IP's scheduling, ECC, refresh and
  calibration. It is encrypted for Vivado / VCS / Questa / Xcelium simulators. The HDK's
  XSIM test bench with the RDIMM model (`USE_64GB_DDR_DIMM`) can run it on the FPGA
  Developer AMI.
- **The shell's real PCIS burst shapes** (TLP → AXI). The PCIS model is a cocotbext-axi
  master.
- **`cl_pulsar.sv`** (the HDK wrapper). It is only linted, with Verilator, against the HDK's
  `cl_ports.vh` and `sh_ddr.stub.sv`.
- **Synthesis, placement, routing and timing at 250 MHz.** Not known until the build.
  Yosys technology-mapping estimates for UltraScale+ (`synth_xilinx -family xcup`, no P&R),
  `pulsar_top` without the CL path:

  | config | LUT | FF | DSP | BRAM (18 Kb) | share of the VU47P (9,024 DSP; one SLR ≈ 3,008) |
  |---|---:|---:|---:|---:|---|
  | N = 16, 128 bit | 27,340 | 25,654 | 323 | 67 | DSP 3.6 % (≈ 11 % of one SLR) |
  | N = 32, 256 bit | 83,732 | 85,068 | 1,155 | 145 | DSP 12.8 % (≈ 38 % of one SLR) |

### Part B, step 3: the real `sh_ddr` in XSIM (2026-11-29)

The HDK test bench under XSIM (Vivado 2025.2, FPGA Developer AMI 1.19.3, aws-fpga 2.4.0)
with the encrypted DDR4 controller and the 64 GB RDIMM model: `fpga/aws_f2/verif`,
`scripts/f2_xsim.sh`. The host side is a trace (`pulsar.f2.xsim`) of what `session.py`
does on F2; the same trace runs on the RTL under Verilator in CI (`cl_xsim_trace`), where it
is bit-exact and equal to the model, so a difference under XSIM comes from the controller.

- Test bench: 0 errors. CL registers, PCIS writes with strobes, program load and the
  outputs of both runs bit-exact against the golden model.
- Cycles (simulation of the real controller, not hardware), against `F2_DDR4`:

  | run | XSIM | sampled set (32 phases) | bound | ideal |
  |---|---:|---:|---:|---:|
  | self-test, random input | 4,410 | 4,051 – 4,389 (outside by 21) | 9,139 (within) | 4,043 |
  | MNIST, test image 7 | 26,829 | 26,543 – 26,851 (inside) | 40,487 (within) | 25,855 |

  The first data on A2–A8 from the real controller. The self-test is 21 cycles above the
  sampled set and below the bound; one run per network cannot separate the refresh phase
  from a latency error yet. The ten counters of both runs are in `build/f2/n16/xsim.json`
  for the calibration of step 6.
- In the BFM the test starts the DDR4 calibration through the stat bus (as the HDK examples'
  `initialize_ddr()`); on F2 the shell does it when the AFI loads.

### Part B, step 3b: synthesis on Vivado (2026-11-29)

- `sh_ddr` (encrypted) needs, besides the DDR4 core, IP that its encrypted body
  instantiates. With only `cl_ddr4.xci` read, elaboration fails with "Error generated from
  encrypted envelope". The synthesis script now reads the same IP list as the HDK's
  cl_mem_perf example (DDR4 cores, AXI register slices, clock converters, interconnects).
- `--clock_recipe_a` is refused by HDK 2.4.0 without the AWS_CLK_GEN IP; `clk_main_a0` is
  250 MHz under every group-A recipe, so the defaults stay.
- The build runs with `--no-encrypt`: PULSAR is open source, and encrypted sources hide the
  synthesis messages.
- N = 16 synthesis (whole CL with `sh_ddr`): 80,133 LUT, 59,950 FF, 56 RAMB36 + 2 RAMB18,
  2 URAM, 37 DSP (34 DSP48E2 + 3 DSP48E1 cells). Vivado maps the 8-bit PE multipliers to
  LUTs; the Yosys estimate above
  (323 DSP) assumed DSPs.
- Implementation (place, phys_opt, route; about 38 min in all on r6i.2xlarge): **timing met
  at 250 MHz.** Post-route WNS +0.127 ns (inside the DDR4 controller, 266.5 MHz domain),
  WHS +0.010 ns, TNS 0. On `clk_main_a0` (PULSAR, 4 ns) the worst slack is +0.218 ns: the
  PCIS register stage that crosses SLR1 → SLR2 (`u_pcis_pipe/u_b`), then the ABUF URAM read.
- The HDK writes the build tag into the manifest's `date` field, which must be
  `YY_MM_DD-HHMMSS`; a tag like `pulsar_n16` was rewritten in the manifest (DCP hash unchanged)
  and `scripts/f2_build.sh` now refuses other tags.
- First AFI (obsolete since stage 8c, see below): `afi-0c44310a9e83242ab` / `agfi-05118635f2cb232e9` (us-east-1), from
  `26_11_29-162647.Developer_CL.tar`. Not yet loaded on hardware: the F2 quota is pending.
- Stage 8c (ADR-0022) changed the CL RTL: the core's AXI master valids are gated by reset,
  `rst_q` powers up at 1, and the PE has a `USE_DSP` parameter (off for n16, no logic
  change). On the FPGA the AFI above behaves the same (flops power up at INIT = 0, an idle
  state), but its netlist no longer matches the repository.
- **AFIs.** The stage-8c rebuild ran on 2026-11-30: same flow, same r6i.2xlarge, tag
  `26_11_29-232507`, 45 min of instance time.

  | AFI / AGFI | built from | status |
  |---|---|---|
  | `afi-00d7d75895cfdb8b9` / `agfi-0004fac1139abe576` | RTL of stage 8c (commit `bbba225`), `26_11_29-232507.Developer_CL.tar`, DCP hash `41f6b008…` | **current**; `available` 15 min after `create-fpga-image` |
  | `afi-0c44310a9e83242ab` / `agfi-05118635f2cb232e9` | RTL of stage 8 B, `26_11_29-162647.Developer_CL.tar` | **obsolete**: its netlist predates the reset fixes of ADR-0022 (same behaviour on the FPGA, but not what the repository describes); kept, not to be loaded |

  Timing is met at 250 MHz, with less margin than before:
  - post-route WNS +0.041 ns (before: +0.127 ns), WHS +0.010 ns, TNS 0;
  - the worst path is now on `clk_main_a0`: FDRE → LUT3 → LUTRAM → FDRE, 3.744 ns, of which
    3.403 ns is routing. The report hides its cell names (encrypted CL), so which block it
    is cannot be read from the report.
  - The RTL change (three AND gates on AXI valids, an INIT value) is tiny next to a 3.4 ns
    route, so the smaller margin is most likely placement variation between runs. That is
    a guess, not a measurement.
  - A margin this small is a reason to watch n16 timing at every rebuild.

  Neither AFI has been loaded on hardware: the F2 quota is pending.
- **DSP mapping for N = 32.** Vivado mapped the n16 PE multipliers to LUTs (above). The PE's
  `USE_DSP` parameter puts a `use_dsp = "yes"` attribute on the multiply-add, which asks
  Vivado for DSP48E2 slices; `scripts/f2_build.sh <config> --dsp on|off` overrides the
  spec's default (`F2Spec.use_dsp`: n16 off, so its closed timing is not touched; n32 on,
  untested until its Vivado build). The arithmetic is the same either way (`test_pe` runs
  both).

## Latency on F2

PULSAR's memory path in the CL is cycle-exact. The DDR4 behind `sh_ddr` is `F2_DDR4`, an
**assumption-based** model (`pulsar.perf.f2`). Cycles are at 250 MHz:

| config | network | ideal | sampled set (refresh phases) | guaranteed bound |
|---|---|---:|---:|---:|
| n16 | MNIST | 25,855 | 26,543 – 26,851 (32 of 1,950) | 40,487 (162 µs) |
| n16 | ResNet-18 | 10,151,684 | 10,288,731 – 10,290,168 (16) | 12,328,223 (49.3 ms) |
| n32 | MNIST | 17,614 | 18,040 – 18,443 (32) | 27,178 (109 µs) |
| n32 | ResNet-18 | 3,602,373 | 3,650,061 – 3,650,692 (4) | 4,531,374 (18.1 ms) |

The set is a sample of the 1,950 refresh phases, not the whole set. With 4 phases the
ResNet-18 range was 10,289,096 – 10,290,168, and the RTL run (10,289,073 cycles, equal to the
model for its own phase) fell 23 cycles below it. With 16 phases (24 min of model time) it
is inside. `pulsar-f2` says how many phases were sampled; `--phases N` gives more.

## Assumptions to calibrate on F2

Each assumption is listed with its value, its source, and how part B measures it:

| # | assumption | value | source | measure on F2 |
|---|---|---|---|---|
| A1 | clk_main_a0 | 250 MHz | HDK Clock_Recipes_User_Guide | `pulsar-f2 probe`: CL cycle counter vs the shell's 4 ns counter |
| A2 | read latency at the `sh_ddr` port, open row | 32 cycles = 128 ns | estimate: CDC 250 ↔ 266.5 MHz both ways, AXI front end, CL 15 at tCK 938 ps, PHY | single-burst read programs (DMA LOAD of one beat, repeated) vs the model; fit |
| A3 | write response after the last W beat | 16 cycles | estimate | single-burst STORE programs |
| A4 | row miss | 8 cycles (tRP + tRCD = 28.1 ns + 1) | DDR4-2133 timing, cl_ddr4.xci (tCK 938 ps, CL 15) | strided reads, same bank vs different banks |
| A5 | page window | 128 KiB per "row" (16 banks interleaved at 64 B, 8 KiB pages) | ROW_COLUMN_BANK_INTLV map, x4 16 Gb devices | stride sweep 4 KiB … 1 MiB |
| A6 | refresh | tREFI 7.8 µs, tRFC 550 ns, rank 0 only | JEDEC 16 Gb; addresses < 32 GB are rank 0 | spread of repeated identical runs (phase) |
| A7 | bandwidth | 1 beat of 64 B per cycle (16 GB/s) | under the 17.1 GB/s DDR4-2133 peak | GEMV bandwidth program |
| A8 | AR / AW always accepted by `sh_ddr` | arready = awready = 1 | model simplification | many bursts in flight; residuals |
| A9 | bound slack | wc_extra = 16 cycles | covers reordering, ECC, ZQ, crossing jitter | max(measured − model) over all runs |
| A10 | state at START | controller idle, all rows closed (set); every burst a miss (bound) | host idle before START | repeated runs: is the spread only the refresh phase? |
| A11 | no host traffic during a run | PCIS idle | `pulsar-f2` never touches BAR4 while busy | — (by construction) |

Fitting method: run the self-test, MNIST and microbenchmark programs many times. Compare
all ten counters with `F2Path` over the parameter space of A2–A8. Then update `F2_DDR4` and
this table, with each value marked as measured.

## Consequences

- An F2 run can check the same three things as the boards:
  - output bit-exact;
  - cycles inside the predicted set (after calibration);
  - cycles at or below the bound.
- N = 32 has the RTL support, the prediction, simulation (opt-in, `F2_N32=1`) and a
  floorplan. 250 MHz is not known for it. If it fails timing, the fallbacks are:
  - AWS_CLK_GEN (e.g. 125 / 200 MHz recipes) with an AXI clock converter between PULSAR
    and the 250 MHz shell ports;
  - DSP_CHAIN pipelining (ADR-0015).
- **HBM:** a stub only. `cl_pulsar` ties off the HBM monitor APB. Using HBM needs:
  - the `cl_hbm` IP;
  - `clk_hbm_axi` from AWS_CLK_GEN;
  - the APB monitor connected;
  - a 256-bit AXI3 port per channel (`CL_HBM_AXI4` converts 512 → 256 bit, AXI4 → AXI3).

  32 channels at up to 450 MHz fit PULSAR's multi-stream DMA (weights, activations,
  outputs on separate channels). That is a later stage, not a goal of stage 8.

---

**Кратко (RU).** PULSAR перенесён на AWS F2 как Custom Logic Small Shell, всё на 250 МГц.
- **Тракт до DDR4.** Путь к DDR4 — свой преобразователь ширины, мультиплексор PULSAR/PCIS и
  конвейер, только регистровые выходы. Поэтому Python-модель повторяет их до такта
  (проверено пошагово со случайным трафиком).
- **Симуляция.** Вся CL прошла в Verilator: самотест, MNIST и ResNet-18. Выход бит в бит,
  все счётчики равны модели.
- **Что не проверено без Vivado.** Сам контроллер DDR4 оболочки (`sh_ddr`) зашифрован, его
  тайминг — набор допущений A1–A11, их калибруем на F2.
- **N=32.** Пришлось научить выборку команд принимать порт шире 128 бит (проверено на
  N=8/256).
- **HBM.** Пока только заготовка.

## Links

- aws-fpga (branch f2) `hdk/docs`:
  - AWS_Shell_Interface_Specification;
  - Clock_Recipes_User_Guide;
  - Supported_DDR_Modes;
  - shell_floorplan.
- aws-fpga-resources `cl_ip/.../cl_ddr4.xci`: DIMM part, tCK, CL / CWL, address map,
  ordering.
- ADR-0011, ADR-0012, ADR-0015, ADR-0018, ADR-0019.
- `docs/f2-bringup.md`.
