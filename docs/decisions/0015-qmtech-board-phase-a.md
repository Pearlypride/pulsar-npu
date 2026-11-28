# ADR-0015: QMTECH XC7A100T board, phase A: open toolchain, on-chip memory, UART loader

- Status: Accepted
- Date: 2026-11-28
- Stage: 6

## Context

Stage 6 ports PULSAR to the QMTECH XC7A100T DDR3 core board (XC7A100T-2FGG676I, 50 MHz
oscillator, 256 MB DDR3, 8 MB SPI flash, CH347T as JTAG + UART). The board arrives after
the stage, so the first run has to work: everything that can be checked without the
board must be checked in simulation **with the same top-level wrapper** that goes into
the bitstream. No Vivado: an open flow only.

## Decisions

### 1. Toolchain: openXC7

Yosys (OSS CAD Suite) → `nextpnr-himbaechel` with the xilinx uarch → prjxray
`fasm2frames` / `xc7frames2bit`, built from the openXC7 toolchain-installer release
pinned in `scripts/versions.env` (`scripts/install_openxc7.sh`, no sudo: build
dependencies from conda-forge through micromamba). Programming: openFPGALoader (OSS CAD
Suite) with the `ch347_jtag` cable. Problems found and how they are handled:

| problem | workaround |
|---|---|
| FASM's ANTLR parser needs Java to generate its grammar; without it the installer stops ("FASM ANTLR parser failed to build") | `openjdk` from conda-forge in the dependency environment |
| the chip database is per die (`xc7a100t`), not per part; `--device xc7a100tfgg676-2` selects the package | `chipdb-xc7a100t.bin` generated once (72 s, 3 GB RAM) |
| the OSS CAD Suite ships its own `nextpnr-himbaechel` without the xilinx uarch | the openXC7 binaries are called by absolute path |
| Yosys `hierarchy -check` fails on Xilinx primitives (BUFG, PLLE2_BASE) before `synth_xilinx` | plain `hierarchy` first; `synth_xilinx` loads the cell library |
| nextpnr's XDC reader: no `-dict`, no port lists in `get_ports`, ignores `create_clock -name` | one `set_property` per port and property |
| **openFPGALoader has no SPI-over-JTAG bridge for the FGG676 package** (upstream builds bridges with Vivado; only the XDC exists) | the bridge is built from openFPGALoader's sources (pinned commit) with openXC7: BSCANE2 and STARTUPE2 are supported (`scripts/build_qmtech.sh bridge`) |
| **the placer cannot legalise the 12-long DSP48E1 PCOUT→PCIN cascades** Yosys builds for the array columns (HeAP stalls in strict legalisation; with a short timeout: "Unable to find legal placement for cell ... DSP48E1"). Chains of 4 place (checked on an N = 4 build) | `pulsar_systolic_array` parameter `DSP_CHAIN` (board top: 4): every 4 rows the partial sum crosses a `keep_hierarchy` wire module (`pulsar_chain_break`), so Yosys builds chains of ≤ 4; no functional or cycle change, other targets keep `DSP_CHAIN = 0`. Packing DSPs as plain multipliers (`DSP_MULTONLY=1`) also places, but its fabric adders made routing diverge |
| openXC7 validated working hardware with specific placer settings and Eigen 3.4.0 (the HeAP solver; another Eigen version produced a non-working SoC in their CI) | `--router router2 -o hold-fix --placer-heap-timingweight 60`, Eigen pinned to 3.4.0 |
| **routing congestion** (router2 never converged: 400–5000 overused wires after 30–60 iterations). The congestion maps (`--router2-heatmap`) showed (a) the 12 per-lane copies of the activation table in LUTRAM (361 RAM32M) with their 16:1 read muxes, (b) the HeAP placer packing the whole design against the left edge (where all IO and the PLL are; its density `beta` is fixed in the xilinx uarch) | (a) `ACT_LUT = 0` on this board (MNIST / ResNet use ReLU only; the compiler refuses table activations for such a configuration), RAM32M 361 → 97; smaller scratchpads (WBUF 512, ABUF 2048, ACC 512 rows), RAMB36 114 → 86; (b) the analytic `static` placer (`--placer static`) |
| nextpnr-xilinx has a single timing model (`DEFAULT` speed grade, prjxray timing data); it does not distinguish -1 / -2 / -3 | the clock is chosen with margin below the reported Fmax (section 4) |

Not a blocker in phase A, but recorded: DDR3 needs IDELAY / ISERDES / OSERDES support
(ADR-0016).

### 2. Configuration: N = 8 by default, N = 12 as the resource maximum

*Resources.* PULSAR needs `AXI_DATA_W` a power of two ≥ 8·N with N·32 a multiple of it
(parameter rows), so the candidates are N = 8 (64 bit), 12 and 16 (128 bit). N = 16
needs 256 PE multipliers > 240 DSP48E1 whatever `RQ_LANES` is, so **N = 12 is the
largest array that fits**: 195 DSP48E1 with one requantization lane per channel, 163
with 4 shared lanes (`RQ_LANES = 4`, ADR-0013).

*Routability with the open flow.* N = 12 synthesises and places (post-placement
estimate 70–78 MHz), but router2 did not converge: 3 000 – 5 000 overused wires after
10 – 60 iterations in every variant tried (195 / 171 / 163 DSP, HeAP and static
placers, router1 needs hours). N = 8 (99 DSP48E1) routes in 65 router2 iterations
(4.5 min). The first board run must work, so **the default bitstream is N = 8**; N = 12
stays a supported build (`QMTECH_A12`, `top_params()`), simulated through the UART like
N = 8, and becomes the default once it routes (open question: floor-planning / router
settings, or Vivado for comparison).

### 3. Memory in phase A: block RAM with the timing of the model

`fpga/common/pulsar_axi_bram.sv` is an AXI4 slave whose timing is *by construction* the
deterministic memory model of the predictor, `MemTiming(rd_latency=2, b_latency=2)`
(bursts in order, first beat 2 cycles after AR, back-to-back beats, B 2 cycles after the
last W). Consequence: the compiler's cycle prediction holds on the board, to the cycle,
for every counter. The compiler uses 256-byte region alignment for this memory (4 KiB
alignment would waste ~40 KB). N = 8: 256 KiB (64-bit words); MNIST needs 192 816 bytes,
the self-test network 18 192. N = 12: 320 KiB (128-bit words); MNIST 288 672 bytes.
The scratchpads are smaller than in the KV260 configuration (WBUF 512, ABUF 2048, ACC
512 rows) because block RAM is shared with this memory; at N = 12 that saves 28 RAMB36
and MNIST is even 3 % faster with these tilings (45 523 vs 46 937 cycles).

### 4. Clock

PLL (PLLE2_BASE) 50 MHz × 20 = 1 GHz VCO, core clock = 1000 / `PLL_DIV` MHz:
**50 MHz** (`PLL_DIV = 20`). The routed Fmax of the same N = 8 netlist varied between
runs: 69.4 and 70.2 MHz locally, **55.3 MHz in CI** (a different machine; the critical
path there was 1.3 ns of logic and 16.8 ns of routing detours). 62.5 MHz, chosen first,
failed in CI. Therefore `scripts/build_qmtech.sh` tries placement seeds until every
clock reaches **1.1 × the clock** after routing and fails otherwise — a bitstream that
misses timing is never produced silently; and the timing model does not know the speed
grade (section 1), another reason for the margin.

### 5. Host link: UART loader

`fpga/common/pulsar_loader.sv`, 8N1, **115200 baud by default** (works with any
adapter; MNIST load ≈ 17 s, inference I/O < 0.2 s); `BAUD` is a build parameter.
Byte protocol: ping, echo, memory write / read (byte-wise, any alignment), CSR write /
read. The host side (`sw/pulsar/board`) expresses every operation as a generator of
commands; the same generators drive the serial port (`pulsar-board`) and the cocotb
testbench. Expected results come from the golden machine (output) and the cycle model
(all 10 counters).

### 6. Verification without the board

- `sim/board/test_board.py`: the board top (`pulsar_qmtech_top`, PLL replaced by a
  pass-through model) is driven **only through its UART pin**, except the network
  preload (simulation backdoor, stands for `pulsar-board load`). N = 8: self-test network
  and MNIST, N = 12: self-test network; output = golden, all 10 counters = prediction. A mutant with a different memory
  latency (`MEM_RD_LAT = 3`) fails on the counters (measured ≠ predicted by a few cycles).
- `sw/tests/test_board_cli.py`: the `pulsar-board` CLI end to end over a pseudo-terminal
  against a byte-level model of the loader.
- Bitstreams of all three designs (PULSAR, blink, flash bridge) build with the scripts.

## Results

Measured by the tools (nextpnr-xilinx timing model, `DEFAULT` speed grade), N = 8 board
top, `scripts/build_qmtech.sh pulsar`:

| quantity | N = 8 board top (default) |
|---|---|
| Fmax after routing | **70.2 MHz** locally (seed 1), 55.3 MHz in one CI run; required ≥ 55 MHz for the 50 MHz clock; hold-fix: no violations |
| critical path | DMA address generator (`pulsar_dma`, burst compare) → AR queue of `pulsar_axi_bram`, 14.4 ns; the post-processing unit, critical on ECP5 in stage 5 and on a first Artix-7 build, is off the critical path after the rounding-constant pipelining (latency unchanged at 6) |
| DSP48E1 | 99 / 240 (41 %) |
| RAMB36E1 | 78 / 135 (57 %) |
| LUT (SLICE_LUTX) / FF | 13 989 / 126 800 (11 %), 7 324 / 126 800 (5 %) |
| CARRY4 | 897 / 15 850 |
| run time | placer 100 s, router2 274 s (41 iterations) |
| N = 12 (`RQ_LANES` 12 / 6 / 4) | 195 / 171 / 163 DSP48E1, 86 RAMB36E1; places (70–78 MHz estimated), does not route (see section 2) |
| bring-up design (blink + UART echo) | 259 MHz at 50 MHz |

Predicted on the board (cycle-exact model with the block-RAM timing; checked against the
RTL of the same board top in simulation): self-test network 3 956 cycles, MNIST 58 372
cycles = 1.17 ms at 50 MHz, identical for every input image.

---

## Кратко (RU)

Порт на QMTECH XC7A100T, фаза A. Открытый тулчейн openXC7 (Yosys → nextpnr-xilinx →
prjxray) ставится без sudo; найденные проблемы и обходы собраны в таблице: Java для FASM,
chipdb на кристалл, свой nextpnr в OSS CAD Suite, нет моста SPI-over-JTAG для FGG676 (собрали
сами из исходников openFPGALoader), длинные каскады DSP не размещаются (ограничили цепочки
до 4), заторы трассировки (убрали таблицу активации, уменьшили буферы). По ресурсам
максимум — N = 12 (163–195 из 240 DSP48E1; N = 16 не помещается), но открытый роутер N = 12
пока не разводит, поэтому штатная прошивка — N = 8 (99 DSP, 50 МГц; измеренная Fmax 55–70 МГц в зависимости
от размещения, сборка требует запас 10 % и перебирает сиды). Сеть лежит в блочной памяти с таймингом ровно как у модели предсказателя, поэтому
число тактов на плате должно совпасть с предсказанием до такта. Связь — UART 115200 и
байтовый протокол; одни и те же последовательности команд гоняются в симуляции и на плате.
Без платы проверено: вся обёртка платы в симуляции через UART (N = 8 и N = 12; выход и все
10 счётчиков совпали; мутант с другой задержкой памяти пойман), CLI через псевдотерминал,
сборка битстримов.
