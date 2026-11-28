# ADR-0018: Phase B: LiteDRAM DDR3 core, host-side init, calibrated DDR3 bound

- Status: **Frozen** (2026-11-29): simulated only, the board is not ordered; §5–6 amended
  by [ADR-0019](0019-cycle-exact-litedram-model.md) (cycle-exact LiteDRAM model)
- Date: 2026-11-28
- Stage: 7
- Supersedes: [ADR-0016](0016-qmtech-ddr3-phase-b.md)

## Freeze (2026-11-29)

The hardware plan changed: the QMTECH board is not ordered; the target platforms are
AWS EC2 F2 (Virtex UltraScale+ VU47P, waiting for the quota) and later the AMD KV260.
State at the freeze:

- **Phase A** (BRAM, ADR-0015) stays as it is: the supported open-source target (openXC7
  bitstream builds and meets timing; board top simulated through its UART).
- **Phase B** (this ADR) is frozen in simulation: LiteDRAM core generator, host-side
  DDR3 init and read leveling, board top with DDR3, cycle-exact LiteDRAM model
  (ADR-0019) and the bound — all tested in simulation and kept in the regression.
- **No further openXC7 attempts** on the DDR3 top: it places but does not route
  (router2 not converging after 2.8 h, §7) and its 100 MHz controller domain is short
  of timing before routing. The remaining options (smaller array, router1, a slower
  DDR3 clock, Vivado) are not pursued. Reason: with no QMTECH board coming, a routed
  DDR3 bitstream has no use; the effort goes to the F2 port, where DDR4 / HBM come
  with the AWS shell and Vivado is the flow.
- Not done because of the freeze: the ResNet-18 run of the DDR3 board top in RTL (its
  prediction, 32,677,012 ideal … 32,884,312 bound cycles, and the exact model's
  per-phase values are in the jitter benchmark), measurements on the board, the
  calibration list below.
- What carries over to F2 / KV260: the method of ADR-0019 (model the memory controller
  register by register or bound it; prediction = RTL for a known start state, a set
  plus a bound otherwise), the DAG compiler, POOL / Add, the jitter benchmark.

## Context

Phase A (ADR-0015) keeps the network in block RAM. ResNet-18 at N = 8 needs a 41 MB
DRAM image (11.7 M INT8 weights, 550 k instructions, activations), so phase B must use
the board's 256 MB DDR3 (one MT41K128M16JT-125:K, x16, run as DDR3-800). Stage 7 asks
for LiteDRAM + a model of this board's DDR3 in simulation, the board top with DDR3
built by openXC7 and meeting timing, a WCET bound that accounts for the real DDR3, and
a separate list of what must be calibrated on the board.

## Decisions

### 1. Core: our own LiteX / LiteDRAM generator, two targets, one interface

`fpga/litedram/gen_litedram.py` (LiteX / LiteDRAM 2026.08, Migen; commits pinned in
pyproject.toml) builds the controller, crossbar, frontends and clock-domain crossings:

| | `--target hw` | `--target sim` |
|---|---|---|
| PHY | A7DDRPHY (ISERDESE2 / OSERDESE2 / IDELAYE2, IDELAYCTRL) | SDRAMPHYModel built from **the A7DDRPHY's own PhySettings** (CL 6, CWL 5, read latency 8, write latency 1, rd/wr phase 3) and the MT41K128M16 timings |
| clocks | one PLLE2: sys 100, sys4x 400 (+90° for DQS), IDELAY 200, PULSAR 50 MHz | inputs; the wrapper models the PLL (PULSAR = sys / 2, edges aligned) |
| wrapper | `fpga/xilinx/pulsar_ddr3_mem.sv` | `fpga/sim/pulsar_ddr3_mem.sv` |

Controller 1:4 at 100 MHz (DDR3-800, 1.6 GB/s). User ports, all in the PULSAR domain:
AXI4 128-bit for PULSAR's DMA, Wishbone 32-bit for the UART loader, AXI-Lite to the
LiteDRAM CSRs. The board top `pulsar_qmtech_ddr3_top.sv` is the same module in
simulation and synthesis; only the `pulsar_ddr3_mem` wrapper differs (like
`pulsar_clkgen` in phase A). The CSR map is the same for both targets (csr.json).

**PULSAR's port is 128-bit** (N = 8 with `AXI_DATA_W = 128`: one DDR3 BL8 burst per
beat). With a 64-bit port, LiteDRAM's up-converter (64 → 128) keeps one read in
flight (its command buffer has depth 0): R beats came every 6.5 cycles on average and
the self-test network took 14,448 cycles instead of ~4,500 (measured). A 128-bit beat
carries 8 useful bytes; the DRAM image doubles (ResNet-18: 41 MB, fits 256 MB).

Not `litedram_gen`: it has no crossing to a user clock domain, and without a CPU it
leaves the calibration to the user anyway.

### 2. DDR3 bring-up from the host, no CPU in the FPGA

`sw/pulsar/board/ddr3.py` drives LiteDRAM's DFII (software control of the DFI bus)
through two new loader commands `X` / `x` (CSR write / read with a 32-bit address,
`pulsar_loader EXT_CSR`), what LiteX's BIOS does with liblitedram: software control,
PHY reset, the JEDEC sequence LiteDRAM generates for this PHY and module (stored in
csr.json: reset, CKE, MR2/3/1/0, ZQCL), **read leveling** (port of liblitedram's
exhaustive path: score each of 8 bitslips over 32 IDELAY taps with the same
pseudo-random patterns — the LFSR is checked bit-exact against LiteX's C code — keep
the best, centre the delay in the widest error-free window), then hardware control.
The UART loader writes programs and tensors into DDR3 through the Wishbone port
(`pulsar_wb_bridge.sv`: an in-order request queue; overflow lights LED 0). The
simulation runs the same sequences over the UART pin; the PHY model has no delay lines,
so leveling is skipped there (flag in csr.json).

### 3. openXC7 findings and workarounds

| problem | workaround |
|---|---|
| nextpnr-xilinx ignores `INTERNAL_VREF` and sets the internal VREF of every SSTL bank to 0.675 V (SSTL135) | the build script patches the FASM to `VREF.V_750_MV` (a prjxray-db bit) for SSTL15; bank 16 needs an internal VREF because its VREF balls (C17, B25) carry DDR3 signals |
| one `--freq` for all clocks without a constraint | PLL outputs get constraints derived from the 50 MHz input; the build requires **Fmax ≥ 1.1 × constraint for every clock domain** |
| two reset synchronisers on one domain (S7PLL `create_clkout` already adds one): Yosys driver conflict | removed ours |
| no pblocks in XDC, no Python `--pre-place` hook in the openXC7 build | N = 12 floor-planning not attempted with this flow (README, stage 7 report) |

### 4. IO standard of bank 16

The vendor UCF says SSTL135; the core-board schematic powers VCCO_16 from a rail named
"1V5"; litex-boards uses SSTL15 with VREF 0.75 V. Default **SSTL15**;
`scripts/build_qmtech.sh ddr3 IOSTD=SSTL135` for 1.35 V. Measure VCCO_16 first
(docs/board-bringup.md).

### 5. DDR3 timing model, calibrated on LiteDRAM

`sim/board_ddr3` `characterize` runs PULSAR micro-programs (streaming reads,
single-beat reads with row hits / same-bank row misses / bank rotation, stores) on the
board top with LiteDRAM and records every AXI event (PULSAR cycles, 50 MHz):

| quantity | measured | model `QMTECH_DDR3` |
|---|---|---|
| read, row hit (ARVALID → first beat) | 12 | `rd_latency = 12` |
| read, same-bank row miss | 16 | `row_miss = 4` |
| beats within a burst | 1 per cycle | `rd_gap = 1` |
| refresh | every 391 cycles (7.8 µs), R stalled 18 (21 once) | `t_refi = 391`, `t_rfc = 18` |
| write response | 3 (up to 31 with refresh / misses) | `b_latency = 3` |
| row misses rotating over banks | 23 (up to 45 with a refresh): command-bus queueing | `wc_extra = 11` (bound only) |
| back-pressure | ARVALID held up to 52 cycles while bursts drain, W up to 11 | not modelled; latency measured from VALID; covered by the bound |

This fixed-latency model is not cycle-exact for LiteDRAM (queueing, CDC, back-pressure):
its typical prediction was within ±2 % (self-test 1–2 % low, MNIST 0.7 % high). The
typical prediction now comes from the cycle-exact model of ADR-0019, equal to the RTL
to the cycle. **The guaranteed bound stays `MemTiming.wcet()`**: every
burst a row miss, charged a full refresh plus `wc_extra`, refresh windows on top. The
"exhaustive over refresh phases" bound of ADR-0012 without `wc_extra` came out 3 cycles
*below* a measured self-test run, so it is not used for LiteDRAM (it now includes
`wc_extra`; only the fast bound is validated against the RTL).

### 6. Results (simulation)

| network (board, N = 8, 50 MHz) | ideal (no DDR effects) | exact LiteDRAM model (ADR-0019), all 782 refresh phases | RTL + LiteDRAM, measured (= model) | bound |
|---|---:|---:|---:|---:|
| self-test | 4,309 | 4,476 – 4,549 | 4,513 / 4,504 / 4,518 | 5,248 |
| MNIST | 60,019 | 60,791 – 60,949 | 60,807 / 60,829; 300 runs 60,795 – 60,949, all = model | 64,144 |
| ResNet-18 | 32,677,012 | 32,742,327 – 32,742,988 (12 of the 782 phases) | not run (frozen) | 32,884,312 |

Outputs bit-exact with the golden model in every run; every measured run equals the
exact model started from the controller state read at the program start (all ten
counters). The simulation clocking was corrected for this (ADR-0019 §4); RTL numbers
of the earlier clocking (MNIST 60,576 / 60,580) are superseded.

### 7. Synthesis and P&R of the board top with DDR3 (openXC7)

**Not closed; frozen** (see *Freeze*). Synthesis (Yosys) and placement (nextpnr-himbaechel, HeAP + SA,
seed 1) succeed; routing (router2) did not converge:

| | DDR3 top (N = 8, LiteDRAM) | phase-A top (N = 8, BRAM), for comparison |
|---|---|---|
| LUT / FF / CARRY4 | 22,308 (17 %) / 11,275 / 1,149 | 13,997 (11 %) / — / — |
| RAMB36 / RAMB18 / DSP48E1 | 24 / 15 / 99 | 78 / 0 / 99 |
| DDR3 PHY | 16 ISERDESE2, 44 OSERDESE2, 16 IDELAYE2, 1 IDELAYCTRL, 6 BUFG, 1 PLLE2 | — |
| pre-route Fmax (nextpnr estimate) | sys 94.1 MHz (needs 100), PULSAR 97.7 MHz (needs 50), IDELAY 345 MHz (needs 200) | PULSAR 83.5 MHz |
| router2: overused wires per iteration | 32,691 → 16,032 → … → 7,314 (iter. 8) → 8,557 (iter. 15), ~10 min / iteration: **not converging**, stopped after 2.8 h | 20,664 → 6,653 → … → 27 (iter. 19): converges |

So the DDR3 bitstream is **not built** and its timing is **not met** (state at the
freeze; no further attempts). Two separate
problems: (1) routing congestion that router2 does not resolve (the DDR3 PHY sits in
bank 16 on the left edge of the die; LiteDRAM's 128-bit datapath, the crossbar and the
CDC FIFOs are pulled towards it); (2) the 100 MHz controller domain is 6 % short
before routing, and the build requires 1.1 × (110 MHz). Options that were open at the freeze: the same
top with a smaller array (N = 4) to separate congestion of the PHY region from size;
`ROUTER=router1`; a slower controller clock (DDR3 runs from 300 MHz with the DLL on:
sys = 80 MHz, DDR3-640, would give the controller 25 % more time per cycle; the exact
model and the bound would be re-derived for that clock). Vivado would very likely
close this design; the project's rule is the open flow (ADR-0015).

## Calibration list (to measure on the board; frozen with the board)

1. VCCO_16 (1.35 or 1.5 V) → IO standard and VREF.
2. Read leveling result (bitslip, IDELAY tap per byte lane) and window width; if no
   window: ODT / drive strength (MR1 `rtt_nom` / `ron`), IO standard.
3. Controller timing: nothing to calibrate (the board runs the same controller RTL as
   the exact model, ADR-0019); check instead that every board run of self-test / MNIST
   falls inside the predicted set over the refresh phases, and the `characterize`
   micro-programs against the model. A run outside the set points to the clock-domain
   crossings at the common edge (ADR-0019, "not covered").
4. ZQCS: LiteDRAM issues it only when its timer pulse meets the end of a refresh (at
   most once per 391 s); one refresh then lasts ≈ 20 sys cycles longer — covered only
   by the bound's margin.
5. `wc_extra` of the fast bound: worst AXI latency seen on the board − (12 + 4 + 18),
   over long runs.
6. Re-validate measured ≤ bound on ≥ 1000 MNIST and ≥ 10 ResNet-18 runs on the board.
7. Drift of the IDELAY taps with temperature / voltage over hours (no periodic
   recalibration is implemented).

---

## Кратко (RU)

**Заморожено 29.11.2026:** плату QMTECH не заказываем, цели — AWS F2 и затем KV260. Фаза A
остаётся поддерживаемой open-source целью; фаза B (DDR3) остаётся как есть — в симуляции и
в регрессии; попытки развести DDR3 в openXC7 прекращены (размещение есть, трассировка не
сходится, контроллер на 100 МГц не проходит по времени), потому что без платы разведённый
битстрим не нужен, а на F2 память и Vivado даёт оболочка AWS.


Фаза B в симуляции: свой генератор ядра LiteDRAM (DDR3-800, контроллер 1:4 на 100 МГц,
PULSAR в своём домене 50 МГц) в двух вариантах с одним интерфейсом: для железа — A7DDRPHY
и PLL, для симуляции — модель PHY LiteDRAM, построенная по настройкам самого A7DDRPHY.
Порт PULSAR 128-битный: 64-битный шёл через преобразователь LiteDRAM, который держит
только одно чтение в полёте (самотест в 3 раза медленнее). Процессора в ПЛИС нет: DDR3
инициализирует и калибрует хост через UART (перенос алгоритма liblitedram). Модель DDR3
откалибрована микротестами на RTL LiteDRAM; граница WCET — «каждый пакет промахивается и
платит полную регенерацию + поправку на очереди контроллера», проверена на RTL. Типичное
предсказание теперь даёт потактовая модель LiteDRAM (ADR-0019) — равна RTL до такта. В openXC7
найдено: внутренний VREF всегда 0,675 В — для SSTL15 правим FASM на 0,75 В. Список того,
что откалибровать на плате, — выше.
