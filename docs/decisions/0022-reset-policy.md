# ADR-0022: Reset policy — no write before reset, reviewed unreset registers, random-initial-state regression

- Status: Accepted
- Date: 2026-11-30
- Stage: 8c

## Context

`test_board[mnist-8]` failed in GitHub CI once (Verilator initial-state seed 904377364):
the cycle count equalled the prediction (58,372), but one output byte of layer 3 was 137
instead of 133. Locally about 1 initial-state seed in 8 failed (e.g. 22); with
`--x-initial 0` every seed passed. So the result depended on the power-up state.

Diagnosis (`PULSAR_VSEED` sweep, VPI zeroing of register groups, watch on the BRAM):

- the DMA loaded garbage from BRAM word 14,338 (the layer-3 FC weights), which changed at
  the **first clock edge** of the simulation, with no AXI or loader write logged;
- zeroing the DMA's `store_q` alone (no reset; it selects store vs load) made the run pass;
- the board reset is synchronous. Before the first edge every flop holds its power-up
  value: the DMA's `state_q`/`store_q`, and the write queue of `pulsar_axi_bram`. The
  BRAM's write enable is combinational from them (`wvalid && !awq_empty`), so at that edge
  the BRAM took one stray write. The registers were reset at the same edge, but a memory
  has no reset: the corrupted word stayed.

On the FPGA every flop powers up at INIT = 0, which is a consistent idle state, so the
boards and the F2 AFI were not affected in practice. It matters for simulation (which is
what the project trusts for every number), for an ASIC (stage 7c), and as a protocol rule:
AXI requires a master's ARVALID / AWVALID / WVALID to be LOW during reset.

## Decisions

1. **No write before reset takes effect.** The core gates its AXI master valids with
   `!rst_i` (`rtl/top/pulsar_top.sv`); the board's BRAM slave gates its write enable with
   `!rst_i` (`fpga/common/pulsar_axi_bram.sv`). Each fix alone makes the failing seeds pass;
   both stay (the master obeys AXI, the slave does not trust its master during reset).
2. **Reset asserted from time 0.** The QMTECH tops assert `rst` while the clock is not
   locked (`rst = !locked || !por_q[...]`; the DDR3 top: `mem_rst || ...`); before, `rst` came
   only from the POR counter, which itself is cleared only at an edge. On F2 `rst_q` powers up
   at 1 (`logic rst_q = 1'b1`, INIT = 1 in Vivado), so the core is in reset from
   configuration on, not from the first edge of `clk_main_a0`.
3. **Unreset registers are allowed, but every one is reviewed.** Datapath registers stay
   without reset (ADR-0002: smaller, faster). `scripts/reset_audit.py` (Yosys with the
   yosys-slang frontend; the core at three shapes, the F2 CL core, the QMTECH top) lists
   every flop the module reset does not reach, plus every memory array. Each one is in
   `rtl/reset_audit.allow` with the reason its power-up value cannot change a result.
   `make reset-audit` (in `make ci` and GitHub CI) fails on a new unreset register or a
   stale line. Stage 8c review: 124 entries, none unsafe; three are tool artefacts (arrays
   reset element by element in a generate loop).
4. **Random-initial-state regression.** Every RTL simulation already starts from random
   power-up values (Verilator `--x-initial unique`, `+verilator+rand+reset+2`); the seed is
   now separate (`PULSAR_VSEED`, default = the stimulus seed) so a failure can be pinned on the
   initial state. `scripts/random_init.py` runs tests over many seeds:
   - `make test-random-init-ci` (in `make ci` and a GitHub CI job, about 4 min): the two
     seeds of this bug plus 3 fresh ones on the board tests and the N = 4 / N = 8 tops;
   - `make test-random-init RANDOM_INIT_N=32` on request: `test_top` + `test_board`,
     about 3 min per seed.

## What did not change

- Cycles and outputs of the regular runs: every test asserts the cycle count against the
  model and the outputs against the golden model, and all pass unchanged. The host trace of
  the F2 XSIM test replayed on the RTL (`cl_xsim_trace`, Verilator) gives the same cycles
  before and after the fix (self-test 4,151, MNIST 26,612 against the `F2_DDR4` model; the
  XSIM numbers 4,410 / 26,829 come from the real controller and need XSIM to re-check).
- Scratchpads, the accumulator, the activation LUT: they may take a stray write before reset
  too; the program always writes them before reading (DMA load + SYNC, `acc = 0` first), and
  random power-up contents are already exercised. A program must not rely on scratchpad
  contents surviving a reset.

## Not done (considered)

- Gating the AXI-Lite slave's `bvalid` / `rvalid` and `irq_o` with `!rst_i`: every wrapper
  resets the AXI-Lite master and the interrupt consumer together with PULSAR. Worth doing for
  an SoC where they leave reset separately.
- The DDR3 top (LiteDRAM, generated Verilog) is not in the audit's list of tops; its
  PULSAR-side logic is the same core and loader.
- `pulsar_uart_tx` can drive one clock of low before the first edge in simulation: far
  shorter than a bit at 115,200 baud; INIT = 0 makes it idle-high on the FPGA.
