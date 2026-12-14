// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_clkgen (simulation model) — passes the input clock through; the testbench
// drives the board top's clock at the target core frequency.

/* verilator lint_off UNUSEDPARAM */
module pulsar_clkgen #(
    parameter real IN_PERIOD_NS = 20.0,
    parameter int MULT = 20,
    parameter int DIV = 10
)
/* verilator lint_on UNUSEDPARAM */
(
    input  logic clk_in_i,
    output logic clk_o,
    output logic locked_o
);
  // LOCKED is low for the first LockEdges input clock edges, like a PLL acquiring lock, so
  // the board top's reset logic sees the same sequence as in hardware: its synchronous
  // branch runs with LOCKED low on real clock edges. Low until only the first edge was not
  // enough: with some Verilator initial-state seeds (stage 17, seed 1519205615) that edge
  // fell at time 0 and LOCKED was high before the board top ever saw it low, so its
  // power-on counter kept its random value and the board never left the reset-free state.
  // A plain always: an always_ff may not share its variable with the initial block
  // (IEEE 1800-2023 9.2.2.4).
  localparam int unsigned LockEdges = 4;
  // LOCKED feeds the board top's asynchronous reset, as the PLL's LOCKED output does.
  /* verilator lint_off SYNCASYNCNET */
  logic [2:0] lock_cnt_q;
  /* verilator lint_on SYNCASYNCNET */
  initial lock_cnt_q = '0;
  always @(posedge clk_in_i) if (lock_cnt_q != 3'(LockEdges)) lock_cnt_q <= lock_cnt_q + 3'd1;
  assign clk_o = clk_in_i;
  assign locked_o = lock_cnt_q == 3'(LockEdges);
endmodule
