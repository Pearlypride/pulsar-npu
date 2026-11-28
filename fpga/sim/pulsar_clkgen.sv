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
  // LOCKED is low until the first input clock edge, like a PLL acquiring lock, so the
  // board top's reset logic sees the same sequence as in hardware.
  /* verilator lint_off PROCASSINIT */
  logic locked_q = 1'b0;
  /* verilator lint_on PROCASSINIT */
  always_ff @(posedge clk_in_i) locked_q <= 1'b1;
  assign clk_o = clk_in_i;
  assign locked_o = locked_q;
endmodule
