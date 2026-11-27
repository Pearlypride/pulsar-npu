// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_delay — fixed-latency shift register (DEPTH cycles, DEPTH = 0 is a wire).
//
// RESET = 0 (datapath): no reset, so Xilinx tools can map the chain onto SRL16/SRL32
//                       LUT shift registers instead of flip-flops.
// RESET = 1 (control):  all stages clear on rst_i (use for valid / flag bits).
//
// The stages are kept in one flat vector (newest value in the low WIDTH bits):
// Yosys' native frontend cannot size 2-D packed arrays declared inside generate
// blocks (ADR-0002, conservative SV subset).

module pulsar_delay #(
    parameter int unsigned WIDTH = 1,
    parameter int unsigned DEPTH = 1,
    parameter bit          RESET = 1'b0
) (
    input  logic             clk_i,
    input  logic             rst_i,
    input  logic [WIDTH-1:0] d_i,
    output logic [WIDTH-1:0] q_o
);

  if (DEPTH == 0) begin : g_wire
    assign q_o = d_i;
    // clk_i / rst_i are intentionally unused in the zero-depth case.
    logic unused_ok;
    assign unused_ok = &{1'b0, clk_i, rst_i};
  end else begin : g_pipe
    localparam int unsigned TotalW = DEPTH * WIDTH;
    logic [TotalW-1:0] stages_q, stages_d;

    if (DEPTH == 1) begin : g_one
      assign stages_d = d_i;
    end else begin : g_many
      assign stages_d = {stages_q[TotalW-WIDTH-1:0], d_i};
    end

    if (RESET) begin : g_rst
      always_ff @(posedge clk_i) begin
        if (rst_i) stages_q <= '0;
        else stages_q <= stages_d;
      end
    end else begin : g_norst
      always_ff @(posedge clk_i) stages_q <= stages_d;
      logic unused_ok;
      assign unused_ok = &{1'b0, rst_i};
    end

    assign q_o = stages_q[TotalW-1-:WIDTH];
  end

endmodule
