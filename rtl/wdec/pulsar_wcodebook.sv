// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_wcodebook — code -> INT8 weight stage of the weight decoder (ADR-0024).
//
//   integer formats:   w = sign_extend(code[b-1:0]) << shift_i    (modulo 2**8)
//   codebook formats:  w = table[code[3:0]]                       (16 INT8 entries)
//
// The table is one register row, loaded from the parameter buffer (cb_we_i) before the
// burst of a tile that uses it; all N lanes of a tile share it (one table per group of
// N output channels). The group scale of the integer formats is the left shift.
//
// Latency: 1 cycle (code_i -> w_o), the same for every format. Datapath registers only,
// no reset (ADR-0002, ADR-0022): the table is always written before it is read.

module pulsar_wcodebook #(
    parameter int unsigned N = 16
) (
    input  logic           clk_i,
    // Table load.
    input  logic           cb_we_i,
    input  logic [  127:0] cb_row_i,  // entry e at bits [8e +: 8]
    // Decode.
    input  logic           en_i,
    input  logic [N*8-1:0] code_i,
    input  logic [    1:0] bsel_i,    // code width: 0: 8, 1: 4, 2: 3, 3: 2 bits
    input  logic           cb_i,      // 1: codebook lookup, 0: integer + shift
    input  logic [    2:0] shift_i,
    output logic [N*8-1:0] w_o
);

  logic [  127:0] table_q;
  logic [N*8-1:0] w_q;

  always_ff @(posedge clk_i) begin
    if (cb_we_i) table_q <= cb_row_i;
  end

  for (genvar c = 0; c < N; c++) begin : g_lane
    logic [7:0] code, sext, scaled, looked;
    assign code = code_i[c*8+:8];
    always_comb begin
      unique case (bsel_i)
        2'd0: sext = code;
        2'd1: sext = {{4{code[3]}}, code[3:0]};
        2'd2: sext = {{5{code[2]}}, code[2:0]};
        default: sext = {{6{code[1]}}, code[1:0]};
      endcase
    end
    assign scaled = sext << shift_i;
    assign looked = table_q[32'(code[3:0])*8+:8];
    always_ff @(posedge clk_i) begin
      if (en_i) w_q[c*8+:8] <= cb_i ? looked : scaled;
    end
  end

  assign w_o = w_q;

endmodule
