// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_lut_lane — one lane's copy of the 256-entry activation table of
// pulsar_postproc, stored as LutRows words of LUT_W bits (the DMA writes one word
// per beat); asynchronous read so it maps onto LUTRAM.

module pulsar_lut_lane #(
    parameter int unsigned LUT_W = 128,
    localparam int unsigned E = LUT_W / 8,  // entries per word
    localparam int unsigned LutRows = 256 / E,
    localparam int unsigned LutAw = $clog2(LutRows)  // requires LUT_W <= 1024
) (
    input  logic             clk_i,
    input  logic             we_i,
    input  logic [LutAw-1:0] row_i,
    input  logic [LUT_W-1:0] data_i,
    input  logic [      7:0] idx_i,
    output logic [      7:0] val_o
);
  localparam int unsigned EB = $clog2(E);

  logic [LUT_W-1:0] mem  [LutRows];
  logic [LUT_W-1:0] word;

  always_ff @(posedge clk_i) begin
    if (we_i) mem[row_i] <= data_i;
  end

  assign word  = mem[idx_i[7:EB]];
  assign val_o = word[idx_i[EB-1:0]*8+:8];

endmodule
