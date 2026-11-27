// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_sem — counting semaphores between the DMA and compute queues (ADR-0006).
// d2c[ch]: tokens sent by the DMA queue to the compute queue; c2d[ch]: the reverse.
// A SYNC.signal increments, a SYNC.wait blocks while zero and then decrements.
// Counters are W bits; a program must not keep more than 2^W-1 tokens outstanding.

module pulsar_sem #(
    parameter int unsigned CH = 4,
    parameter int unsigned W  = 8
) (
    input  logic                  clk_i,
    input  logic                  rst_i,
    input  logic                  clear_i,
    input  logic                  d2c_inc_i,
    input  logic [$clog2(CH)-1:0] d2c_inc_ch_i,
    input  logic                  d2c_dec_i,
    input  logic [$clog2(CH)-1:0] d2c_dec_ch_i,
    input  logic                  c2d_inc_i,
    input  logic [$clog2(CH)-1:0] c2d_inc_ch_i,
    input  logic                  c2d_dec_i,
    input  logic [$clog2(CH)-1:0] c2d_dec_ch_i,
    output logic [        CH-1:0] d2c_nz_o,
    output logic [        CH-1:0] c2d_nz_o
);

  logic [W-1:0] d2c_q[CH];
  logic [W-1:0] c2d_q[CH];

  for (genvar c = 0; c < CH; c++) begin : g_ch
    logic d_inc, d_dec, c_inc, c_dec;
    assign d_inc = d2c_inc_i && d2c_inc_ch_i == c;
    assign d_dec = d2c_dec_i && d2c_dec_ch_i == c;
    assign c_inc = c2d_inc_i && c2d_inc_ch_i == c;
    assign c_dec = c2d_dec_i && c2d_dec_ch_i == c;

    always_ff @(posedge clk_i) begin
      if (rst_i || clear_i) begin
        d2c_q[c] <= '0;
        c2d_q[c] <= '0;
      end else begin
        d2c_q[c] <= d2c_q[c] + W'(d_inc) - W'(d_dec);
        c2d_q[c] <= c2d_q[c] + W'(c_inc) - W'(c_dec);
      end
    end

    assign d2c_nz_o[c] = d2c_q[c] != '0;
    assign c2d_nz_o[c] = c2d_q[c] != '0;
  end

endmodule
