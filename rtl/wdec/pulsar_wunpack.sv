// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_wunpack — bit gearbox of the weight decoder (ADR-0024).
//
// A packed weight tile is a little-endian bit stream over consecutive WBUF rows
// (N bytes each): weight (beat k, lane c) of width b occupies stream bits
// [(k*N + c)*b +: b]. A beat is N*b bits and may straddle two rows (b = 3), so the
// gearbox keeps the previous row and cuts the beat out of the window {row_i, prev}:
//
//   beat = window >> (osel_i * N)        osel_i[3] = 1: the beat starts in row_i
//   code[c] = beat[c*b +: b]             zero-extended to 8 bits
//
// The row read for beat k is always the row holding the beat's last bit, so the row
// read for beat k-1 holds its first bits whenever the beat straddles (pulsar_compute).
//
// Latency: 1 cycle (row_i -> code_o). No data-dependent timing. Datapath registers
// only, no reset (ADR-0002, ADR-0022).

module pulsar_wunpack #(
    parameter int unsigned N = 16
) (
    input  logic           clk_i,
    input  logic           en_i,    // row_i holds the row of a beat this cycle
    input  logic [N*8-1:0] row_i,   // WBUF read data
    input  logic [    3:0] osel_i,  // window offset, units of N bits
    input  logic [    1:0] bsel_i,  // code width: 0: 8, 1: 4, 2: 3, 3: 2 bits
    output logic [N*8-1:0] code_o   // N codes, zero-extended to 8 bits
);

  logic [N*8-1:0] prev_q, code_q;
  logic [2*N*8-1:0] win, shifted;
  logic [N*8-1:0] beat;

  assign win = {row_i, prev_q};
  assign shifted = win >> (32'(osel_i) * N);
  assign beat = shifted[N*8-1:0];

  for (genvar c = 0; c < N; c++) begin : g_lane
    logic [7:0] code;
    always_comb begin
      unique case (bsel_i)
        2'd0: code = beat[c*8+:8];
        2'd1: code = {4'd0, beat[c*4+:4]};
        2'd2: code = {5'd0, beat[c*3+:3]};
        default: code = {6'd0, beat[c*2+:2]};
      endcase
    end
    always_ff @(posedge clk_i) begin
      if (en_i) code_q[c*8+:8] <= code;
    end
  end

  always_ff @(posedge clk_i) begin
    if (en_i) prev_q <= row_i;
  end

  assign code_o = code_q;

  logic unused_ok;
  assign unused_ok = &{1'b0, shifted[2*N*8-1:N*8]};

endmodule
