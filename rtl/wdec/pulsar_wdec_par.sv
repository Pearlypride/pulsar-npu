// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_wdec_par — the weight decoder for several weight rows per beat (ADR-0032): what
// pulsar_wdec does for one row of N weights, W_PAR times side by side. A WBUF row is one
// beat of W_PAR * N * 4 bits:
//
//   4-bit codes   W_PAR weight rows: slot s, lane c at bits [(s*N + c)*4 +: 4]; beat j
//                 holds the array rows j*W_PAR + s. A tile is N / W_PAR beats.
//   INT8          W_PAR / 2 weight rows: row i, lane c at bits [(i*N + c)*8 +: 8]; beat j
//                 holds the array rows j*W_PAR/2 + i. A tile is 2 * N / W_PAR beats.
//
// (The bytes of a tile are those of the one-row decoder: a little-endian stream of codes,
// row by row.) Slot s of the output serves the array rows s, s + W_PAR, ..; for INT8 the
// slots s and s + W_PAR / 2 carry the same row, and w_valid_o names the array rows that
// take their slot.
//
//   t      pulsar_compute issues the WBUF read of a beat (iss_i) with its control word
//   t+1    WBUF data on row_i; the codes are cut out
//   t+2    pulsar_wcodebook per slot: sign-extend + shift, table lookup or affine
//   t+3    w_row_o / w_valid_o at the array
//
// The side row of a codebook / affine tile is read under the first beat: cb_we_i comes
// one cycle after the iss_i of beat 0, so the table is in place for the decode at t+2.
// The latency (3 cycles, iss_i -> w_valid_o) is fixed, the same for every format and data value. Formats: 0 INT8, 1 INT4,
// 4 codebook with 4-bit indices, 7 affine with 4-bit codes (W_AFF). No 3- or 2-bit codes.

module pulsar_wdec_par #(
    parameter int unsigned N = 16,
    parameter int unsigned W_PAR = 8,
    parameter bit W_AFF = 1'b0,
    parameter bit W_ZP = 1'b0,
    localparam int unsigned RowW = W_PAR * N * 4,
    localparam int unsigned BeatW = $clog2(2 * N / W_PAR)
) (
    input  logic                 clk_i,
    input  logic                 rst_i,
    // Beat control, in the cycle the WBUF read is issued.
    input  logic                 iss_i,
    input  logic [    BeatW-1:0] beat_i,
    input  logic [          2:0] fmt_i,
    input  logic [          2:0] shift_i,
    // WBUF read data (one cycle after iss_i).
    input  logic [     RowW-1:0] row_i,
    // Codebook / side-byte load (from the parameter buffer).
    input  logic                 cb_we_i,
    input  logic [     N*32-1:0] cb_row_i,
    input  logic [          1:0] side_sel_i,
    // To the array.
    output logic [        N-1:0] w_valid_o,
    output logic [W_PAR*N*8-1:0] w_row_o
);

  localparam int unsigned Half = W_PAR / 2;

  // Array rows of this beat.
  logic b8;
  logic [N-1:0] rows;
  assign b8 = fmt_i == 3'd0;
  for (genvar r = 0; r < N; r++) begin : g_rows
    assign rows[r] = iss_i && (b8 ? (32'(beat_i) == r / Half) : (32'(beat_i) == r / W_PAR));
  end

  // Control pipeline (reset).
  logic [N-1:0] rows_q, rows_qq, rows_qqq;
  logic valid_q, valid_qq;
  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      rows_q   <= '0;
      rows_qq  <= '0;
      rows_qqq <= '0;
      valid_q  <= 1'b0;
      valid_qq <= 1'b0;
    end else begin
      rows_q   <= rows;
      rows_qq  <= rows_q;
      rows_qqq <= rows_qq;
      valid_q  <= iss_i;
      valid_qq <= valid_q;
    end
  end

  // Format sideband (no reset: only used together with a valid beat).
  logic b8_q, b8_qq, cb_q, cb_qq, aff, aff_q, aff_qq;
  logic [2:0] shift_q, shift_qq;
  assign aff = W_AFF && fmt_i == 3'd7;
  always_ff @(posedge clk_i) begin
    if (iss_i) begin
      b8_q    <= b8;
      cb_q    <= fmt_i[2] && !aff;
      aff_q   <= aff;
      shift_q <= shift_i;
    end
    if (valid_q) begin
      b8_qq    <= b8_q;
      cb_qq    <= cb_q;
      aff_qq   <= aff_q;
      shift_qq <= shift_q;
    end
  end

  for (genvar s = 0; s < W_PAR; s++) begin : g_slot
    logic [N*8-1:0] code, code_q;
    for (genvar c = 0; c < N; c++) begin : g_lane
      assign code[c*8+:8] = b8_q ? row_i[((s%Half)*N+c)*8+:8] : {4'd0, row_i[(s*N+c)*4+:4]};
    end
    always_ff @(posedge clk_i) begin
      if (valid_q) code_q <= code;
    end

    pulsar_wcodebook #(
        .N    (N),
        .W_AFF(W_AFF),
        .W_ZP (W_ZP)
    ) u_codebook (
        .clk_i,
        .cb_we_i,
        .cb_row_i,
        .side_sel_i,
        .en_i   (valid_qq),
        .code_i (code_q),
        .bsel_i ({1'b0, !b8_qq}),
        .cb_i   (cb_qq),
        .aff_i  (aff_qq),
        .shift_i(shift_qq),
        .w_o    (w_row_o[s*N*8+:N*8])
    );
  end

  assign w_valid_o = rows_qqq;

endmodule
