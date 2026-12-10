// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_wdec — weight decoder in front of the systolic array (ADR-0024): unpacks
// sub-8-bit weight tiles from the weight buffer and turns the codes into the INT8
// weights the PEs multiply with.
//
//   t      pulsar_compute issues the WBUF read of a beat (iss_i) with its control word
//   t+1    WBUF data on row_i; pulsar_wunpack cuts the beat's N codes out
//   t+2    pulsar_wcodebook: sign-extend + shift, or table lookup
//   t+3    w_row_o / w_valid_o / w_last_o at the array
//
// LATENCY is fixed: the same for every format (INT8 tiles included) and for every data
// value, so the cycle model only adds a constant (2 cycles more than the direct WBUF ->
// array path of a build without the decoder).
//
// Formats (fmt_i, ISA field w_fmt): 0 INT8, 1 INT4, 2 INT3, 3 INT2, 4..6 codebook with
// 4 / 3 / 2-bit indices, 7 affine (W_AFF builds, ADR-0027): 4-bit codes, or 3-bit with
// shift_i[2]; shift_i[1:0] selects the side byte at the parameter-row load.

module pulsar_wdec #(
    parameter int unsigned N = 16,
    parameter bit W_AFF = 1'b0,  // affine formats: multiplier per lane (decoder v2, ADR-0027)
    parameter bit W_ZP = 1'b0,  // affine formats: zero point per lane (needs W_AFF)
    localparam int unsigned Latency = 3  // iss_i -> w_valid_o
) (
    input  logic            clk_i,
    input  logic            rst_i,
    // Beat control, in the cycle the WBUF read is issued.
    input  logic            iss_i,
    input  logic            last_i,
    input  logic [     3:0] osel_i,
    input  logic [     2:0] fmt_i,
    input  logic [     2:0] shift_i,
    // WBUF read data (one cycle after iss_i).
    input  logic [ N*8-1:0] row_i,
    // Codebook load (from the parameter buffer).
    input  logic            cb_we_i,
    input  logic [N*32-1:0] cb_row_i,
    input  logic [     1:0] side_sel_i,
    // To the array.
    output logic            w_valid_o,
    output logic            w_last_o,
    output logic [ N*8-1:0] w_row_o
);

  // Control pipeline (reset): valid / last.
  logic [Latency-1:0] valid_q, last_q;
  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      valid_q <= '0;
      last_q  <= '0;
    end else begin
      valid_q <= {valid_q[Latency-2:0], iss_i};
      last_q  <= {last_q[Latency-2:0], iss_i & last_i};
    end
  end

  // Format sideband (no reset: only used together with a valid beat).
  logic [3:0] osel_q;
  logic [1:0] bsel, bsel_q, bsel_qq;
  logic cb_q, cb_qq, aff, aff_q, aff_qq;
  logic [2:0] shift_q, shift_qq;

  assign aff = W_AFF && fmt_i == 3'd7;
  always_comb begin
    unique case (fmt_i)
      3'd0: bsel = 2'd0;
      3'd1, 3'd4: bsel = 2'd1;
      3'd2, 3'd5: bsel = 2'd2;
      3'd7: bsel = shift_i[2] ? 2'd2 : 2'd1;
      default: bsel = 2'd3;
    endcase
  end

  always_ff @(posedge clk_i) begin
    if (iss_i) begin
      osel_q  <= osel_i;
      bsel_q  <= bsel;
      cb_q    <= fmt_i[2] && !aff;
      aff_q   <= aff;
      shift_q <= shift_i;
    end
    if (valid_q[0]) begin
      bsel_qq  <= bsel_q;
      cb_qq    <= cb_q;
      aff_qq   <= aff_q;
      shift_qq <= shift_q;
    end
  end

  logic [N*8-1:0] code;

  pulsar_wunpack #(
      .N(N)
  ) u_unpack (
      .clk_i,
      .en_i  (valid_q[0]),
      .row_i,
      .osel_i(osel_q),
      .bsel_i(bsel_q),
      .code_o(code)
  );

  pulsar_wcodebook #(
      .N    (N),
      .W_AFF(W_AFF),
      .W_ZP (W_ZP)
  ) u_codebook (
      .clk_i,
      .cb_we_i,
      .cb_row_i,
      .side_sel_i,
      .en_i   (valid_q[1]),
      .code_i (code),
      .bsel_i (bsel_qq),
      .cb_i   (cb_qq),
      .aff_i  (aff_qq),
      .shift_i(shift_qq),
      .w_o    (w_row_o)
  );

  assign w_valid_o = valid_q[Latency-1];
  assign w_last_o  = last_q[Latency-1];

endmodule
