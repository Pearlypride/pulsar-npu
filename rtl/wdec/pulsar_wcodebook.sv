// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_wcodebook — code -> INT8 weight stage of the weight decoder (ADR-0024, ADR-0027).
//
//   integer formats:   w = sign_extend(code[b-1:0]) << shift_i         (modulo 2**8)
//   codebook formats:  w = table[code[3:0]]                            (16 INT8 entries)
//   affine formats:    w = (code[b-1:0] - z[c]) * m[c]                 (modulo 2**8, W_AFF)
//
// The table is one register row, loaded from the parameter buffer (cb_we_i) before the
// burst of a tile that uses it; all N lanes of a tile share it (one table per group of
// N output channels). The group scale of the integer formats is the left shift.
//
// Affine formats (decoder v2, W_AFF = 1): the same parameter-row load also captures one
// byte per lane, m[c] << 4 | z[c], from byte side_sel_i of the lane's 32-bit word. m is an
// unsigned 4-bit multiplier (a 5 x 4-bit signed product per lane), z the zero point; with
// W_ZP = 0 there is no zero-point register and z = 2**(b-1) (a symmetric grid).
//
// Latency: 1 cycle (code_i -> w_o), the same for every format. Datapath registers only,
// no reset (ADR-0002, ADR-0022): the table and the side bytes are always written before
// they are read.

module pulsar_wcodebook #(
    parameter int unsigned N = 16,
    parameter bit W_AFF = 1'b0,  // affine formats (multiplier per lane, ADR-0027)
    parameter bit W_ZP = 1'b0  // zero point per lane (needs W_AFF)
) (
    input  logic            clk_i,
    // Table / side-byte load.
    input  logic            cb_we_i,
    input  logic [N*32-1:0] cb_row_i,    // table entry e at bits [8e +: 8]; lane c at [32c +: 32]
    input  logic [     1:0] side_sel_i,  // affine: byte of the lane word (valid with cb_we_i)
    // Decode.
    input  logic            en_i,
    input  logic [ N*8-1:0] code_i,
    input  logic [     1:0] bsel_i,      // code width: 0: 8, 1: 4, 2: 3, 3: 2 bits
    input  logic            cb_i,        // 1: codebook lookup
    input  logic            aff_i,       // 1: affine (W_AFF builds)
    input  logic [     2:0] shift_i,
    output logic [ N*8-1:0] w_o
);

  logic [  127:0] table_q;
  logic [N*8-1:0] w_q;

  always_ff @(posedge clk_i) begin
    if (cb_we_i) table_q <= cb_row_i[127:0];
  end

  // Affine side bytes: {m, z} per lane.
  logic [N*4-1:0] mul_q, zp_q;
  if (W_AFF) begin : g_side
    for (genvar c = 0; c < N; c++) begin : g_lane
      logic [7:0] b;
      assign b = cb_row_i[c*32+32'(side_sel_i)*8+:8];
      always_ff @(posedge clk_i) begin
        if (cb_we_i) mul_q[c*4+:4] <= b[7:4];
      end
      if (W_ZP) begin : g_zp
        always_ff @(posedge clk_i) begin
          if (cb_we_i) zp_q[c*4+:4] <= b[3:0];
        end
      end else begin : g_nozp
        assign zp_q[c*4+:4] = '0;  // not read: z = 2**(b-1)
        logic unused_zp;
        assign unused_zp = &{1'b0, zp_q[c*4+:4], b[3:0]};
      end
    end
  end else begin : g_noside
    assign mul_q = '0;
    assign zp_q  = '0;
    logic unused_side;
    assign unused_side = &{1'b0, side_sel_i, aff_i, mul_q, zp_q};
  end

  for (genvar c = 0; c < N; c++) begin : g_lane
    logic [7:0] code, sext, scaled, looked, affw;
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

    if (W_AFF) begin : g_aff
      // (code - z) in 5 bits signed, times the 4-bit multiplier; low 8 bits.
      logic [3:0] z;
      logic signed [4:0] diff;
      logic signed [9:0] prod;
      assign z = W_ZP ? zp_q[c*4+:4] : ((bsel_i == 2'd2) ? 4'd4 : 4'd8);
      assign diff = $signed({1'b0, code[3:0]}) - $signed({1'b0, z});
      assign prod = diff * $signed({1'b0, mul_q[c*4+:4]});
      assign affw = prod[7:0];
      logic unused_prod;
      assign unused_prod = &{1'b0, prod[9:8]};
    end else begin : g_noaff
      assign affw = '0;
    end

    always_ff @(posedge clk_i) begin
      if (en_i) w_q[c*8+:8] <= (W_AFF && aff_i) ? affw : cb_i ? looked : scaled;
    end
  end

  assign w_o = w_q;

  logic unused_row;
  assign unused_row = &{1'b0, cb_row_i};

endmodule
