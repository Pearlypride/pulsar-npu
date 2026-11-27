// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_postproc — per-channel bias, requantization and activation (ADR-0008).
//
// For every lane c (output channel) of an accumulator row:
//   S1  s = acc + bias[c]                       (INT32, wraps)
//   S2  p = s * mult[c]                         (mult unsigned RQ_MULT_W bits)
//   S3  r = (p + 2^(shift-1)) >>> shift         (round half up; shift 0: r = p)
//   S4  y = clamp(r + zp[c], -128, 127); RELU: y = max(y, zp[c])
//   S5  LUT: y = lut[y & 0xFF]                  (256-entry table, one copy per lane)
// Fixed latency 5 cycles, no back-pressure. With LANES < N the unit is shared
// in time (ADR-0013): it processes one group of LANES channels per cycle, the group
// index travels with the data and selects the channels' parameters.
// Parameters must only change while no
// row is in the pipeline (the compute engine guarantees this).
//
// Bit-exact reference: sw/pulsar/golden/postproc.py.

module pulsar_postproc #(
    parameter int unsigned N = 16,  // channels (parameter sets)
    parameter int unsigned LANES = N,  // datapath lanes; N / LANES groups
    parameter int unsigned TAG_W = 16,
    parameter int unsigned LUT_W = 128,  // LUT write width (= AXI data width)
    parameter bit HAS_LUT = 1'b1,
    parameter int unsigned RQ_MULT_W = 24,
    localparam int unsigned Groups = N / LANES,
    localparam int unsigned GW = (Groups > 1) ? $clog2(Groups) : 1,
    localparam int unsigned LutRows = 256 / (LUT_W / 8),
    localparam int unsigned LutAw = $clog2(LutRows)
) (
    input  logic                clk_i,
    input  logic                rst_i,
    // Parameter rows from PBUF: sel 0 = bias, 1 = mult, 2 = cfg {func, zp, shift}.
    input  logic                prm_we_i,
    input  logic [         1:0] prm_sel_i,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [    N*32-1:0] prm_row_i,    // reserved bits of mult/cfg lanes unused
    /* verilator lint_on UNUSEDSIGNAL */
    // Activation LUT writes (from DMA).
    input  logic                lut_we_i,
    input  logic [   LutAw-1:0] lut_row_i,
    input  logic [   LUT_W-1:0] lut_data_i,
    // One group of LANES accumulators in, LANES INT8 values out.
    input  logic                in_valid_i,
    input  logic [   TAG_W-1:0] in_tag_i,
    input  logic [      GW-1:0] in_grp_i,
    input  logic [LANES*32-1:0] in_acc_i,
    output logic                out_valid_o,
    output logic [   TAG_W-1:0] out_tag_o,
    output logic [      GW-1:0] out_grp_o,
    output logic [ LANES*8-1:0] out_row_o
);

  localparam int unsigned Stages = 5;
  localparam int unsigned ProdW  = 32 + RQ_MULT_W + 1;
  // Wide enough for the rounding constant 2^62 (shift <= 63) on top of the product.
  localparam int unsigned RndW   = 65;

  // Per-channel parameters (flat vectors, channel c at [c*W +: W]).
  logic [N*32-1:0] bias_q;
  logic [N*RQ_MULT_W-1:0] mult_q;
  logic [N*6-1:0] shift_q;
  logic [N*8-1:0] zp_q;
  logic [N*2-1:0] func_q;

  always_ff @(posedge clk_i) begin
    if (prm_we_i) begin
      for (int unsigned c = 0; c < N; c++) begin
        case (prm_sel_i)
          2'd0: bias_q[c*32+:32] <= prm_row_i[c*32+:32];
          2'd1: mult_q[c*RQ_MULT_W+:RQ_MULT_W] <= prm_row_i[c*32+:RQ_MULT_W];
          default: begin
            shift_q[c*6+:6] <= prm_row_i[c*32+:6];
            zp_q[c*8+:8]    <= prm_row_i[c*32+8+:8];
            func_q[c*2+:2]  <= prm_row_i[c*32+16+:2];
          end
        endcase
      end
    end
  end

  logic [Stages-1:0] valid_q;
  logic [TAG_W-1:0] tag_q[Stages];
  logic [GW-1:0] grp_q[Stages];

  always_ff @(posedge clk_i) begin
    if (rst_i) valid_q <= '0;
    else valid_q <= {valid_q[Stages-2:0], in_valid_i};
  end

  always_ff @(posedge clk_i) begin
    tag_q[0] <= in_tag_i;
    grp_q[0] <= in_grp_i;
    for (int unsigned s = 1; s < Stages; s++) begin
      tag_q[s] <= tag_q[s-1];
      grp_q[s] <= grp_q[s-1];
    end
  end

  assign out_valid_o = valid_q[Stages-1];
  assign out_tag_o   = tag_q[Stages-1];
  assign out_grp_o   = grp_q[Stages-1];

  for (genvar l = 0; l < LANES; l++) begin : g_lane
    // Channel of this lane at each stage: group * LANES + l.
    logic [$clog2(N)-1:0] c0, c1, c2, c3, c4;
    if (Groups > 1) begin : g_sel
      assign c0 = $clog2(N)'(in_grp_i) * $clog2(N)'(LANES) + $clog2(N)'(l);
      assign c1 = $clog2(N)'(grp_q[0]) * $clog2(N)'(LANES) + $clog2(N)'(l);
      assign c2 = $clog2(N)'(grp_q[1]) * $clog2(N)'(LANES) + $clog2(N)'(l);
      assign c3 = $clog2(N)'(grp_q[2]) * $clog2(N)'(LANES) + $clog2(N)'(l);
      assign c4 = $clog2(N)'(grp_q[3]) * $clog2(N)'(LANES) + $clog2(N)'(l);
    end else begin : g_fix
      assign {c0, c1, c2, c3, c4} = {5{$clog2(N)'(l)}};
    end

    logic signed [31:0] bias_l;
    logic [RQ_MULT_W-1:0] mult_l;
    logic [5:0] shift_l;
    logic signed [7:0] zp_l;
    logic [1:0] func_l, func_o;
    assign bias_l  = bias_q[c0*32+:32];
    assign mult_l  = mult_q[c1*RQ_MULT_W+:RQ_MULT_W];
    assign shift_l = shift_q[c2*6+:6];
    assign zp_l    = zp_q[c3*8+:8];
    assign func_l  = func_q[c3*2+:2];
    assign func_o  = func_q[c4*2+:2];

    // S1..S4 datapath (no reset).
    logic signed [31:0] sum_q;
    logic signed [ProdW-1:0] prod_q;
    logic signed [RndW-1:0] rnd, shr_q;
    logic signed [RndW:0] biased;
    logic signed [7:0] y_sat, y_q, out_q;

    assign rnd = (shift_l == 6'd0) ? '0 : (RndW'(1) <<< (shift_l - 6'd1));
    assign biased = (RndW + 1)'(shr_q) + (RndW + 1)'(zp_l);

    always_comb begin
      if (biased > 127) y_sat = 8'sd127;
      else if (biased < -128) y_sat = -8'sd128;
      else y_sat = biased[7:0];
      if (func_l == pulsar_isa_pkg::FuncRelu && y_sat < zp_l) y_sat = zp_l;
    end

    always_ff @(posedge clk_i) begin
      sum_q  <= $signed(in_acc_i[l*32+:32]) + bias_l;
      prod_q <= ProdW'(sum_q) * ProdW'($signed({1'b0, mult_l}));
      shr_q  <= (RndW'(prod_q) + rnd) >>> shift_l;
      y_q    <= y_sat;
    end

    if (HAS_LUT) begin : g_lut
      logic [7:0] lut_out;
      pulsar_lut_lane #(
          .LUT_W(LUT_W)
      ) u_lut (
          .clk_i,
          .we_i  (lut_we_i),
          .row_i (lut_row_i),
          .data_i(lut_data_i),
          .idx_i (y_q),
          .val_o (lut_out)
      );
      always_ff @(posedge clk_i) out_q <= (func_o == pulsar_isa_pkg::FuncLut) ? lut_out : y_q;
    end else begin : g_nolut
      always_ff @(posedge clk_i) out_q <= y_q;
    end

    assign out_row_o[l*8+:8] = out_q;
  end

  // Unused inputs when the LUT is disabled / with a single group.
  if (!HAS_LUT) begin : g_unused
    logic unused_ok;
    assign unused_ok = &{1'b0, lut_we_i, lut_row_i, lut_data_i};
  end
  if (Groups == 1) begin : g_unused_grp
    logic unused_grp;
    assign unused_grp = &{1'b0, in_grp_i, grp_q[Stages-1]};
  end

endmodule
