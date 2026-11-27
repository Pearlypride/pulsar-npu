// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_pe — weight-stationary processing element.
//
//   psum_o <= psum_i + a_i * w      (signed, wraps modulo 2**ACC_W; only when a_valid_i)
//
// Dataflow inside the array:
//   * activations  west  -> east  (a_*),   one register per PE;
//   * partial sums north -> south (psum_*), one register per PE;
//   * weights      north -> south through the shadow chain (w_*), shifted by w_shift_i.
//
// Weight double-buffering (ADR-0003): the shadow register is loaded while the
// active weight is in use. A flip token (a_flip_i) travelling with an activation
// copies shadow -> active; the activation carrying the token already multiplies
// with the new weight, so the swap follows the skewed activation wavefront
// without any global control signal.
//
// Latency: 1 cycle for a_* and psum_* (a_valid_o is aligned with psum_o).
// Reset: synchronous, active-high, control registers only (ADR-0002).
//
// Bit-exact reference: sw/pulsar/golden/pe.py.

module pulsar_pe #(
    parameter int unsigned IN_W  = 8,  // activation / weight width (signed)
    parameter int unsigned ACC_W = 32  // partial-sum width (signed), >= 2*IN_W
) (
    input  logic                    clk_i,
    input  logic                    rst_i,
    // Activation stream, west -> east.
    input  logic                    a_valid_i,
    input  logic                    a_flip_i,   // first activation of a new weight tile
    input  logic signed [ IN_W-1:0] a_i,
    output logic                    a_valid_o,
    output logic                    a_flip_o,
    output logic signed [ IN_W-1:0] a_o,
    // Weight preload chain, north -> south.
    input  logic                    w_shift_i,
    input  logic signed [ IN_W-1:0] w_i,
    output logic signed [ IN_W-1:0] w_o,
    // Partial sums, north -> south.
    input  logic signed [ACC_W-1:0] psum_i,
    output logic signed [ACC_W-1:0] psum_o
);

`ifndef SYNTHESIS
  initial begin
    if (ACC_W < 2 * IN_W) begin
      $fatal(1, "pulsar_pe: ACC_W (%0d) must be >= 2*IN_W (%0d)", ACC_W, 2 * IN_W);
    end
  end
`endif

  localparam int unsigned ProdW = 2 * IN_W;  // exact width of a signed IN_W x IN_W product

  // Control (reset).
  logic a_valid_q, a_flip_q;
  // Datapath (no reset).
  logic signed [IN_W-1:0] a_q;
  logic signed [IN_W-1:0] w_shadow_q, w_active_q;
  logic signed [ACC_W-1:0] psum_q;

  logic                    flip;
  logic signed [ IN_W-1:0] w_eff;  // weight used this cycle
  logic signed [ IN_W-1:0] a_eff;  // activation gated by valid
  logic signed [ProdW-1:0] prod;

  assign flip  = a_valid_i & a_flip_i;
  assign w_eff = flip ? w_shadow_q : w_active_q;
  assign a_eff = a_valid_i ? a_i : '0;
  assign prod  = ProdW'(a_eff) * ProdW'(w_eff);

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      a_valid_q <= 1'b0;
      a_flip_q  <= 1'b0;
    end else begin
      a_valid_q <= a_valid_i;
      a_flip_q  <= flip;
    end
  end

  always_ff @(posedge clk_i) begin
    a_q    <= a_i;
    psum_q <= psum_i + ACC_W'(prod);
    if (w_shift_i) w_shadow_q <= w_i;
    if (flip) w_active_q <= w_shadow_q;
  end

  assign a_valid_o = a_valid_q;
  assign a_flip_o  = a_flip_q;
  assign a_o       = a_q;
  assign w_o       = w_shadow_q;
  assign psum_o    = psum_q;

endmodule
