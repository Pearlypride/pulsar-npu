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
//   * weights      north -> south through a transport chain (w_*), one register per PE.
//
// Weight double-buffering (ADR-0003, ADR-0004):
//   * Drop-off preload: a weight burst travels down the column, first value first.
//     Each PE captures the first valid weight it sees into its shadow register and
//     forwards the rest; the burst's last value (w_last) re-arms every PE it passes.
//     A shadow register therefore changes exactly once per burst, so the next
//     tile can be loaded while the current one is still being used.
//   * A flip token (a_flip_i) travelling with an activation copies shadow -> active;
//     the activation carrying the token already multiplies with the new weight.
//
// Latency: 1 cycle for a_*, w_* and psum_* (a_valid_o is aligned with psum_o).
// Reset: synchronous, active-high, control registers only (ADR-0002).
//
// Bit-exact reference: sw/pulsar/golden/pe.py.

module pulsar_pe #(
    parameter int unsigned IN_W = 8,  // activation / weight width (signed)
    parameter int unsigned ACC_W = 32,  // partial-sum width (signed), >= 2*IN_W
    // 1: ask Vivado to build the multiply-add in a DSP slice (use_dsp attribute). Off by
    // default: the timing-closed F2 N = 16 build keeps its LUT multipliers (ADR-0021).
    parameter bit USE_DSP = 1'b0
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
    // Weight transport chain, north -> south.
    input  logic                    w_valid_i,
    input  logic                    w_last_i,   // last value of a burst
    input  logic signed [ IN_W-1:0] w_i,
    output logic                    w_valid_o,
    output logic                    w_last_o,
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
  logic w_valid_q, w_last_q;
  logic taken_q;  // this PE already captured its weight of the current burst
  // Datapath (no reset).
  logic signed [IN_W-1:0] a_q;
  logic signed [IN_W-1:0] w_q;
  logic signed [IN_W-1:0] w_shadow_q, w_active_q;
  logic signed [ACC_W-1:0] psum_q;

  logic                    flip;
  logic                    take;  // capture w_i into the shadow register
  logic signed [ IN_W-1:0] w_eff;  // weight used this cycle
  logic signed [ IN_W-1:0] a_eff;  // activation gated by valid
  logic signed [ACC_W-1:0] mac;  // psum_i + a * w

  assign flip  = a_valid_i & a_flip_i;
  assign take  = w_valid_i & ~taken_q;
  assign w_eff = flip ? w_shadow_q : w_active_q;
  assign a_eff = a_valid_i ? a_i : '0;

  // The multiply-add: the same arithmetic either way, only the synthesis mapping differs.
  if (USE_DSP) begin : g_dsp
    (* use_dsp = "yes" *)logic signed [ProdW-1:0] prod_dsp;
    (* use_dsp = "yes" *)logic signed [ACC_W-1:0] mac_dsp;
    assign prod_dsp = ProdW'(a_eff) * ProdW'(w_eff);
    assign mac_dsp  = psum_i + ACC_W'(prod_dsp);
    assign mac      = mac_dsp;
  end else begin : g_fabric
    logic signed [ProdW-1:0] prod;
    assign prod = ProdW'(a_eff) * ProdW'(w_eff);
    assign mac  = psum_i + ACC_W'(prod);
  end

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      a_valid_q <= 1'b0;
      a_flip_q  <= 1'b0;
      w_valid_q <= 1'b0;
      w_last_q  <= 1'b0;
      taken_q   <= 1'b0;
    end else begin
      a_valid_q <= a_valid_i;
      a_flip_q  <= flip;
      w_valid_q <= w_valid_i & ~take;
      w_last_q  <= w_valid_i & ~take & w_last_i;
      if (w_valid_i & w_last_i) taken_q <= 1'b0;
      else if (take) taken_q <= 1'b1;
    end
  end

  always_ff @(posedge clk_i) begin
    a_q    <= a_i;
    w_q    <= w_i;
    psum_q <= mac;
    if (take) w_shadow_q <= w_i;
    if (flip) w_active_q <= w_shadow_q;
  end

  assign a_valid_o = a_valid_q;
  assign a_flip_o  = a_flip_q;
  assign a_o       = a_q;
  assign w_valid_o = w_valid_q;
  assign w_last_o  = w_last_q;
  assign w_o       = w_q;
  assign psum_o    = psum_q;

endmodule
