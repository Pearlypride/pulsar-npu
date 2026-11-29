// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_systolic_array — N x N weight-stationary systolic array with aligned I/O.
//
// Computes one N x N tile product per streamed activation row:
//   out_row_o[c] = sum_{r<N} a_row_i[r] * W[r][c]     (signed, wraps modulo 2**ACC_W)
//
// Interface (all rows are *aligned*: skew and de-skew are internal, ADR-0005):
//   * Weights: a burst of exactly N beats, w_row_i[c] = W[beat][c], row 0 first,
//     w_last_i on beat N-1. Column c is delayed by c cycles (column-skewed drop-off
//     preload, ADR-0004); each PE keeps the first value of the burst that reaches it.
//   * Activations: a_row_i[r] = A[m][r]; a_flip_i on the first row that must use the
//     most recently loaded tile.
//   * Results: out_row_o appears LATENCY = 2N-1 cycles after the matching a_row_i,
//     with out_valid_o / out_flip_o.
//
// Scheduling rules (checked by the golden model, sw/pulsar/golden/array.py):
//   if tile i is flipped in at input cycle t_i and its burst starts at e_i:
//     e_i >= t_{i-1}          (burst may start once the previous tile was flipped in)
//     t_i >= e_i + N          (flip once the whole burst has landed)
//   => steady-state tile period max(M, N) for M activation rows per tile.

module pulsar_systolic_array #(
    parameter int unsigned N         = 16,
    parameter int unsigned IN_W      = 8,
    parameter int unsigned ACC_W     = 32,
    // > 0: the partial-sum path of each column passes through a kept hierarchy
    // boundary every DSP_CHAIN rows, which limits the DSP cascade chains synthesis
    // builds (nextpnr-xilinx cannot place 12-long PCOUT->PCIN chains, ADR-0015).
    // No functional or timing change: the boundary is a wire.
    parameter int unsigned DSP_CHAIN = 0,
    parameter bit          USE_DSP   = 1'b0  // PE multiply-add forced into DSP slices (Vivado)
) (
    input  logic                    clk_i,
    input  logic                    rst_i,
    // Weight burst.
    input  logic                    w_valid_i,
    input  logic                    w_last_i,
    input  logic [N-1:0][ IN_W-1:0] w_row_i,
    // Activation stream.
    input  logic                    a_valid_i,
    input  logic                    a_flip_i,
    input  logic [N-1:0][ IN_W-1:0] a_row_i,
    // Results.
    output logic                    out_valid_o,
    output logic                    out_flip_o,
    output logic [N-1:0][ACC_W-1:0] out_row_o
);

  // Inter-PE nets. Index [r][c] is the input of PE(r, c); the extra row/column
  // holds the outputs leaving the array (bottom / east), most of which are unused.
  /* verilator lint_off UNUSEDSIGNAL */
  logic [N-1:0][  N:0][ IN_W-1:0] a_h;
  logic [N-1:0][  N:0]            a_valid_h;
  logic [N-1:0][  N:0]            a_flip_h;
  logic [  N:0][N-1:0][ IN_W-1:0] w_v;
  logic [  N:0][N-1:0]            w_valid_v;
  logic [  N:0][N-1:0]            w_last_v;
  logic [  N:0][N-1:0][ACC_W-1:0] psum_v;
  /* verilator lint_on UNUSEDSIGNAL */

  for (genvar i = 0; i < N; i++) begin : g_edge
    // West edge: activation row i is delayed by i cycles.
    pulsar_delay #(
        .WIDTH(IN_W),
        .DEPTH(i),
        .RESET(1'b0)
    ) u_a_skew (
        .clk_i,
        .rst_i,
        .d_i(a_row_i[i]),
        .q_o(a_h[i][0])
    );
    pulsar_delay #(
        .WIDTH(2),
        .DEPTH(i),
        .RESET(1'b1)
    ) u_a_ctl_skew (
        .clk_i,
        .rst_i,
        .d_i({a_valid_i, a_flip_i}),
        .q_o({a_valid_h[i][0], a_flip_h[i][0]})
    );

    // North edge: weight column i is delayed by i cycles; top partial sums are zero.
    pulsar_delay #(
        .WIDTH(IN_W),
        .DEPTH(i),
        .RESET(1'b0)
    ) u_w_skew (
        .clk_i,
        .rst_i,
        .d_i(w_row_i[i]),
        .q_o(w_v[0][i])
    );
    pulsar_delay #(
        .WIDTH(2),
        .DEPTH(i),
        .RESET(1'b1)
    ) u_w_ctl_skew (
        .clk_i,
        .rst_i,
        .d_i({w_valid_i, w_last_i}),
        .q_o({w_valid_v[0][i], w_last_v[0][i]})
    );
    assign psum_v[0][i] = '0;

    // South edge: column i is delayed by N-1-i cycles so the whole row lines up.
    pulsar_delay #(
        .WIDTH(ACC_W),
        .DEPTH(N - 1 - i),
        .RESET(1'b0)
    ) u_out_deskew (
        .clk_i,
        .rst_i,
        .d_i(psum_v[N][i]),
        .q_o(out_row_o[i])
    );
  end

  for (genvar r = 0; r < N; r++) begin : g_row
    logic [N*ACC_W-1:0] psum_in;  // flat: Yosys rejects 2-D packed arrays in generate
    if (DSP_CHAIN > 0 && r > 0 && r % DSP_CHAIN == 0) begin : g_brk
      pulsar_chain_break #(
          .WIDTH(N * ACC_W)
      ) u_brk (
          .d_i(psum_v[r]),
          .q_o(psum_in)
      );
    end else begin : g_thru
      assign psum_in = psum_v[r];
    end
    for (genvar c = 0; c < N; c++) begin : g_col
      pulsar_pe #(
          .IN_W   (IN_W),
          .ACC_W  (ACC_W),
          .USE_DSP(USE_DSP)
      ) u_pe (
          .clk_i,
          .rst_i,
          .a_valid_i(a_valid_h[r][c]),
          .a_flip_i (a_flip_h[r][c]),
          .a_i      (a_h[r][c]),
          .a_valid_o(a_valid_h[r][c+1]),
          .a_flip_o (a_flip_h[r][c+1]),
          .a_o      (a_h[r][c+1]),
          .w_valid_i(w_valid_v[r][c]),
          .w_last_i (w_last_v[r][c]),
          .w_i      (w_v[r][c]),
          .w_valid_o(w_valid_v[r+1][c]),
          .w_last_o (w_last_v[r+1][c]),
          .w_o      (w_v[r+1][c]),
          .psum_i   (psum_in[c*ACC_W+:ACC_W]),
          .psum_o   (psum_v[r+1][c])
      );
    end
  end

  // PE(N-1, N-1) sees each activation row last; its valid/flip are aligned with
  // the de-skewed output row (column N-1 has zero de-skew delay).
  assign out_valid_o = a_valid_h[N-1][N];
  assign out_flip_o  = a_flip_h[N-1][N];

endmodule
