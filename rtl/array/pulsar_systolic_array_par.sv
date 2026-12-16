// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_systolic_array_par — pulsar_systolic_array with the weights of a tile entering
// W_PAR rows per beat (ADR-0032). The same PEs, activations, partial sums and latency
// (2N-1); only the weight path differs:
//
//   * A beat carries W_PAR weight rows (wp_row_i: slot s serves the array rows s,
//     s + W_PAR, ..) and wp_valid_i names the array rows that take their slot this cycle.
//   * The weights do not travel down the columns: the weight of PE(r, c) is delayed by
//     r + c cycles, the delay of its activation, so it reaches the shadow register as far
//     ahead of the flip as a weight entering at the north edge of row 0. Every PE sees
//     one weight per burst (its first and last).
//
// Scheduling rules, with B = beats of the burst (N / W_PAR, or twice that for INT8):
//     e_i >= t_{i-1}          (burst may start once the previous tile was flipped in)
//     t_i >= e_i + B          (flip once the whole burst has been issued)
//   => steady-state tile period max(M, B) for M activation rows per tile.

module pulsar_systolic_array_par #(
    parameter int unsigned N         = 16,
    parameter int unsigned IN_W      = 8,
    parameter int unsigned ACC_W     = 32,
    // > 0: the partial-sum path of each column passes through a kept hierarchy
    // boundary every DSP_CHAIN rows, which limits the DSP cascade chains synthesis
    // builds (nextpnr-xilinx cannot place 12-long PCOUT->PCIN chains, ADR-0015).
    // No functional or timing change: the boundary is a wire.
    parameter int unsigned DSP_CHAIN = 0,
    parameter bit          USE_DSP   = 1'b0,  // PE multiply-add forced into DSP slices (Vivado)
    parameter int unsigned W_PAR     = 8      // weight rows per beat
) (
    input  logic                               clk_i,
    input  logic                               rst_i,
    // Weight rows of a beat: slot s, lane c at [(s*N + c)*IN_W +: IN_W]; wp_valid_i[r]:
    // array row r takes slot r % W_PAR this cycle.
    input  logic [           N-1:0]            wp_valid_i,
    input  logic [W_PAR*N*IN_W-1:0]            wp_row_i,
    // Activation stream.
    input  logic                               a_valid_i,
    input  logic                               a_flip_i,
    input  logic [           N-1:0][ IN_W-1:0] a_row_i,
    // Results.
    output logic                               out_valid_o,
    output logic                               out_flip_o,
    output logic [           N-1:0][ACC_W-1:0] out_row_o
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
  // Weight inputs of the PEs: the rows of a wide beat, skewed like the activations.
  logic [N-1:0][N-1:0][ IN_W-1:0] w_in;
  logic [N-1:0][N-1:0]            w_valid_in;
  logic [N-1:0][N-1:0]            w_last_in;

  for (genvar r = 0; r < N; r++) begin : g_r
    for (genvar c = 0; c < N; c++) begin : g_c
      pulsar_delay #(
          .WIDTH(IN_W),
          .DEPTH(r + c),
          .RESET(1'b0)
      ) u_w_skew (
          .clk_i,
          .rst_i,
          .d_i(wp_row_i[((r%W_PAR)*N+c)*IN_W+:IN_W]),
          .q_o(w_in[r][c])
      );
      pulsar_delay #(
          .WIDTH(1),
          .DEPTH(r + c),
          .RESET(1'b1)
      ) u_w_ctl_skew (
          .clk_i,
          .rst_i,
          .d_i(wp_valid_i[r]),
          .q_o(w_valid_in[r][c])
      );
      // every PE gets one weight per burst: it is the first and the last it sees
      assign w_last_in[r][c] = w_valid_in[r][c];
    end
  end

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
          .w_valid_i(w_valid_in[r][c]),
          .w_last_i (w_last_in[r][c]),
          .w_i      (w_in[r][c]),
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
