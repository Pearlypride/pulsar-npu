// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_tfm_amax — the arg-max of the transformer unit over LANES logits per cycle
// (ADR-0032, option D). The result is the one of the serial search of pulsar_tfm: the
// product acc[j] * word[j] (signed 32 x unsigned 32), a strictly larger product replaces
// the best, so the first largest wins.
//
// One row per cycle: row_v_i with LANES accumulators and LANES multiplier words. Stages:
//   1, 2   operands and products registered (two stages for the DSP slices)
//   3 ..   a tree of pairwise comparisons, one level per stage; of two equal products the
//          lower lane wins
//   last   the row's winner against the best so far
// The latency does not depend on the data. Rows are numbered from clear_i: lane l of row
// r is token base_i + r * LANES + l.

module pulsar_tfm_amax #(
    parameter int unsigned LANES = 16,  // a power of two
    localparam int unsigned Lw = $clog2(LANES),
    localparam int unsigned PrW = 65  // signed 32 x unsigned 32
) (
    input  logic                clk_i,
    input  logic                rst_i,
    input  logic                clear_i,    // an operation begins: rows are counted from 0
    input  logic                restart_i,  // with clear_i: a new search (forget the best)
    input  logic [        15:0] base_i,     // token of lane 0 of row 0 (held during the operation)
    input  logic                row_v_i,
    input  logic [LANES*32-1:0] acc_i,
    input  logic [LANES*32-1:0] word_i,
    output logic [        15:0] next_o      // the best token so far
);

  // ---- products
  logic v1_q, v2_q;
  logic signed [31:0] a1_q[LANES];
  logic [31:0] w1_q[LANES];
  (* use_dsp = "yes" *) logic signed [PrW-1:0] p2_q[LANES];
  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      v1_q <= 1'b0;
      v2_q <= 1'b0;
    end else begin
      v1_q <= row_v_i;
      v2_q <= v1_q;
    end
  end
  always_ff @(posedge clk_i) begin
    for (int l = 0; l < LANES; l++) begin
      a1_q[l] <= signed'(acc_i[l*32+:32]);
      w1_q[l] <= word_i[l*32+:32];
      p2_q[l] <= PrW'(a1_q[l]) * PrW'(signed'({1'b0, w1_q[l]}));
    end
  end

  // ---- comparison tree: level k has LANES >> k candidates
  logic signed [PrW-1:0] t_p[Lw+1][LANES];
  logic [Lw-1:0] t_i[Lw+1][LANES];
  logic [Lw:0] t_v;
  assign t_v[0] = v2_q;
  for (genvar l = 0; l < LANES; l++) begin : g_leaf
    assign t_p[0][l] = p2_q[l];
    assign t_i[0][l] = Lw'(l);
  end
  for (genvar k = 0; k < Lw; k++) begin : g_lvl
    logic v_q;
    always_ff @(posedge clk_i) begin
      if (rst_i) v_q <= 1'b0;
      else v_q <= t_v[k];
    end
    assign t_v[k+1] = v_q;
    for (genvar l = 0; l < LANES; l++) begin : g_node
      if (l < (LANES >> (k + 1))) begin : g_cmp
        logic signed [PrW-1:0] p_q;
        logic [Lw-1:0] i_q;
        always_ff @(posedge clk_i) begin
          if (t_p[k][2*l+1] > t_p[k][2*l]) begin
            p_q <= t_p[k][2*l+1];
            i_q <= t_i[k][2*l+1];
          end else begin
            p_q <= t_p[k][2*l];
            i_q <= t_i[k][2*l];
          end
        end
        assign t_p[k+1][l] = p_q;
        assign t_i[k+1][l] = i_q;
      end else begin : g_none
        assign t_p[k+1][l] = '0;
        assign t_i[k+1][l] = '0;
      end
    end
  end

  // ---- the row's winner against the best so far
  logic best_v_q;
  logic signed [PrW-1:0] best_q;
  logic [15-Lw:0] row_q;
  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      best_v_q <= 1'b0;
      next_o   <= '0;
      row_q    <= '0;
    end else if (clear_i) begin
      row_q <= '0;
      if (restart_i) best_v_q <= 1'b0;
    end else if (t_v[Lw]) begin
      row_q <= row_q + 1'b1;
      if (!best_v_q || t_p[Lw][0] > best_q) begin
        best_v_q <= 1'b1;
        best_q   <= t_p[Lw][0];
        next_o   <= base_i + {row_q, t_i[Lw][0]};
      end
    end
  end

endmodule
