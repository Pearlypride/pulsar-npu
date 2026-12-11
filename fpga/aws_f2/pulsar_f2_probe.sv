// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_f2_probe — measurement registers of one AXI4 memory port of the F2 CL (stage 14,
// ADR-0028): what crossed the port during the last run of a program, and when. One
// instance watches the sh_ddr port, one the on-chip memory's port, so the host reads from
// the card itself which memory served a run (the other one counts nothing) and where the
// cycles of a DDR4 run went.
//
// Time is counted in cycles of the run: t = 0 in the first cycle PULSAR is busy, the same
// base as PULSAR's own CYCLES counter. Everything is cleared when a run starts and frozen
// when it ends (the host's own PCIS accesses between runs are not counted). The port's
// signals and busy_i go through one register stage first, so the probe adds no load worth
// mentioning to the memory path.
//
//   idx  name      value
//    0   AR        AR handshakes (read bursts)
//    1   R         R beats
//    2   AW        AW handshakes (write bursts)
//    3   W         W beats
//    4   B         B handshakes
//    5   T_AR0     t of the first AR handshake
//    6   T_R0      t of the first R beat
//    7   T_R1      t of the last R beat
//    8   T_W1      t of the last W beat
//    9   T_B1      t of the last B handshake
//   10   AR_STALL  cycles ARVALID && !ARREADY
//   11   AW_STALL  cycles AWVALID && !AWREADY
//   12   W_STALL   cycles WVALID && !WREADY
//   13   R_WAIT    cycles with a read burst outstanding and no R beat transferred
//   14   R_GAP     the longest run of such cycles
//   15   W_BUSY    cycles with a write burst outstanding (AW accepted, B not yet)
// pulsar.perf.f2.PortProbe computes the same numbers in the cycle model.

module pulsar_f2_probe (
    input  logic              clk_i,
    input  logic              rst_i,
    input  logic              busy_i,
    input  logic              arvalid_i,
    input  logic              arready_i,
    input  logic              rvalid_i,
    input  logic              rready_i,
    input  logic              rlast_i,
    input  logic              awvalid_i,
    input  logic              awready_i,
    input  logic              wvalid_i,
    input  logic              wready_i,
    input  logic              bvalid_i,
    input  logic              bready_i,
    output logic [15:0][31:0] reg_o
);

  logic busy_q, busy_d_q;
  logic arv_q, arr_q, rv_q, rr_q, rl_q, awv_q, awr_q, wv_q, wr_q, bv_q, br_q;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      busy_q   <= 1'b0;
      busy_d_q <= 1'b0;
    end else begin
      busy_q   <= busy_i;
      busy_d_q <= busy_q;
    end
    arv_q <= arvalid_i;
    arr_q <= arready_i;
    rv_q  <= rvalid_i;
    rr_q  <= rready_i;
    rl_q  <= rlast_i;
    awv_q <= awvalid_i;
    awr_q <= awready_i;
    wv_q  <= wvalid_i;
    wr_q  <= wready_i;
    bv_q  <= bvalid_i;
    br_q  <= bready_i;
  end

  logic first, ar, r, aw, w, b, r_wait;
  assign first = busy_q && !busy_d_q;  // the first cycle of a run: t = 0
  assign ar = arv_q && arr_q;
  assign r = rv_q && rr_q;
  assign aw = awv_q && awr_q;
  assign w = wv_q && wr_q;
  assign b = bv_q && br_q;

  logic [31:0] t_q, gap_q;
  logic [31:0] c_q[16];
  logic [7:0] rd_out_q, wr_out_q;
  logic seen_ar_q, seen_r_q;

  assign r_wait = rd_out_q != '0 && !r;

  always_ff @(posedge clk_i) begin
    if (rst_i || first) begin
      // No port activity is possible in the first busy cycle (the memory path is several
      // register stages away from START), so clearing in it loses nothing.
      t_q       <= 32'd1;
      gap_q     <= '0;
      rd_out_q  <= '0;
      wr_out_q  <= '0;
      seen_ar_q <= 1'b0;
      seen_r_q  <= 1'b0;
      for (int i = 0; i < 16; i++) c_q[i] <= '0;
    end else if (busy_q) begin
      t_q      <= t_q + 1'b1;
      rd_out_q <= rd_out_q + 8'(ar) - 8'(r && rl_q);
      wr_out_q <= wr_out_q + 8'(aw) - 8'(b);
      if (ar) begin
        c_q[0] <= c_q[0] + 1'b1;
        if (!seen_ar_q) c_q[5] <= t_q;
        seen_ar_q <= 1'b1;
      end
      if (r) begin
        c_q[1] <= c_q[1] + 1'b1;
        if (!seen_r_q) c_q[6] <= t_q;
        seen_r_q <= 1'b1;
        c_q[7]   <= t_q;
      end
      if (aw) c_q[2] <= c_q[2] + 1'b1;
      if (w) begin
        c_q[3] <= c_q[3] + 1'b1;
        c_q[8] <= t_q;
      end
      if (b) begin
        c_q[4] <= c_q[4] + 1'b1;
        c_q[9] <= t_q;
      end
      if (arv_q && !arr_q) c_q[10] <= c_q[10] + 1'b1;
      if (awv_q && !awr_q) c_q[11] <= c_q[11] + 1'b1;
      if (wv_q && !wr_q) c_q[12] <= c_q[12] + 1'b1;
      if (r_wait) begin
        c_q[13] <= c_q[13] + 1'b1;
        gap_q   <= gap_q + 1'b1;
        if (gap_q >= c_q[14]) c_q[14] <= gap_q + 1'b1;
      end else begin
        gap_q <= '0;
      end
      if (wr_out_q != '0) c_q[15] <= c_q[15] + 1'b1;
    end
  end

  for (genvar i = 0; i < 16; i++) begin : g_out
    assign reg_o[i] = c_q[i];
  end

endmodule
