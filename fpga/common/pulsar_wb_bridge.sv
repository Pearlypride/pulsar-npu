// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_wb_bridge — the UART loader's byte-wise memory port on a 32-bit Wishbone
// (classic) master: the LiteDRAM loader port in phase B (ADR-0018). Requests (byte
// writes, byte reads) are queued in order, so a read always sees earlier writes. The
// loader sends at most one byte per UART character (>= 10 bit times); the queue only
// absorbs DRAM latency (refresh, the other crossbar port). overflow_o is sticky.

module pulsar_wb_bridge #(
    parameter int unsigned AW = 26,  // 32-bit word address bits
    parameter int unsigned DEPTH = 8
) (
    input  logic          clk_i,
    input  logic          rst_i,
    // Loader side (pulsar_loader, DW = 32).
    input  logic          ld_we_i,
    input  logic [AW-1:0] ld_waddr_i,
    input  logic [  31:0] ld_wdata_i,
    input  logic [   3:0] ld_wmask_i,
    input  logic          ld_re_i,
    input  logic [AW-1:0] ld_raddr_i,
    output logic [  31:0] ld_rdata_o,
    output logic          ld_rvalid_o,
    // Wishbone master.
    output logic [AW-1:0] wb_adr_o,
    output logic [  31:0] wb_dat_w_o,
    input  logic [  31:0] wb_dat_r_i,
    output logic [   3:0] wb_sel_o,
    output logic          wb_cyc_o,
    output logic          wb_stb_o,
    output logic          wb_we_o,
    input  logic          wb_ack_i,
    output logic          overflow_o
);
  localparam int unsigned W = 1 + AW + 32 + 4;  // {we, addr, data, sel}

  logic full, empty, busy_q;
  logic [W-1:0] head;
  logic [$clog2(DEPTH):0] cnt;

  pulsar_fifo #(
      .WIDTH(W),
      .DEPTH(DEPTH)
  ) u_q (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i(ld_we_i || ld_re_i),
      .data_i (ld_we_i ? {1'b1, ld_waddr_i, ld_wdata_i, ld_wmask_i} :
                         {1'b0, ld_raddr_i, 32'd0, 4'hF}),
      .full_o(full),
      .pop_i(busy_q && wb_ack_i),
      .data_o(head),
      .empty_o(empty),
      .count_o(cnt)
  );

  // One transaction at a time: cyc/stb from the queue head until ack.
  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      busy_q      <= 1'b0;
      ld_rvalid_o <= 1'b0;
      overflow_o  <= 1'b0;
    end else begin
      if (!busy_q && !empty) busy_q <= 1'b1;
      else if (busy_q && wb_ack_i) busy_q <= 1'b0;
      ld_rvalid_o <= busy_q && wb_ack_i && !head[W-1];
      if ((ld_we_i || ld_re_i) && full) overflow_o <= 1'b1;
    end
  end
  always_ff @(posedge clk_i) begin
    if (busy_q && wb_ack_i) ld_rdata_o <= wb_dat_r_i;
  end

  assign wb_cyc_o   = busy_q;
  assign wb_stb_o   = busy_q;
  assign wb_we_o    = head[W-1];
  assign wb_adr_o   = head[W-2-:AW];
  assign wb_dat_w_o = head[35:4];
  assign wb_sel_o   = head[3:0];

  logic unused_ok;
  assign unused_ok = &{1'b0, cnt};

endmodule
