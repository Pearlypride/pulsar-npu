// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_axi_bram — AXI4 slave memory in block RAM with the *exact* timing of the
// deterministic memory model (sw/pulsar/perf/axi_mem.py, MemTiming(rd_latency=RD_LAT,
// rd_gap=1, wr_gap=1, b_latency=B_LAT)), so the compiler's cycle prediction also holds
// on the board (ADR-0015):
//   * AR / AW always accepted; bursts served in order (queues of depth 8, PULSAR has at
//     most DMA_MAX_OUT + 1 reads in flight);
//   * the first R beat of a burst accepted at edge c is valid from cycle c + RD_LAT,
//     then one beat per cycle (the master always accepts R beats; asserted in simulation);
//   * W beats accepted whenever an AW is queued; BVALID B_LAT cycles after the last beat.
// A second, simple port (loader) reads / writes bytes while PULSAR is idle.

module pulsar_axi_bram #(
    parameter int unsigned DW = 128,  // AXI data width
    parameter int unsigned WORDS = 16384,  // memory size in DW-bit words
    parameter int unsigned RD_LAT = 2,  // >= 2
    parameter int unsigned B_LAT = 2,  // >= 1
    localparam int unsigned AW = $clog2(WORDS),
    localparam int unsigned BB = DW / 8
) (
    input  logic          clk_i,
    input  logic          rst_i,
    // AXI4 slave (from pulsar_top's master).
    input  logic          arvalid_i,
    output logic          arready_o,
    input  logic          arid_i,
    input  logic [  31:0] araddr_i,
    input  logic [   7:0] arlen_i,
    output logic          rvalid_o,
    input  logic          rready_i,
    output logic          rid_o,
    output logic [DW-1:0] rdata_o,
    output logic          rlast_o,
    input  logic          awvalid_i,
    output logic          awready_o,
    input  logic [  31:0] awaddr_i,
    input  logic [   7:0] awlen_i,
    input  logic          wvalid_i,
    output logic          wready_o,
    input  logic [DW-1:0] wdata_i,
    input  logic [BB-1:0] wstrb_i,
    output logic          bvalid_o,
    input  logic          bready_i,
    // Loader port (used only while the AXI side is idle).
    input  logic          ld_we_i,
    input  logic [AW-1:0] ld_waddr_i,
    input  logic [DW-1:0] ld_wdata_i,
    input  logic [BB-1:0] ld_wmask_i,
    input  logic          ld_re_i,
    input  logic [AW-1:0] ld_raddr_i,
    output logic [DW-1:0] ld_rdata_o
);

  localparam int unsigned QW = 1 + AW + 9 + 32;  // {id, word addr, beats, ready cycle}

  logic [31:0] cyc_q;
  always_ff @(posedge clk_i) begin
    if (rst_i) cyc_q <= '0;
    else cyc_q <= cyc_q + 32'd1;
  end

  // ---------------------------------------------------------------- read side
  logic arq_full, arq_empty, arq_pop;
  logic [QW-1:0] arq_head;
  logic [3:0] arq_cnt;
  pulsar_fifo #(
      .WIDTH(QW),
      .DEPTH(8)
  ) u_arq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (arvalid_i),
      .data_i ({arid_i, AW'(araddr_i >> $clog2(BB)), 9'(arlen_i) + 9'd1, cyc_q + 32'(RD_LAT)}),
      .full_o (arq_full),
      .pop_i  (arq_pop),
      .data_o (arq_head),
      .empty_o(arq_empty),
      .count_o(arq_cnt)
  );

  // Burst being served.
  logic cur_q, cur_id_q;
  logic [AW-1:0] cur_addr_q;
  logic [8:0] cur_left_q;
  logic h_id;
  logic [AW-1:0] h_addr;
  logic [8:0] h_beats;
  logic [31:0] h_ready;
  assign {h_id, h_addr, h_beats, h_ready} = arq_head;

  // Decide in cycle t whether a beat is presented in cycle t+1 (BRAM read latency 1).
  logic cont, start, issue;
  assign cont = cur_q && cur_left_q != 9'd0;
  assign start = !cont && !arq_empty && (cyc_q + 32'd1 >= h_ready);
  assign issue = cont || start;
  assign arq_pop = start;

  logic rvalid_q, rlast_q, rid_q;
  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      cur_q    <= 1'b0;
      rvalid_q <= 1'b0;
    end else begin
      rvalid_q <= issue;
      if (start) begin
        cur_q      <= 1'b1;
        cur_id_q   <= h_id;
        cur_addr_q <= h_addr + AW'(1);
        cur_left_q <= h_beats - 9'd1;
        rlast_q    <= h_beats == 9'd1;
        rid_q      <= h_id;
      end else if (cont) begin
        cur_addr_q <= cur_addr_q + AW'(1);
        cur_left_q <= cur_left_q - 9'd1;
        rlast_q    <= cur_left_q == 9'd1;
        rid_q      <= cur_id_q;
      end else begin
        cur_q <= 1'b0;
      end
    end
  end

  logic [DW-1:0] rd_data;
  logic re;
  logic [AW-1:0] raddr;
  assign re = issue || ld_re_i;
  assign raddr = issue ? (start ? h_addr : cur_addr_q) : ld_raddr_i;

  // ---------------------------------------------------------------- write side
  logic awq_full, awq_empty, w_fire, w_last;
  logic [AW+9-1:0] awq_head;
  logic [3:0] awq_cnt;
  logic [8:0] wcnt_q;
  pulsar_fifo #(
      .WIDTH(AW + 9),
      .DEPTH(8)
  ) u_awq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (awvalid_i),
      .data_i ({AW'(awaddr_i >> $clog2(BB)), 9'(awlen_i) + 9'd1}),
      .full_o (awq_full),
      .pop_i  (w_fire && w_last),
      .data_o (awq_head),
      .empty_o(awq_empty),
      .count_o(awq_cnt)
  );
  assign wready_o = !awq_empty;
  assign w_fire   = wvalid_i && !awq_empty;
  assign w_last   = wcnt_q + 9'd1 == awq_head[8:0];
  always_ff @(posedge clk_i) begin
    if (rst_i) wcnt_q <= '0;
    else if (w_fire) wcnt_q <= w_last ? 9'd0 : wcnt_q + 9'd1;
  end

  logic bq_full, bq_empty;
  logic [31:0] bq_head;
  logic [ 3:0] bq_cnt;
  pulsar_fifo #(
      .WIDTH(32),
      .DEPTH(8)
  ) u_bq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (w_fire && w_last),
      .data_i (cyc_q + 32'(B_LAT)),
      .full_o (bq_full),
      .pop_i  (bvalid_o && bready_i),
      .data_o (bq_head),
      .empty_o(bq_empty),
      .count_o(bq_cnt)
  );
  assign bvalid_o = !bq_empty && cyc_q >= bq_head;

  // ---------------------------------------------------------------- memory
  // No write while in reset: the reset is synchronous, so before the first clock edge the
  // queues and the master hold their power-up state (stage 8c, ADR-0022).
  logic we;
  assign we = (w_fire || ld_we_i) && !rst_i;
  pulsar_sram_1r1w #(
      .WIDTH(DW),
      .DEPTH(WORDS),
      .LANES(BB)
  ) u_mem (
      .clk_i,
      .we_i   (we),
      .waddr_i(w_fire ? awq_head[AW+8:9] + AW'(wcnt_q) : ld_waddr_i),
      .wdata_i(w_fire ? wdata_i : ld_wdata_i),
      .wmask_i(w_fire ? wstrb_i : ld_wmask_i),
      .re_i   (re),
      .raddr_i(raddr),
      .rdata_o(rd_data)
  );

  assign arready_o = 1'b1;
  assign awready_o = 1'b1;
  assign rvalid_o = rvalid_q;
  assign rid_o = rid_q;
  assign rlast_o = rlast_q;
  assign rdata_o = rd_data;
  assign ld_rdata_o = rd_data;

`ifndef SYNTHESIS
  // Simulation backdoor: +PULSAR_MEMH=<file> preloads the memory (one DW-bit hex word per
  // line), so board-level tests need not push a whole network through the UART.
  initial begin
    string memh;
    if ($value$plusargs("PULSAR_MEMH=%s", memh)) $readmemh(memh, u_mem.mem);
  end

  /* verilator lint_off PROCASSINIT */
  logic was_reset_q = 1'b0;  // checks start after the first reset
  /* verilator lint_on PROCASSINIT */
  always_ff @(posedge clk_i) begin
    if (rst_i) was_reset_q <= 1'b1;
    if (!rst_i && was_reset_q) begin
      if (rvalid_o && !rready_i) $error("pulsar_axi_bram: R beat not accepted");
      if (arvalid_i && arq_full) $error("pulsar_axi_bram: AR queue overflow");
      if (awvalid_i && awq_full) $error("pulsar_axi_bram: AW queue overflow");
    end
  end
`endif

  logic unused_ok;
  assign unused_ok = &{1'b0, arq_cnt, awq_cnt, bq_cnt, bq_full};

endmodule
