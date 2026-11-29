// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_f2_axi_pipe — registered AXI4 pipeline stage (all five channels), for SLR
// crossings and long routes on the VU47P. Each channel is a 2-entry pulsar_fifo: READY and
// VALID are register outputs (ready = not full, valid = not empty), one cycle of latency,
// full throughput. Every output depends on state only, which keeps the cycle model of the
// F2 data path (pulsar.perf.f2) a plain transcription.

// count_o of the internal FIFOs is not needed.
/* verilator lint_off PINCONNECTEMPTY */
module pulsar_f2_axi_pipe #(
    parameter int unsigned IDW = 16,
    parameter int unsigned AW  = 64,
    parameter int unsigned DW  = 512
) (
    input  logic            clk_i,
    input  logic            rst_i,
    // slave side
    input  logic [ IDW-1:0] s_awid,
    input  logic [  AW-1:0] s_awaddr,
    input  logic [     7:0] s_awlen,
    input  logic [     2:0] s_awsize,
    input  logic [     1:0] s_awburst,
    input  logic            s_awvalid,
    output logic            s_awready,
    input  logic [  DW-1:0] s_wdata,
    input  logic [DW/8-1:0] s_wstrb,
    input  logic            s_wlast,
    input  logic            s_wvalid,
    output logic            s_wready,
    output logic [ IDW-1:0] s_bid,
    output logic [     1:0] s_bresp,
    output logic            s_bvalid,
    input  logic            s_bready,
    input  logic [ IDW-1:0] s_arid,
    input  logic [  AW-1:0] s_araddr,
    input  logic [     7:0] s_arlen,
    input  logic [     2:0] s_arsize,
    input  logic [     1:0] s_arburst,
    input  logic            s_arvalid,
    output logic            s_arready,
    output logic [ IDW-1:0] s_rid,
    output logic [  DW-1:0] s_rdata,
    output logic [     1:0] s_rresp,
    output logic            s_rlast,
    output logic            s_rvalid,
    input  logic            s_rready,
    // master side
    output logic [ IDW-1:0] m_awid,
    output logic [  AW-1:0] m_awaddr,
    output logic [     7:0] m_awlen,
    output logic [     2:0] m_awsize,
    output logic [     1:0] m_awburst,
    output logic            m_awvalid,
    input  logic            m_awready,
    output logic [  DW-1:0] m_wdata,
    output logic [DW/8-1:0] m_wstrb,
    output logic            m_wlast,
    output logic            m_wvalid,
    input  logic            m_wready,
    input  logic [ IDW-1:0] m_bid,
    input  logic [     1:0] m_bresp,
    input  logic            m_bvalid,
    output logic            m_bready,
    output logic [ IDW-1:0] m_arid,
    output logic [  AW-1:0] m_araddr,
    output logic [     7:0] m_arlen,
    output logic [     2:0] m_arsize,
    output logic [     1:0] m_arburst,
    output logic            m_arvalid,
    input  logic            m_arready,
    input  logic [ IDW-1:0] m_rid,
    input  logic [  DW-1:0] m_rdata,
    input  logic [     1:0] m_rresp,
    input  logic            m_rlast,
    input  logic            m_rvalid,
    output logic            m_rready
);

  localparam int unsigned AxW = IDW + AW + 8 + 3 + 2;

  logic aw_full, aw_empty, w_full, w_empty, b_full, b_empty;
  logic ar_full, ar_empty, r_full, r_empty;

  pulsar_fifo #(
      .WIDTH(AxW),
      .DEPTH(2)
  ) u_aw (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (s_awvalid),
      .data_i ({s_awid, s_awaddr, s_awlen, s_awsize, s_awburst}),
      .full_o (aw_full),
      .pop_i  (m_awready),
      .data_o ({m_awid, m_awaddr, m_awlen, m_awsize, m_awburst}),
      .empty_o(aw_empty),
      .count_o()
  );
  assign s_awready = !aw_full;
  assign m_awvalid = !aw_empty;

  pulsar_fifo #(
      .WIDTH(DW + DW / 8 + 1),
      .DEPTH(2)
  ) u_w (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (s_wvalid),
      .data_i ({s_wdata, s_wstrb, s_wlast}),
      .full_o (w_full),
      .pop_i  (m_wready),
      .data_o ({m_wdata, m_wstrb, m_wlast}),
      .empty_o(w_empty),
      .count_o()
  );
  assign s_wready = !w_full;
  assign m_wvalid = !w_empty;

  pulsar_fifo #(
      .WIDTH(IDW + 2),
      .DEPTH(2)
  ) u_b (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (m_bvalid),
      .data_i ({m_bid, m_bresp}),
      .full_o (b_full),
      .pop_i  (s_bready),
      .data_o ({s_bid, s_bresp}),
      .empty_o(b_empty),
      .count_o()
  );
  assign m_bready = !b_full;
  assign s_bvalid = !b_empty;

  pulsar_fifo #(
      .WIDTH(AxW),
      .DEPTH(2)
  ) u_ar (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (s_arvalid),
      .data_i ({s_arid, s_araddr, s_arlen, s_arsize, s_arburst}),
      .full_o (ar_full),
      .pop_i  (m_arready),
      .data_o ({m_arid, m_araddr, m_arlen, m_arsize, m_arburst}),
      .empty_o(ar_empty),
      .count_o()
  );
  assign s_arready = !ar_full;
  assign m_arvalid = !ar_empty;

  pulsar_fifo #(
      .WIDTH(IDW + DW + 2 + 1),
      .DEPTH(2)
  ) u_r (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (m_rvalid),
      .data_i ({m_rid, m_rdata, m_rresp, m_rlast}),
      .full_o (r_full),
      .pop_i  (s_rready),
      .data_o ({s_rid, s_rdata, s_rresp, s_rlast}),
      .empty_o(r_empty),
      .count_o()
  );
  assign m_rready = !r_full;
  assign s_rvalid = !r_empty;

endmodule
/* verilator lint_on PINCONNECTEMPTY */
