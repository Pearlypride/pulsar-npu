// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_f2_axi_pipe2 — two pulsar_f2_axi_pipe stages in series (an SLR crossing with a
// register on each side).

module pulsar_f2_axi_pipe2 #(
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

  logic [ IDW-1:0] mid_awid;
  logic [  AW-1:0] mid_awaddr;
  logic [     7:0] mid_awlen;
  logic [     2:0] mid_awsize;
  logic [     1:0] mid_awburst;
  logic            mid_awvalid;
  logic            mid_awready;
  logic [  DW-1:0] mid_wdata;
  logic [DW/8-1:0] mid_wstrb;
  logic            mid_wlast;
  logic            mid_wvalid;
  logic            mid_wready;
  logic [ IDW-1:0] mid_bid;
  logic [     1:0] mid_bresp;
  logic            mid_bvalid;
  logic            mid_bready;
  logic [ IDW-1:0] mid_arid;
  logic [  AW-1:0] mid_araddr;
  logic [     7:0] mid_arlen;
  logic [     2:0] mid_arsize;
  logic [     1:0] mid_arburst;
  logic            mid_arvalid;
  logic            mid_arready;
  logic [ IDW-1:0] mid_rid;
  logic [  DW-1:0] mid_rdata;
  logic [     1:0] mid_rresp;
  logic            mid_rlast;
  logic            mid_rvalid;
  logic            mid_rready;

  pulsar_f2_axi_pipe #(
      .IDW(IDW),
      .AW (AW),
      .DW (DW)
  ) u_a (
      .clk_i,
      .rst_i,
      .s_awid(s_awid),
      .s_awaddr(s_awaddr),
      .s_awlen(s_awlen),
      .s_awsize(s_awsize),
      .s_awburst(s_awburst),
      .s_awvalid(s_awvalid),
      .s_awready(s_awready),
      .s_wdata(s_wdata),
      .s_wstrb(s_wstrb),
      .s_wlast(s_wlast),
      .s_wvalid(s_wvalid),
      .s_wready(s_wready),
      .s_bid(s_bid),
      .s_bresp(s_bresp),
      .s_bvalid(s_bvalid),
      .s_bready(s_bready),
      .s_arid(s_arid),
      .s_araddr(s_araddr),
      .s_arlen(s_arlen),
      .s_arsize(s_arsize),
      .s_arburst(s_arburst),
      .s_arvalid(s_arvalid),
      .s_arready(s_arready),
      .s_rid(s_rid),
      .s_rdata(s_rdata),
      .s_rresp(s_rresp),
      .s_rlast(s_rlast),
      .s_rvalid(s_rvalid),
      .s_rready(s_rready),
      .m_awid(mid_awid),
      .m_awaddr(mid_awaddr),
      .m_awlen(mid_awlen),
      .m_awsize(mid_awsize),
      .m_awburst(mid_awburst),
      .m_awvalid(mid_awvalid),
      .m_awready(mid_awready),
      .m_wdata(mid_wdata),
      .m_wstrb(mid_wstrb),
      .m_wlast(mid_wlast),
      .m_wvalid(mid_wvalid),
      .m_wready(mid_wready),
      .m_bid(mid_bid),
      .m_bresp(mid_bresp),
      .m_bvalid(mid_bvalid),
      .m_bready(mid_bready),
      .m_arid(mid_arid),
      .m_araddr(mid_araddr),
      .m_arlen(mid_arlen),
      .m_arsize(mid_arsize),
      .m_arburst(mid_arburst),
      .m_arvalid(mid_arvalid),
      .m_arready(mid_arready),
      .m_rid(mid_rid),
      .m_rdata(mid_rdata),
      .m_rresp(mid_rresp),
      .m_rlast(mid_rlast),
      .m_rvalid(mid_rvalid),
      .m_rready(mid_rready)
  );

  pulsar_f2_axi_pipe #(
      .IDW(IDW),
      .AW (AW),
      .DW (DW)
  ) u_b (
      .clk_i,
      .rst_i,
      .s_awid(mid_awid),
      .s_awaddr(mid_awaddr),
      .s_awlen(mid_awlen),
      .s_awsize(mid_awsize),
      .s_awburst(mid_awburst),
      .s_awvalid(mid_awvalid),
      .s_awready(mid_awready),
      .s_wdata(mid_wdata),
      .s_wstrb(mid_wstrb),
      .s_wlast(mid_wlast),
      .s_wvalid(mid_wvalid),
      .s_wready(mid_wready),
      .s_bid(mid_bid),
      .s_bresp(mid_bresp),
      .s_bvalid(mid_bvalid),
      .s_bready(mid_bready),
      .s_arid(mid_arid),
      .s_araddr(mid_araddr),
      .s_arlen(mid_arlen),
      .s_arsize(mid_arsize),
      .s_arburst(mid_arburst),
      .s_arvalid(mid_arvalid),
      .s_arready(mid_arready),
      .s_rid(mid_rid),
      .s_rdata(mid_rdata),
      .s_rresp(mid_rresp),
      .s_rlast(mid_rlast),
      .s_rvalid(mid_rvalid),
      .s_rready(mid_rready),
      .m_awid(m_awid),
      .m_awaddr(m_awaddr),
      .m_awlen(m_awlen),
      .m_awsize(m_awsize),
      .m_awburst(m_awburst),
      .m_awvalid(m_awvalid),
      .m_awready(m_awready),
      .m_wdata(m_wdata),
      .m_wstrb(m_wstrb),
      .m_wlast(m_wlast),
      .m_wvalid(m_wvalid),
      .m_wready(m_wready),
      .m_bid(m_bid),
      .m_bresp(m_bresp),
      .m_bvalid(m_bvalid),
      .m_bready(m_bready),
      .m_arid(m_arid),
      .m_araddr(m_araddr),
      .m_arlen(m_arlen),
      .m_arsize(m_arsize),
      .m_arburst(m_arburst),
      .m_arvalid(m_arvalid),
      .m_arready(m_arready),
      .m_rid(m_rid),
      .m_rdata(m_rdata),
      .m_rresp(m_rresp),
      .m_rlast(m_rlast),
      .m_rvalid(m_rvalid),
      .m_rready(m_rready)
  );

endmodule
