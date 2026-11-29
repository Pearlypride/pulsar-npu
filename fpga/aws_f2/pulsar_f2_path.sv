// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_f2_path — PULSAR's memory path on F2: pulsar_f2_upsizer (AXI_DATA_W -> 512 bit)
// -> pulsar_f2_mux port 0 (port 1: PCIS, from the host) -> pulsar_f2_axi_pipe -> the DDR4
// port (sh_ddr). Modelled cycle-exactly by pulsar.perf.f2.F2Path; sim/aws_f2 runs the two
// in lock-step on random traffic.

module pulsar_f2_path #(
    parameter int unsigned NW = 128
) (
    input  logic            clk_i,
    input  logic            rst_i,
    // PULSAR's AXI4 master (narrow)
    input  logic            p_arid,
    input  logic [    31:0] p_araddr,
    input  logic [     7:0] p_arlen,
    input  logic            p_arvalid,
    output logic            p_arready,
    output logic            p_rid,
    output logic [  NW-1:0] p_rdata,
    output logic [     1:0] p_rresp,
    output logic            p_rlast,
    output logic            p_rvalid,
    input  logic            p_rready,
    input  logic            p_awid,
    input  logic [    31:0] p_awaddr,
    input  logic [     7:0] p_awlen,
    input  logic            p_awvalid,
    output logic            p_awready,
    input  logic [  NW-1:0] p_wdata,
    input  logic [NW/8-1:0] p_wstrb,
    input  logic            p_wlast,
    input  logic            p_wvalid,
    output logic            p_wready,
    output logic            p_bid,
    output logic [     1:0] p_bresp,
    output logic            p_bvalid,
    input  logic            p_bready,
    // PCIS master (mux port 1, 512 bit)
    input  logic [    15:0] h_awid,
    input  logic [    63:0] h_awaddr,
    input  logic [     7:0] h_awlen,
    input  logic            h_awvalid,
    output logic            h_awready,
    input  logic [   511:0] h_wdata,
    input  logic [    63:0] h_wstrb,
    input  logic            h_wlast,
    input  logic            h_wvalid,
    output logic            h_wready,
    output logic [    15:0] h_bid,
    output logic [     1:0] h_bresp,
    output logic            h_bvalid,
    input  logic            h_bready,
    input  logic [    15:0] h_arid,
    input  logic [    63:0] h_araddr,
    input  logic [     7:0] h_arlen,
    input  logic            h_arvalid,
    output logic            h_arready,
    output logic [    15:0] h_rid,
    output logic [   511:0] h_rdata,
    output logic [     1:0] h_rresp,
    output logic            h_rlast,
    output logic            h_rvalid,
    input  logic            h_rready,
    // DDR4 (sh_ddr)
    output logic [    15:0] ddr_awid,
    output logic [    63:0] ddr_awaddr,
    output logic [     7:0] ddr_awlen,
    output logic            ddr_awvalid,
    input  logic            ddr_awready,
    output logic [   511:0] ddr_wdata,
    output logic [    63:0] ddr_wstrb,
    output logic            ddr_wlast,
    output logic            ddr_wvalid,
    input  logic            ddr_wready,
    input  logic [    15:0] ddr_bid,
    input  logic [     1:0] ddr_bresp,
    input  logic            ddr_bvalid,
    output logic            ddr_bready,
    output logic [    15:0] ddr_arid,
    output logic [    63:0] ddr_araddr,
    output logic [     7:0] ddr_arlen,
    output logic            ddr_arvalid,
    input  logic            ddr_arready,
    input  logic [    15:0] ddr_rid,
    input  logic [   511:0] ddr_rdata,
    input  logic [     1:0] ddr_rresp,
    input  logic            ddr_rlast,
    input  logic            ddr_rvalid,
    output logic            ddr_rready
);

  localparam int unsigned DW = 512;

  // ================================================================ upsizer
  logic [1:0][15:0] x_awid, x_arid;
  logic [1:0][63:0] x_awaddr, x_araddr;
  logic [1:0][7:0] x_awlen, x_arlen;
  logic [1:0] x_awvalid, x_awready, x_wlast, x_wvalid, x_wready, x_bvalid, x_bready;
  logic [1:0] x_arvalid, x_arready, x_rvalid, x_rready;
  logic [1:0][  DW-1:0] x_wdata;
  logic [1:0][DW/8-1:0] x_wstrb;
  logic [15:0] x_bid, x_rid;
  logic [1:0] x_bresp, x_rresp;
  logic [DW-1:0] x_rdata;
  logic x_rlast;

  pulsar_f2_upsizer #(
      .NW  (NW),
      .WW  (DW),
      .AW  (32),
      .OAW (64),
      .INFO(16)
  ) u_upsizer (
      .clk_i,
      .rst_i,
      .s_arid   (p_arid),
      .s_araddr (p_araddr),
      .s_arlen  (p_arlen),
      .s_arvalid(p_arvalid),
      .s_arready(p_arready),
      .s_rid    (p_rid),
      .s_rdata  (p_rdata),
      .s_rresp  (p_rresp),
      .s_rlast  (p_rlast),
      .s_rvalid (p_rvalid),
      .s_rready (p_rready),
      .s_awid   (p_awid),
      .s_awaddr (p_awaddr),
      .s_awlen  (p_awlen),
      .s_awvalid(p_awvalid),
      .s_awready(p_awready),
      .s_wdata  (p_wdata),
      .s_wstrb  (p_wstrb),
      .s_wlast  (p_wlast),
      .m_rlast  (x_rlast),
      .s_wvalid (p_wvalid),
      .s_wready (p_wready),
      .s_bid    (p_bid),
      .s_bresp  (p_bresp),
      .s_bvalid (p_bvalid),
      .s_bready (p_bready),
      .m_araddr (x_araddr[0]),
      .m_arlen  (x_arlen[0]),
      .m_arvalid(x_arvalid[0]),
      .m_arready(x_arready[0]),
      .m_rdata  (x_rdata),
      .m_rresp  (x_rresp),
      .m_rvalid (x_rvalid[0]),
      .m_rready (x_rready[0]),
      .m_awaddr (x_awaddr[0]),
      .m_awlen  (x_awlen[0]),
      .m_awvalid(x_awvalid[0]),
      .m_awready(x_awready[0]),
      .m_wdata  (x_wdata[0]),
      .m_wstrb  (x_wstrb[0]),
      .m_wlast  (x_wlast[0]),
      .m_wvalid (x_wvalid[0]),
      .m_wready (x_wready[0]),
      .m_bresp  (x_bresp),
      .m_bvalid (x_bvalid[0]),
      .m_bready (x_bready[0])
  );
  assign x_awid[0] = '0;
  assign x_arid[0] = '0;

  // PCIS master on mux port 1
  assign x_awid[1] = h_awid;
  assign x_awaddr[1] = h_awaddr;
  assign x_awlen[1] = h_awlen;
  assign x_awvalid[1] = h_awvalid;
  assign h_awready = x_awready[1];
  assign x_wdata[1] = h_wdata;
  assign x_wstrb[1] = h_wstrb;
  assign x_wlast[1] = h_wlast;
  assign x_wvalid[1] = h_wvalid;
  assign h_wready = x_wready[1];
  assign h_bid = x_bid;
  assign h_bresp = x_bresp;
  assign h_bvalid = x_bvalid[1];
  assign x_bready[1] = h_bready;
  assign x_arid[1] = h_arid;
  assign x_araddr[1] = h_araddr;
  assign x_arlen[1] = h_arlen;
  assign x_arvalid[1] = h_arvalid;
  assign h_arready = x_arready[1];
  assign h_rid = x_rid;
  assign h_rdata = x_rdata;
  assign h_rresp = x_rresp;
  assign h_rlast = x_rlast;
  assign h_rvalid = x_rvalid[1];
  assign x_rready[1] = h_rready;

  // ================================================================ mux -> DDR
  logic [15:0] d_awid, d_arid, d_bid, d_rid;
  logic [63:0] d_awaddr, d_araddr;
  logic [7:0] d_awlen, d_arlen;
  logic [DW-1:0] d_wdata, d_rdata;
  logic [DW/8-1:0] d_wstrb;
  logic [1:0] d_bresp, d_rresp;
  logic d_awvalid, d_awready, d_wlast, d_wvalid, d_wready, d_bvalid, d_bready;
  logic d_arvalid, d_arready, d_rlast, d_rvalid, d_rready;
  logic [2:0] dd_arsize, dd_awsize;
  logic [1:0] dd_arburst, dd_awburst;
  logic unused_dd;
  assign unused_dd = ^{dd_arsize, dd_awsize, dd_arburst, dd_awburst};

  pulsar_f2_mux #(
      .IDW(16),
      .AW (64),
      .DW (DW)
  ) u_mux (
      .clk_i,
      .rst_i,
      .s_awid   (x_awid),
      .s_awaddr (x_awaddr),
      .s_awlen  (x_awlen),
      .s_awvalid(x_awvalid),
      .s_awready(x_awready),
      .s_wdata  (x_wdata),
      .s_wstrb  (x_wstrb),
      .s_wlast  (x_wlast),
      .s_wvalid (x_wvalid),
      .s_wready (x_wready),
      .s_bid    (x_bid),
      .s_bresp  (x_bresp),
      .s_bvalid (x_bvalid),
      .s_bready (x_bready),
      .s_arid   (x_arid),
      .s_araddr (x_araddr),
      .s_arlen  (x_arlen),
      .s_arvalid(x_arvalid),
      .s_arready(x_arready),
      .s_rid    (x_rid),
      .s_rdata  (x_rdata),
      .s_rresp  (x_rresp),
      .s_rlast  (x_rlast),
      .s_rvalid (x_rvalid),
      .s_rready (x_rready),
      .m_awid   (d_awid),
      .m_awaddr (d_awaddr),
      .m_awlen  (d_awlen),
      .m_awvalid(d_awvalid),
      .m_awready(d_awready),
      .m_wdata  (d_wdata),
      .m_wstrb  (d_wstrb),
      .m_wlast  (d_wlast),
      .m_wvalid (d_wvalid),
      .m_wready (d_wready),
      .m_bid    (d_bid),
      .m_bresp  (d_bresp),
      .m_bvalid (d_bvalid),
      .m_bready (d_bready),
      .m_arid   (d_arid),
      .m_araddr (d_araddr),
      .m_arlen  (d_arlen),
      .m_arvalid(d_arvalid),
      .m_arready(d_arready),
      .m_rid    (d_rid),
      .m_rdata  (d_rdata),
      .m_rresp  (d_rresp),
      .m_rlast  (d_rlast),
      .m_rvalid (d_rvalid),
      .m_rready (d_rready)
  );

  pulsar_f2_axi_pipe #(
      .IDW(16),
      .AW (64),
      .DW (DW)
  ) u_ddr_pipe (
      .clk_i,
      .rst_i,
      .s_awid   (d_awid),
      .s_awaddr (d_awaddr),
      .s_awlen  (d_awlen),
      .s_awsize (3'd6),
      .s_awburst(2'd1),
      .s_awvalid(d_awvalid),
      .s_awready(d_awready),
      .s_wdata  (d_wdata),
      .s_wstrb  (d_wstrb),
      .s_wlast  (d_wlast),
      .s_wvalid (d_wvalid),
      .s_wready (d_wready),
      .s_bid    (d_bid),
      .s_bresp  (d_bresp),
      .s_bvalid (d_bvalid),
      .s_bready (d_bready),
      .s_arid   (d_arid),
      .s_araddr (d_araddr),
      .s_arlen  (d_arlen),
      .s_arsize (3'd6),
      .s_arburst(2'd1),
      .s_arvalid(d_arvalid),
      .s_arready(d_arready),
      .s_rid    (d_rid),
      .s_rdata  (d_rdata),
      .s_rresp  (d_rresp),
      .s_rlast  (d_rlast),
      .s_rvalid (d_rvalid),
      .s_rready (d_rready),
      .m_awid   (ddr_awid),
      .m_awaddr (ddr_awaddr),
      .m_awlen  (ddr_awlen),
      .m_awsize (dd_awsize),
      .m_awburst(dd_awburst),
      .m_awvalid(ddr_awvalid),
      .m_awready(ddr_awready),
      .m_wdata  (ddr_wdata),
      .m_wstrb  (ddr_wstrb),
      .m_wlast  (ddr_wlast),
      .m_wvalid (ddr_wvalid),
      .m_wready (ddr_wready),
      .m_bid    (ddr_bid),
      .m_bresp  (ddr_bresp),
      .m_bvalid (ddr_bvalid),
      .m_bready (ddr_bready),
      .m_arid   (ddr_arid),
      .m_araddr (ddr_araddr),
      .m_arlen  (ddr_arlen),
      .m_arsize (dd_arsize),
      .m_arburst(dd_arburst),
      .m_arvalid(ddr_arvalid),
      .m_arready(ddr_arready),
      .m_rid    (ddr_rid),
      .m_rdata  (ddr_rdata),
      .m_rresp  (ddr_rresp),
      .m_rlast  (ddr_rlast),
      .m_rvalid (ddr_rvalid),
      .m_rready (ddr_rready)
  );

endmodule
