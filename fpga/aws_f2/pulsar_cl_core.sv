// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_cl_core — PULSAR as the Custom Logic of an AWS EC2 F2 FPGA (Small Shell), without
// the shell-specific wrapper (cl_pulsar.sv adds the HDK ports, sh_ddr and the tie-offs).
// This is the part simulated with Verilator / cocotb (sim/aws_f2), with the shell and
// sh_ddr replaced by models at its ports.
//
//   OCL (AXI-Lite, BAR0) -> 2 pipeline stages (SLR1 -> SLR2) -> pulsar_f2_ocl
//                           -> PULSAR CSRs | CL registers
//   PULSAR AXI4 master (AXI_DATA_W) -> pulsar_f2_upsizer (-> 512 bit) -> mux port 0
//   PCIS (AXI4 512, BAR4)  -> 2 pipeline stages (SLR1 -> SLR2)          -> mux port 1
//   mux -> 1 pipeline stage -> DDR4 AXI (sh_ddr, 512 bit, 64-bit address, 16-bit IDs)
// Everything runs on clk_main_a0 (250 MHz in every F2 clock recipe), no clock crossing in
// the CL; sh_ddr crosses to the DDR4 controller clock internally.
//
// Timing of PULSAR's memory path (upsizer + mux + pipe) is modelled cycle-exactly by
// pulsar.perf.f2; the DDR4 behind sh_ddr is the assumption-based model of ADR-0021.

module pulsar_cl_core #(
    parameter int unsigned N           = 16,
    parameter int unsigned AXI_DATA_W  = 128,
    parameter int unsigned WBUF_ROWS   = 1024,
    parameter int unsigned ABUF_ROWS   = 4096,
    parameter int unsigned ACC_ROWS    = 1024,
    parameter int unsigned PBUF_ROWS   = 192,
    parameter int unsigned DMA_MAX_OUT = 4,
    parameter int unsigned RQ_LANES    = N,
    parameter int unsigned DSP_CHAIN   = 0,
    parameter bit          USE_DSP     = 1'b0,
    parameter bit          ACT_LUT     = 1'b1,
    parameter int unsigned CLK_MHZ     = 250
) (
    input  logic         clk_i,
    input  logic         rst_i,
    input  logic         ddr_ready_i,
    input  logic [ 63:0] glcount_i,
    output logic         irq_o,
    // OCL (AXI-Lite slave)
    input  logic [ 31:0] ocl_awaddr,
    input  logic         ocl_awvalid,
    output logic         ocl_awready,
    input  logic [ 31:0] ocl_wdata,
    input  logic [  3:0] ocl_wstrb,
    input  logic         ocl_wvalid,
    output logic         ocl_wready,
    output logic [  1:0] ocl_bresp,
    output logic         ocl_bvalid,
    input  logic         ocl_bready,
    input  logic [ 31:0] ocl_araddr,
    input  logic         ocl_arvalid,
    output logic         ocl_arready,
    output logic [ 31:0] ocl_rdata,
    output logic [  1:0] ocl_rresp,
    output logic         ocl_rvalid,
    input  logic         ocl_rready,
    // PCIS (AXI4 slave, 512 bit)
    input  logic [ 15:0] pcis_awid,
    input  logic [ 63:0] pcis_awaddr,
    input  logic [  7:0] pcis_awlen,
    input  logic [  2:0] pcis_awsize,   // ignored: every DDR request is SIZE 6, INCR
    input  logic [  1:0] pcis_awburst,
    input  logic         pcis_awvalid,
    output logic         pcis_awready,
    input  logic [511:0] pcis_wdata,
    input  logic [ 63:0] pcis_wstrb,
    input  logic         pcis_wlast,
    input  logic         pcis_wvalid,
    output logic         pcis_wready,
    output logic [ 15:0] pcis_bid,
    output logic [  1:0] pcis_bresp,
    output logic         pcis_bvalid,
    input  logic         pcis_bready,
    input  logic [ 15:0] pcis_arid,
    input  logic [ 63:0] pcis_araddr,
    input  logic [  7:0] pcis_arlen,
    input  logic [  2:0] pcis_arsize,
    input  logic [  1:0] pcis_arburst,
    input  logic         pcis_arvalid,
    output logic         pcis_arready,
    output logic [ 15:0] pcis_rid,
    output logic [511:0] pcis_rdata,
    output logic [  1:0] pcis_rresp,
    output logic         pcis_rlast,
    output logic         pcis_rvalid,
    input  logic         pcis_rready,
    // DDR4 (AXI4 master to sh_ddr, 512 bit; SIZE 6, INCR)
    output logic [ 15:0] ddr_awid,
    output logic [ 63:0] ddr_awaddr,
    output logic [  7:0] ddr_awlen,
    output logic         ddr_awvalid,
    input  logic         ddr_awready,
    output logic [511:0] ddr_wdata,
    output logic [ 63:0] ddr_wstrb,
    output logic         ddr_wlast,
    output logic         ddr_wvalid,
    input  logic         ddr_wready,
    input  logic [ 15:0] ddr_bid,
    input  logic [  1:0] ddr_bresp,
    input  logic         ddr_bvalid,
    output logic         ddr_bready,
    output logic [ 15:0] ddr_arid,
    output logic [ 63:0] ddr_araddr,
    output logic [  7:0] ddr_arlen,
    output logic         ddr_arvalid,
    input  logic         ddr_arready,
    input  logic [ 15:0] ddr_rid,
    input  logic [511:0] ddr_rdata,
    input  logic [  1:0] ddr_rresp,
    input  logic         ddr_rlast,
    input  logic         ddr_rvalid,
    output logic         ddr_rready
);

  localparam int unsigned DW = 512;
  localparam int unsigned NW = AXI_DATA_W;

  // ================================================================ OCL
  // Two AXI-Lite stages (32-bit address/data in the AXI4 pipe's fields; one beat).
  logic [31:0] o_awaddr, o_araddr, o_wdata, o_rdata;
  logic [3:0] o_wstrb;
  logic [1:0] o_bresp, o_rresp;
  logic o_awvalid, o_awready, o_wvalid, o_wready, o_bvalid, o_bready;
  logic o_arvalid, o_arready, o_rvalid, o_rready;

  pulsar_f2_axil_pipe #(
      .STAGES(2)
  ) u_ocl_pipe (
      .clk_i,
      .rst_i,
      .s_awaddr (ocl_awaddr),
      .s_awvalid(ocl_awvalid),
      .s_awready(ocl_awready),
      .s_wdata  (ocl_wdata),
      .s_wstrb  (ocl_wstrb),
      .s_wvalid (ocl_wvalid),
      .s_wready (ocl_wready),
      .s_bresp  (ocl_bresp),
      .s_bvalid (ocl_bvalid),
      .s_bready (ocl_bready),
      .s_araddr (ocl_araddr),
      .s_arvalid(ocl_arvalid),
      .s_arready(ocl_arready),
      .s_rdata  (ocl_rdata),
      .s_rresp  (ocl_rresp),
      .s_rvalid (ocl_rvalid),
      .s_rready (ocl_rready),
      .m_awaddr (o_awaddr),
      .m_awvalid(o_awvalid),
      .m_awready(o_awready),
      .m_wdata  (o_wdata),
      .m_wstrb  (o_wstrb),
      .m_wvalid (o_wvalid),
      .m_wready (o_wready),
      .m_bresp  (o_bresp),
      .m_bvalid (o_bvalid),
      .m_bready (o_bready),
      .m_araddr (o_araddr),
      .m_arvalid(o_arvalid),
      .m_arready(o_arready),
      .m_rdata  (o_rdata),
      .m_rresp  (o_rresp),
      .m_rvalid (o_rvalid),
      .m_rready (o_rready)
  );

  logic [7:0] c_awaddr, c_araddr;
  logic [31:0] c_wdata, c_rdata;
  logic [3:0] c_wstrb;
  logic [1:0] c_bresp, c_rresp;
  logic c_awvalid, c_awready, c_wvalid, c_wready, c_bvalid, c_bready;
  logic c_arvalid, c_arready, c_rvalid, c_rready;
  logic irq;

  // PCIS write bursts in flight inside the CL (AW accepted at the port, B not yet sent).
  logic [15:0] pcis_wr_pend_q;
  always_ff @(posedge clk_i) begin
    if (rst_i) pcis_wr_pend_q <= '0;
    else
      pcis_wr_pend_q <= pcis_wr_pend_q + 16'(pcis_awvalid && pcis_awready)
                        - 16'(pcis_bvalid && pcis_bready);
  end

  pulsar_f2_ocl #(
      .N         (N),
      .AXI_DATA_W(AXI_DATA_W),
      .CLK_MHZ   (CLK_MHZ)
  ) u_ocl (
      .clk_i,
      .rst_i,
      .ddr_ready_i,
      .irq_i         (irq),
      .glcount_i,
      .pcis_wr_pend_i(pcis_wr_pend_q),
      .s_awaddr      (o_awaddr),
      .s_awvalid     (o_awvalid),
      .s_awready     (o_awready),
      .s_wdata       (o_wdata),
      .s_wstrb       (o_wstrb),
      .s_wvalid      (o_wvalid),
      .s_wready      (o_wready),
      .s_bresp       (o_bresp),
      .s_bvalid      (o_bvalid),
      .s_bready      (o_bready),
      .s_araddr      (o_araddr),
      .s_arvalid     (o_arvalid),
      .s_arready     (o_arready),
      .s_rdata       (o_rdata),
      .s_rresp       (o_rresp),
      .s_rvalid      (o_rvalid),
      .s_rready      (o_rready),
      .m_awaddr      (c_awaddr),
      .m_awvalid     (c_awvalid),
      .m_awready     (c_awready),
      .m_wdata       (c_wdata),
      .m_wstrb       (c_wstrb),
      .m_wvalid      (c_wvalid),
      .m_wready      (c_wready),
      .m_bresp       (c_bresp),
      .m_bvalid      (c_bvalid),
      .m_bready      (c_bready),
      .m_araddr      (c_araddr),
      .m_arvalid     (c_arvalid),
      .m_arready     (c_arready),
      .m_rdata       (c_rdata),
      .m_rresp       (c_rresp),
      .m_rvalid      (c_rvalid),
      .m_rready      (c_rready)
  );
  assign irq_o = irq;

  // ================================================================ PULSAR
  logic p_arid, p_arvalid, p_arready, p_rid, p_rlast, p_rvalid, p_rready;
  logic p_awid, p_awvalid, p_awready, p_wlast, p_wvalid, p_wready, p_bid, p_bvalid, p_bready;
  logic [31:0] p_araddr, p_awaddr;
  logic [7:0] p_arlen, p_awlen;
  logic [2:0] p_arsize, p_awsize;
  logic [1:0] p_arburst, p_awburst, p_rresp, p_bresp;
  logic [NW-1:0] p_rdata, p_wdata;
  logic [NW/8-1:0] p_wstrb;

  pulsar_top #(
      .N          (N),
      .AXI_DATA_W (AXI_DATA_W),
      .AXI_ADDR_W (32),
      .WBUF_ROWS  (WBUF_ROWS),
      .ABUF_ROWS  (ABUF_ROWS),
      .ACC_ROWS   (ACC_ROWS),
      .PBUF_ROWS  (PBUF_ROWS),
      .DMA_MAX_OUT(DMA_MAX_OUT),
      .RQ_LANES   (RQ_LANES),
      .DSP_CHAIN  (DSP_CHAIN),
      .USE_DSP    (USE_DSP),
      .ACT_LUT    (ACT_LUT)
  ) u_pulsar (
      .clk_i,
      .rst_i,
      .irq_o         (irq),
      .s_axil_awaddr (c_awaddr),
      .s_axil_awvalid(c_awvalid),
      .s_axil_awready(c_awready),
      .s_axil_wdata  (c_wdata),
      .s_axil_wstrb  (c_wstrb),
      .s_axil_wvalid (c_wvalid),
      .s_axil_wready (c_wready),
      .s_axil_bresp  (c_bresp),
      .s_axil_bvalid (c_bvalid),
      .s_axil_bready (c_bready),
      .s_axil_araddr (c_araddr),
      .s_axil_arvalid(c_arvalid),
      .s_axil_arready(c_arready),
      .s_axil_rdata  (c_rdata),
      .s_axil_rresp  (c_rresp),
      .s_axil_rvalid (c_rvalid),
      .s_axil_rready (c_rready),
      .m_axi_arid    (p_arid),
      .m_axi_araddr  (p_araddr),
      .m_axi_arlen   (p_arlen),
      .m_axi_arsize  (p_arsize),
      .m_axi_arburst (p_arburst),
      .m_axi_arvalid (p_arvalid),
      .m_axi_arready (p_arready),
      .m_axi_rid     (p_rid),
      .m_axi_rdata   (p_rdata),
      .m_axi_rresp   (p_rresp),
      .m_axi_rlast   (p_rlast),
      .m_axi_bid     (p_bid),
      .m_axi_bresp   (p_bresp),
      .m_axi_rvalid  (p_rvalid),
      .m_axi_rready  (p_rready),
      .m_axi_awid    (p_awid),
      .m_axi_awaddr  (p_awaddr),
      .m_axi_awlen   (p_awlen),
      .m_axi_awsize  (p_awsize),
      .m_axi_awburst (p_awburst),
      .m_axi_awvalid (p_awvalid),
      .m_axi_awready (p_awready),
      .m_axi_wdata   (p_wdata),
      .m_axi_wstrb   (p_wstrb),
      .m_axi_wlast   (p_wlast),
      .m_axi_wvalid  (p_wvalid),
      .m_axi_wready  (p_wready),
      .m_axi_bvalid  (p_bvalid),
      .m_axi_bready  (p_bready)
  );

  // SIZE is always log2(AXI_DATA_W/8) and BURST INCR (pulsar_dma / pulsar_fetch).
  logic unused_size;
  assign unused_size = ^{p_arsize, p_awsize, p_arburst, p_awburst};

  // ================================================================ PCIS
  logic [15:0] h_awid, h_arid, h_bid, h_rid;
  logic [63:0] h_awaddr, h_araddr;
  logic [7:0] h_awlen, h_arlen;
  logic [DW-1:0] h_wdata, h_rdata;
  logic [DW/8-1:0] h_wstrb;
  logic [1:0] h_bresp, h_rresp;
  logic h_awvalid, h_awready, h_wlast, h_wvalid, h_wready, h_bvalid, h_bready;
  logic h_arvalid, h_arready, h_rlast, h_rvalid, h_rready;
  logic [2:0] pc_arsize, pc_awsize;
  logic [1:0] pc_arburst, pc_awburst;
  logic unused_pc;
  assign unused_pc = ^{pc_arsize, pc_awsize, pc_arburst, pc_awburst};

  pulsar_f2_axi_pipe2 #(
      .IDW(16),
      .AW (64),
      .DW (DW)
  ) u_pcis_pipe (
      .clk_i,
      .rst_i,
      .s_awid   (pcis_awid),
      .s_awaddr (pcis_awaddr),
      .s_awlen  (pcis_awlen),
      .s_awsize (pcis_awsize),
      .s_awburst(pcis_awburst),
      .s_awvalid(pcis_awvalid),
      .s_awready(pcis_awready),
      .s_wdata  (pcis_wdata),
      .s_wstrb  (pcis_wstrb),
      .s_wlast  (pcis_wlast),
      .s_wvalid (pcis_wvalid),
      .s_wready (pcis_wready),
      .s_bid    (pcis_bid),
      .s_bresp  (pcis_bresp),
      .s_bvalid (pcis_bvalid),
      .s_bready (pcis_bready),
      .s_arid   (pcis_arid),
      .s_araddr (pcis_araddr),
      .s_arlen  (pcis_arlen),
      .s_arsize (pcis_arsize),
      .s_arburst(pcis_arburst),
      .s_arvalid(pcis_arvalid),
      .s_arready(pcis_arready),
      .s_rid    (pcis_rid),
      .s_rdata  (pcis_rdata),
      .s_rresp  (pcis_rresp),
      .s_rlast  (pcis_rlast),
      .s_rvalid (pcis_rvalid),
      .s_rready (pcis_rready),
      .m_awid   (h_awid),
      .m_awaddr (h_awaddr),
      .m_awlen  (h_awlen),
      .m_awsize (pc_awsize),
      .m_awburst(pc_awburst),
      .m_awvalid(h_awvalid),
      .m_awready(h_awready),
      .m_wdata  (h_wdata),
      .m_wstrb  (h_wstrb),
      .m_wlast  (h_wlast),
      .m_wvalid (h_wvalid),
      .m_wready (h_wready),
      .m_bid    (h_bid),
      .m_bresp  (h_bresp),
      .m_bvalid (h_bvalid),
      .m_bready (h_bready),
      .m_arid   (h_arid),
      .m_araddr (h_araddr),
      .m_arlen  (h_arlen),
      .m_arsize (pc_arsize),
      .m_arburst(pc_arburst),
      .m_arvalid(h_arvalid),
      .m_arready(h_arready),
      .m_rid    (h_rid),
      .m_rdata  (h_rdata),
      .m_rresp  (h_rresp),
      .m_rlast  (h_rlast),
      .m_rvalid (h_rvalid),
      .m_rready (h_rready)
  );

  // ================================================================ memory path
  pulsar_f2_path #(
      .NW(NW)
  ) u_path (
      .clk_i,
      .rst_i,
      .p_arid(p_arid),
      .p_araddr(p_araddr),
      .p_arlen(p_arlen),
      .p_arvalid(p_arvalid),
      .p_arready(p_arready),
      .p_rid(p_rid),
      .p_rdata(p_rdata),
      .p_rresp(p_rresp),
      .p_rlast(p_rlast),
      .p_rvalid(p_rvalid),
      .p_rready(p_rready),
      .p_awid(p_awid),
      .p_awaddr(p_awaddr),
      .p_awlen(p_awlen),
      .p_awvalid(p_awvalid),
      .p_awready(p_awready),
      .p_wdata(p_wdata),
      .p_wstrb(p_wstrb),
      .p_wlast(p_wlast),
      .p_wvalid(p_wvalid),
      .p_wready(p_wready),
      .p_bid(p_bid),
      .p_bresp(p_bresp),
      .p_bvalid(p_bvalid),
      .p_bready(p_bready),
      .h_awid(h_awid),
      .h_awaddr(h_awaddr),
      .h_awlen(h_awlen),
      .h_awvalid(h_awvalid),
      .h_awready(h_awready),
      .h_wdata(h_wdata),
      .h_wstrb(h_wstrb),
      .h_wlast(h_wlast),
      .h_wvalid(h_wvalid),
      .h_wready(h_wready),
      .h_bid(h_bid),
      .h_bresp(h_bresp),
      .h_bvalid(h_bvalid),
      .h_bready(h_bready),
      .h_arid(h_arid),
      .h_araddr(h_araddr),
      .h_arlen(h_arlen),
      .h_arvalid(h_arvalid),
      .h_arready(h_arready),
      .h_rid(h_rid),
      .h_rdata(h_rdata),
      .h_rresp(h_rresp),
      .h_rlast(h_rlast),
      .h_rvalid(h_rvalid),
      .h_rready(h_rready),
      .ddr_awid(ddr_awid),
      .ddr_awaddr(ddr_awaddr),
      .ddr_awlen(ddr_awlen),
      .ddr_awvalid(ddr_awvalid),
      .ddr_awready(ddr_awready),
      .ddr_wdata(ddr_wdata),
      .ddr_wstrb(ddr_wstrb),
      .ddr_wlast(ddr_wlast),
      .ddr_wvalid(ddr_wvalid),
      .ddr_wready(ddr_wready),
      .ddr_bid(ddr_bid),
      .ddr_bresp(ddr_bresp),
      .ddr_bvalid(ddr_bvalid),
      .ddr_bready(ddr_bready),
      .ddr_arid(ddr_arid),
      .ddr_araddr(ddr_araddr),
      .ddr_arlen(ddr_arlen),
      .ddr_arvalid(ddr_arvalid),
      .ddr_arready(ddr_arready),
      .ddr_rid(ddr_rid),
      .ddr_rdata(ddr_rdata),
      .ddr_rresp(ddr_rresp),
      .ddr_rlast(ddr_rlast),
      .ddr_rvalid(ddr_rvalid),
      .ddr_rready(ddr_rready)
  );

endmodule
