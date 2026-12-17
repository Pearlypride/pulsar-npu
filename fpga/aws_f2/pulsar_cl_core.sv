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
//                            | on-chip memory (pulsar_f2_sram, SRAM_AW > 0; stage 14)
// Everything runs on clk_main_a0 (250 MHz in every F2 clock recipe), no clock crossing in
// the CL; sh_ddr crosses to the DDR4 controller clock internally.
//
// Timing of PULSAR's memory path (upsizer + mux + pipe) is modelled cycle-exactly by
// pulsar.perf.f2; the DDR4 behind sh_ddr is the measured model of ADR-0021 (the card is
// not cycle-reproducible there). With SRAM_AW > 0 the CL also holds a memory of
// 2**SRAM_AW x 64 bytes in UltraRAM, and the CL register MEM_SEL picks which of the two
// serves the path (pulsar_f2_memsel): with the on-chip memory selected nothing reaches
// sh_ddr and every cycle of a run is determined by the CL alone (ADR-0028). Both memory
// ports carry a pulsar_f2_probe.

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
    parameter bit          W_PACK      = 1'b0,   // weight decoder (ADR-0024)
    parameter bit          W_AFF       = 1'b0,   // decoder v2: affine formats (ADR-0027)
    parameter bit          W_ZP        = 1'b0,   // decoder v2: zero points
    parameter int unsigned W_PAR       = 1,      // weight rows per beat (ADR-0032)
    parameter bit          TFM         = 1'b0,   // transformer unit (ADR-0030)
    parameter int unsigned KV_ROWS     = 65536,  // its key / value memory, rows of N bytes
    parameter int unsigned KV_LAT      = 3,      // read latency of that memory
    parameter int unsigned AMAX_PAR    = 1,      // logits ARGMAX compares per cycle (ADR-0032)
    parameter int unsigned SRAM_AW     = 0,      // on-chip memory: 2**SRAM_AW x 64 bytes; 0 none
    parameter int unsigned SRAM_RD_LAT = 10,     // its timing (pulsar.perf.f2.F2_SRAM)
    parameter int unsigned SRAM_B_LAT  = 4,
    parameter int unsigned SRAM_NBANK  = 0,      // banks that are there (0: all of the address space)
    parameter int unsigned SRAM_NBRAM  = 0,      // the last of them, built from block RAM
    parameter bit          KV_BRAM     = 1'b0,   // key / value memory in block RAM
    parameter int unsigned VEC_AW      = 10,     // 2**VEC_AW elements per vector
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
  logic irq, busy, mem_sel, mem_sel_req, sram_qfull;
  logic [15:0][31:0] probe_ddr, probe_sram;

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
      .CLK_MHZ   (CLK_MHZ),
      .W_PACK    (W_PACK),
      .W_AFF     (W_AFF),
      .W_ZP      (W_ZP),
      .TFM       (TFM),
      .SRAM_AW   (SRAM_AW)
  ) u_ocl (
      .clk_i,
      .rst_i,
      .ddr_ready_i,
      .irq_i         (irq),
      .glcount_i,
      .pcis_wr_pend_i(pcis_wr_pend_q),
      .busy_i        (busy),
      .mem_sel_i     (mem_sel),
      .mem_sel_req_o (mem_sel_req),
      .sram_qfull_i  (sram_qfull),
      .probe_ddr_i   (probe_ddr),
      .probe_sram_i  (probe_sram),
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
      .ACT_LUT    (ACT_LUT),
      .W_PACK     (W_PACK),
      .W_AFF      (W_AFF),
      .W_ZP       (W_ZP),
      .W_PAR      (W_PAR),
      .TFM        (TFM),
      .KV_ROWS    (KV_ROWS),
      .KV_LAT     (KV_LAT),
      .AMAX_PAR   (AMAX_PAR),
      .VEC_AW     (VEC_AW),
      .KV_BRAM    (KV_BRAM)
  ) u_pulsar (
      .clk_i,
      .rst_i,
      .irq_o         (irq),
      .busy_o        (busy),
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
  // x_*: the path's memory port (behind its pipeline stage).
  logic [15:0] x_awid, x_bid, x_arid, x_rid;
  logic [63:0] x_awaddr, x_araddr;
  logic [7:0] x_awlen, x_arlen;
  logic [DW-1:0] x_wdata, x_rdata;
  logic [DW/8-1:0] x_wstrb;
  logic [1:0] x_bresp, x_rresp;
  logic x_awvalid, x_awready, x_wlast, x_wvalid, x_wready, x_bvalid, x_bready;
  logic x_arvalid, x_arready, x_rlast, x_rvalid, x_rready;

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
      .ddr_awid(x_awid),
      .ddr_awaddr(x_awaddr),
      .ddr_awlen(x_awlen),
      .ddr_awvalid(x_awvalid),
      .ddr_awready(x_awready),
      .ddr_wdata(x_wdata),
      .ddr_wstrb(x_wstrb),
      .ddr_wlast(x_wlast),
      .ddr_wvalid(x_wvalid),
      .ddr_wready(x_wready),
      .ddr_bid(x_bid),
      .ddr_bresp(x_bresp),
      .ddr_bvalid(x_bvalid),
      .ddr_bready(x_bready),
      .ddr_arid(x_arid),
      .ddr_araddr(x_araddr),
      .ddr_arlen(x_arlen),
      .ddr_arvalid(x_arvalid),
      .ddr_arready(x_arready),
      .ddr_rid(x_rid),
      .ddr_rdata(x_rdata),
      .ddr_rresp(x_rresp),
      .ddr_rlast(x_rlast),
      .ddr_rvalid(x_rvalid),
      .ddr_rready(x_rready)
  );

  // ================================================================ memory select
  // Address, data and IDs go to both memories; only the handshakes are switched.
  assign ddr_awid   = x_awid;
  assign ddr_awaddr = x_awaddr;
  assign ddr_awlen  = x_awlen;
  assign ddr_wdata  = x_wdata;
  assign ddr_wstrb  = x_wstrb;
  assign ddr_wlast  = x_wlast;
  assign ddr_arid   = x_arid;
  assign ddr_araddr = x_araddr;
  assign ddr_arlen  = x_arlen;

  logic s_awvalid, s_awready, s_wvalid, s_wready, s_bvalid, s_bready;
  logic s_arvalid, s_arready, s_rvalid, s_rready, s_rlast;

  if (SRAM_AW == 0) begin : g_ddr_only
    assign ddr_awvalid                                                    = x_awvalid;
    assign x_awready                                                      = ddr_awready;
    assign ddr_wvalid                                                     = x_wvalid;
    assign x_wready                                                       = ddr_wready;
    assign x_bid                                                          = ddr_bid;
    assign x_bresp                                                        = ddr_bresp;
    assign x_bvalid                                                       = ddr_bvalid;
    assign ddr_bready                                                     = x_bready;
    assign ddr_arvalid                                                    = x_arvalid;
    assign x_arready                                                      = ddr_arready;
    assign x_rid                                                          = ddr_rid;
    assign x_rdata                                                        = ddr_rdata;
    assign x_rresp                                                        = ddr_rresp;
    assign x_rlast                                                        = ddr_rlast;
    assign x_rvalid                                                       = ddr_rvalid;
    assign ddr_rready                                                     = x_rready;
    assign mem_sel                                                        = 1'b0;
    assign sram_qfull                                                     = 1'b0;
    assign {s_awvalid, s_awready, s_wvalid, s_wready, s_bvalid, s_bready} = '0;
    assign {s_arvalid, s_arready, s_rvalid, s_rready, s_rlast}            = '0;
    logic unused_sel;
    assign unused_sel = mem_sel_req;
  end else begin : g_sram
    logic [15:0] s_bid, s_rid;
    logic [1:0] s_bresp, s_rresp;
    logic [DW-1:0] s_rdata;

    pulsar_f2_memsel #(
        .IDW(16),
        .DW (DW)
    ) u_memsel (
        .clk_i,
        .rst_i,
        .sel_req_i(mem_sel_req),
        .busy_i   (busy),
        .sel_o    (mem_sel),
        .s_awvalid(x_awvalid),
        .s_awready(x_awready),
        .s_wvalid (x_wvalid),
        .s_wready (x_wready),
        .s_bid    (x_bid),
        .s_bresp  (x_bresp),
        .s_bvalid (x_bvalid),
        .s_bready (x_bready),
        .s_arvalid(x_arvalid),
        .s_arready(x_arready),
        .s_rid    (x_rid),
        .s_rdata  (x_rdata),
        .s_rresp  (x_rresp),
        .s_rlast  (x_rlast),
        .s_rvalid (x_rvalid),
        .s_rready (x_rready),
        .m_awvalid({s_awvalid, ddr_awvalid}),
        .m_awready({s_awready, ddr_awready}),
        .m_wvalid ({s_wvalid, ddr_wvalid}),
        .m_wready ({s_wready, ddr_wready}),
        .m_bid    ({s_bid, ddr_bid}),
        .m_bresp  ({s_bresp, ddr_bresp}),
        .m_bvalid ({s_bvalid, ddr_bvalid}),
        .m_bready ({s_bready, ddr_bready}),
        .m_arvalid({s_arvalid, ddr_arvalid}),
        .m_arready({s_arready, ddr_arready}),
        .m_rid    ({s_rid, ddr_rid}),
        .m_rdata  ({s_rdata, ddr_rdata}),
        .m_rresp  ({s_rresp, ddr_rresp}),
        .m_rlast  ({s_rlast, ddr_rlast}),
        .m_rvalid ({s_rvalid, ddr_rvalid}),
        .m_rready ({s_rready, ddr_rready})
    );

    pulsar_f2_sram #(
        .IDW   (16),
        .AW    (SRAM_AW),
        .RD_LAT(SRAM_RD_LAT),
        .B_LAT (SRAM_B_LAT),
        .NBANK (SRAM_NBANK),
        .NBRAM (SRAM_NBRAM),
        .ODEPTH(SRAM_AW > 14 ? 32 : 16)  // several banks: a longer read pipeline
    ) u_sram (
        .clk_i,
        .rst_i,
        .s_awid   (x_awid),
        .s_awaddr (x_awaddr),
        .s_wlast  (x_wlast),
        .s_araddr (x_araddr),
        .s_awlen  (x_awlen),
        .s_awvalid(s_awvalid),
        .s_awready(s_awready),
        .s_wdata  (x_wdata),
        .s_wstrb  (x_wstrb),
        .s_wvalid (s_wvalid),
        .s_wready (s_wready),
        .s_bid    (s_bid),
        .s_bresp  (s_bresp),
        .s_bvalid (s_bvalid),
        .s_bready (s_bready),
        .s_arid   (x_arid),
        .s_arlen  (x_arlen),
        .s_arvalid(s_arvalid),
        .s_arready(s_arready),
        .s_rid    (s_rid),
        .s_rdata  (s_rdata),
        .s_rresp  (s_rresp),
        .s_rlast  (s_rlast),
        .s_rvalid (s_rvalid),
        .s_rready (s_rready),
        .q_full_o (sram_qfull)
    );
  end

  // ================================================================ port probes
  pulsar_f2_probe u_probe_ddr (
      .clk_i,
      .rst_i,
      .busy_i   (busy),
      .arvalid_i(ddr_arvalid),
      .arready_i(ddr_arready),
      .rvalid_i (ddr_rvalid),
      .rready_i (ddr_rready),
      .rlast_i  (ddr_rlast),
      .awvalid_i(ddr_awvalid),
      .awready_i(ddr_awready),
      .wvalid_i (ddr_wvalid),
      .wready_i (ddr_wready),
      .bvalid_i (ddr_bvalid),
      .bready_i (ddr_bready),
      .reg_o    (probe_ddr)
  );

  if (SRAM_AW == 0) begin : g_no_sram_probe
    assign probe_sram = '0;
    logic unused_s;
    assign unused_s = &{s_awvalid, s_awready, s_wvalid, s_wready, s_bvalid, s_bready,
                        s_arvalid, s_arready, s_rvalid, s_rready, s_rlast};
  end else begin : g_sram_probe
    pulsar_f2_probe u_probe_sram (
        .clk_i,
        .rst_i,
        .busy_i   (busy),
        .arvalid_i(s_arvalid),
        .arready_i(s_arready),
        .rvalid_i (s_rvalid),
        .rready_i (s_rready),
        .rlast_i  (s_rlast),
        .awvalid_i(s_awvalid),
        .awready_i(s_awready),
        .wvalid_i (s_wvalid),
        .wready_i (s_wready),
        .bvalid_i (s_bvalid),
        .bready_i (s_bready),
        .reg_o    (probe_sram)
    );
  end

endmodule
