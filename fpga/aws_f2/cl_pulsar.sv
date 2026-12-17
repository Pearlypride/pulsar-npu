// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// cl_pulsar — PULSAR as the Custom Logic (CL) of an AWS EC2 F2 instance, Small Shell
// (aws-fpga, branch f2, HDK 2.4.0). Built with the HDK's aws_build_dcp_from_cl.py (see
// scripts/f2_build.sh and docs/f2-bringup.md); needs the HDK sources (cl_ports.vh,
// sh_ddr, lib_pipe) and is therefore not part of the Verilator simulation, which covers
// pulsar_cl_core.
//
//   OCL  (AppPF BAR0, AXI-Lite) -> PULSAR CSRs at 0x0000, CL registers at 0x1000
//   PCIS (AppPF BAR4, AXI4 512) -> DDR4 (host loads programs / weights / inputs and reads
//                                  results; address = DDR4 byte address)
//   PULSAR AXI4 master          -> 512-bit upsizer -> DDR4 (sh_ddr, 64 GB RDIMM)
//   PULSAR IRQ                  -> MSI-X vector 0 (cl_sh_apppf_irq_req[0])
//   unused: PCIM, SDA, HBM (monitor APB tied off: HBM is a later step, ADR-0021),
//           virtual JTAG
// Configuration: `define in cl_pulsar_defines.vh (written by scripts/f2_build.sh).
// Floorplan: build/constraints/small_shell_cl_pnr_user.xdc (PULSAR + sh_ddr in SLR2).

`include "cl_pulsar_defines.vh"
`include "cl_id_defines.vh"

module cl_pulsar #(
    parameter int unsigned EN_DDR = 1
) (
    `include "cl_ports.vh"
);

  // ================================================================ reset
  // rst_main_n is synchronous to clk_main_a0; registered once more (fan-out into SLR2).
  // rst_q powers up asserted (INIT = 1): PULSAR is in reset from configuration on, not only
  // from the first clock edge (stage 8c, ADR-0022). The declaration initializer is Vivado's
  // INIT value, intended here.
  /* verilator lint_off PROCASSINIT */
  logic rst_q = 1'b1;
  /* verilator lint_on PROCASSINIT */
  logic rst_n_ddr;
  always_ff @(posedge clk_main_a0) rst_q <= !rst_main_n;

  xpm_cdc_async_rst CDC_ASYNC_RST_N_DDR (
      .src_arst (rst_main_n),
      .dest_clk (clk_main_a0),
      .dest_arst(rst_n_ddr)
  );

  // ================================================================ globals
  logic ddr_ready, irq;
  always_comb begin
    cl_sh_flr_done    = 1'b1;
    cl_sh_status0     = {30'h0, irq, ddr_ready};
    cl_sh_status1     = `PULSAR_N;
    cl_sh_status2     = `PULSAR_AXI_DATA_W;
    cl_sh_id0         = `CL_SH_ID0;
    cl_sh_id1         = `CL_SH_ID1;
    cl_sh_status_vled = {14'h0, irq, ddr_ready};
    cl_sh_dma_wr_full = 1'b0;
    cl_sh_dma_rd_full = 1'b0;
  end

  // ================================================================ PULSAR + data path
  logic [15:0] ddr_awid, ddr_arid, ddr_bid, ddr_rid;
  logic [63:0] ddr_awaddr, ddr_araddr;
  logic [7:0] ddr_awlen, ddr_arlen;
  logic [511:0] ddr_wdata, ddr_rdata;
  logic [63:0] ddr_wstrb;
  logic [1:0] ddr_bresp, ddr_rresp;
  logic ddr_awvalid, ddr_awready, ddr_wlast, ddr_wvalid, ddr_wready, ddr_bvalid, ddr_bready;
  logic ddr_arvalid, ddr_arready, ddr_rlast, ddr_rvalid, ddr_rready;

  pulsar_cl_core #(
      .N          (`PULSAR_N),
      .AXI_DATA_W (`PULSAR_AXI_DATA_W),
      .WBUF_ROWS  (`PULSAR_WBUF_ROWS),
      .ABUF_ROWS  (`PULSAR_ABUF_ROWS),
      .ACC_ROWS   (`PULSAR_ACC_ROWS),
      .PBUF_ROWS  (`PULSAR_PBUF_ROWS),
      .DMA_MAX_OUT(`PULSAR_DMA_MAX_OUT),
      .RQ_LANES   (`PULSAR_RQ_LANES),
      .DSP_CHAIN  (`PULSAR_DSP_CHAIN),
      .USE_DSP    (`PULSAR_USE_DSP),
      .ACT_LUT    (`PULSAR_ACT_LUT),
      .W_PACK     (`PULSAR_W_PACK),
      .W_AFF      (`PULSAR_W_AFF),
      .W_ZP       (`PULSAR_W_ZP),
      .W_PAR      (`PULSAR_W_PAR),
      .TFM        (`PULSAR_TFM),
      .KV_ROWS    (`PULSAR_KV_ROWS),
      .KV_LAT     (`PULSAR_KV_LAT),
      .AMAX_PAR   (`PULSAR_AMAX_PAR),
      .SRAM_AW    (`PULSAR_SRAM_AW),
      .SRAM_RD_LAT(`PULSAR_SRAM_RD_LAT),
      .SRAM_B_LAT (`PULSAR_SRAM_B_LAT),
      .SRAM_NBANK (`PULSAR_SRAM_NBANK),
      .SRAM_NBRAM (`PULSAR_SRAM_NBRAM),
      .KV_BRAM    (`PULSAR_KV_BRAM),
      .VEC_AW     (`PULSAR_VEC_AW),
      .CLK_MHZ    (250)
  ) CORE (
      .clk_i       (clk_main_a0),
      .rst_i       (rst_q),
      .ddr_ready_i (ddr_ready),
      .glcount_i   (sh_cl_glcount0),
      .irq_o       (irq),
      .ocl_awaddr  (ocl_cl_awaddr),
      .ocl_awvalid (ocl_cl_awvalid),
      .ocl_awready (cl_ocl_awready),
      .ocl_wdata   (ocl_cl_wdata),
      .ocl_wstrb   (ocl_cl_wstrb),
      .ocl_wvalid  (ocl_cl_wvalid),
      .ocl_wready  (cl_ocl_wready),
      .ocl_bresp   (cl_ocl_bresp),
      .ocl_bvalid  (cl_ocl_bvalid),
      .ocl_bready  (ocl_cl_bready),
      .ocl_araddr  (ocl_cl_araddr),
      .ocl_arvalid (ocl_cl_arvalid),
      .ocl_arready (cl_ocl_arready),
      .ocl_rdata   (cl_ocl_rdata),
      .ocl_rresp   (cl_ocl_rresp),
      .ocl_rvalid  (cl_ocl_rvalid),
      .ocl_rready  (ocl_cl_rready),
      .pcis_awid   (sh_cl_dma_pcis_awid),
      .pcis_awaddr (sh_cl_dma_pcis_awaddr),
      .pcis_awlen  (sh_cl_dma_pcis_awlen),
      .pcis_awsize (sh_cl_dma_pcis_awsize),
      .pcis_awburst(sh_cl_dma_pcis_awburst),
      .pcis_awvalid(sh_cl_dma_pcis_awvalid),
      .pcis_awready(cl_sh_dma_pcis_awready),
      .pcis_wdata  (sh_cl_dma_pcis_wdata),
      .pcis_wstrb  (sh_cl_dma_pcis_wstrb),
      .pcis_wlast  (sh_cl_dma_pcis_wlast),
      .pcis_wvalid (sh_cl_dma_pcis_wvalid),
      .pcis_wready (cl_sh_dma_pcis_wready),
      .pcis_bid    (cl_sh_dma_pcis_bid),
      .pcis_bresp  (cl_sh_dma_pcis_bresp),
      .pcis_bvalid (cl_sh_dma_pcis_bvalid),
      .pcis_bready (sh_cl_dma_pcis_bready),
      .pcis_arid   (sh_cl_dma_pcis_arid),
      .pcis_araddr (sh_cl_dma_pcis_araddr),
      .pcis_arlen  (sh_cl_dma_pcis_arlen),
      .pcis_arsize (sh_cl_dma_pcis_arsize),
      .pcis_arburst(sh_cl_dma_pcis_arburst),
      .pcis_arvalid(sh_cl_dma_pcis_arvalid),
      .pcis_arready(cl_sh_dma_pcis_arready),
      .pcis_rid    (cl_sh_dma_pcis_rid),
      .pcis_rdata  (cl_sh_dma_pcis_rdata),
      .pcis_rresp  (cl_sh_dma_pcis_rresp),
      .pcis_rlast  (cl_sh_dma_pcis_rlast),
      .pcis_rvalid (cl_sh_dma_pcis_rvalid),
      .pcis_rready (sh_cl_dma_pcis_rready),
      .ddr_awid    (ddr_awid),
      .ddr_awaddr  (ddr_awaddr),
      .ddr_awlen   (ddr_awlen),
      .ddr_awvalid (ddr_awvalid),
      .ddr_awready (ddr_awready),
      .ddr_wdata   (ddr_wdata),
      .ddr_wstrb   (ddr_wstrb),
      .ddr_wlast   (ddr_wlast),
      .ddr_wvalid  (ddr_wvalid),
      .ddr_wready  (ddr_wready),
      .ddr_bid     (ddr_bid),
      .ddr_bresp   (ddr_bresp),
      .ddr_bvalid  (ddr_bvalid),
      .ddr_bready  (ddr_bready),
      .ddr_arid    (ddr_arid),
      .ddr_araddr  (ddr_araddr),
      .ddr_arlen   (ddr_arlen),
      .ddr_arvalid (ddr_arvalid),
      .ddr_arready (ddr_arready),
      .ddr_rid     (ddr_rid),
      .ddr_rdata   (ddr_rdata),
      .ddr_rresp   (ddr_rresp),
      .ddr_rlast   (ddr_rlast),
      .ddr_rvalid  (ddr_rvalid),
      .ddr_rready  (ddr_rready)
  );
  assign cl_sh_dma_pcis_ruser = '0;

  // ================================================================ interrupt
  // One request pulse per rising edge of PULSAR's IRQ; no new request before the ack.
  logic irq_q, irq_pend_q;
  always_ff @(posedge clk_main_a0) begin
    if (rst_q) begin
      irq_q <= 1'b0;
      irq_pend_q <= 1'b0;
      cl_sh_apppf_irq_req <= '0;
    end else begin
      irq_q <= irq;
      cl_sh_apppf_irq_req <= {15'h0, irq && !irq_q && !irq_pend_q};
      if (irq && !irq_q && !irq_pend_q) irq_pend_q <= 1'b1;
      else if (sh_cl_apppf_irq_ack[0]) irq_pend_q <= 1'b0;
    end
  end

  // ================================================================ DDR4 (sh_ddr)
  localparam int unsigned StatStages = 8;  // stat bus: shell (SLR1) <-> sh_ddr (SLR2)
  logic [7:0] stat_addr_q, stat_int_q;
  logic stat_wr_q, stat_rd_q, stat_ack_q;
  logic [31:0] stat_wdata_q, stat_rdata_q;

  lib_pipe #(
      .WIDTH (1 + 1 + 8 + 32),
      .STAGES(StatStages)
  ) PIPE_DDR_STAT0 (
      .clk    (clk_main_a0),
      .rst_n  (rst_n_ddr),
      .in_bus ({sh_cl_ddr_stat_wr, sh_cl_ddr_stat_rd, sh_cl_ddr_stat_addr, sh_cl_ddr_stat_wdata}),
      .out_bus({stat_wr_q, stat_rd_q, stat_addr_q, stat_wdata_q})
  );

  lib_pipe #(
      .WIDTH (1 + 8 + 32),
      .STAGES(StatStages)
  ) PIPE_DDR_STAT_ACK0 (
      .clk    (clk_main_a0),
      .rst_n  (rst_n_ddr),
      .in_bus ({stat_ack_q, stat_int_q, stat_rdata_q}),
      .out_bus({cl_sh_ddr_stat_ack, cl_sh_ddr_stat_int, cl_sh_ddr_stat_rdata})
  );

  sh_ddr #(
      .DDR_PRESENT(EN_DDR)
  ) SH_DDR (
      .clk                  (clk_main_a0),
      .rst_n                (rst_n_ddr),
      .stat_clk             (clk_main_a0),
      .stat_rst_n           (rst_n_ddr),
      .CLK_DIMM_DP          (CLK_DIMM_DP),
      .CLK_DIMM_DN          (CLK_DIMM_DN),
      .M_ACT_N              (M_ACT_N),
      .M_MA                 (M_MA),
      .M_BA                 (M_BA),
      .M_BG                 (M_BG),
      .M_CKE                (M_CKE),
      .M_ODT                (M_ODT),
      .M_CS_N               (M_CS_N),
      .M_CLK_DN             (M_CLK_DN),
      .M_CLK_DP             (M_CLK_DP),
      .M_PAR                (M_PAR),
      .M_DQ                 (M_DQ),
      .M_ECC                (M_ECC),
      .M_DQS_DP             (M_DQS_DP),
      .M_DQS_DN             (M_DQS_DN),
      .cl_RST_DIMM_N        (RST_DIMM_N),
      .cl_sh_ddr_axi_awid   (ddr_awid),
      .cl_sh_ddr_axi_awaddr (ddr_awaddr),
      .cl_sh_ddr_axi_awlen  (ddr_awlen),
      .cl_sh_ddr_axi_awsize (3'd6),
      .cl_sh_ddr_axi_awvalid(ddr_awvalid),
      .cl_sh_ddr_axi_awburst(2'd1),
      .cl_sh_ddr_axi_awuser (1'b0),
      .cl_sh_ddr_axi_awready(ddr_awready),
      .cl_sh_ddr_axi_wdata  (ddr_wdata),
      .cl_sh_ddr_axi_wstrb  (ddr_wstrb),
      .cl_sh_ddr_axi_wlast  (ddr_wlast),
      .cl_sh_ddr_axi_wvalid (ddr_wvalid),
      .cl_sh_ddr_axi_wready (ddr_wready),
      .cl_sh_ddr_axi_bid    (ddr_bid),
      .cl_sh_ddr_axi_bresp  (ddr_bresp),
      .cl_sh_ddr_axi_bvalid (ddr_bvalid),
      .cl_sh_ddr_axi_bready (ddr_bready),
      .cl_sh_ddr_axi_arid   (ddr_arid),
      .cl_sh_ddr_axi_araddr (ddr_araddr),
      .cl_sh_ddr_axi_arlen  (ddr_arlen),
      .cl_sh_ddr_axi_arsize (3'd6),
      .cl_sh_ddr_axi_arvalid(ddr_arvalid),
      .cl_sh_ddr_axi_arburst(2'd1),
      .cl_sh_ddr_axi_aruser (1'b0),
      .cl_sh_ddr_axi_arready(ddr_arready),
      .cl_sh_ddr_axi_rid    (ddr_rid),
      .cl_sh_ddr_axi_rdata  (ddr_rdata),
      .cl_sh_ddr_axi_rresp  (ddr_rresp),
      .cl_sh_ddr_axi_rlast  (ddr_rlast),
      .cl_sh_ddr_axi_rvalid (ddr_rvalid),
      .cl_sh_ddr_axi_rready (ddr_rready),
      .sh_ddr_stat_bus_addr (stat_addr_q),
      .sh_ddr_stat_bus_wdata(stat_wdata_q),
      .sh_ddr_stat_bus_wr   (stat_wr_q),
      .sh_ddr_stat_bus_rd   (stat_rd_q),
      .sh_ddr_stat_bus_ack  (stat_ack_q),
      .sh_ddr_stat_bus_rdata(stat_rdata_q),
      .ddr_sh_stat_int      (stat_int_q),
      .sh_cl_ddr_is_ready   (ddr_ready)
  );

  // ================================================================ unused interfaces
  // PCIM (CL -> host): not used.
  always_comb begin
    cl_sh_pcim_awid    = '0;
    cl_sh_pcim_awaddr  = '0;
    cl_sh_pcim_awlen   = '0;
    cl_sh_pcim_awsize  = 3'd6;
    cl_sh_pcim_awburst = 2'd1;
    cl_sh_pcim_awcache = '0;
    cl_sh_pcim_awlock  = '0;
    cl_sh_pcim_awprot  = '0;
    cl_sh_pcim_awqos   = '0;
    cl_sh_pcim_awuser  = '0;
    cl_sh_pcim_awvalid = 1'b0;
    cl_sh_pcim_wid     = '0;
    cl_sh_pcim_wdata   = '0;
    cl_sh_pcim_wstrb   = '0;
    cl_sh_pcim_wlast   = 1'b0;
    cl_sh_pcim_wuser   = '0;
    cl_sh_pcim_wvalid  = 1'b0;
    cl_sh_pcim_bready  = 1'b1;
    cl_sh_pcim_arid    = '0;
    cl_sh_pcim_araddr  = '0;
    cl_sh_pcim_arlen   = '0;
    cl_sh_pcim_arsize  = 3'd6;
    cl_sh_pcim_arburst = 2'd1;
    cl_sh_pcim_arcache = '0;
    cl_sh_pcim_arlock  = '0;
    cl_sh_pcim_arprot  = '0;
    cl_sh_pcim_arqos   = '0;
    cl_sh_pcim_aruser  = '0;
    cl_sh_pcim_arvalid = 1'b0;
    cl_sh_pcim_rready  = 1'b1;
  end

  // SDA (MgmtPF BAR4): every access answered with OKAY / 0 (no AWS_CLK_GEN in this CL:
  // clk_main_a0 is 250 MHz in every recipe).
  logic sda_aw_q, sda_w_q, sda_ar_q;
  always_ff @(posedge clk_main_a0) begin
    if (rst_q) begin
      sda_aw_q <= 1'b0;
      sda_w_q <= 1'b0;
      sda_ar_q <= 1'b0;
      cl_sda_bvalid <= 1'b0;
      cl_sda_rvalid <= 1'b0;
    end else begin
      if (sda_cl_awvalid && cl_sda_awready) sda_aw_q <= 1'b1;
      if (sda_cl_wvalid && cl_sda_wready) sda_w_q <= 1'b1;
      if (sda_aw_q && sda_w_q && !cl_sda_bvalid) begin
        cl_sda_bvalid <= 1'b1;
        sda_aw_q <= 1'b0;
        sda_w_q <= 1'b0;
      end else if (cl_sda_bvalid && sda_cl_bready) cl_sda_bvalid <= 1'b0;
      if (sda_cl_arvalid && cl_sda_arready) sda_ar_q <= 1'b1;
      if (sda_ar_q && !cl_sda_rvalid) begin
        cl_sda_rvalid <= 1'b1;
        sda_ar_q <= 1'b0;
      end else if (cl_sda_rvalid && sda_cl_rready) cl_sda_rvalid <= 1'b0;
    end
  end
  assign cl_sda_awready = !sda_aw_q;
  assign cl_sda_wready  = !sda_w_q;
  assign cl_sda_bresp   = 2'b00;
  assign cl_sda_arready = !sda_ar_q;
  assign cl_sda_rdata   = 32'h0;
  assign cl_sda_rresp   = 2'b00;

  // Virtual JTAG, HBM monitor APB, spare PCIe pins: tied off as in the HDK's CL_TEMPLATE.
  // HBM (16 GiB, 32 AXI3 channels) is a later step: it needs the cl_hbm IP, AWS_CLK_GEN
  // for clk_hbm_axi and this APB monitor connected (ADR-0021, "HBM").
  always_comb begin
    tdo               = 1'b0;
    hbm_apb_paddr_1   = '0;
    hbm_apb_pprot_1   = '0;
    hbm_apb_psel_1    = 1'b0;
    hbm_apb_penable_1 = 1'b0;
    hbm_apb_pwrite_1  = 1'b0;
    hbm_apb_pwdata_1  = '0;
    hbm_apb_pstrb_1   = '0;
    hbm_apb_pready_1  = 1'b0;
    hbm_apb_prdata_1  = '0;
    hbm_apb_pslverr_1 = 1'b0;
    hbm_apb_paddr_0   = '0;
    hbm_apb_pprot_0   = '0;
    hbm_apb_psel_0    = 1'b0;
    hbm_apb_penable_0 = 1'b0;
    hbm_apb_pwrite_0  = 1'b0;
    hbm_apb_pwdata_0  = '0;
    hbm_apb_pstrb_0   = '0;
    hbm_apb_pready_0  = 1'b0;
    hbm_apb_prdata_0  = '0;
    hbm_apb_pslverr_0 = 1'b0;
    PCIE_EP_TXP       = '0;
    PCIE_EP_TXN       = '0;
    PCIE_RP_PERSTN    = 1'b0;
    PCIE_RP_TXP       = '0;
    PCIE_RP_TXN       = '0;
  end

endmodule
