// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_qmtech_ddr3_top — PULSAR on the QMTECH XC7A100T DDR3 core board, phase B
// (ADR-0018): the accelerator's AXI4 master is served by the board's 256 MB DDR3
// (MT41K128M16, DDR3-800) through LiteDRAM. The UART loader reaches the DDR3 through a
// second LiteDRAM port (byte-wise, for programs / tensors / results) and the LiteDRAM
// CSRs through its extended CSR commands (DDR3 initialisation and read leveling are run
// by the host, sw/pulsar/board/ddr3.py). The same module is simulated with cocotb
// (sim/board_ddr3) using fpga/sim/pulsar_ddr3_mem.sv (LiteDRAM PHY model) instead of
// fpga/xilinx/pulsar_ddr3_mem.sv (A7DDRPHY + PLL).
//
// Pins (official ChinaQMTECH schematic / DDR3.ucf, see qmtech_xc7a100t_ddr3.xdc):
//   sys_clk_i U22 50 MHz, key_n_i P4, led_n_o T23 / R23, uart_rx_i E26, uart_tx_o D26,
//   ddr3_* bank 16.

module pulsar_qmtech_ddr3_top #(
    parameter int unsigned BAUD = 115200,
    parameter int unsigned CLK_HZ = 50000000,  // PULSAR clock (LiteDRAM PLL output)
    parameter int unsigned N = 8,
    parameter int unsigned AXI_DATA_W = 128,  // = LiteDRAM user port (gen_litedram.py)
    parameter int unsigned WBUF_ROWS = 1024,
    parameter int unsigned ABUF_ROWS = 8192,
    parameter int unsigned ACC_ROWS = 1024,
    parameter int unsigned PBUF_ROWS = 192,
    parameter int unsigned RQ_LANES = N,
    parameter int unsigned DSP_CHAIN = 4,
    parameter bit ACT_LUT = 1'b0,
    parameter int unsigned POR_BITS = 20
) (
    input  logic        sys_clk_i,
    input  logic        key_n_i,
    output logic [ 1:0] led_n_o,
    input  logic        uart_rx_i,
    output logic        uart_tx_o,
    output logic [13:0] ddr3_a,
    output logic [ 2:0] ddr3_ba,
    output logic        ddr3_ras_n,
    output logic        ddr3_cas_n,
    output logic        ddr3_we_n,
    output logic [ 1:0] ddr3_dm,
    inout  wire  [15:0] ddr3_dq,
    inout  wire  [ 1:0] ddr3_dqs_p,
    inout  wire  [ 1:0] ddr3_dqs_n,
    output logic        ddr3_ck_p,
    output logic        ddr3_ck_n,
    output logic        ddr3_cke,
    output logic        ddr3_odt,
    output logic        ddr3_reset_n
);

  localparam int unsigned UartDiv = (CLK_HZ + BAUD / 2) / BAUD;
  localparam int unsigned BB = AXI_DATA_W / 8;
  localparam int unsigned WORDS = 1 << 26;  // 256 MB in 32-bit loader words

  // ---------------------------------------------------------------- clock, reset
  logic clk, mem_rst;
  logic [2:0] key_sync_q;
  logic [POR_BITS:0] por_q;
  logic rst;

  // AXI / Wishbone / AXI-Lite between PULSAR, the loader and the memory.
  logic arid, rid, arvalid, arready, rvalid, rready, rlast, awid, awvalid, awready;
  logic wvalid, wready, wlast, bvalid, bready, bid;
  logic [31:0] araddr, awaddr;
  logic [7:0] arlen, awlen;
  logic [2:0] arsize, awsize;
  logic [1:0] arburst, awburst, rresp, bresp;
  logic [AXI_DATA_W-1:0] rdata, wdata;
  logic [BB-1:0] wstrb;
  logic [  25:0] wb_adr;
  logic [31:0] wb_dat_w, wb_dat_r;
  logic [3:0] wb_sel;
  logic wb_cyc, wb_stb, wb_we, wb_ack;
  logic c_awvalid, c_awready, c_wvalid, c_wready, c_bvalid, c_arvalid, c_arready, c_rvalid;
  logic [31:0] c_rdata;
  // Loader.
  logic ld_we, ld_re, ld_rvalid, rx_act, l_ext, wb_overflow;
  logic [25:0] ld_waddr, ld_raddr;
  logic [31:0] ld_wdata, ld_rdata, l_awaddr, l_araddr, l_wdata, l_rdata;
  logic [3:0] ld_wmask;
  logic l_awvalid, l_awready, l_wvalid, l_wready, l_bvalid, l_arvalid, l_arready, l_rvalid;

  pulsar_ddr3_mem u_mem (
      .clk_osc_i   (sys_clk_i),
      .rst_i       (1'b0),
      .pulsar_clk_o(clk),
      .pulsar_rst_o(mem_rst),
      .axi_arvalid (arvalid),
      .axi_arready (arready),
      .axi_arid    (arid),
      .axi_araddr  (araddr[27:0]),
      .axi_arlen   (arlen),
      .axi_rvalid  (rvalid),
      .axi_rready  (rready),
      .axi_rid     (rid),
      .axi_rdata   (rdata),
      .axi_rresp   (rresp),
      .axi_rlast   (rlast),
      .axi_awvalid (awvalid),
      .axi_awready (awready),
      .axi_awid    (awid),
      .axi_awaddr  (awaddr[27:0]),
      .axi_awlen   (awlen),
      .axi_wvalid  (wvalid),
      .axi_wready  (wready),
      .axi_wdata   (wdata),
      .axi_wstrb   (wstrb),
      .axi_wlast   (wlast),
      .axi_bvalid  (bvalid),
      .axi_bready  (bready),
      .axi_bid     (bid),
      .axi_bresp   (bresp),
      .wb_adr,
      .wb_dat_w,
      .wb_dat_r,
      .wb_sel,
      .wb_cyc,
      .wb_stb,
      .wb_we,
      .wb_ack,
      .ctrl_awvalid(c_awvalid),
      .ctrl_awready(c_awready),
      .ctrl_awaddr (l_awaddr),
      .ctrl_wvalid (c_wvalid),
      .ctrl_wready (c_wready),
      .ctrl_wdata  (l_wdata),
      .ctrl_bvalid (c_bvalid),
      .ctrl_bready (1'b1),
      .ctrl_arvalid(c_arvalid),
      .ctrl_arready(c_arready),
      .ctrl_araddr (l_araddr),
      .ctrl_rvalid (c_rvalid),
      .ctrl_rready (1'b1),
      .ctrl_rdata  (c_rdata),
      .ddr3_a,
      .ddr3_ba,
      .ddr3_ras_n,
      .ddr3_cas_n,
      .ddr3_we_n,
      .ddr3_dm,
      .ddr3_dq,
      .ddr3_dqs_p,
      .ddr3_dqs_n,
      .ddr3_ck_p,
      .ddr3_ck_n,
      .ddr3_cke,
      .ddr3_odt,
      .ddr3_reset_n
  );

  always_ff @(posedge clk) begin
    if (mem_rst) begin
      key_sync_q <= '0;
      por_q      <= '0;
    end else begin
      key_sync_q <= {key_sync_q[1:0], key_n_i};
      if (!key_sync_q[2]) por_q <= '0;
      else if (!por_q[POR_BITS]) por_q <= por_q + 1'b1;
    end
  end
  // Asserted from time 0 (see pulsar_qmtech_top): por_q is only cleared at the first edge.
  assign rst = mem_rst || !por_q[POR_BITS];

  // ---------------------------------------------------------------- PULSAR
  logic p_awvalid, p_awready, p_wvalid, p_wready, p_bvalid, p_arvalid, p_arready, p_rvalid;
  logic [31:0] p_rdata;
  logic [1:0] p_bresp, p_rresp;
  logic irq, unused_busy;

  pulsar_top #(
      .N         (N),
      .AXI_DATA_W(AXI_DATA_W),
      .WBUF_ROWS (WBUF_ROWS),
      .ABUF_ROWS (ABUF_ROWS),
      .ACC_ROWS  (ACC_ROWS),
      .PBUF_ROWS (PBUF_ROWS),
      .RQ_LANES  (RQ_LANES),
      .DSP_CHAIN (DSP_CHAIN),
      .ACT_LUT   (ACT_LUT)
  ) u_pulsar (
      .clk_i         (clk),
      .rst_i         (rst),
      .irq_o         (irq),
      .busy_o        (unused_busy),
      .s_axil_awaddr (l_awaddr[7:0]),
      .s_axil_awvalid(p_awvalid),
      .s_axil_awready(p_awready),
      .s_axil_wdata  (l_wdata),
      .s_axil_wstrb  (4'hF),
      .s_axil_wvalid (p_wvalid),
      .s_axil_wready (p_wready),
      .s_axil_bresp  (p_bresp),
      .s_axil_bvalid (p_bvalid),
      .s_axil_bready (1'b1),
      .s_axil_araddr (l_araddr[7:0]),
      .s_axil_arvalid(p_arvalid),
      .s_axil_arready(p_arready),
      .s_axil_rdata  (p_rdata),
      .s_axil_rresp  (p_rresp),
      .s_axil_rvalid (p_rvalid),
      .s_axil_rready (1'b1),
      .m_axi_arid    (arid),
      .m_axi_araddr  (araddr),
      .m_axi_arlen   (arlen),
      .m_axi_arsize  (arsize),
      .m_axi_arburst (arburst),
      .m_axi_arvalid (arvalid),
      .m_axi_arready (arready),
      .m_axi_rid     (rid),
      .m_axi_rdata   (rdata),
      .m_axi_rresp   (rresp),
      .m_axi_rlast   (rlast),
      .m_axi_bid     (bid),
      .m_axi_bresp   (bresp),
      .m_axi_rvalid  (rvalid),
      .m_axi_rready  (rready),
      .m_axi_awid    (awid),
      .m_axi_awaddr  (awaddr),
      .m_axi_awlen   (awlen),
      .m_axi_awsize  (awsize),
      .m_axi_awburst (awburst),
      .m_axi_awvalid (awvalid),
      .m_axi_awready (awready),
      .m_axi_wdata   (wdata),
      .m_axi_wstrb   (wstrb),
      .m_axi_wlast   (wlast),
      .m_axi_wvalid  (wvalid),
      .m_axi_wready  (wready),
      .m_axi_bvalid  (bvalid),
      .m_axi_bready  (bready)
  );

  // ---------------------------------------------------------------- loader
  pulsar_loader #(
      .DIV    (UartDiv),
      .DW     (32),
      .WORDS  (WORDS),
      .EXT_CSR(1'b1)
  ) u_loader (
      .clk_i        (clk),
      .rst_i        (rst),
      .uart_rx_i    (uart_rx_i),
      .uart_tx_o    (uart_tx_o),
      .rx_activity_o(rx_act),
      .ld_we_o      (ld_we),
      .ld_waddr_o   (ld_waddr),
      .ld_wdata_o   (ld_wdata),
      .ld_wmask_o   (ld_wmask),
      .ld_re_o      (ld_re),
      .ld_raddr_o   (ld_raddr),
      .ld_rdata_i   (ld_rdata),
      .ld_rvalid_i  (ld_rvalid),
      .m_ext_o      (l_ext),
      .m_awaddr_o   (l_awaddr),
      .m_awvalid_o  (l_awvalid),
      .m_awready_i  (l_awready),
      .m_wdata_o    (l_wdata),
      .m_wvalid_o   (l_wvalid),
      .m_wready_i   (l_wready),
      .m_bvalid_i   (l_bvalid),
      .m_araddr_o   (l_araddr),
      .m_arvalid_o  (l_arvalid),
      .m_arready_i  (l_arready),
      .m_rdata_i    (l_rdata),
      .m_rvalid_i   (l_rvalid)
  );

  // CSR demultiplexer: PULSAR CSRs ('C' / 'c') or LiteDRAM CSRs ('X' / 'x'). The loader
  // runs one transaction at a time and m_ext_o is constant during it.
  assign p_awvalid = l_awvalid && !l_ext;
  assign p_wvalid  = l_wvalid && !l_ext;
  assign p_arvalid = l_arvalid && !l_ext;
  assign c_awvalid = l_awvalid && l_ext;
  assign c_wvalid  = l_wvalid && l_ext;
  assign c_arvalid = l_arvalid && l_ext;
  assign l_awready = l_ext ? c_awready : p_awready;
  assign l_wready  = l_ext ? c_wready : p_wready;
  assign l_bvalid  = l_ext ? c_bvalid : p_bvalid;
  assign l_arready = l_ext ? c_arready : p_arready;
  assign l_rvalid  = l_ext ? c_rvalid : p_rvalid;
  assign l_rdata   = l_ext ? c_rdata : p_rdata;

  pulsar_wb_bridge #(
      .AW(26)
  ) u_wb (
      .clk_i      (clk),
      .rst_i      (rst),
      .ld_we_i    (ld_we),
      .ld_waddr_i (ld_waddr),
      .ld_wdata_i (ld_wdata),
      .ld_wmask_i (ld_wmask),
      .ld_re_i    (ld_re),
      .ld_raddr_i (ld_raddr),
      .ld_rdata_o (ld_rdata),
      .ld_rvalid_o(ld_rvalid),
      .wb_adr_o   (wb_adr),
      .wb_dat_w_o (wb_dat_w),
      .wb_dat_r_i (wb_dat_r),
      .wb_sel_o   (wb_sel),
      .wb_cyc_o   (wb_cyc),
      .wb_stb_o   (wb_stb),
      .wb_we_o    (wb_we),
      .wb_ack_i   (wb_ack),
      .overflow_o (wb_overflow)
  );

  // ---------------------------------------------------------------- LEDs (active low)
  localparam int unsigned HbBits = $clog2(CLK_HZ) - 1;
  logic [  HbBits:0] hb_q;
  logic [HbBits-4:0] act_q;
  always_ff @(posedge clk) begin
    if (rst) begin
      hb_q  <= '0;
      act_q <= '0;
    end else begin
      hb_q <= hb_q + 1'b1;
      if (rx_act) act_q <= '1;
      else if (act_q != '0) act_q <= act_q - 1'b1;
    end
  end
  // LED 0: heartbeat; it stays on if the loader's DDR3 queue ever overflowed.
  assign led_n_o[0] = !(hb_q[HbBits] || wb_overflow);
  assign led_n_o[1] = !(act_q != '0);

  logic unused_ok;
  assign unused_ok = &{1'b0, irq, p_bresp, p_rresp, arsize, awsize, arburst, awburst,
                       araddr[31:28], awaddr[31:28]};

endmodule
