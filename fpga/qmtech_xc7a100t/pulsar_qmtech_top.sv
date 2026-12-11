// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_qmtech_top — PULSAR on the QMTECH XC7A100T DDR3 core board, phase A
// (ADR-0015): the accelerator's AXI4 master is served by on-chip block RAM with
// deterministic timing (pulsar_axi_bram), programs / tensors are loaded and results
// read back over UART (pulsar_loader). The same module is simulated with cocotb
// (sim/board) using fpga/sim/pulsar_clkgen.sv instead of the PLL.
//
// Pins (official ChinaQMTECH schematic, see qmtech_xc7a100t.xdc):
//   sys_clk_i  U22  50 MHz oscillator       key_n_i  P4   user key SW2 (active low)
//   led_n_o[0] T23  heartbeat (PLL locked)  led_n_o[1] R23 UART receive activity
//   uart_rx_i  E26  header U2 pin 8         uart_tx_o D26 header U2 pin 7

module pulsar_qmtech_top #(
    parameter int unsigned PLL_DIV = 20,  // core clock = 50 MHz * 20 / PLL_DIV = 50 MHz
    parameter int unsigned BAUD = 115200,
    parameter int unsigned N = 8,  // N = 12 fits too (ADR-0015)
    parameter int unsigned AXI_DATA_W = 64,
    parameter int unsigned MEM_WORDS = 32768,  // 256 KiB at 64 bit
    parameter int unsigned WBUF_ROWS = 512,
    parameter int unsigned ABUF_ROWS = 2048,
    parameter int unsigned ACC_ROWS = 512,
    parameter int unsigned PBUF_ROWS = 192,
    parameter int unsigned RQ_LANES = N,
    parameter int unsigned DSP_CHAIN = 4,  // DSP cascades of <= 4 (placeable, ADR-0015)
    // No activation table: its per-lane LUTRAM copies were a routing hot spot; CNNs
    // use ReLU only (ADR-0015).
    parameter bit ACT_LUT = 1'b0,
    parameter int unsigned MEM_RD_LAT = 2,
    parameter int unsigned MEM_B_LAT = 2,
    parameter int unsigned POR_BITS = 20  // reset held 2^POR_BITS cycles after lock
) (
    input  logic       sys_clk_i,
    input  logic       key_n_i,
    output logic [1:0] led_n_o,
    input  logic       uart_rx_i,
    output logic       uart_tx_o
);

  localparam int unsigned ClkHz = 1000000000 / PLL_DIV;
  localparam int unsigned UartDiv = (ClkHz + BAUD / 2) / BAUD;
  localparam int unsigned BB = AXI_DATA_W / 8;
  localparam int unsigned MAW = $clog2(MEM_WORDS);

  // ---------------------------------------------------------------- clock, reset
  logic clk, locked;
  pulsar_clkgen #(
      .MULT(20),
      .DIV (PLL_DIV)
  ) u_clk (
      .clk_in_i(sys_clk_i),
      .clk_o   (clk),
      .locked_o(locked)
  );

  logic [2:0] key_sync_q;
  logic [POR_BITS:0] por_q;
  logic rst;
  always_ff @(posedge clk or negedge locked) begin
    if (!locked) begin
      key_sync_q <= '0;
      por_q      <= '0;
    end else begin
      key_sync_q <= {key_sync_q[1:0], key_n_i};
      if (!key_sync_q[2]) por_q <= '0;
      else if (!por_q[POR_BITS]) por_q <= por_q + 1'b1;
    end
  end
  // Reset is asserted from time 0, not only from the first clock edge: until that edge
  // por_q holds its power-up value (zero on the FPGA, anything in simulation or on an
  // ASIC) and the core, the memory and the loader would run a cycle from arbitrary state
  // (a stray BRAM write in that cycle was found by the random-initial-state tests).
  assign rst = !locked || !por_q[POR_BITS];

  // ---------------------------------------------------------------- PULSAR
  logic [31:0] s_awaddr, s_araddr;
  logic s_awvalid, s_awready, s_wvalid, s_wready, s_bvalid, s_arvalid, s_arready, s_rvalid;
  logic [31:0] s_wdata, s_rdata;
  logic arid, rid, arvalid, arready, rvalid, rready, rlast, awid, awvalid, awready;
  logic wvalid, wready, wlast, bvalid, bready;
  logic [31:0] araddr, awaddr;
  logic [7:0] arlen, awlen;
  logic [2:0] arsize, awsize;
  logic [1:0] arburst, awburst, s_bresp, s_rresp;
  logic [AXI_DATA_W-1:0] rdata, wdata;
  logic [BB-1:0] wstrb;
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
      .s_axil_awaddr (s_awaddr[7:0]),
      .s_axil_awvalid(s_awvalid),
      .s_axil_awready(s_awready),
      .s_axil_wdata  (s_wdata),
      .s_axil_wstrb  (4'hF),
      .s_axil_wvalid (s_wvalid),
      .s_axil_wready (s_wready),
      .s_axil_bresp  (s_bresp),
      .s_axil_bvalid (s_bvalid),
      .s_axil_bready (1'b1),
      .s_axil_araddr (s_araddr[7:0]),
      .s_axil_arvalid(s_arvalid),
      .s_axil_arready(s_arready),
      .s_axil_rdata  (s_rdata),
      .s_axil_rresp  (s_rresp),
      .s_axil_rvalid (s_rvalid),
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
      .m_axi_rresp   (2'b00),
      .m_axi_rlast   (rlast),
      .m_axi_bid     (1'b0),
      .m_axi_bresp   (2'b00),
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

  // ---------------------------------------------------------------- memory, loader
  logic ld_we, ld_re, ld_rvalid_q, rx_act, ext_unused;
  logic [MAW-1:0] ld_waddr, ld_raddr;
  logic [AXI_DATA_W-1:0] ld_wdata, ld_rdata;
  logic [BB-1:0] ld_wmask;

  pulsar_axi_bram #(
      .DW    (AXI_DATA_W),
      .WORDS (MEM_WORDS),
      .RD_LAT(MEM_RD_LAT),
      .B_LAT (MEM_B_LAT)
  ) u_mem (
      .clk_i     (clk),
      .rst_i     (rst),
      .arvalid_i (arvalid),
      .arready_o (arready),
      .arid_i    (arid),
      .araddr_i  (araddr),
      .arlen_i   (arlen),
      .rvalid_o  (rvalid),
      .rready_i  (rready),
      .rid_o     (rid),
      .rdata_o   (rdata),
      .rlast_o   (rlast),
      .awvalid_i (awvalid),
      .awready_o (awready),
      .awaddr_i  (awaddr),
      .awlen_i   (awlen),
      .wvalid_i  (wvalid),
      .wready_o  (wready),
      .wdata_i   (wdata),
      .wstrb_i   (wstrb),
      .bvalid_o  (bvalid),
      .bready_i  (bready),
      .ld_we_i   (ld_we),
      .ld_waddr_i(ld_waddr),
      .ld_wdata_i(ld_wdata),
      .ld_wmask_i(ld_wmask),
      .ld_re_i   (ld_re),
      .ld_raddr_i(ld_raddr),
      .ld_rdata_o(ld_rdata)
  );

  pulsar_loader #(
      .DIV  (UartDiv),
      .DW   (AXI_DATA_W),
      .WORDS(MEM_WORDS)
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
      .ld_rvalid_i  (ld_rvalid_q),
      .m_ext_o      (ext_unused),
      .m_awaddr_o   (s_awaddr),
      .m_awvalid_o  (s_awvalid),
      .m_awready_i  (s_awready),
      .m_wdata_o    (s_wdata),
      .m_wvalid_o   (s_wvalid),
      .m_wready_i   (s_wready),
      .m_bvalid_i   (s_bvalid),
      .m_araddr_o   (s_araddr),
      .m_arvalid_o  (s_arvalid),
      .m_arready_i  (s_arready),
      .m_rdata_i    (s_rdata),
      .m_rvalid_i   (s_rvalid)
  );

  always_ff @(posedge clk) begin  // block RAM: read data one cycle after the request
    if (rst) ld_rvalid_q <= 1'b0;
    else ld_rvalid_q <= ld_re;
  end

  // ---------------------------------------------------------------- LEDs (active low)
  localparam int unsigned HbBits = $clog2(ClkHz) - 1;  // heartbeat ~0.5-1 Hz
  logic [  HbBits:0] hb_q;
  logic [HbBits-4:0] act_q;  // ~1/16 s after each received byte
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
  assign led_n_o[0] = !hb_q[HbBits];
  assign led_n_o[1] = !(act_q != '0);

  logic unused_ok;
  assign unused_ok = &{1'b0, irq, s_bresp, s_rresp, arsize, awsize, arburst, awburst, awid, wlast,
                       ext_unused, s_awaddr[31:8], s_araddr[31:8]};

endmodule
