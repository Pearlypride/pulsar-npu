// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_ddr3_mem (simulation) — the same LiteDRAM controller, crossbar, clock-domain
// crossings and frontends as the hardware core, with LiteDRAM's SDRAMPHYModel built
// from the A7DDRPHY's PhySettings (fpga/litedram/gen_litedram.py --target sim,
// ADR-0018). Clocking model of the PLL: in simulation the oscillator input carries a
// 200 MHz clock; the 100 MHz LiteDRAM system clock and the 50 MHz PULSAR clock are both
// derived from one counter, so their rising edges coincide and flops of either domain
// sample the other domain's pre-edge values, as with the PLL's phase-aligned outputs.
// (Deriving the PULSAR clock from the system clock instead would make the simulator
// update the system-domain flops before the PULSAR-domain flops sample them, shifting
// every clock-domain crossing by one system cycle against the board.) Resets are
// released a few cycles after the "PLL" reset, as after lock. The DDR3 pads are not
// driven (no PHY).

module pulsar_ddr3_mem (
    input  logic         clk_osc_i,     // simulation: 200 MHz (2x LiteDRAM system clock)
    input  logic         rst_i,
    output logic         pulsar_clk_o,
    output logic         pulsar_rst_o,
    // AXI4 slave (pulsar domain): PULSAR DMA, 128-bit, 1-bit IDs.
    input  logic         axi_arvalid,
    output logic         axi_arready,
    input  logic         axi_arid,
    input  logic [ 27:0] axi_araddr,
    input  logic [  7:0] axi_arlen,
    output logic         axi_rvalid,
    input  logic         axi_rready,
    output logic         axi_rid,
    output logic [127:0] axi_rdata,
    output logic [  1:0] axi_rresp,
    output logic         axi_rlast,
    input  logic         axi_awvalid,
    output logic         axi_awready,
    input  logic         axi_awid,
    input  logic [ 27:0] axi_awaddr,
    input  logic [  7:0] axi_awlen,
    input  logic         axi_wvalid,
    output logic         axi_wready,
    input  logic [127:0] axi_wdata,
    input  logic [ 15:0] axi_wstrb,
    input  logic         axi_wlast,
    output logic         axi_bvalid,
    input  logic         axi_bready,
    output logic         axi_bid,
    output logic [  1:0] axi_bresp,
    // Wishbone slave (pulsar domain): UART loader, 32-bit words.
    input  logic [ 25:0] wb_adr,
    input  logic [ 31:0] wb_dat_w,
    output logic [ 31:0] wb_dat_r,
    input  logic [  3:0] wb_sel,
    input  logic         wb_cyc,
    input  logic         wb_stb,
    input  logic         wb_we,
    output logic         wb_ack,
    // AXI4-Lite slave (pulsar domain): LiteDRAM CSRs.
    input  logic         ctrl_awvalid,
    output logic         ctrl_awready,
    input  logic [ 31:0] ctrl_awaddr,
    input  logic         ctrl_wvalid,
    output logic         ctrl_wready,
    input  logic [ 31:0] ctrl_wdata,
    output logic         ctrl_bvalid,
    input  logic         ctrl_bready,
    input  logic         ctrl_arvalid,
    output logic         ctrl_arready,
    input  logic [ 31:0] ctrl_araddr,
    output logic         ctrl_rvalid,
    input  logic         ctrl_rready,
    output logic [ 31:0] ctrl_rdata,
    // DDR3 pads (bank 16).
    output logic [ 13:0] ddr3_a,
    output logic [  2:0] ddr3_ba,
    output logic         ddr3_ras_n,
    output logic         ddr3_cas_n,
    output logic         ddr3_we_n,
    output logic [  1:0] ddr3_dm,
    inout  wire  [ 15:0] ddr3_dq,
    inout  wire  [  1:0] ddr3_dqs_p,
    inout  wire  [  1:0] ddr3_dqs_n,
    output logic         ddr3_ck_p,
    output logic         ddr3_ck_n,
    output logic         ddr3_cke,
    output logic         ddr3_odt,
    output logic         ddr3_reset_n
);
  /* verilator lint_off PROCASSINIT */
  logic [1:0] div_q = 2'd0;
  logic [3:0] sys_por_q = '1;
  logic [3:0] p_por_q = '1;
  /* verilator lint_on PROCASSINIT */
  logic sys_clk, sys_rst;
  // div_q: 0 1 2 3 ...; both clocks rise on the 1 -> 2 step (sys also on 3 -> 0).
  always_ff @(posedge clk_osc_i) div_q <= div_q + 2'd1;
  assign sys_clk = !div_q[0];
  assign pulsar_clk_o = div_q[1];
  always_ff @(posedge sys_clk) begin
    if (rst_i) sys_por_q <= '1;
    else if (sys_por_q != '0) sys_por_q <= sys_por_q - 1'b1;
  end
  assign sys_rst = sys_por_q != '0;
  always_ff @(posedge pulsar_clk_o) begin
    if (sys_rst) p_por_q <= '1;
    else if (p_por_q != '0) p_por_q <= p_por_q - 1'b1;
  end
  assign pulsar_rst_o = p_por_q != '0;

  /* verilator lint_off PINCONNECTEMPTY */
  pulsar_litedram_sim u_core (
      .sys_clk            (sys_clk),
      .sys_rst            (sys_rst),
      .pulsar_clk         (pulsar_clk_o),
      .pulsar_rst         (pulsar_rst_o),
      .sim_trace          (1'b0),
      .pulsar_axi_arvalid (axi_arvalid),
      .pulsar_axi_arready (axi_arready),
      .pulsar_axi_arid    (axi_arid),
      .pulsar_axi_araddr  (axi_araddr),
      .pulsar_axi_arlen   (axi_arlen),
      .pulsar_axi_arsize  (3'd4),
      .pulsar_axi_arburst (2'd1),
      .pulsar_axi_arcache (4'd0),
      .pulsar_axi_arlock  (1'b0),
      .pulsar_axi_arprot  (3'd0),
      .pulsar_axi_arqos   (4'd0),
      .pulsar_axi_arregion(4'd0),
      .pulsar_axi_aruser  (1'b0),
      .pulsar_axi_rvalid  (axi_rvalid),
      .pulsar_axi_rready  (axi_rready),
      .pulsar_axi_rid     (axi_rid),
      .pulsar_axi_rdata   (axi_rdata),
      .pulsar_axi_rresp   (axi_rresp),
      .pulsar_axi_rlast   (axi_rlast),
      .pulsar_axi_ruser   (),
      .pulsar_axi_awvalid (axi_awvalid),
      .pulsar_axi_awready (axi_awready),
      .pulsar_axi_awid    (axi_awid),
      .pulsar_axi_awaddr  (axi_awaddr),
      .pulsar_axi_awlen   (axi_awlen),
      .pulsar_axi_awsize  (3'd4),
      .pulsar_axi_awburst (2'd1),
      .pulsar_axi_awcache (4'd0),
      .pulsar_axi_awlock  (1'b0),
      .pulsar_axi_awprot  (3'd0),
      .pulsar_axi_awqos   (4'd0),
      .pulsar_axi_awregion(4'd0),
      .pulsar_axi_awuser  (1'b0),
      .pulsar_axi_wvalid  (axi_wvalid),
      .pulsar_axi_wready  (axi_wready),
      .pulsar_axi_wdata   (axi_wdata),
      .pulsar_axi_wstrb   (axi_wstrb),
      .pulsar_axi_wlast   (axi_wlast),
      .pulsar_axi_wuser   (1'b0),
      .pulsar_axi_bvalid  (axi_bvalid),
      .pulsar_axi_bready  (axi_bready),
      .pulsar_axi_bid     (axi_bid),
      .pulsar_axi_bresp   (axi_bresp),
      .pulsar_axi_buser   (),
      .loader_wb_adr      (wb_adr),
      .loader_wb_dat_w    (wb_dat_w),
      .loader_wb_dat_r    (wb_dat_r),
      .loader_wb_sel      (wb_sel),
      .loader_wb_cyc      (wb_cyc),
      .loader_wb_stb      (wb_stb),
      .loader_wb_we       (wb_we),
      .loader_wb_ack      (wb_ack),
      .loader_wb_cti      (3'd0),
      .loader_wb_bte      (2'd0),
      .loader_wb_err      (),
      .ctrl_awvalid       (ctrl_awvalid),
      .ctrl_awready       (ctrl_awready),
      .ctrl_awaddr        (ctrl_awaddr),
      .ctrl_awprot        (3'd0),
      .ctrl_wvalid        (ctrl_wvalid),
      .ctrl_wready        (ctrl_wready),
      .ctrl_wdata         (ctrl_wdata),
      .ctrl_wstrb         (4'hF),
      .ctrl_bvalid        (ctrl_bvalid),
      .ctrl_bready        (ctrl_bready),
      .ctrl_bresp         (),
      .ctrl_arvalid       (ctrl_arvalid),
      .ctrl_arready       (ctrl_arready),
      .ctrl_araddr        (ctrl_araddr),
      .ctrl_arprot        (3'd0),
      .ctrl_rvalid        (ctrl_rvalid),
      .ctrl_rready        (ctrl_rready),
      .ctrl_rdata         (ctrl_rdata),
      .ctrl_rresp         ()
  );
  /* verilator lint_on PINCONNECTEMPTY */

  assign ddr3_a       = '0;
  assign ddr3_ba      = '0;
  assign ddr3_ras_n   = 1'b1;
  assign ddr3_cas_n   = 1'b1;
  assign ddr3_we_n    = 1'b1;
  assign ddr3_dm      = '0;
  assign ddr3_ck_p    = 1'b0;
  assign ddr3_ck_n    = 1'b1;
  assign ddr3_cke     = 1'b0;
  assign ddr3_odt     = 1'b0;
  assign ddr3_reset_n = 1'b0;
endmodule
