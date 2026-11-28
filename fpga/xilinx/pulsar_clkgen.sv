// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_clkgen (Xilinx 7-series) — PLLE2_BASE: VCO = IN_MHZ * MULT, out = VCO / DIV.
// Vendor primitive: lives in fpga/xilinx (ADR-0002); fpga/sim has a model for Verilator.

module pulsar_clkgen #(
    parameter real IN_PERIOD_NS = 20.0,  // 50 MHz board oscillator
    parameter int MULT = 20,  // VCO 1000 MHz
    parameter int DIV = 10  // 100 MHz
) (
    input  logic clk_in_i,
    output logic clk_o,
    output logic locked_o
);
  logic clk_fb, clk_fb_buf, clk_raw;
  PLLE2_BASE #(
      .CLKIN1_PERIOD (IN_PERIOD_NS),
      .CLKFBOUT_MULT (MULT),
      .CLKOUT0_DIVIDE(DIV),
      .DIVCLK_DIVIDE (1)
  ) u_pll (
      .CLKIN1  (clk_in_i),
      .CLKFBIN (clk_fb_buf),
      .CLKFBOUT(clk_fb),
      .CLKOUT0 (clk_raw),
      .CLKOUT1 (),
      .CLKOUT2 (),
      .CLKOUT3 (),
      .CLKOUT4 (),
      .CLKOUT5 (),
      .LOCKED  (locked_o),
      .PWRDWN  (1'b0),
      .RST     (1'b0)
  );
  BUFG u_fb (
      .I(clk_fb),
      .O(clk_fb_buf)
  );
  BUFG u_out (
      .I(clk_raw),
      .O(clk_o)
  );
endmodule
