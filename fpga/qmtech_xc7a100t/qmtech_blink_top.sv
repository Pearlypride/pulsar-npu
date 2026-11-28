// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// qmtech_blink_top — bring-up steps 1 and 2 on the QMTECH XC7A100T board, without the
// PLL or PULSAR: LED T23 blinks at ~1.5 Hz from the 50 MHz oscillator, LED R23 lights
// while key SW2 (P4) is pressed, and every byte received on UART (U2 pin 8) is sent
// back unchanged (U2 pin 7) through the same UART modules as the full design.

module qmtech_blink_top #(
    parameter int unsigned CLK_HZ = 50000000,
    parameter int unsigned BAUD   = 115200
) (
    input  logic       sys_clk_i,
    input  logic       key_n_i,
    output logic [1:0] led_n_o,
    input  logic       uart_rx_i,
    output logic       uart_tx_o
);
  localparam int unsigned Div = (CLK_HZ + BAUD / 2) / BAUD;

  // FPGA power-up value (no reset pin is needed for this test design).
  /* verilator lint_off PROCASSINIT */
  logic [7:0] por_q = '0;
  /* verilator lint_on PROCASSINIT */
  logic rst;
  always_ff @(posedge sys_clk_i) if (!por_q[7]) por_q <= por_q + 8'd1;
  assign rst = !por_q[7];

  logic [24:0] cnt_q;
  logic [ 1:0] key_q;
  always_ff @(posedge sys_clk_i) begin
    cnt_q <= rst ? '0 : cnt_q + 25'd1;
    key_q <= {key_q[0], key_n_i};
  end
  assign led_n_o[0] = cnt_q[24];
  assign led_n_o[1] = key_q[1];  // pressed key (0) lights the LED

  logic rx_valid, tx_ready;
  logic [7:0] rx_data;
  pulsar_uart_rx #(
      .DIV(Div)
  ) u_rx (
      .clk_i  (sys_clk_i),
      .rst_i  (rst),
      .rx_i   (uart_rx_i),
      .valid_o(rx_valid),
      .data_o (rx_data)
  );
  pulsar_uart_tx #(
      .DIV(Div)
  ) u_tx (
      .clk_i  (sys_clk_i),
      .rst_i  (rst),
      .valid_i(rx_valid),
      .data_i (rx_data),
      .ready_o(tx_ready),
      .tx_o   (uart_tx_o)
  );
  logic unused_ok;
  assign unused_ok = tx_ready;
endmodule
