// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_uart_rx — 8N1 receiver, DIV clock cycles per bit, 2-FF input synchronizer,
// samples in the middle of each bit. Emits one-cycle valid with the byte.

module pulsar_uart_rx #(
    parameter int unsigned DIV = 100
) (
    input  logic       clk_i,
    input  logic       rst_i,
    input  logic       rx_i,
    output logic       valid_o,
    output logic [7:0] data_o
);
  localparam int unsigned CW = $clog2(DIV + 1);
  logic [1:0] sync_q;
  logic busy_q;
  logic [CW-1:0] cnt_q;
  logic [3:0] bit_q;
  logic [7:0] sh_q;
  logic valid_q;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      sync_q  <= 2'b11;
      busy_q  <= 1'b0;
      valid_q <= 1'b0;
    end else begin
      sync_q  <= {sync_q[0], rx_i};
      valid_q <= 1'b0;
      if (!busy_q) begin
        if (!sync_q[1]) begin  // start bit edge
          busy_q <= 1'b1;
          cnt_q  <= CW'(DIV / 2);
          bit_q  <= 4'd0;
        end
      end else if (cnt_q != '0) begin
        cnt_q <= cnt_q - 1'b1;
      end else begin
        cnt_q <= CW'(DIV - 1);
        bit_q <= bit_q + 4'd1;
        if (bit_q == 4'd0) begin
          if (sync_q[1]) busy_q <= 1'b0;  // false start
        end else if (bit_q <= 4'd8) begin
          sh_q <= {sync_q[1], sh_q[7:1]};
        end else begin
          busy_q  <= 1'b0;  // stop bit
          valid_q <= sync_q[1];
        end
      end
    end
  end
  assign valid_o = valid_q;
  assign data_o  = sh_q;
endmodule
