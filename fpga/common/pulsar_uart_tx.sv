// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_uart_tx — 8N1 transmitter, DIV clock cycles per bit.

module pulsar_uart_tx #(
    parameter int unsigned DIV = 100
) (
    input  logic       clk_i,
    input  logic       rst_i,
    input  logic       valid_i,
    input  logic [7:0] data_i,
    output logic       ready_o,
    output logic       tx_o
);
  localparam int unsigned CW = $clog2(DIV + 1);
  logic busy_q;
  logic [CW-1:0] cnt_q;
  logic [3:0] bit_q;
  logic [9:0] sh_q;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      busy_q <= 1'b0;
      sh_q   <= '1;
    end else if (!busy_q) begin
      if (valid_i) begin
        busy_q <= 1'b1;
        sh_q   <= {1'b1, data_i, 1'b0};
        cnt_q  <= CW'(DIV - 1);
        bit_q  <= 4'd0;
      end
    end else if (cnt_q != '0) begin
      cnt_q <= cnt_q - 1'b1;
    end else begin
      cnt_q <= CW'(DIV - 1);
      sh_q  <= {1'b1, sh_q[9:1]};
      bit_q <= bit_q + 4'd1;
      if (bit_q == 4'd9) busy_q <= 1'b0;
    end
  end
  assign ready_o = !busy_q;
  assign tx_o = busy_q ? sh_q[0] : 1'b1;
endmodule
