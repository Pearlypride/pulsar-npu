// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_axi_rd_arb — shares one AXI4 read channel between two requesters
// (0: DMA, 1: instruction fetch). Fixed priority to the fetch (short, latency-
// critical bursts), locked while an AR is pending; ARID = requester index; R beats
// are routed back by RID. The DMA cannot starve: the fetch has at most one burst
// outstanding and only refills when its prefetch buffer has room.

module pulsar_axi_rd_arb #(
    parameter int unsigned AXI_ADDR_W = 32
) (
    input  logic                                  clk_i,
    input  logic                                  rst_i,
    // Requesters.
    input  logic [           1:0]                 s_ar_valid_i,
    output logic [           1:0]                 s_ar_ready_o,
    input  logic [           1:0][AXI_ADDR_W-1:0] s_ar_addr_i,
    input  logic [           1:0][           7:0] s_ar_len_i,
    output logic [           1:0]                 s_r_valid_o,
    input  logic [           1:0]                 s_r_ready_i,
    // Shared channel.
    output logic                                  m_ar_valid_o,
    input  logic                                  m_ar_ready_i,
    output logic                                  m_ar_id_o,
    output logic [AXI_ADDR_W-1:0]                 m_ar_addr_o,
    output logic [           7:0]                 m_ar_len_o,
    input  logic                                  m_r_valid_i,
    output logic                                  m_r_ready_o,
    input  logic                                  m_r_id_i
);

  logic lock_q, sel_q, sel;

  always_comb begin
    if (lock_q) sel = sel_q;
    else sel = s_ar_valid_i[1];
  end

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      lock_q <= 1'b0;
      sel_q  <= 1'b0;
    end else begin
      if (m_ar_valid_o && m_ar_ready_i) begin
        lock_q <= 1'b0;
      end else if (m_ar_valid_o) begin
        lock_q <= 1'b1;
        sel_q  <= sel;
      end
    end
  end

  assign m_ar_valid_o = s_ar_valid_i[sel];
  assign m_ar_id_o = sel;
  assign m_ar_addr_o = s_ar_addr_i[sel];
  assign m_ar_len_o = s_ar_len_i[sel];
  assign s_ar_ready_o = m_ar_ready_i ? (sel ? 2'b10 : 2'b01) : 2'b00;

  assign s_r_valid_o = m_r_valid_i ? (m_r_id_i ? 2'b10 : 2'b01) : 2'b00;
  assign m_r_ready_o = s_r_ready_i[m_r_id_i];

endmodule
