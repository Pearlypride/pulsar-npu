// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_f2_memsel — which memory serves the F2 CL's memory path (stage 14, ADR-0028):
// port 0 the DDR4 behind sh_ddr, port 1 the on-chip memory (pulsar_f2_sram). A
// combinational 1:2 switch behind the path's pipeline stage, so both memories see the
// same path (pulsar.perf.f2.F2Path is the model of either; only the memory's timing
// differs) and the memory that is not selected sees no VALID at all. Only the handshakes
// and the response channels pass through here: address, write data and IDs are wired to
// both memories outside.
//
// The selection is static while anything is in flight: the host writes its request
// (sel_req_i, CL register MEM_SEL), and it takes effect in a cycle in which PULSAR is
// idle, no burst is outstanding at the switch and none is offered. The host reads the
// effective value back (sel_o) before it uses the memory.

module pulsar_f2_memsel #(
    parameter int unsigned IDW = 16,
    parameter int unsigned DW  = 512
) (
    input  logic                    clk_i,
    input  logic                    rst_i,
    input  logic                    sel_req_i,
    input  logic                    busy_i,     // PULSAR runs a program
    output logic                    sel_o,
    // slave side (the path's pipeline stage)
    input  logic                    s_awvalid,
    output logic                    s_awready,
    input  logic                    s_wvalid,
    output logic                    s_wready,
    output logic [IDW-1:0]          s_bid,
    output logic [    1:0]          s_bresp,
    output logic                    s_bvalid,
    input  logic                    s_bready,
    input  logic                    s_arvalid,
    output logic                    s_arready,
    output logic [IDW-1:0]          s_rid,
    output logic [ DW-1:0]          s_rdata,
    output logic [    1:0]          s_rresp,
    output logic                    s_rlast,
    output logic                    s_rvalid,
    input  logic                    s_rready,
    // master side: [0] DDR4, [1] on-chip memory
    output logic [    1:0]          m_awvalid,
    input  logic [    1:0]          m_awready,
    output logic [    1:0]          m_wvalid,
    input  logic [    1:0]          m_wready,
    input  logic [    1:0][IDW-1:0] m_bid,
    input  logic [    1:0][    1:0] m_bresp,
    input  logic [    1:0]          m_bvalid,
    output logic [    1:0]          m_bready,
    output logic [    1:0]          m_arvalid,
    input  logic [    1:0]          m_arready,
    input  logic [    1:0][IDW-1:0] m_rid,
    input  logic [    1:0][ DW-1:0] m_rdata,
    input  logic [    1:0][    1:0] m_rresp,
    input  logic [    1:0]          m_rlast,
    input  logic [    1:0]          m_rvalid,
    output logic [    1:0]          m_rready
);

  logic sel_q;
  logic [7:0] rd_out_q, wr_out_q;

  assign sel_o = sel_q;

  always_comb begin
    m_awvalid        = '0;
    m_wvalid         = '0;
    m_arvalid        = '0;
    m_bready         = '0;
    m_rready         = '0;
    m_awvalid[sel_q] = s_awvalid;
    m_wvalid[sel_q]  = s_wvalid;
    m_arvalid[sel_q] = s_arvalid;
    m_bready[sel_q]  = s_bready;
    m_rready[sel_q]  = s_rready;
  end

  assign s_awready = m_awready[sel_q];
  assign s_wready  = m_wready[sel_q];
  assign s_arready = m_arready[sel_q];
  assign s_bid     = m_bid[sel_q];
  assign s_bresp   = m_bresp[sel_q];
  assign s_bvalid  = m_bvalid[sel_q];
  assign s_rid     = m_rid[sel_q];
  assign s_rdata   = m_rdata[sel_q];
  assign s_rresp   = m_rresp[sel_q];
  assign s_rlast   = m_rlast[sel_q];
  assign s_rvalid  = m_rvalid[sel_q];

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      sel_q    <= 1'b0;
      rd_out_q <= '0;
      wr_out_q <= '0;
    end else begin
      rd_out_q <= rd_out_q + 8'(s_arvalid && s_arready) - 8'(s_rvalid && s_rready && s_rlast);
      wr_out_q <= wr_out_q + 8'(s_awvalid && s_awready) - 8'(s_bvalid && s_bready);
      if (!busy_i && rd_out_q == '0 && wr_out_q == '0 && !s_arvalid && !s_awvalid && !s_wvalid)
        sel_q <= sel_req_i;
    end
  end

endmodule
