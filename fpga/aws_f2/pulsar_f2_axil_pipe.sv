// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_f2_axil_pipe — STAGES registered stages on a 32-bit AXI-Lite link (each channel a
// 2-entry pulsar_fifo per stage), for the OCL port's SLR crossing.

// count_o of the internal FIFOs is not needed.
/* verilator lint_off PINCONNECTEMPTY */
module pulsar_f2_axil_pipe #(
    parameter int unsigned STAGES = 2
) (
    input  logic        clk_i,
    input  logic        rst_i,
    input  logic [31:0] s_awaddr,
    input  logic        s_awvalid,
    output logic        s_awready,
    input  logic [31:0] s_wdata,
    input  logic [ 3:0] s_wstrb,
    input  logic        s_wvalid,
    output logic        s_wready,
    output logic [ 1:0] s_bresp,
    output logic        s_bvalid,
    input  logic        s_bready,
    input  logic [31:0] s_araddr,
    input  logic        s_arvalid,
    output logic        s_arready,
    output logic [31:0] s_rdata,
    output logic [ 1:0] s_rresp,
    output logic        s_rvalid,
    input  logic        s_rready,
    output logic [31:0] m_awaddr,
    output logic        m_awvalid,
    input  logic        m_awready,
    output logic [31:0] m_wdata,
    output logic [ 3:0] m_wstrb,
    output logic        m_wvalid,
    input  logic        m_wready,
    input  logic [ 1:0] m_bresp,
    input  logic        m_bvalid,
    output logic        m_bready,
    output logic [31:0] m_araddr,
    output logic        m_arvalid,
    input  logic        m_arready,
    input  logic [31:0] m_rdata,
    input  logic [ 1:0] m_rresp,
    input  logic        m_rvalid,
    output logic        m_rready
);

  // Index k = the link after k stages (0 = slave side, STAGES = master side).
  logic [STAGES:0][31:0] aw_d, ar_d;
  logic [STAGES:0][35:0] w_d;
  logic [STAGES:0][ 1:0] b_d;
  logic [STAGES:0][33:0] r_d;
  logic [STAGES:0] aw_v, aw_r, w_v, w_r, b_v, b_r, ar_v, ar_r, r_v, r_r;

  assign aw_d[0] = s_awaddr;
  assign aw_v[0] = s_awvalid;
  assign s_awready = aw_r[0];
  assign w_d[0] = {s_wdata, s_wstrb};
  assign w_v[0] = s_wvalid;
  assign s_wready = w_r[0];
  assign {s_bresp} = b_d[0];
  assign s_bvalid = b_v[0];
  assign b_r[0] = s_bready;
  assign ar_d[0] = s_araddr;
  assign ar_v[0] = s_arvalid;
  assign s_arready = ar_r[0];
  assign {s_rdata, s_rresp} = r_d[0];
  assign s_rvalid = r_v[0];
  assign r_r[0] = s_rready;

  assign m_awaddr = aw_d[STAGES];
  assign m_awvalid = aw_v[STAGES];
  assign aw_r[STAGES] = m_awready;
  assign {m_wdata, m_wstrb} = w_d[STAGES];
  assign m_wvalid = w_v[STAGES];
  assign w_r[STAGES] = m_wready;
  assign b_d[STAGES] = m_bresp;
  assign b_v[STAGES] = m_bvalid;
  assign m_bready = b_r[STAGES];
  assign m_araddr = ar_d[STAGES];
  assign m_arvalid = ar_v[STAGES];
  assign ar_r[STAGES] = m_arready;
  assign r_d[STAGES] = {m_rdata, m_rresp};
  assign r_v[STAGES] = m_rvalid;
  assign m_rready = r_r[STAGES];

  for (genvar k = 0; k < STAGES; k++) begin : g_stage
    logic aw_full, aw_empty, w_full, w_empty, b_full, b_empty;
    logic ar_full, ar_empty, r_full, r_empty;
    // request channels: link k -> link k+1
    pulsar_fifo #(
        .WIDTH(32),
        .DEPTH(2)
    ) u_aw (
        .clk_i,
        .rst_i,
        .flush_i(1'b0),
        .push_i (aw_v[k]),
        .data_i (aw_d[k]),
        .full_o (aw_full),
        .pop_i  (aw_r[k+1]),
        .data_o (aw_d[k+1]),
        .empty_o(aw_empty),
        .count_o()
    );
    assign aw_r[k]   = !aw_full;
    assign aw_v[k+1] = !aw_empty;
    pulsar_fifo #(
        .WIDTH(36),
        .DEPTH(2)
    ) u_w (
        .clk_i,
        .rst_i,
        .flush_i(1'b0),
        .push_i (w_v[k]),
        .data_i (w_d[k]),
        .full_o (w_full),
        .pop_i  (w_r[k+1]),
        .data_o (w_d[k+1]),
        .empty_o(w_empty),
        .count_o()
    );
    assign w_r[k]   = !w_full;
    assign w_v[k+1] = !w_empty;
    pulsar_fifo #(
        .WIDTH(32),
        .DEPTH(2)
    ) u_ar (
        .clk_i,
        .rst_i,
        .flush_i(1'b0),
        .push_i (ar_v[k]),
        .data_i (ar_d[k]),
        .full_o (ar_full),
        .pop_i  (ar_r[k+1]),
        .data_o (ar_d[k+1]),
        .empty_o(ar_empty),
        .count_o()
    );
    assign ar_r[k]   = !ar_full;
    assign ar_v[k+1] = !ar_empty;
    // response channels: link k+1 -> link k
    pulsar_fifo #(
        .WIDTH(2),
        .DEPTH(2)
    ) u_b (
        .clk_i,
        .rst_i,
        .flush_i(1'b0),
        .push_i (b_v[k+1]),
        .data_i (b_d[k+1]),
        .full_o (b_full),
        .pop_i  (b_r[k]),
        .data_o (b_d[k]),
        .empty_o(b_empty),
        .count_o()
    );
    assign b_r[k+1] = !b_full;
    assign b_v[k]   = !b_empty;
    pulsar_fifo #(
        .WIDTH(34),
        .DEPTH(2)
    ) u_r (
        .clk_i,
        .rst_i,
        .flush_i(1'b0),
        .push_i (r_v[k+1]),
        .data_i (r_d[k+1]),
        .full_o (r_full),
        .pop_i  (r_r[k]),
        .data_o (r_d[k]),
        .empty_o(r_empty),
        .count_o()
    );
    assign r_r[k+1] = !r_full;
    assign r_v[k]   = !r_empty;
  end

endmodule
/* verilator lint_on PINCONNECTEMPTY */
