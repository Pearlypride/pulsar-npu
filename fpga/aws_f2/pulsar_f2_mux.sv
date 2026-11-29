// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_f2_mux — two AXI4 masters onto the DDR4 port: port 0 = PULSAR (through the
// upsizer), port 1 = PCIS (host writes / reads of the card memory through AppPF BAR4).
//
// Read and write channels each have an owner. Only the owner's requests are accepted;
// responses go to the owner, so IDs pass through unchanged (the PCIS IDs are 16 bits wide,
// there is no room to tag them). Ownership changes only when the owner has nothing in
// flight:
//   * the other port asks (AxVALID): a switch is requested, the owner gets no new
//     requests accepted, and the owner changes once its outstanding bursts are done
//     (bounded wait for the host: the PCIS timeout is 8 us);
//   * PCIS owns the channel, has nothing in flight and is not asking: the channel parks on
//     PULSAR, so a program always starts with PULSAR as owner (deterministic latency).
// While PULSAR runs and the host leaves BAR4 alone, the mux is a fixed register stage.
//
// PCIS requests are aligned down to 64 bytes (the shell passes the PCIe byte address in
// AxADDR[5:0] and the byte lanes in WSTRB; the DDR4 controller does not take narrow or
// unaligned bursts). Every request to the DDR is SIZE 6 (64 bytes), INCR.
// Register outputs only (state: pulsar_fifo full/empty, owners, counters).

// count_o of the internal FIFOs is not needed.
/* verilator lint_off PINCONNECTEMPTY */
module pulsar_f2_mux #(
    parameter int unsigned IDW = 16,
    parameter int unsigned AW  = 64,
    parameter int unsigned DW  = 512
) (
    input  logic                      clk_i,
    input  logic                      rst_i,
    // slaves: index 0 = PULSAR, 1 = PCIS
    input  logic [     1:0][ IDW-1:0] s_awid,
    input  logic [     1:0][  AW-1:0] s_awaddr,
    input  logic [     1:0][     7:0] s_awlen,
    input  logic [     1:0]           s_awvalid,
    output logic [     1:0]           s_awready,
    input  logic [     1:0][  DW-1:0] s_wdata,
    input  logic [     1:0][DW/8-1:0] s_wstrb,
    input  logic [     1:0]           s_wlast,
    input  logic [     1:0]           s_wvalid,
    output logic [     1:0]           s_wready,
    output logic [ IDW-1:0]           s_bid,
    output logic [     1:0]           s_bresp,
    output logic [     1:0]           s_bvalid,
    input  logic [     1:0]           s_bready,
    input  logic [     1:0][ IDW-1:0] s_arid,
    input  logic [     1:0][  AW-1:0] s_araddr,
    input  logic [     1:0][     7:0] s_arlen,
    input  logic [     1:0]           s_arvalid,
    output logic [     1:0]           s_arready,
    output logic [ IDW-1:0]           s_rid,
    output logic [  DW-1:0]           s_rdata,
    output logic [     1:0]           s_rresp,
    output logic                      s_rlast,
    output logic [     1:0]           s_rvalid,
    input  logic [     1:0]           s_rready,
    // master (DDR4)
    output logic [ IDW-1:0]           m_awid,
    output logic [  AW-1:0]           m_awaddr,
    output logic [     7:0]           m_awlen,
    output logic                      m_awvalid,
    input  logic                      m_awready,
    output logic [  DW-1:0]           m_wdata,
    output logic [DW/8-1:0]           m_wstrb,
    output logic                      m_wlast,
    output logic                      m_wvalid,
    input  logic                      m_wready,
    input  logic [ IDW-1:0]           m_bid,
    input  logic [     1:0]           m_bresp,
    input  logic                      m_bvalid,
    output logic                      m_bready,
    output logic [ IDW-1:0]           m_arid,
    output logic [  AW-1:0]           m_araddr,
    output logic [     7:0]           m_arlen,
    output logic                      m_arvalid,
    input  logic                      m_arready,
    input  logic [ IDW-1:0]           m_rid,
    input  logic [  DW-1:0]           m_rdata,
    input  logic [     1:0]           m_rresp,
    input  logic                      m_rlast,
    input  logic                      m_rvalid,
    output logic                      m_rready
);

  localparam logic [AW-1:0] Align = ~AW'(63);

  // ================================================================ read
  logic r_own_q, r_sw_q;
  logic [7:0] r_out_q;
  logic arq_full, arq_empty, rq_full, rq_empty, ar_fire, r_fire, r_done;
  logic [IDW-1:0] ar_id;
  logic [AW-1:0] ar_addr;
  logic [7:0] ar_len;

  always_comb begin
    s_arready = '0;
    s_arready[r_own_q] = !r_sw_q && !arq_full;
    ar_id = s_arid[r_own_q];
    ar_addr = r_own_q ? (s_araddr[1] & Align) : s_araddr[0];
    ar_len = s_arlen[r_own_q];
  end
  assign ar_fire = s_arvalid[r_own_q] && s_arready[r_own_q];

  pulsar_fifo #(
      .WIDTH(IDW + AW + 8),
      .DEPTH(2)
  ) u_arq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (ar_fire),
      .data_i ({ar_id, ar_addr, ar_len}),
      .full_o (arq_full),
      .pop_i  (m_arready),
      .data_o ({m_arid, m_araddr, m_arlen}),
      .empty_o(arq_empty),
      .count_o()
  );
  assign m_arvalid = !arq_empty;

  pulsar_fifo #(
      .WIDTH(IDW + DW + 2 + 1),
      .DEPTH(2)
  ) u_rq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (m_rvalid),
      .data_i ({m_rid, m_rdata, m_rresp, m_rlast}),
      .full_o (rq_full),
      .pop_i  (r_fire),
      .data_o ({s_rid, s_rdata, s_rresp, s_rlast}),
      .empty_o(rq_empty),
      .count_o()
  );
  assign m_rready = !rq_full;

  always_comb begin
    s_rvalid = '0;
    s_rvalid[r_own_q] = !rq_empty;
  end
  assign r_fire = s_rvalid[r_own_q] && s_rready[r_own_q];
  assign r_done = r_fire && s_rlast;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      r_own_q <= 1'b0;
      r_sw_q  <= 1'b0;
      r_out_q <= '0;
    end else begin
      r_out_q <= r_out_q + 8'(ar_fire) - 8'(r_done);
      if (r_out_q == '0 && r_own_q && !s_arvalid[1]) begin
        r_own_q <= 1'b0;  // park on PULSAR
        r_sw_q  <= 1'b0;
      end else if (r_sw_q && r_out_q == '0) begin
        r_own_q <= !r_own_q;
        r_sw_q  <= 1'b0;
      end else if (!r_sw_q && s_arvalid[!r_own_q]) begin
        r_sw_q <= 1'b1;
      end
    end
  end

  // ================================================================ write
  logic w_own_q, w_sw_q;
  logic [7:0] w_out_q, w_pend_q;
  logic awq_full, awq_empty, wq_full, wq_empty, bq_full, bq_empty;
  logic aw_fire, w_fire, w_done, b_fire;
  logic [IDW-1:0] aw_id;
  logic [AW-1:0] aw_addr;
  logic [7:0] aw_len;

  always_comb begin
    s_awready = '0;
    s_awready[w_own_q] = !w_sw_q && !awq_full;
    s_wready = '0;
    s_wready[w_own_q] = !wq_full && w_pend_q != '0;
    aw_id = s_awid[w_own_q];
    aw_addr = w_own_q ? (s_awaddr[1] & Align) : s_awaddr[0];
    aw_len = s_awlen[w_own_q];
  end
  assign aw_fire = s_awvalid[w_own_q] && s_awready[w_own_q];
  assign w_fire  = s_wvalid[w_own_q] && s_wready[w_own_q];
  assign w_done  = w_fire && s_wlast[w_own_q];

  pulsar_fifo #(
      .WIDTH(IDW + AW + 8),
      .DEPTH(2)
  ) u_awq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (aw_fire),
      .data_i ({aw_id, aw_addr, aw_len}),
      .full_o (awq_full),
      .pop_i  (m_awready),
      .data_o ({m_awid, m_awaddr, m_awlen}),
      .empty_o(awq_empty),
      .count_o()
  );
  assign m_awvalid = !awq_empty;

  pulsar_fifo #(
      .WIDTH(DW + DW / 8 + 1),
      .DEPTH(2)
  ) u_wq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (w_fire),
      .data_i ({s_wdata[w_own_q], s_wstrb[w_own_q], s_wlast[w_own_q]}),
      .full_o (wq_full),
      .pop_i  (m_wready),
      .data_o ({m_wdata, m_wstrb, m_wlast}),
      .empty_o(wq_empty),
      .count_o()
  );
  assign m_wvalid = !wq_empty;

  pulsar_fifo #(
      .WIDTH(IDW + 2),
      .DEPTH(2)
  ) u_bq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (m_bvalid),
      .data_i ({m_bid, m_bresp}),
      .full_o (bq_full),
      .pop_i  (b_fire),
      .data_o ({s_bid, s_bresp}),
      .empty_o(bq_empty),
      .count_o()
  );
  assign m_bready = !bq_full;

  always_comb begin
    s_bvalid = '0;
    s_bvalid[w_own_q] = !bq_empty;
  end
  assign b_fire = s_bvalid[w_own_q] && s_bready[w_own_q];

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      w_own_q  <= 1'b0;
      w_sw_q   <= 1'b0;
      w_out_q  <= '0;
      w_pend_q <= '0;
    end else begin
      w_out_q  <= w_out_q + 8'(aw_fire) - 8'(b_fire);
      w_pend_q <= w_pend_q + 8'(aw_fire) - 8'(w_done);
      if (w_out_q == '0 && w_own_q && !s_awvalid[1]) begin
        w_own_q <= 1'b0;
        w_sw_q  <= 1'b0;
      end else if (w_sw_q && w_out_q == '0) begin
        w_own_q <= !w_own_q;
        w_sw_q  <= 1'b0;
      end else if (!w_sw_q && s_awvalid[!w_own_q]) begin
        w_sw_q <= 1'b1;
      end
    end
  end

endmodule
/* verilator lint_on PINCONNECTEMPTY */
