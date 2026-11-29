// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_f2_upsizer — AXI4 width converter from PULSAR's master port (NW = AXI_DATA_W bits,
// 1-bit IDs, INCR bursts of full-width beats aligned to NW/8, never crossing 4 KiB) to the
// 512-bit DDR4 port of the F2 shell (sh_ddr).
//
//   AR / AW   one wide burst per narrow burst: address aligned down to WW/8, length
//             ((lane0 + len) >> log2(R)) with lane0 = the narrow lane of the first beat
//             and R = WW / NW. A narrow burst never shares a wide beat with another burst,
//             so every narrow burst maps onto a whole wide burst.
//   R         a wide beat feeds R narrow beats (from lane0 for the first one); it is
//             popped after the last lane or at the narrow RLAST
//   W         narrow beats are packed into a wide beat (unused lanes get WSTRB = 0); the
//             wide beat is queued after the last lane or the narrow burst's last beat
//   IDs       every wide burst uses ID 0, so the DDR controller returns R / B in order
//             (AXI ordering within one ID); PULSAR's IDs come back from info FIFOs
//
// All outputs are register outputs (pulsar_fifo full/empty and state): the cycle model in
// pulsar.perf.f2 transcribes this module and is checked against it in lock-step (sim/aws_f2).

// count_o of the internal FIFOs is not needed.
/* verilator lint_off PINCONNECTEMPTY */
module pulsar_f2_upsizer #(
    parameter int unsigned NW   = 128,  // narrow data width (PULSAR AXI_DATA_W)
    parameter int unsigned WW   = 512,  // wide data width (DDR4 AXI)
    parameter int unsigned AW   = 32,   // narrow address width
    parameter int unsigned OAW  = 64,   // wide address width
    parameter int unsigned INFO = 16    // bursts in flight per direction (power of two)
) (
    input  logic            clk_i,
    input  logic            rst_i,
    // narrow slave (PULSAR's master port)
    input  logic            s_arid,
    input  logic [  AW-1:0] s_araddr,
    input  logic [     7:0] s_arlen,
    input  logic            s_arvalid,
    output logic            s_arready,
    output logic            s_rid,
    output logic [  NW-1:0] s_rdata,
    output logic [     1:0] s_rresp,
    output logic            s_rlast,
    output logic            s_rvalid,
    input  logic            s_rready,
    input  logic            s_awid,
    input  logic [  AW-1:0] s_awaddr,
    input  logic [     7:0] s_awlen,
    input  logic            s_awvalid,
    output logic            s_awready,
    input  logic [  NW-1:0] s_wdata,
    input  logic [NW/8-1:0] s_wstrb,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic            s_wlast,    // the burst length decides (PULSAR keeps them equal)
    input  logic            m_rlast,    // idem
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic            s_wvalid,
    output logic            s_wready,
    output logic            s_bid,
    output logic [     1:0] s_bresp,
    output logic            s_bvalid,
    input  logic            s_bready,
    // wide master (ID 0, SIZE log2(WW/8), INCR: tied off by the caller)
    output logic [ OAW-1:0] m_araddr,
    output logic [     7:0] m_arlen,
    output logic            m_arvalid,
    input  logic            m_arready,
    input  logic [  WW-1:0] m_rdata,
    input  logic [     1:0] m_rresp,
    input  logic            m_rvalid,
    output logic            m_rready,
    output logic [ OAW-1:0] m_awaddr,
    output logic [     7:0] m_awlen,
    output logic            m_awvalid,
    input  logic            m_awready,
    output logic [  WW-1:0] m_wdata,
    output logic [WW/8-1:0] m_wstrb,
    output logic            m_wlast,
    output logic            m_wvalid,
    input  logic            m_wready,
    input  logic [     1:0] m_bresp,
    input  logic            m_bvalid,
    output logic            m_bready
);

  localparam int unsigned R = WW / NW;
  localparam int unsigned LW = (R > 1) ? $clog2(R) : 1;
  localparam int unsigned NB = $clog2(NW / 8);  // narrow beat address bits
  localparam int unsigned WB = $clog2(WW / 8);  // wide beat address bits
  localparam logic [LW-1:0] LastLane = LW'(R - 1);

  function automatic logic [LW-1:0] lane_of(input logic [AW-1:0] a);
    return (R > 1) ? LW'(a >> NB) : '0;
  endfunction

  function automatic logic [7:0] wide_len(input logic [LW-1:0] lane0, input logic [7:0] len);
    logic [8:0] last_narrow;
    last_narrow = 9'(lane0) + 9'(len);
    return 8'(last_narrow >> (LW * (R > 1)));
  endfunction

  function automatic logic [LW-1:0] next_lane(input logic [LW-1:0] l);
    return (R > 1) ? l + 1'b1 : '0;
  endfunction

  function automatic logic [OAW-1:0] wide_addr(input logic [AW-1:0] a);
    return OAW'(a >> WB) << WB;
  endfunction

  // ================================================================ read
  logic arq_full, arq_empty, ri_full, ri_empty, rq_full, rq_empty;
  logic ri_id;
  logic [LW-1:0] ri_lane, r_lane_q, r_lane;
  logic [7:0] ri_len, r_left_q, r_left;
  logic r_act_q, ar_fire, r_fire, r_last, r_pop_wide;
  logic [WW-1:0] rq_data;

  assign ar_fire   = s_arvalid && s_arready;
  assign s_arready = !arq_full && !ri_full;

  pulsar_fifo #(
      .WIDTH(OAW + 8),
      .DEPTH(2)
  ) u_arq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (ar_fire),
      .data_i ({wide_addr(s_araddr), wide_len(lane_of(s_araddr), s_arlen)}),
      .full_o (arq_full),
      .pop_i  (m_arready),
      .data_o ({m_araddr, m_arlen}),
      .empty_o(arq_empty),
      .count_o()
  );
  assign m_arvalid = !arq_empty;

  pulsar_fifo #(
      .WIDTH(1 + LW + 8),
      .DEPTH(INFO)
  ) u_rinfo (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (ar_fire),
      .data_i ({s_arid, lane_of(s_araddr), s_arlen}),
      .full_o (ri_full),
      .pop_i  (r_fire && r_last),
      .data_o ({ri_id, ri_lane, ri_len}),
      .empty_o(ri_empty),
      .count_o()
  );

  pulsar_fifo #(
      .WIDTH(WW + 2),
      .DEPTH(2)
  ) u_rq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (m_rvalid),
      .data_i ({m_rdata, m_rresp}),
      .full_o (rq_full),
      .pop_i  (r_pop_wide),
      .data_o ({rq_data, s_rresp}),
      .empty_o(rq_empty),
      .count_o()
  );
  assign m_rready = !rq_full;

  assign r_lane = r_act_q ? r_lane_q : ri_lane;
  assign r_left = r_act_q ? r_left_q : ri_len;  // narrow beats left after this one
  assign r_last = r_left == '0;
  assign s_rvalid = !rq_empty && !ri_empty;
  assign s_rid = ri_id;
  assign s_rlast = r_last;
  assign s_rdata = rq_data[NW*r_lane+:NW];
  assign r_fire = s_rvalid && s_rready;
  assign r_pop_wide = r_fire && (r_last || r_lane == LastLane);

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      r_act_q  <= 1'b0;
      r_lane_q <= '0;
      r_left_q <= '0;
    end else if (r_fire) begin
      r_act_q  <= !r_last;
      r_lane_q <= next_lane(r_lane);
      r_left_q <= r_left - 1'b1;
    end
  end

  // ================================================================ write
  logic awq_full, awq_empty, wi_full, wi_empty, bi_full, bi_empty;
  logic wq_full, wq_empty, bq_full, bq_empty;
  logic [LW-1:0] wi_lane, w_lane_q, w_lane;
  logic [7:0] wi_len, w_left_q, w_left;
  logic w_act_q, aw_fire, w_fire, w_last, w_push_wide, b_fire;
  logic [WW-1:0] acc_data_q, w_data;
  logic [WW/8-1:0] acc_strb_q, w_strb;

  assign aw_fire   = s_awvalid && s_awready;
  assign s_awready = !awq_full && !wi_full && !bi_full;

  pulsar_fifo #(
      .WIDTH(OAW + 8),
      .DEPTH(2)
  ) u_awq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (aw_fire),
      .data_i ({wide_addr(s_awaddr), wide_len(lane_of(s_awaddr), s_awlen)}),
      .full_o (awq_full),
      .pop_i  (m_awready),
      .data_o ({m_awaddr, m_awlen}),
      .empty_o(awq_empty),
      .count_o()
  );
  assign m_awvalid = !awq_empty;

  pulsar_fifo #(
      .WIDTH(LW + 8),
      .DEPTH(INFO)
  ) u_winfo (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (aw_fire),
      .data_i ({lane_of(s_awaddr), s_awlen}),
      .full_o (wi_full),
      .pop_i  (w_fire && w_last),
      .data_o ({wi_lane, wi_len}),
      .empty_o(wi_empty),
      .count_o()
  );

  pulsar_fifo #(
      .WIDTH(1),
      .DEPTH(INFO)
  ) u_bid (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (aw_fire),
      .data_i (s_awid),
      .full_o (bi_full),
      .pop_i  (b_fire),
      .data_o (s_bid),
      .empty_o(bi_empty),
      .count_o()
  );

  assign w_lane = w_act_q ? w_lane_q : wi_lane;
  assign w_left = w_act_q ? w_left_q : wi_len;
  assign w_last = w_left == '0;
  assign s_wready = !wq_full && !wi_empty;
  assign w_fire = s_wvalid && s_wready;
  assign w_push_wide = w_fire && (w_last || w_lane == LastLane);

  always_comb begin
    w_data = acc_data_q;
    w_strb = acc_strb_q;
    w_data[NW*w_lane+:NW] = s_wdata;
    w_strb[NW/8*w_lane+:NW/8] = s_wstrb;
  end

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      w_act_q <= 1'b0;
      w_lane_q <= '0;
      w_left_q <= '0;
      acc_strb_q <= '0;
    end else if (w_fire) begin
      w_act_q <= !w_last;
      w_lane_q <= next_lane(w_lane);
      w_left_q <= w_left - 1'b1;
      acc_strb_q <= w_push_wide ? '0 : w_strb;
    end
  end

  always_ff @(posedge clk_i) begin
    if (w_fire) acc_data_q <= w_data;
  end

  pulsar_fifo #(
      .WIDTH(WW + WW / 8 + 1),
      .DEPTH(2)
  ) u_wq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (w_push_wide),
      .data_i ({w_data, w_strb, w_last}),
      .full_o (wq_full),
      .pop_i  (m_wready),
      .data_o ({m_wdata, m_wstrb, m_wlast}),
      .empty_o(wq_empty),
      .count_o()
  );
  assign m_wvalid = !wq_empty;

  pulsar_fifo #(
      .WIDTH(2),
      .DEPTH(2)
  ) u_bq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (m_bvalid),
      .data_i (m_bresp),
      .full_o (bq_full),
      .pop_i  (b_fire),
      .data_o (s_bresp),
      .empty_o(bq_empty),
      .count_o()
  );
  assign m_bready = !bq_full;
  assign s_bvalid = !bq_empty && !bi_empty;
  assign b_fire   = s_bvalid && s_bready;

endmodule
/* verilator lint_on PINCONNECTEMPTY */
