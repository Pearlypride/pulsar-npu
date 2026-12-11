// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_f2_sram — on-chip memory of the F2 CL (stage 14, ADR-0028): an AXI4 slave of
// 2**AW beats of 64 bytes in UltraRAM, on clk_main_a0 like everything else in the CL. It
// takes the place of sh_ddr behind PULSAR's memory path (pulsar_f2_path, second pipe) when
// the CL register MEM_SEL selects it; the DDR4 controller then sees no transaction at all.
//
// Timing contract: exactly pulsar.perf.axi_mem.DetAxiMem with the ideal timing
//     MemTiming(rd_latency = RD_LAT, rd_gap = 1, wr_gap = 1, b_latency = B_LAT)
// (pulsar.perf.f2.F2_SRAM), with no state that outlives a request and no second clock:
//   * AR / AW are accepted in every cycle (while the request queues are not full, which
//     PULSAR's path cannot make them: at most 16 bursts per direction are in flight;
//     q_full_o is a sticky flag for the case it ever happens);
//   * the first R beat of a burst accepted at edge c is valid in cycle c + RD_LAT, the
//     following beats in every cycle the master takes one; bursts are served in order;
//   * W beats are accepted in every cycle once their AW was accepted;
//   * BVALID rises B_LAT cycles after the last W beat of a burst (the AWLEN-th, WLAST is
//     not looked at); responses in AW order.
// sim/aws_f2/test_f2_sram.py runs it in lock-step with that model.
//
// How the read side keeps the contract: a fetch engine reads the array ahead of time, one
// beat per cycle, into an output FIFO (credits = free FIFO slots); a beat is offered only
// when its burst is RD_LAT cycles old (a delay line of the AR handshakes). The array's
// read pipeline is 3 + RPIPE register stages (address, address, array, RPIPE outputs:
// room for the UltraRAM output and cascade registers), so data is in the FIFO 7 + RPIPE
// cycles after AR at the earliest: RD_LAT >= RPIPE + 6 keeps the delay line the only thing
// that decides when a beat is valid.
//
// Address: bits [6 +: AW] of the byte address (the memory repeats above 2**AW * 64 bytes;
// bursts wrap inside it). SIZE is 6 and BURST INCR, as on the sh_ddr port.

// count_o of the internal FIFOs is not needed.
/* verilator lint_off PINCONNECTEMPTY */
module pulsar_f2_sram #(
    parameter int unsigned IDW    = 16,
    parameter int unsigned AW     = 14,  // 2**AW beats of 64 bytes (14: 1 MiB, 32 UltraRAM)
    parameter int unsigned RD_LAT = 10,
    parameter int unsigned B_LAT  = 4,
    parameter int unsigned RPIPE  = 3,
    parameter int unsigned QDEPTH = 32,  // AR / AW / B-ID queues
    parameter int unsigned ODEPTH = 16   // read-data FIFO
) (
    input  logic           clk_i,
    input  logic           rst_i,
    input  logic [IDW-1:0] s_awid,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [   63:0] s_awaddr,
    input  logic           s_wlast,
    input  logic [   63:0] s_araddr,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic [    7:0] s_awlen,
    input  logic           s_awvalid,
    output logic           s_awready,
    input  logic [  511:0] s_wdata,
    input  logic [   63:0] s_wstrb,
    input  logic           s_wvalid,
    output logic           s_wready,
    output logic [IDW-1:0] s_bid,
    output logic [    1:0] s_bresp,
    output logic           s_bvalid,
    input  logic           s_bready,
    input  logic [IDW-1:0] s_arid,
    input  logic [    7:0] s_arlen,
    input  logic           s_arvalid,
    output logic           s_arready,
    output logic [IDW-1:0] s_rid,
    output logic [  511:0] s_rdata,
    output logic [    1:0] s_rresp,
    output logic           s_rlast,
    output logic           s_rvalid,
    input  logic           s_rready,
    output logic           q_full_o    // sticky: a request met a full queue (never expected)
);

  localparam int unsigned DW = 512;
  localparam int unsigned NS = 3 + RPIPE;  // register stages from the issue to the FIFO push
  localparam int unsigned CW = $clog2(ODEPTH + 1);
  localparam int unsigned EW = $clog2(QDEPTH + 2);

  if (RD_LAT < RPIPE + 6) begin : g_bad_rd_lat
    $error("pulsar_f2_sram: RD_LAT must be at least RPIPE + 6");
  end
  if (ODEPTH < RPIPE + 6 || B_LAT < 3 || RPIPE < 1) begin : g_bad_params
    $error("pulsar_f2_sram: need ODEPTH >= RPIPE + 6, B_LAT >= 3, RPIPE >= 1");
  end

  // ================================================================ the array
  // Simple dual port, byte write enables, registered read: the form Vivado maps to
  // UltraRAM (ram_style); the RPIPE registers behind it become its output / cascade stages.
  (* ram_style = "ultra" *)logic [  DW-1:0] mem  [2**AW];
  logic            we_q;
  logic [  AW-1:0] wa_q;
  logic [  DW-1:0] wd_q;
  logic [DW/8-1:0] ws_q;
  logic [AW-1:0] ra_q, ra2_q;
  logic [DW-1:0] rd_q;
  logic [DW-1:0] rp_q [RPIPE];

  always_ff @(posedge clk_i) begin
    if (we_q) begin
      for (int b = 0; b < int'(DW / 8); b++) begin
        if (ws_q[b]) mem[wa_q][8*b+:8] <= wd_q[8*b+:8];
      end
    end
  end

  always_ff @(posedge clk_i) begin
    ra2_q   <= ra_q;
    rd_q    <= mem[ra2_q];
    rp_q[0] <= rd_q;
    for (int i = 1; i < int'(RPIPE); i++) rp_q[i] <= rp_q[i-1];
  end

  // ================================================================ read
  logic ar_full, ar_empty, ar_fire, take, issue;
  logic [IDW-1:0] arq_id;
  logic [AW-1:0] arq_addr;
  logic [7:0] arq_len;

  assign s_arready = !ar_full;
  assign ar_fire   = s_arvalid && !ar_full;

  pulsar_fifo #(
      .WIDTH(IDW + AW + 8),
      .DEPTH(QDEPTH)
  ) u_arq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (s_arvalid),
      .data_i ({s_arid, s_araddr[6+:AW], s_arlen}),
      .full_o (ar_full),
      .pop_i  (take),
      .data_o ({arq_id, arq_addr, arq_len}),
      .empty_o(ar_empty),
      .count_o()
  );

  // Fetch engine: the burst being read from the array, one beat per cycle while there is
  // a credit; the next burst is taken in the cycle the last beat of this one is issued.
  logic cur_v_q;
  logic [IDW-1:0] cur_id_q;
  logic [AW-1:0] cur_addr_q;
  logic [7:0] cur_left_q;
  logic [CW-1:0] credit_q;
  logic [NS-1:0] sv_q;  // valid of the pipeline stages
  logic [NS-1:0] sl_q;  // last beat of its burst
  logic [IDW-1:0] sid_q[NS];
  logic o_full, o_empty, o_last, r_fire;

  assign issue = cur_v_q && credit_q != '0;
  assign take  = !ar_empty && (!cur_v_q || (issue && cur_left_q == '0));

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      cur_v_q  <= 1'b0;
      credit_q <= CW'(ODEPTH);
      sv_q     <= '0;
    end else begin
      if (take) cur_v_q <= 1'b1;
      else if (issue && cur_left_q == '0) cur_v_q <= 1'b0;
      credit_q <= credit_q - CW'(issue) + CW'(r_fire);
      sv_q     <= {sv_q[NS-2:0], issue};
    end
  end

  always_ff @(posedge clk_i) begin
    if (take) begin
      cur_id_q   <= arq_id;
      cur_addr_q <= arq_addr;
      cur_left_q <= arq_len;
    end else if (issue) begin
      cur_addr_q <= cur_addr_q + 1'b1;
      cur_left_q <= cur_left_q - 1'b1;
    end
    ra_q     <= cur_addr_q;
    sl_q     <= {sl_q[NS-2:0], cur_left_q == '0};
    sid_q[0] <= cur_id_q;
    for (int i = 1; i < int'(NS); i++) sid_q[i] <= sid_q[i-1];
  end

  pulsar_fifo #(
      .WIDTH(IDW + DW + 1),
      .DEPTH(ODEPTH)
  ) u_oq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (sv_q[NS-1]),
      .data_i ({sid_q[NS-1], rp_q[RPIPE-1], sl_q[NS-1]}),
      .full_o (o_full),
      .pop_i  (r_fire),
      .data_o ({s_rid, s_rdata, o_last}),
      .empty_o(o_empty),
      .count_o()
  );

  // A burst may show its first beat RD_LAT cycles after its AR: the handshakes go down a
  // delay line and are counted at its end; the first beat of a burst takes one count.
  logic [RD_LAT-2:0] ep_q;
  logic [EW-1:0] elig_q;
  logic mid_q;  // inside a burst (its first beat has been taken)

  assign s_rvalid = !o_empty && (mid_q || elig_q != '0);
  assign s_rlast  = o_last;
  assign s_rresp  = 2'b00;
  assign r_fire   = s_rvalid && s_rready;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      ep_q   <= '0;
      elig_q <= '0;
      mid_q  <= 1'b0;
    end else begin
      ep_q   <= {ep_q[RD_LAT-3:0], ar_fire};
      elig_q <= elig_q + EW'(ep_q[RD_LAT-2]) - EW'(r_fire && !mid_q);
      if (r_fire) mid_q <= !o_last;
    end
  end

  // ================================================================ write
  logic aw_full, aw_empty, w_fire, w_done, bid_full, bid_empty;
  logic [IDW-1:0] awq_id;
  logic [ AW-1:0] awq_addr;
  logic [7:0] awq_len, woff_q;

  assign s_awready = !aw_full;
  assign s_wready  = !aw_empty && !bid_full;
  assign w_fire    = s_wvalid && s_wready;
  assign w_done    = w_fire && woff_q == awq_len;

  pulsar_fifo #(
      .WIDTH(IDW + AW + 8),
      .DEPTH(QDEPTH)
  ) u_awq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (s_awvalid),
      .data_i ({s_awid, s_awaddr[6+:AW], s_awlen}),
      .full_o (aw_full),
      .pop_i  (w_done),
      .data_o ({awq_id, awq_addr, awq_len}),
      .empty_o(aw_empty),
      .count_o()
  );

  logic we1_q;
  logic [AW-1:0] wa1_q;
  logic [DW-1:0] wd1_q;
  logic [DW/8-1:0] ws1_q;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      woff_q <= '0;
      we1_q  <= 1'b0;
      we_q   <= 1'b0;
    end else begin
      if (w_done) woff_q <= '0;
      else if (w_fire) woff_q <= woff_q + 1'b1;
      we1_q <= w_fire;
      we_q  <= we1_q;
    end
  end

  always_ff @(posedge clk_i) begin
    wa1_q <= awq_addr + AW'(woff_q);
    wd1_q <= s_wdata;
    ws1_q <= s_wstrb;
    wa_q  <= wa1_q;
    wd_q  <= wd1_q;
    ws_q  <= ws1_q;
  end

  // Responses: in AW order, B_LAT cycles after the last W beat.
  pulsar_fifo #(
      .WIDTH(IDW),
      .DEPTH(QDEPTH)
  ) u_bid (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (w_done),
      .data_i (awq_id),
      .full_o (bid_full),
      .pop_i  (s_bvalid && s_bready),
      .data_o (s_bid),
      .empty_o(bid_empty),
      .count_o()
  );

  logic [B_LAT-2:0] bp_q;
  logic [EW-1:0] bcnt_q;

  assign s_bvalid = bcnt_q != '0 && !bid_empty;
  assign s_bresp  = 2'b00;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      bp_q   <= '0;
      bcnt_q <= '0;
    end else begin
      bp_q   <= {bp_q[B_LAT-3:0], w_done};
      bcnt_q <= bcnt_q + EW'(bp_q[B_LAT-2]) - EW'(s_bvalid && s_bready);
    end
  end

  // ================================================================ never expected
  logic unused_ofull;
  assign unused_ofull = o_full;  // the credits keep the FIFO from overflowing

  always_ff @(posedge clk_i) begin
    if (rst_i) q_full_o <= 1'b0;
    else if ((s_arvalid && ar_full) || (s_awvalid && aw_full)) q_full_o <= 1'b1;
  end

endmodule
/* verilator lint_on PINCONNECTEMPTY */
