// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_fetch — instruction prefetch, decode and in-order dispatch (ADR-0006).
//
// Prefetch: bursts of up to FETCH_BURST 128-bit instructions (never crossing 4 KiB)
// into a PF_DEPTH-entry buffer, refilled whenever FETCH_BURST entries are free; the
// read arbiter gives the fetch priority over the DMA (ADR-0009).
// Dispatch: the buffer head goes to the DMA queue (LOAD, STORE, SYNC.queue=0) or the
// compute queue (GEMM, CONV, ACT, SYNC.queue=1); NOP is dropped. END stops prefetching,
// discards what was prefetched after it, and raises done once both queues are empty
// and both engines idle. An unknown opcode ends the program with error instead.
//
// The program address must be 16-byte aligned; up to FETCH_BURST-1 instructions after
// END are read (and ignored), so that memory must be readable.
// AXI_DATA_W < 128: an instruction takes several beats. AXI_DATA_W > 128 (N = 32 and up, the
// F2 port; the program address must then be aligned to AXI_DATA_W/8): a beat carries
// Ipb = AXI_DATA_W/128 instructions; it is held in an unpack register and pushed into the
// prefetch buffer one instruction per cycle, R is not accepted meanwhile.

module pulsar_fetch #(
    parameter int unsigned AXI_DATA_W = 128,
    parameter int unsigned AXI_ADDR_W = 32,
    parameter int unsigned FETCH_BURST = 8,
    parameter int unsigned PF_DEPTH = 32
) (
    input logic clk_i,
    input logic rst_i,
    input logic start_i,
    input logic [31:0] prog_addr_i,
    output logic busy_o,
    output logic done_o,  // pulse
    output logic error_o,  // pulse
    output logic insn_o,  // pulse per dispatched instruction
    // AXI read (through the arbiter).
    output logic ar_valid_o,
    input logic ar_ready_i,
    output logic [AXI_ADDR_W-1:0] ar_addr_o,
    output logic [7:0] ar_len_o,
    input logic r_valid_i,
    output logic r_ready_o,
    input logic [AXI_DATA_W-1:0] r_data_i,
    // Queues.
    output logic [pulsar_isa_pkg::InsnW-1:0] insn_data_o,
    output logic dma_push_o,
    input logic dma_full_i,
    output logic cmp_push_o,
    input logic cmp_full_i,
    input logic all_idle_i  // both queues empty and both engines idle
);


  localparam int unsigned Beats = (AXI_DATA_W < pulsar_isa_pkg::InsnW) ?
      pulsar_isa_pkg::InsnW / AXI_DATA_W : 1;
  localparam int unsigned Ipb = (AXI_DATA_W > pulsar_isa_pkg::InsnW) ?
      AXI_DATA_W / pulsar_isa_pkg::InsnW : 1;
  localparam int unsigned LW = $clog2(Ipb + 1);
  localparam int unsigned BW = (Beats > 1) ? $clog2(Beats) : 1;
  localparam int unsigned KW = $clog2(FETCH_BURST + 1);

  logic run_q, end_q, err_q, out_q;
  logic [31:0] pc_q;
  logic [pulsar_isa_pkg::InsnW-1:0] word_q;
  logic [BW-1:0] beat_q;
  logic [KW-1:0] k_q, got_q;

  // Instructions to the 4 KiB boundary (pc is 16-byte aligned).
  logic [8:0] to_4k;
  logic [KW-1:0] k_next;
  assign to_4k  = 9'((13'd4096 - {1'b0, pc_q[11:0]}) >> 4);
  assign k_next = (to_4k < 9'(FETCH_BURST)) ? KW'(to_4k) : KW'(FETCH_BURST);

  // Prefetch buffer.
  logic pf_push, pf_pop, pf_full, pf_empty, pf_flush;
  logic [pulsar_isa_pkg::InsnW-1:0] head;
  logic [$clog2(PF_DEPTH):0] pf_cnt;

  logic ar_fire, r_fire, insn_done;
  assign ar_valid_o = run_q && !end_q && !out_q && 32'(pf_cnt) + FETCH_BURST <= PF_DEPTH;
  assign ar_fire = ar_valid_o && ar_ready_i;
  // Wide port: unpack register (Ipb > 1 only; left_q stays 0 otherwise).
  logic [LW-1:0] left_q;
  logic [pulsar_isa_pkg::InsnW-1:0] pf_data;
  assign r_ready_o = out_q && left_q == '0;
  assign r_fire = r_valid_i && r_ready_o;
  if (Ipb > 1) begin : g_wide
    logic [AXI_DATA_W-1:0] wide_q;
    always_ff @(posedge clk_i) begin
      if (rst_i) left_q <= '0;
      else if (r_fire) left_q <= LW'(Ipb - 1);
      else if (left_q != '0) left_q <= left_q - 1'b1;
      if (r_fire) wide_q <= r_data_i;
    end
    assign insn_done = r_fire || left_q != '0;
    assign pf_data = r_fire ? r_data_i[pulsar_isa_pkg::InsnW-1:0] :
        wide_q[pulsar_isa_pkg::InsnW*(Ipb-32'(left_q))+:pulsar_isa_pkg::InsnW];
  end else begin : g_narrow
    assign insn_done = r_fire && 32'(beat_q) == Beats - 1;
    assign pf_data = pulsar_isa_pkg::InsnW'({r_data_i, word_q} >> AXI_DATA_W);
    assign left_q = '0;
  end
  assign pf_push = insn_done && !end_q;

  pulsar_fifo #(
      .WIDTH(pulsar_isa_pkg::InsnW),
      .DEPTH(PF_DEPTH)
  ) u_pf (
      .clk_i,
      .rst_i,
      .flush_i(pf_flush),
      .push_i (pf_push),
      .data_i (pf_data),
      .full_o (pf_full),
      .pop_i  (pf_pop),
      .data_o (head),
      .empty_o(pf_empty),
      .count_o(pf_cnt)
  );

  // Decode / dispatch of the buffer head.
  logic [3:0] op;
  logic to_cmp, to_dma, known, head_ok, dispatch;
  assign op = head[3:0];
  logic is_sync, sync_cmp;
  assign is_sync = op == pulsar_isa_pkg::OpSync;
  assign sync_cmp = head[pulsar_isa_pkg::FQueueBit];
  assign to_dma = op == pulsar_isa_pkg::OpLoad || op == pulsar_isa_pkg::OpStore ||
                  (is_sync && !sync_cmp);
  assign to_cmp = op == pulsar_isa_pkg::OpGemm || op == pulsar_isa_pkg::OpConv ||
                  op == pulsar_isa_pkg::OpAct || op == pulsar_isa_pkg::OpPool ||
                  op == pulsar_isa_pkg::OpVec ||
                  (is_sync && sync_cmp);
  assign known = to_dma || to_cmp || op == pulsar_isa_pkg::OpNop || op == pulsar_isa_pkg::OpEnd;
  assign head_ok = run_q && !end_q && !pf_empty;
  assign dispatch = head_ok && known && op != pulsar_isa_pkg::OpEnd &&
                    !(to_dma && dma_full_i) && !(to_cmp && cmp_full_i);
  assign pf_pop = dispatch;
  assign pf_flush = start_i || (head_ok && (!known || op == pulsar_isa_pkg::OpEnd));

  logic finish;
  assign finish = run_q && end_q && !out_q && all_idle_i;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      run_q <= 1'b0;
      end_q <= 1'b0;
      err_q <= 1'b0;
      out_q <= 1'b0;
    end else begin
      if (start_i && !run_q) begin
        run_q <= 1'b1;
        end_q <= 1'b0;
        err_q <= 1'b0;
        pc_q  <= prog_addr_i;
      end
      if (head_ok && (!known || op == pulsar_isa_pkg::OpEnd)) begin
        end_q <= 1'b1;
        err_q <= !known;
      end
      if (ar_fire) begin
        out_q  <= 1'b1;
        k_q    <= k_next;
        got_q  <= '0;
        beat_q <= '0;
        pc_q   <= pc_q + (32'(k_next) << 4);
      end
      if (r_fire) begin
        word_q <= pulsar_isa_pkg::InsnW'({r_data_i, word_q} >> AXI_DATA_W);
        beat_q <= (32'(beat_q) == Beats - 1) ? '0 : beat_q + 1'b1;
      end
      if (insn_done) begin
        got_q <= got_q + 1'b1;
        if (got_q + 1'b1 == k_q) out_q <= 1'b0;
      end
      if (finish) run_q <= 1'b0;
    end
  end

  assign busy_o = run_q;
  assign done_o = finish && !err_q;
  assign error_o = finish && err_q;
  assign insn_o = dispatch;
  assign ar_addr_o = AXI_ADDR_W'(pc_q);
  assign ar_len_o = 8'(32'(k_next) * Beats / Ipb - 1);
  assign insn_data_o = head;
  assign dma_push_o = dispatch && to_dma;
  assign cmp_push_o = dispatch && to_cmp;

  logic unused_ok;
  assign unused_ok = &{1'b0, pf_full};

endmodule
