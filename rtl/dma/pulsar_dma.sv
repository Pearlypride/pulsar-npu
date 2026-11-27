// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_dma — executes LOAD (DRAM -> scratchpad) and STORE (OBUF -> DRAM).
//
// A transfer is seg_count segments; segment s starts at dram_addr + s*dram_stride
// and covers seg_rows consecutive scratchpad rows. One scratchpad row is one AXI
// beat (low bits used) except parameter rows (N x 32 bit = PBeats beats).
// Bursts are INCR, full width, at most MAX_BURST beats (so that instruction fetches
// can interleave) and never cross a 4 KiB boundary.
//
// Up to MAX_OUT bursts are in flight (ADR-0012): an address generator issues AR / AW
// ahead of the data; LOAD beats are written to the scratchpad as they arrive (bursts
// return in order), STORE beats stream from the OBUF behind their AW, write responses
// are collected in the background. The command completes when every beat has arrived
// (LOAD) or every write response has been received (STORE). STORE writes only the low
// N byte lanes of each beat (wstrb).

module pulsar_dma #(
    parameter int unsigned N = 16,
    parameter int unsigned AXI_DATA_W = 128,
    parameter int unsigned AXI_ADDR_W = 32,
    parameter int unsigned MAX_BURST = 32,  // beats, 1..256
    parameter int unsigned MAX_OUT = 4,  // bursts in flight per direction, 1..8
    localparam int unsigned PBeats = N * 32 / AXI_DATA_W,
    localparam int unsigned LaneW = (PBeats > 1) ? $clog2(PBeats) : 1
) (
    input  logic                    clk_i,
    input  logic                    rst_i,
    // Command (one at a time).
    input  logic                    cmd_valid_i,
    output logic                    cmd_ready_o,
    input  logic                    cmd_store_i,
    input  logic [             2:0] cmd_buf_i,
    input  logic [            15:0] cmd_spad_i,
    input  logic [            31:0] cmd_dram_i,
    input  logic [            15:0] cmd_segcnt_i,
    input  logic [            15:0] cmd_segrows_i,
    input  logic [            31:0] cmd_stride_i,
    output logic                    busy_o,
    // Scratchpad write bus (LOAD).
    output logic                    sp_we_o,
    output logic [             2:0] sp_buf_o,
    output logic [            15:0] sp_row_o,
    output logic [       LaneW-1:0] sp_lane_o,
    output logic [  AXI_DATA_W-1:0] sp_data_o,
    // Output-buffer read port (STORE), 1-cycle latency.
    output logic                    ob_re_o,
    output logic [            15:0] ob_raddr_o,
    input  logic [         N*8-1:0] ob_rdata_i,
    // AXI4 read address / data (single ID, arbitrated outside).
    output logic                    ar_valid_o,
    input  logic                    ar_ready_i,
    output logic [  AXI_ADDR_W-1:0] ar_addr_o,
    output logic [             7:0] ar_len_o,
    input  logic                    r_valid_i,
    output logic                    r_ready_o,
    input  logic [  AXI_DATA_W-1:0] r_data_i,
    input  logic                    r_last_i,
    // AXI4 write address / data / response.
    output logic                    aw_valid_o,
    input  logic                    aw_ready_i,
    output logic [  AXI_ADDR_W-1:0] aw_addr_o,
    output logic [             7:0] aw_len_o,
    output logic                    w_valid_o,
    input  logic                    w_ready_i,
    output logic [  AXI_DATA_W-1:0] w_data_o,
    output logic [AXI_DATA_W/8-1:0] w_strb_o,
    output logic                    w_last_o,
    input  logic                    b_valid_i,
    output logic                    b_ready_o
);

  localparam int unsigned BB = AXI_DATA_W / 8;  // bytes per beat
  localparam int unsigned BBL = $clog2(BB);
  localparam int unsigned OW = $clog2(MAX_OUT + 1);
  localparam int unsigned WlDepth = (MAX_OUT < 2) ? 2 : 2 ** $clog2(MAX_OUT);

  typedef enum logic {
    S_IDLE,
    S_RUN
  } state_e;
  typedef enum logic [1:0] {
    AG_SEG,
    AG_ISSUE,
    AG_DONE
  } ag_e;

  state_e state_q;
  ag_e ag_q;

  // Command registers.
  logic store_q;
  logic [2:0] buf_q;
  logic [15:0] segrows_q, segleft_q;
  logic [31:0] stride_q, seg_addr_q, cur_addr_q;
  logic [20:0] beats_left_q;  // beats of the current segment not yet requested
  // LOAD receive side.
  logic [15:0] row_q;  // next scratchpad row to write (LOAD) / read (STORE)
  logic [LaneW-1:0] lane_q;
  logic [OW-1:0] out_q;  // bursts requested and not yet completed (R: last beat, W: B)
  // STORE data side.
  logic [31:0] rd_left_q;  // OBUF rows not yet read
  logic [8:0] wcnt_q;  // beats sent in the current W burst

  // Beats per scratchpad row of the current buffer.
  logic [4:0] row_beats;
  assign row_beats = (!store_q && buf_q == pulsar_isa_pkg::BufP) ? 5'(PBeats) : 5'd1;

  // Next burst length: min(beats left, MAX_BURST, beats to the 4 KiB boundary).
  logic [12:0] to_4k;
  logic [20:0] blen_full;
  logic [ 8:0] blen_next;
  assign to_4k = (13'd4096 - {1'b0, cur_addr_q[11:0]}) >> BBL;
  always_comb begin
    blen_full = beats_left_q;
    if (blen_full > 21'(MAX_BURST)) blen_full = 21'(MAX_BURST);
    if (blen_full > 21'(to_4k)) blen_full = 21'(to_4k);
    blen_next = blen_full[8:0];
  end

  // Address issue.
  logic issue_ok, ar_fire, aw_fire;
  assign issue_ok = state_q == S_RUN && ag_q == AG_ISSUE && beats_left_q != '0 &&
                    32'(out_q) < MAX_OUT;
  assign ar_fire = issue_ok && !store_q && ar_ready_i;
  assign aw_fire = issue_ok && store_q && aw_ready_i;

  // W burst lengths, in AW order.
  logic wl_full, wl_empty;
  logic [8:0] wl_head;
  logic [$clog2(WlDepth):0] wl_cnt;

  // STORE prefetch FIFO between the OBUF (1-cycle read) and the W channel.
  logic rd_pend_q;
  logic fifo_full, fifo_empty;
  logic [2:0] fifo_cnt;
  logic [N*8-1:0] fifo_data;
  logic ob_re, w_fire, w_last, r_fire, b_fire, r_done;

  assign ob_re = state_q == S_RUN && store_q && rd_left_q != 0 &&
                 (32'(fifo_cnt) + 32'(rd_pend_q) < 32'd4);
  assign w_valid_o = state_q == S_RUN && store_q && !fifo_empty && !wl_empty;
  assign w_fire = w_valid_o && w_ready_i;
  assign w_last = 9'(wcnt_q + 9'd1) == wl_head;
  assign r_fire = state_q == S_RUN && !store_q && r_valid_i;
  assign r_done = r_fire && r_last_i;
  assign b_fire = state_q == S_RUN && store_q && b_valid_i;

  pulsar_fifo #(
      .WIDTH(9),
      .DEPTH(WlDepth)
  ) u_wlen (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (aw_fire),
      .data_i (blen_next),
      .full_o (wl_full),
      .pop_i  (w_fire && w_last),
      .data_o (wl_head),
      .empty_o(wl_empty),
      .count_o(wl_cnt)
  );

  pulsar_fifo #(
      .WIDTH(N * 8),
      .DEPTH(4)
  ) u_wfifo (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (rd_pend_q),
      .data_i (ob_rdata_i),
      .full_o (fifo_full),
      .pop_i  (w_fire),
      .data_o (fifo_data),
      .empty_o(fifo_empty),
      .count_o(fifo_cnt)
  );

  logic done;
  assign done = state_q == S_RUN && ag_q == AG_DONE && out_q == '0 && (!store_q || wl_empty);

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      state_q   <= S_IDLE;
      rd_pend_q <= 1'b0;
      out_q     <= '0;
      wcnt_q    <= '0;
    end else begin
      rd_pend_q <= ob_re;
      out_q <= out_q + OW'(ar_fire || aw_fire) - OW'(r_done || b_fire);
      if (w_fire) wcnt_q <= w_last ? 9'd0 : wcnt_q + 9'd1;
      unique case (state_q)
        S_IDLE: begin
          if (cmd_valid_i) begin
            store_q    <= cmd_store_i;
            buf_q      <= cmd_buf_i;
            row_q      <= cmd_spad_i;
            seg_addr_q <= cmd_dram_i;
            segleft_q  <= cmd_segcnt_i;
            segrows_q  <= cmd_segrows_i;
            stride_q   <= cmd_stride_i;
            rd_left_q  <= 32'(cmd_segcnt_i) * 32'(cmd_segrows_i);
            lane_q     <= '0;
            ag_q       <= AG_SEG;
            state_q    <= S_RUN;
          end
        end
        S_RUN: begin
          if (done) state_q <= S_IDLE;
        end
        default: state_q <= S_IDLE;
      endcase
      // Address generator.
      if (state_q == S_RUN) begin
        unique case (ag_q)
          AG_SEG: begin
            if (segleft_q == 16'd0) begin
              ag_q <= AG_DONE;
            end else begin
              cur_addr_q   <= seg_addr_q;
              beats_left_q <= 21'(segrows_q) * 21'(row_beats);
              ag_q         <= AG_ISSUE;
            end
          end
          AG_ISSUE: begin
            if (beats_left_q == '0) begin
              segleft_q  <= segleft_q - 16'd1;
              seg_addr_q <= seg_addr_q + stride_q;
              ag_q       <= AG_SEG;
            end else if (ar_fire || aw_fire) begin
              beats_left_q <= beats_left_q - 21'(blen_next);
              cur_addr_q   <= cur_addr_q + (32'(blen_next) << BBL);
            end
          end
          default: ;
        endcase
      end
      // LOAD data.
      if (r_fire) begin
        if (32'(lane_q) == PBeats - 1 || row_beats == 5'd1) begin
          lane_q <= '0;
          row_q  <= row_q + 16'd1;
        end else begin
          lane_q <= lane_q + 1'b1;
        end
      end
      // STORE data.
      if (ob_re) begin
        row_q     <= row_q + 16'd1;
        rd_left_q <= rd_left_q - 32'd1;
      end
    end
  end

  assign cmd_ready_o = state_q == S_IDLE;
  assign busy_o = state_q != S_IDLE;

  // AXI read.
  assign ar_valid_o = issue_ok && !store_q;
  assign ar_addr_o = AXI_ADDR_W'(cur_addr_q);
  assign ar_len_o = 8'(blen_next - 9'd1);
  assign r_ready_o = state_q == S_RUN && !store_q;

  // Scratchpad writes.
  assign sp_we_o = r_fire;
  assign sp_buf_o = buf_q;
  assign sp_row_o = row_q;
  assign sp_lane_o = lane_q;
  assign sp_data_o = r_data_i;

  // AXI write.
  assign aw_valid_o = issue_ok && store_q;
  assign aw_addr_o = AXI_ADDR_W'(cur_addr_q);
  assign aw_len_o = 8'(blen_next - 9'd1);
  assign ob_re_o = ob_re;
  assign ob_raddr_o = row_q;
  assign w_data_o = AXI_DATA_W'(fifo_data);
  assign w_strb_o = (AXI_DATA_W / 8)'({N{1'b1}});
  assign w_last_o = w_last;
  assign b_ready_o = state_q == S_RUN && store_q;

  logic unused_ok;
  assign unused_ok = &{1'b0, fifo_full, wl_full, wl_cnt};

endmodule
