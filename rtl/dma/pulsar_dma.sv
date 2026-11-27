// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_dma — executes LOAD (DRAM -> scratchpad) and STORE (OBUF -> DRAM).
//
// A transfer is seg_count segments; segment s starts at dram_addr + s*dram_stride
// and covers seg_rows consecutive scratchpad rows. One scratchpad row is one AXI
// beat (low bits used) except parameter rows (N x 32 bit = PBeats beats).
// Bursts are INCR, full width, at most MAX_BURST beats (so that instruction fetches
// can interleave, ADR-0009) and never cross a 4 KiB boundary.
// One burst is outstanding at a time (ADR-0009). STORE writes only the low N byte
// lanes of each beat (wstrb), so the padding bytes of the DRAM layout are untouched.

module pulsar_dma #(
    parameter int unsigned N = 16,
    parameter int unsigned AXI_DATA_W = 128,
    parameter int unsigned AXI_ADDR_W = 32,
    parameter int unsigned MAX_BURST = 32,  // beats, 1..256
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


  localparam int unsigned BB  = AXI_DATA_W / 8;  // bytes per beat
  localparam int unsigned BBL = $clog2(BB);

  typedef enum logic [2:0] {
    S_IDLE,
    S_SEG,
    S_ADDR,
    S_RDATA,
    S_WDATA,
    S_BRESP
  } state_e;

  state_e state_q;

  // Command registers.
  logic store_q;
  logic [2:0] buf_q;
  logic [15:0] segrows_q, segleft_q;
  logic [31:0] stride_q, seg_addr_q, cur_addr_q;
  logic [15:0] row_q;  // next scratchpad row to write (LOAD) / read (STORE)
  logic [LaneW-1:0] lane_q;
  logic [20:0] beats_left_q;  // beats left in the current segment
  logic [8:0] blen_q;  // beats in the current burst
  logic [8:0] wleft_q;  // STORE: beats of the burst not yet accepted on W
  logic [8:0] rdleft_q;  // STORE: OBUF reads of the burst not yet issued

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

  // STORE prefetch FIFO between the OBUF (1-cycle read) and the W channel.
  logic rd_pend_q;
  logic fifo_full, fifo_empty;
  logic [2:0] fifo_cnt;
  logic [N*8-1:0] fifo_data;
  logic ob_re;
  logic w_fire;

  assign w_fire = w_valid_o && w_ready_i;
  assign ob_re  = (state_q == S_WDATA) && rdleft_q != 0 && (32'(fifo_cnt) + 32'(rd_pend_q) < 32'd4);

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

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      state_q   <= S_IDLE;
      rd_pend_q <= 1'b0;
    end else begin
      rd_pend_q <= ob_re;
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
            lane_q     <= '0;
            state_q    <= S_SEG;
          end
        end
        S_SEG: begin
          if (segleft_q == 16'd0) begin
            state_q <= S_IDLE;
          end else begin
            cur_addr_q   <= seg_addr_q;
            beats_left_q <= 21'(segrows_q) * 21'(row_beats);
            state_q      <= S_ADDR;
          end
        end
        S_ADDR: begin
          if (beats_left_q == '0) begin  // segment done
            segleft_q  <= segleft_q - 16'd1;
            seg_addr_q <= seg_addr_q + stride_q;
            state_q    <= S_SEG;
          end else if ((!store_q && ar_ready_i) || (store_q && aw_ready_i)) begin
            blen_q   <= blen_next;
            wleft_q  <= blen_next;
            rdleft_q <= blen_next;
            state_q  <= store_q ? S_WDATA : S_RDATA;
          end
        end
        S_RDATA: begin
          if (r_valid_i) begin
            if (32'(lane_q) == PBeats - 1 || row_beats == 5'd1) begin
              lane_q <= '0;
              row_q  <= row_q + 16'd1;
            end else begin
              lane_q <= lane_q + 1'b1;
            end
            if (r_last_i) begin
              beats_left_q <= beats_left_q - 21'(blen_q);
              cur_addr_q   <= cur_addr_q + (32'(blen_q) << BBL);
              state_q      <= S_ADDR;
            end
          end
        end
        S_WDATA: begin
          if (ob_re) begin
            row_q    <= row_q + 16'd1;
            rdleft_q <= rdleft_q - 9'd1;
          end
          if (w_fire) begin
            wleft_q <= wleft_q - 9'd1;
            if (wleft_q == 9'd1) state_q <= S_BRESP;
          end
        end
        S_BRESP: begin
          if (b_valid_i) begin
            beats_left_q <= beats_left_q - 21'(blen_q);
            cur_addr_q   <= cur_addr_q + (32'(blen_q) << BBL);
            state_q      <= S_ADDR;
          end
        end
        default: state_q <= S_IDLE;
      endcase
    end
  end

  assign cmd_ready_o = state_q == S_IDLE;
  assign busy_o = state_q != S_IDLE;

  // AXI read.
  assign ar_valid_o = state_q == S_ADDR && !store_q && beats_left_q != '0;
  assign ar_addr_o = AXI_ADDR_W'(cur_addr_q);
  assign ar_len_o = 8'(blen_next - 9'd1);
  assign r_ready_o = state_q == S_RDATA;

  // Scratchpad writes.
  assign sp_we_o = state_q == S_RDATA && r_valid_i;
  assign sp_buf_o = buf_q;
  assign sp_row_o = row_q;
  assign sp_lane_o = lane_q;
  assign sp_data_o = r_data_i;

  // AXI write.
  assign aw_valid_o = state_q == S_ADDR && store_q && beats_left_q != '0;
  assign aw_addr_o = AXI_ADDR_W'(cur_addr_q);
  assign aw_len_o = 8'(blen_next - 9'd1);
  assign ob_re_o = ob_re;
  assign ob_raddr_o = row_q;
  assign w_valid_o = state_q == S_WDATA && !fifo_empty;
  assign w_data_o = AXI_DATA_W'(fifo_data);
  assign w_strb_o = (AXI_DATA_W / 8)'({N{1'b1}});
  assign w_last_o = wleft_q == 9'd1;
  assign b_ready_o = state_q == S_BRESP;

  logic unused_ok;
  assign unused_ok = &{1'b0, fifo_full};

endmodule
