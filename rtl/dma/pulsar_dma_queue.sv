// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_dma_queue — in-order executor of the DMA queue: LOAD / STORE are handed
// to pulsar_dma one at a time (the next starts after the previous has finished,
// including the write response); SYNC waits on / signals the semaphores.

module pulsar_dma_queue (
    input  logic                             clk_i,
    input  logic                             rst_i,
    // Queue head.
    input  logic                             q_valid_i,
    input  logic [pulsar_isa_pkg::InsnW-1:0] q_insn_i,
    output logic                             q_pop_o,
    // DMA engine.
    output logic                             dma_valid_o,
    input  logic                             dma_ready_i,
    input  logic                             dma_busy_i,
    output logic                             dma_store_o,
    output logic [                      2:0] dma_buf_o,
    output logic [                     15:0] dma_spad_o,
    output logic [                     31:0] dma_dram_o,
    output logic [                     15:0] dma_segcnt_o,
    output logic [                     15:0] dma_segrows_o,
    output logic [                     31:0] dma_stride_o,
    // Semaphores.
    input  logic [                      3:0] c2d_nz_i,
    output logic                             c2d_dec_o,
    output logic                             d2c_inc_o,
    output logic [                      1:0] chan_o,
    // Status / performance.
    output logic                             idle_o,
    output logic                             wait_sync_o
);


  typedef enum logic [1:0] {
    S_IDLE,
    S_ISSUE,
    S_RUN,
    S_WAIT
  } state_e;

  state_e state_q;
  logic [3:0] op;
  logic is_xfer, is_sync, sync_wait, sync_sig;
  logic [1:0] chan;

  assign op = q_insn_i[3:0];
  assign is_xfer = op == pulsar_isa_pkg::OpLoad || op == pulsar_isa_pkg::OpStore;
  assign is_sync = op == pulsar_isa_pkg::OpSync;
  assign sync_wait = q_insn_i[pulsar_isa_pkg::FWaitBit];
  assign sync_sig = q_insn_i[pulsar_isa_pkg::FSignalBit];
  assign chan = q_insn_i[pulsar_isa_pkg::FChanLsb+:2];

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      state_q <= S_IDLE;
    end else begin
      unique case (state_q)
        S_IDLE: begin
          if (q_valid_i) begin
            if (is_xfer) state_q <= S_ISSUE;
            else if (is_sync && sync_wait && !c2d_nz_i[chan]) state_q <= S_WAIT;
          end
        end
        S_ISSUE: if (dma_ready_i) state_q <= S_RUN;
        S_RUN:   if (!dma_busy_i) state_q <= S_IDLE;
        S_WAIT:  if (c2d_nz_i[chan]) state_q <= S_IDLE;
        default: state_q <= S_IDLE;
      endcase
    end
  end

  // SYNC completes in S_IDLE as soon as its token (if any) is available.
  logic sync_go;
  assign sync_go = state_q == S_IDLE && q_valid_i && is_sync && (!sync_wait || c2d_nz_i[chan]);

  assign q_pop_o = sync_go || (state_q == S_RUN && !dma_busy_i) ||
                   (state_q == S_IDLE && q_valid_i && !is_xfer && !is_sync);
  assign c2d_dec_o = sync_go && sync_wait;
  assign d2c_inc_o = sync_go && sync_sig;
  assign chan_o = chan;

  assign dma_valid_o = state_q == S_ISSUE;
  assign dma_store_o = op == pulsar_isa_pkg::OpStore;
  assign dma_buf_o = q_insn_i[pulsar_isa_pkg::FBufLsb+:3];
  assign dma_spad_o = q_insn_i[pulsar_isa_pkg::FSpadLsb+:16];
  assign dma_dram_o = q_insn_i[pulsar_isa_pkg::FDramLsb+:32];
  assign dma_segcnt_o = q_insn_i[pulsar_isa_pkg::FSegCntLsb+:16];
  assign dma_segrows_o = q_insn_i[pulsar_isa_pkg::FSegRowsLsb+:16];
  assign dma_stride_o = q_insn_i[pulsar_isa_pkg::FStrideLsb+:32];

  assign idle_o = state_q == S_IDLE && !q_valid_i;
  assign wait_sync_o = state_q == S_WAIT || (state_q == S_IDLE && q_valid_i && is_sync &&
                                             sync_wait && !c2d_nz_i[chan]);

endmodule
