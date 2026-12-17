// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_top — the PULSAR accelerator.
//
//   AXI4-Lite slave  -> pulsar_csr (start, status, program address, perf counters)
//   AXI4 master      <- instruction fetch + DMA (reads arbitrated, writes from DMA)
//   pulsar_fetch     -> DMA queue  -> pulsar_dma_queue -> pulsar_dma
//                    -> compute queue -> pulsar_compute (array, ACC, post-processing)
//   pulsar_sem       counting semaphores between the queues (SYNC)
//   scratchpads      WBUF, ABUF (N x INT8 rows), PBUF (N x 32 bit rows), OBUF (N x INT8),
//                    ACC (inside pulsar_compute); each is 1 write port (producer) +
//                    1 read port (consumer), so double buffering is a matter of
//                    addresses and SYNC tokens, never of port arbitration (ADR-0009).

module pulsar_top #(
    parameter int unsigned N = 16,
    parameter int unsigned AXI_DATA_W = 128,
    parameter int unsigned AXI_ADDR_W = 32,
    parameter int unsigned WBUF_ROWS = 1024,
    parameter int unsigned ABUF_ROWS = 4096,
    parameter int unsigned ACC_ROWS = 1024,
    parameter int unsigned PBUF_ROWS = 192,
    parameter int unsigned QDEPTH = 8,
    parameter int unsigned DMA_MAX_OUT = 4,  // DMA bursts in flight per direction
    parameter int unsigned RQ_LANES = N,  // requantization lanes (N: one per channel)
    parameter int unsigned DSP_CHAIN = 0,  // > 0: limit DSP cascade chains (ADR-0015)
    parameter bit USE_DSP = 1'b0,  // 1: PE multiply-add forced into DSP slices (Vivado)
    parameter bit ACT_LUT = 1'b1,  // 0: no activation table (FUNC_LUT unsupported, ADR-0015)
    parameter bit W_PACK = 1'b0,  // 1: packed weight formats + weight decoder (ADR-0024)
    parameter bit W_AFF = 1'b0,  // 1: decoder v2, affine formats with a multiplier (ADR-0027)
    parameter bit W_ZP = 1'b0,  // 1: decoder v2 zero points (needs W_AFF)
    // Weight rows per beat (ADR-0032). > 1: WBUF rows of W_PAR * N * 4 bits = AXI_DATA_W.
    parameter int unsigned W_PAR = 1,
    parameter bit TFM = 1'b0,  // 1: transformer unit, VEC instructions (ADR-0030); N = 16
    parameter int unsigned KV_ROWS = 65536,  // its key / value memory, rows of N bytes
    parameter int unsigned KV_LAT = 3,  // read latency of that memory
    parameter int unsigned AMAX_PAR = 1,  // logits ARGMAX compares per cycle: 1 or N (ADR-0032)
    parameter int unsigned VEC_AW = 10,  // 2**VEC_AW elements per vector of that unit
    parameter bit KV_BRAM = 1'b0  // its key / value memory in block RAM
) (
    input  logic                    clk_i,
    input  logic                    rst_i,
    output logic                    irq_o,
    output logic                    busy_o,          // a program is running (STATUS.BUSY)
    // AXI4-Lite slave (control).
    input  logic [             7:0] s_axil_awaddr,
    input  logic                    s_axil_awvalid,
    output logic                    s_axil_awready,
    input  logic [            31:0] s_axil_wdata,
    input  logic [             3:0] s_axil_wstrb,
    input  logic                    s_axil_wvalid,
    output logic                    s_axil_wready,
    output logic [             1:0] s_axil_bresp,
    output logic                    s_axil_bvalid,
    input  logic                    s_axil_bready,
    input  logic [             7:0] s_axil_araddr,
    input  logic                    s_axil_arvalid,
    output logic                    s_axil_arready,
    output logic [            31:0] s_axil_rdata,
    output logic [             1:0] s_axil_rresp,
    output logic                    s_axil_rvalid,
    input  logic                    s_axil_rready,
    // AXI4 master (data).
    output logic                    m_axi_arid,
    output logic [  AXI_ADDR_W-1:0] m_axi_araddr,
    output logic [             7:0] m_axi_arlen,
    output logic [             2:0] m_axi_arsize,
    output logic [             1:0] m_axi_arburst,
    output logic                    m_axi_arvalid,
    input  logic                    m_axi_arready,
    input  logic                    m_axi_rid,
    input  logic [  AXI_DATA_W-1:0] m_axi_rdata,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [             1:0] m_axi_rresp,
    input  logic                    m_axi_rlast,
    input  logic                    m_axi_bid,
    input  logic [             1:0] m_axi_bresp,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic                    m_axi_rvalid,
    output logic                    m_axi_rready,
    output logic                    m_axi_awid,
    output logic [  AXI_ADDR_W-1:0] m_axi_awaddr,
    output logic [             7:0] m_axi_awlen,
    output logic [             2:0] m_axi_awsize,
    output logic [             1:0] m_axi_awburst,
    output logic                    m_axi_awvalid,
    input  logic                    m_axi_awready,
    output logic [  AXI_DATA_W-1:0] m_axi_wdata,
    output logic [AXI_DATA_W/8-1:0] m_axi_wstrb,
    output logic                    m_axi_wlast,
    output logic                    m_axi_wvalid,
    input  logic                    m_axi_wready,
    input  logic                    m_axi_bvalid,
    output logic                    m_axi_bready
);


  localparam int unsigned PBeats = N * 32 / AXI_DATA_W;
  localparam int unsigned LaneW  = (PBeats > 1) ? $clog2(PBeats) : 1;
  localparam int unsigned WbAw   = $clog2(WBUF_ROWS);
  localparam int unsigned AbAw   = $clog2(ABUF_ROWS);
  localparam int unsigned AccAw  = $clog2(ACC_ROWS);
  localparam int unsigned PbAw   = $clog2(PBUF_ROWS);
  localparam int unsigned LutAw  = $clog2(256 / (AXI_DATA_W / 8));
  localparam int unsigned NCNT   = 10;

  // ------------------------------------------------------------------ CSR
  logic start, busy, done, error;
  assign busy_o = busy;
  logic [31:0] prog_addr;
  logic [NCNT-1:0] cnt_inc;
  logic [15:0] csr_token, csr_pos, tfm_next;

  pulsar_csr #(
      .N   (N),
      .NCNT(NCNT)
  ) u_csr (
      .clk_i,
      .rst_i,
      .s_awaddr_i (s_axil_awaddr),
      .s_awvalid_i(s_axil_awvalid),
      .s_awready_o(s_axil_awready),
      .s_wdata_i  (s_axil_wdata),
      .s_wstrb_i  (s_axil_wstrb),
      .s_wvalid_i (s_axil_wvalid),
      .s_wready_o (s_axil_wready),
      .s_bresp_o  (s_axil_bresp),
      .s_bvalid_o (s_axil_bvalid),
      .s_bready_i (s_axil_bready),
      .s_araddr_i (s_axil_araddr),
      .s_arvalid_i(s_axil_arvalid),
      .s_arready_o(s_axil_arready),
      .s_rdata_o  (s_axil_rdata),
      .s_rresp_o  (s_axil_rresp),
      .s_rvalid_o (s_axil_rvalid),
      .s_rready_i (s_axil_rready),
      .start_o    (start),
      .prog_addr_o(prog_addr),
      .token_o    (csr_token),
      .pos_o      (csr_pos),
      .next_i     (tfm_next),
      .busy_i     (busy),
      .done_i     (done),
      .error_i    (error),
      .cnt_inc_i  (cnt_inc),
      .irq_o
  );

  // ------------------------------------------------------------------ fetch + queues
  logic [pulsar_isa_pkg::InsnW-1:0] insn;
  logic dma_push, cmp_push, insn_pulse, all_idle;
  logic dmaq_full, dmaq_empty, dmaq_pop, cmpq_full, cmpq_empty, cmpq_pop;
  logic [pulsar_isa_pkg::InsnW-1:0] dmaq_head, cmpq_head;
  logic [$clog2(QDEPTH):0] dmaq_cnt, cmpq_cnt;
  logic f_ar_valid, f_ar_ready, f_r_valid, f_r_ready;
  logic [AXI_ADDR_W-1:0] f_ar_addr;
  logic [7:0] f_ar_len;

  pulsar_fetch #(
      .AXI_DATA_W(AXI_DATA_W),
      .AXI_ADDR_W(AXI_ADDR_W)
  ) u_fetch (
      .clk_i,
      .rst_i,
      .start_i    (start),
      .prog_addr_i(prog_addr),
      .busy_o     (busy),
      .done_o     (done),
      .error_o    (error),
      .insn_o     (insn_pulse),
      .ar_valid_o (f_ar_valid),
      .ar_ready_i (f_ar_ready),
      .ar_addr_o  (f_ar_addr),
      .ar_len_o   (f_ar_len),
      .r_valid_i  (f_r_valid),
      .r_ready_o  (f_r_ready),
      .r_data_i   (m_axi_rdata),
      .insn_data_o(insn),
      .dma_push_o (dma_push),
      .dma_full_i (dmaq_full),
      .cmp_push_o (cmp_push),
      .cmp_full_i (cmpq_full),
      .all_idle_i (all_idle)
  );

  pulsar_fifo #(
      .WIDTH(pulsar_isa_pkg::InsnW),
      .DEPTH(QDEPTH)
  ) u_dmaq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (dma_push),
      .data_i (insn),
      .full_o (dmaq_full),
      .pop_i  (dmaq_pop),
      .data_o (dmaq_head),
      .empty_o(dmaq_empty),
      .count_o(dmaq_cnt)
  );

  pulsar_fifo #(
      .WIDTH(pulsar_isa_pkg::InsnW),
      .DEPTH(QDEPTH)
  ) u_cmpq (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (cmp_push),
      .data_i (insn),
      .full_o (cmpq_full),
      .pop_i  (cmpq_pop),
      .data_o (cmpq_head),
      .empty_o(cmpq_empty),
      .count_o(cmpq_cnt)
  );

  // ------------------------------------------------------------------ semaphores
  logic [3:0] d2c_nz, c2d_nz;
  logic d2c_inc, d2c_dec, c2d_inc, c2d_dec;
  logic [1:0] dq_chan, cq_chan;

  pulsar_sem #(
      .CH(pulsar_isa_pkg::NumChan),
      .W (8)
  ) u_sem (
      .clk_i,
      .rst_i,
      .clear_i     (start),
      .d2c_inc_i   (d2c_inc),
      .d2c_inc_ch_i(dq_chan),
      .d2c_dec_i   (d2c_dec),
      .d2c_dec_ch_i(cq_chan),
      .c2d_inc_i   (c2d_inc),
      .c2d_inc_ch_i(cq_chan),
      .c2d_dec_i   (c2d_dec),
      .c2d_dec_ch_i(dq_chan),
      .d2c_nz_o    (d2c_nz),
      .c2d_nz_o    (c2d_nz)
  );

  // ------------------------------------------------------------------ DMA
  logic dq_idle, dq_wait, dma_valid, dma_ready, dma_busy, dma_store;
  logic [2:0] dma_buf;
  logic [15:0] dma_spad, dma_segcnt, dma_segrows;
  logic [31:0] dma_dram, dma_stride;

  pulsar_dma_queue u_dmaq_exec (
      .clk_i,
      .rst_i,
      .q_valid_i    (!dmaq_empty),
      .q_insn_i     (dmaq_head),
      .q_pop_o      (dmaq_pop),
      .dma_valid_o  (dma_valid),
      .dma_ready_i  (dma_ready),
      .dma_busy_i   (dma_busy),
      .dma_store_o  (dma_store),
      .dma_buf_o    (dma_buf),
      .dma_spad_o   (dma_spad),
      .dma_dram_o   (dma_dram),
      .dma_segcnt_o (dma_segcnt),
      .dma_segrows_o(dma_segrows),
      .dma_stride_o (dma_stride),
      .token_i      (csr_token),
      .pos_i        (csr_pos),
      .c2d_nz_i     (c2d_nz),
      .c2d_dec_o    (c2d_dec),
      .d2c_inc_o    (d2c_inc),
      .chan_o       (dq_chan),
      .idle_o       (dq_idle),
      .wait_sync_o  (dq_wait)
  );

  logic sp_we;
  logic [2:0] sp_buf;
  logic [15:0] sp_row;
  logic [LaneW-1:0] sp_lane;
  logic [AXI_DATA_W-1:0] sp_data;
  logic ob_re;
  logic [15:0] ob_raddr;
  logic [N*8-1:0] ob_rdata;
  logic d_ar_valid, d_ar_ready, d_r_valid, d_r_ready;
  logic d_aw_valid, d_w_valid, m_ar_valid;
  logic [AXI_ADDR_W-1:0] d_ar_addr;
  logic [7:0] d_ar_len;

  pulsar_dma #(
      .N         (N),
      .AXI_DATA_W(AXI_DATA_W),
      .AXI_ADDR_W(AXI_ADDR_W),
      .MAX_OUT   (DMA_MAX_OUT)
  ) u_dma (
      .clk_i,
      .rst_i,
      .cmd_valid_i  (dma_valid),
      .cmd_ready_o  (dma_ready),
      .cmd_store_i  (dma_store),
      .cmd_buf_i    (dma_buf),
      .cmd_spad_i   (dma_spad),
      .cmd_dram_i   (dma_dram),
      .cmd_segcnt_i (dma_segcnt),
      .cmd_segrows_i(dma_segrows),
      .cmd_stride_i (dma_stride),
      .busy_o       (dma_busy),
      .sp_we_o      (sp_we),
      .sp_buf_o     (sp_buf),
      .sp_row_o     (sp_row),
      .sp_lane_o    (sp_lane),
      .sp_data_o    (sp_data),
      .ob_re_o      (ob_re),
      .ob_raddr_o   (ob_raddr),
      .ob_rdata_i   (ob_rdata),
      .ar_valid_o   (d_ar_valid),
      .ar_ready_i   (d_ar_ready),
      .ar_addr_o    (d_ar_addr),
      .ar_len_o     (d_ar_len),
      .r_valid_i    (d_r_valid),
      .r_ready_o    (d_r_ready),
      .r_data_i     (m_axi_rdata),
      .r_last_i     (m_axi_rlast),
      .aw_valid_o   (d_aw_valid),
      .aw_ready_i   (m_axi_awready),
      .aw_addr_o    (m_axi_awaddr),
      .aw_len_o     (m_axi_awlen),
      .w_valid_o    (d_w_valid),
      .w_ready_i    (m_axi_wready),
      .w_data_o     (m_axi_wdata),
      .w_strb_o     (m_axi_wstrb),
      .w_last_o     (m_axi_wlast),
      .b_valid_i    (m_axi_bvalid),
      .b_ready_o    (m_axi_bready)
  );

  pulsar_axi_rd_arb #(
      .AXI_ADDR_W(AXI_ADDR_W)
  ) u_rd_arb (
      .clk_i,
      .rst_i,
      .s_ar_valid_i({f_ar_valid, d_ar_valid}),
      .s_ar_ready_o({f_ar_ready, d_ar_ready}),
      .s_ar_addr_i ({f_ar_addr, d_ar_addr}),
      .s_ar_len_i  ({f_ar_len, d_ar_len}),
      .s_r_valid_o ({f_r_valid, d_r_valid}),
      .s_r_ready_i ({f_r_ready, d_r_ready}),
      .m_ar_valid_o(m_ar_valid),
      .m_ar_ready_i(m_axi_arready),
      .m_ar_id_o   (m_axi_arid),
      .m_ar_addr_o (m_axi_araddr),
      .m_ar_len_o  (m_axi_arlen),
      .m_r_valid_i (m_axi_rvalid),
      .m_r_ready_o (m_axi_rready),
      .m_r_id_i    (m_axi_rid)
  );

  // AXI: the master's valids are LOW during reset. The reset is synchronous, so before
  // the first clock edge the DMA state is whatever the flops powered up with; without
  // this gate a stray write could reach memory at that edge (stage 8c, ADR-0022).
  assign m_axi_arvalid = m_ar_valid && !rst_i;
  assign m_axi_awvalid = d_aw_valid && !rst_i;
  assign m_axi_wvalid  = d_w_valid && !rst_i;

  localparam logic [2:0] AxiSize = 3'($clog2(AXI_DATA_W / 8));
  assign m_axi_arsize = AxiSize;
  assign m_axi_arburst = 2'b01;  // INCR
  assign m_axi_awid = 1'b0;
  assign m_axi_awsize = AxiSize;
  assign m_axi_awburst = 2'b01;

  // ------------------------------------------------------------------ scratchpads
  logic wb_re, ab_re, pb_re, ob_we;
  logic [N/RQ_LANES-1:0] ob_wmask;
  logic [WbAw-1:0] wb_raddr;
  logic [AbAw-1:0] ab_raddr;
  logic [PbAw-1:0] pb_raddr;
  logic [AccAw-1:0] ob_waddr;
  localparam int unsigned WbW = (W_PAR == 1) ? N * 8 : W_PAR * N * 4;
  logic [WbW-1:0] wb_rdata;
  logic [N*8-1:0] ab_rdata, ob_wdata;
  logic [N*32-1:0] pb_rdata;

  pulsar_sram_1r1w #(
      .WIDTH(WbW),
      .DEPTH(WBUF_ROWS)
  ) u_wbuf (
      .clk_i,
      .we_i   (sp_we && sp_buf == pulsar_isa_pkg::BufW),
      .waddr_i(sp_row[WbAw-1:0]),
      .wdata_i(sp_data[WbW-1:0]),
      .wmask_i(1'b1),
      .re_i   (wb_re),
      .raddr_i(wb_raddr),
      .rdata_o(wb_rdata)
  );

  // ABUF is written by LOAD A and by the transformer unit (a program never does both at
  // the same time: the unit runs between the LOADs of the activation rows).
  logic tfm_ab_we, ab_we;
  logic [AbAw-1:0] tfm_ab_waddr, ab_waddr;
  logic [N*8-1:0] tfm_ab_wdata, ab_wdata;
  assign ab_we = tfm_ab_we || (sp_we && sp_buf == pulsar_isa_pkg::BufA);
  assign ab_waddr = tfm_ab_we ? tfm_ab_waddr : sp_row[AbAw-1:0];
  assign ab_wdata = tfm_ab_we ? tfm_ab_wdata : sp_data[N*8-1:0];

  pulsar_sram_1r1w #(
      .WIDTH(N * 8),
      .DEPTH(ABUF_ROWS)
  ) u_abuf (
      .clk_i,
      .we_i   (ab_we),
      .waddr_i(ab_waddr),
      .wdata_i(ab_wdata),
      .wmask_i(1'b1),
      .re_i   (ab_re),
      .raddr_i(ab_raddr),
      .rdata_o(ab_rdata)
  );

  logic [PBeats-1:0] pb_mask;
  assign pb_mask = PBeats'(1) << sp_lane;

  pulsar_sram_1r1w #(
      .WIDTH(N * 32),
      .DEPTH(PBUF_ROWS),
      .LANES(PBeats)
  ) u_pbuf (
      .clk_i,
      .we_i   (sp_we && sp_buf == pulsar_isa_pkg::BufP),
      .waddr_i(sp_row[PbAw-1:0]),
      .wdata_i({PBeats{sp_data}}),
      .wmask_i(pb_mask),
      .re_i   (pb_re),
      .raddr_i(pb_raddr),
      .rdata_o(pb_rdata)
  );

  pulsar_sram_1r1w #(
      .WIDTH(N * 8),
      .DEPTH(ACC_ROWS),
      .LANES(N / RQ_LANES)
  ) u_obuf (
      .clk_i,
      .we_i   (ob_we),
      .waddr_i(ob_waddr),
      .wdata_i(ob_wdata),
      .wmask_i(ob_wmask),
      .re_i   (ob_re),
      .raddr_i(ob_raddr[AccAw-1:0]),
      .rdata_o(ob_rdata)
  );

  // ------------------------------------------------------------------ compute
  logic cmp_idle, p_row, p_wdata, p_wdrain, p_starve;
  logic vec_start, vec_done, vec_acc_re;
  logic [AccAw-1:0] vec_acc_raddr;
  logic [ N*32-1:0] acc_rdata;

  pulsar_compute #(
      .N         (N),
      .AXI_DATA_W(AXI_DATA_W),
      .WBUF_ROWS (WBUF_ROWS),
      .ABUF_ROWS (ABUF_ROWS),
      .ACC_ROWS  (ACC_ROWS),
      .PBUF_ROWS (PBUF_ROWS),
      .RQ_LANES  (RQ_LANES),
      .DSP_CHAIN (DSP_CHAIN),
      .USE_DSP   (USE_DSP),
      .ACT_LUT   (ACT_LUT),
      .W_PACK    (W_PACK),
      .W_AFF     (W_AFF),
      .W_ZP      (W_ZP),
      .W_PAR     (W_PAR),
      .TFM       (TFM)
  ) u_compute (
      .clk_i,
      .rst_i,
      .q_valid_i        (!cmpq_empty),
      .q_insn_i         (cmpq_head),
      .q_pop_o          (cmpq_pop),
      .d2c_nz_i         (d2c_nz),
      .d2c_dec_o        (d2c_dec),
      .c2d_inc_o        (c2d_inc),
      .chan_o           (cq_chan),
      .wb_re_o          (wb_re),
      .wb_raddr_o       (wb_raddr),
      .wb_rdata_i       (wb_rdata),
      .ab_re_o          (ab_re),
      .ab_raddr_o       (ab_raddr),
      .ab_rdata_i       (ab_rdata),
      .pb_re_o          (pb_re),
      .pb_raddr_o       (pb_raddr),
      .pb_rdata_i       (pb_rdata),
      .ob_we_o          (ob_we),
      .ob_wmask_o       (ob_wmask),
      .ob_waddr_o       (ob_waddr),
      .ob_wdata_o       (ob_wdata),
      .lut_we_i         (sp_we && sp_buf == pulsar_isa_pkg::BufL),
      .lut_row_i        (sp_row[LutAw-1:0]),
      .lut_data_i       (sp_data),
      .vec_start_o      (vec_start),
      .vec_done_i       (vec_done),
      .vec_acc_re_i     (vec_acc_re),
      .vec_acc_raddr_i  (vec_acc_raddr),
      .acc_rdata_o      (acc_rdata),
      .idle_o           (cmp_idle),
      .perf_row_o       (p_row),
      .perf_wait_data_o (p_wdata),
      .perf_wait_drain_o(p_wdrain),
      .perf_starve_o    (p_starve)
  );

  // ------------------------------------------------------------------ transformer unit
  if (TFM) begin : g_tfm
    pulsar_tfm #(
        .N         (N),
        .AXI_DATA_W(AXI_DATA_W),
        .ACC_ROWS  (ACC_ROWS),
        .ABUF_ROWS (ABUF_ROWS),
        .KV_ROWS   (KV_ROWS),
        .KV_LAT    (KV_LAT),
        .AMAX_PAR  (AMAX_PAR),
        .VEC_AW    (VEC_AW),
        .KV_BRAM   (KV_BRAM)
    ) u_tfm (
        .clk_i,
        .rst_i,
        .start_i    (vec_start),
        .insn_i     (cmpq_head),
        .done_o     (vec_done),
        .token_i    (csr_token),
        .pos_i      (csr_pos),
        .next_o     (tfm_next),
        .acc_re_o   (vec_acc_re),
        .acc_raddr_o(vec_acc_raddr),
        .acc_rdata_i(acc_rdata),
        .ab_we_o    (tfm_ab_we),
        .ab_waddr_o (tfm_ab_waddr),
        .ab_wdata_o (tfm_ab_wdata),
        .vp_we_i    (sp_we && sp_buf == pulsar_isa_pkg::BufV),
        .vp_row_i   (sp_row[9:0]),
        .vp_data_i  (sp_data),
        .lut_we_i   (sp_we && sp_buf == pulsar_isa_pkg::BufL),
        .lut_row_i  (sp_row[LutAw-1:0]),
        .lut_data_i (sp_data)
    );
  end else begin : g_no_tfm
    assign vec_done = 1'b0;
    assign vec_acc_re = 1'b0;
    assign vec_acc_raddr = '0;
    assign tfm_next = '0;
    assign tfm_ab_we = 1'b0;
    assign tfm_ab_waddr = '0;
    assign tfm_ab_wdata = '0;
    logic unused_tfm;
    assign unused_tfm = &{
      1'b0, vec_start, acc_rdata, csr_pos, csr_token, KV_ROWS[0], KV_LAT[0], AMAX_PAR[0]
    };
  end

  assign all_idle = dmaq_empty && dq_idle && !dma_busy && cmpq_empty && cmp_idle;

  // Prologue: cycles before the first activation row of the program enters the array.
  logic seen_row_q;
  always_ff @(posedge clk_i) begin
    if (rst_i || start) seen_row_q <= 1'b0;
    else if (p_row) seen_row_q <= 1'b1;
  end

  assign cnt_inc = {
    seen_row_q && !p_row && p_wdata,  // 9 ARRAY_WAIT_DATA_STEADY
    !seen_row_q,  // 8 PROLOGUE
    insn_pulse,  // 7 INSNS
    dq_wait,  // 6 DMA_WAIT_SYNC
    dma_busy,  // 5 DMA_BUSY
    !p_row && p_starve,  // 4 ARRAY_STARVE
    !p_row && p_wdrain,  // 3 ARRAY_WAIT_DRAIN
    !p_row && p_wdata,  // 2 ARRAY_WAIT_DATA
    p_row,  // 1 ARRAY_ROWS
    1'b1  // 0 CYCLES
  };

  logic unused_ok;
  // Upper address bits beyond the configured buffer depths are ignored.
  assign unused_ok = &{1'b0, dmaq_cnt, cmpq_cnt, sp_row, ob_raddr};

endmodule
