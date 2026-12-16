// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_compute — executes the compute queue (GEMM, CONV, ACT, POOL, SYNC.queue=1).
//
//   front (W-seq)  takes instructions in order; SYNC waits/signals; loads the
//                  post-processing parameters; issues the N-beat weight burst of each
//                  GEMM/CONV and then hands the instruction to the A-seq via a 1-entry
//                  slot. A burst only starts when the slot is empty, i.e. once the
//                  previous instruction's flip row has been issued; the A-seq takes
//                  the slot no earlier than the burst's last beat -> exactly the
//                  ADR-0004 rule, tile period max(M, N).
//   A-seq          streams M = m_x*m_y activation rows (2-D implicit-im2col addressing,
//                  ADR-0007), the first one with the flip flag, and pushes one tag per
//                  row (ACC address, accumulate, act).
//   array          pulsar_systolic_array (fixed latency 2N-1).
//   write-back     WB0 reads the ACC row (accumulate), WB1 adds and either writes ACC
//                  or sends the row through pulsar_postproc into the OBUF (act).
//   ACT            drains the pipeline, then injects M ACC rows into WB0 (act path).
//   POOL           drains the pipeline, then reads the k_y x k_x window of every output
//                  pixel from ABUF (one row per cycle) and reduces it lane by lane (max or
//                  sum, ADR-0017); the result row enters WB0 2 cycles after the read of
//                  its last tap and takes the ACC (act = 0) or post-processing path.
//
// Buffer read latency is 1 cycle everywhere, so issue-cycle timing equals array-input
// timing shifted by one cycle. An accumulate read of an ACC row always comes >= N >= 2
// cycles after the previous write of that row (same rows are revisited one tile period
// later), so there is no read-after-write hazard (ADR-0009).
//
// W_PACK = 1 (ADR-0024): weight tiles may be packed (INT4 / INT3 / INT2 or codebook
// indices, ISA fields w_fmt / w_shift). The burst reads the packed rows through
// pulsar_wdec, which adds a fixed 2 cycles to the weight path for every tile (INT8
// included); the A-seq waits those 2 cycles longer for the burst to land. A codebook
// tile first loads its table from PBUF row p_addr + 3 (F_CB0 / F_CB1, 2 cycles).
// W_PACK = 0: no decoder, timing and behaviour of the INT8-only design.

module pulsar_compute #(
    parameter int unsigned N = 16,
    parameter int unsigned AXI_DATA_W = 128,
    parameter int unsigned WBUF_ROWS = 1024,
    parameter int unsigned ABUF_ROWS = 4096,
    parameter int unsigned ACC_ROWS = 1024,
    parameter int unsigned PBUF_ROWS = 192,
    parameter int unsigned RQ_LANES = N,  // post-processing lanes (ADR-0013)
    parameter int unsigned DSP_CHAIN = 0,  // DSP cascade chain limit (array, ADR-0015)
    parameter bit USE_DSP = 1'b0,  // PE multiply-add forced into DSP slices (Vivado)
    parameter bit ACT_LUT = 1'b1,  // activation table present (FUNC_LUT)
    parameter bit W_PACK = 1'b0,  // packed weight formats + decoder (ADR-0024); needs N >= 4
    parameter bit W_AFF = 1'b0,  // decoder v2: affine formats, w_fmt 7 (ADR-0027); needs W_PACK
    parameter bit W_ZP = 1'b0,  // decoder v2: zero point per lane; needs W_AFF
    // Weight rows per beat (ADR-0032). > 1: a WBUF row is W_PAR * N * 4 bits, the burst of
    // a tile is N / W_PAR beats (INT8: twice that), and a codebook / affine tile reads its
    // side row under the first beat (no F_CB0 / F_CB1). Needs W_PACK; 8- and 4-bit formats.
    parameter int unsigned W_PAR = 1,
    parameter bit TFM = 1'b0,  // transformer unit attached: VEC instructions (ADR-0030)
    localparam int unsigned WbW = (W_PAR == 1) ? N * 8 : W_PAR * N * 4,
    localparam int unsigned WbAw = $clog2(WBUF_ROWS),
    localparam int unsigned AbAw = $clog2(ABUF_ROWS),
    localparam int unsigned AccAw = $clog2(ACC_ROWS),
    localparam int unsigned PbAw = $clog2(PBUF_ROWS),
    localparam int unsigned LutAw = $clog2(256 / (AXI_DATA_W / 8))
) (
    input logic clk_i,
    input logic rst_i,
    // Queue head.
    input logic q_valid_i,
    /* verilator lint_off UNUSEDSIGNAL */
    input logic [pulsar_isa_pkg::InsnW-1:0] q_insn_i,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic q_pop_o,
    // Semaphores.
    input logic [3:0] d2c_nz_i,
    output logic d2c_dec_o,
    output logic c2d_inc_o,
    output logic [1:0] chan_o,
    // Scratchpad read ports.
    output logic wb_re_o,
    output logic [WbAw-1:0] wb_raddr_o,
    input logic [WbW-1:0] wb_rdata_i,
    output logic ab_re_o,
    output logic [AbAw-1:0] ab_raddr_o,
    input logic [N*8-1:0] ab_rdata_i,
    output logic pb_re_o,
    output logic [PbAw-1:0] pb_raddr_o,
    input logic [N*32-1:0] pb_rdata_i,
    // Output buffer write port.
    output logic ob_we_o,
    output logic [N/RQ_LANES-1:0] ob_wmask_o,
    output logic [AccAw-1:0] ob_waddr_o,
    output logic [N*8-1:0] ob_wdata_o,
    // Activation LUT writes (from DMA).
    input logic lut_we_i,
    input logic [LutAw-1:0] lut_row_i,
    input logic [AXI_DATA_W-1:0] lut_data_i,
    // Status / performance.
    // Transformer unit: VEC drains the pipeline, starts the unit and waits for it; the
    // unit reads ACC meanwhile.
    output logic vec_start_o,
    input logic vec_done_i,
    input logic vec_acc_re_i,
    input logic [AccAw-1:0] vec_acc_raddr_i,
    output logic [N*32-1:0] acc_rdata_o,

    output logic idle_o,
    output logic perf_row_o,  // an activation row entered the array
    output logic perf_wait_data_o,  // blocked on a DMA->compute token
    output logic perf_wait_drain_o,  // draining / loading parameters
    output logic perf_starve_o  // no instruction available
);


  // ------------------------------------------------------------------ decode (queue head)
  // Address fields are 16 bits in the ISA; bits beyond the buffer depths are ignored.
  /* verilator lint_off UNUSEDSIGNAL */
  logic [3:0] op;
  logic f_acc, f_act, f_wait, f_sig;
  logic [1:0] f_chan;
  logic [15:0] f_w, f_abase, f_sx, f_sy, f_accaddr;
  logic [11:0] f_mx, f_my, f_paddr;
  logic [2:0] f_kx, f_ky;  // POOL kernel size - 1; GEMM / CONV: w_fmt, w_shift
  logic is_mm, is_pool, is_cb, is_vec;
  /* verilator lint_on UNUSEDSIGNAL */

  assign op = q_insn_i[3:0];
  assign is_mm = op == pulsar_isa_pkg::OpGemm || op == pulsar_isa_pkg::OpConv;
  assign is_pool = op == pulsar_isa_pkg::OpPool;
  assign is_vec = TFM && op == pulsar_isa_pkg::OpVec;
  assign is_cb = W_PACK && W_PAR == 1 && is_mm && f_kx[2];  // codebook formats: w_fmt >= 4
  assign f_kx = q_insn_i[pulsar_isa_pkg::FKxLsb+:3];
  assign f_ky = q_insn_i[pulsar_isa_pkg::FKyLsb+:3];
  assign f_acc = q_insn_i[pulsar_isa_pkg::FAccBit];
  assign f_act = q_insn_i[pulsar_isa_pkg::FActBit];
  assign f_wait = q_insn_i[pulsar_isa_pkg::FWaitBit];
  assign f_sig = q_insn_i[pulsar_isa_pkg::FSignalBit];
  assign f_chan = q_insn_i[pulsar_isa_pkg::FChanLsb+:2];
  assign f_w = q_insn_i[pulsar_isa_pkg::FWAddrLsb+:16];
  assign f_abase = q_insn_i[pulsar_isa_pkg::FABaseLsb+:16];
  assign f_sx = (op == pulsar_isa_pkg::OpGemm) ? 16'd1 : q_insn_i[pulsar_isa_pkg::FAStrXLsb+:16];
  assign f_sy = q_insn_i[pulsar_isa_pkg::FAStrYLsb+:16];
  assign f_mx = q_insn_i[pulsar_isa_pkg::FMxLsb+:12];
  assign f_my = (op == pulsar_isa_pkg::OpGemm) ? 12'd1 : q_insn_i[pulsar_isa_pkg::FMyLsb+:12];
  assign f_accaddr = q_insn_i[pulsar_isa_pkg::FAccAddrLsb+:16];
  assign f_paddr = q_insn_i[pulsar_isa_pkg::FPAddrLsb+:12];

  // ------------------------------------------------------------------ shared state
  typedef enum logic [3:0] {
    F_IDLE,
    F_SYNC_WAIT,
    F_SYNC_DRAIN,
    F_ACT_WAIT,
    F_DRAIN,
    F_PRM,
    F_BURST_WAIT,
    F_BURST,
    F_ACT_RUN,
    F_POOL_RUN,
    F_CB0,
    F_CB1,
    F_VEC_DRAIN,
    F_VEC_RUN
  } front_e;

  front_e front_q, prm_next_q;
  logic [1:0] prm_k_q;
  logic [$clog2(N)-1:0] beat_q, beat_last;
  logic [WbAw-1:0] wptr_q;
  logic [23:0] act_i_q, act_m, act_m_q;  // act_m_q: registered ACT row count (timing)

  // Burst landed in the array's shadow registers (W_PACK: 2 cycles after its last beat
  // was issued; else with the last beat).
  logic land;

  // Slot between W-seq and A-seq.
  logic slot_valid_q, slot_bdone_q, slot_acc_q, slot_act_q;
  logic [15:0] slot_abase_q, slot_sx_q, slot_sy_q, slot_accaddr_q;
  logic [11:0] slot_mx_q, slot_my_q;

  // A-seq.
  logic as_busy_q, as_first_q, as_acc_q, as_act_q;
  logic [11:0] as_x_q, as_y_q, as_mx_q, as_my_q;
  logic [15:0] as_row_q, as_line_q, as_sx_q, as_sy_q, as_accaddr_q;

  // Pipeline occupancy.
  logic [15:0] inflight_q, act_inflight_q;
  logic drained, act_busy;

  // POOL window sequencer (f_w = tap_dy, f_acc = sum).
  logic pl_iss, pl_tap_last, pl_pix_last, pl_last_all;
  logic [2:0] pl_j_q, pl_i_q;
  logic [11:0] pl_x_q, pl_y_q;
  logic [15:0] pl_tap_q, pl_tline_q, pl_pix_q, pl_line_q, pl_oaddr_q;
  assign pl_iss = front_q == F_POOL_RUN;
  assign pl_tap_last = pl_j_q == f_kx && pl_i_q == f_ky;
  assign pl_pix_last = pl_x_q == f_mx - 12'd1 && pl_y_q == f_my - 12'd1;
  assign pl_last_all = pl_iss && pl_tap_last && pl_pix_last;

  assign drained = !slot_valid_q && !as_busy_q && inflight_q == '0 && front_q != F_BURST;
  assign act_busy = (slot_valid_q && slot_act_q) || (as_busy_q && as_act_q) || act_inflight_q != '0;

  // ------------------------------------------------------------------ W-seq (front)
  logic burst_start, w_iss, burst_last_now, act_inj, prm_we;
  logic [1:0] prm_sel;

  assign burst_start = front_q == F_BURST_WAIT && !slot_valid_q;
  assign w_iss = burst_start || front_q == F_BURST;
  assign burst_last_now = w_iss && (burst_start ? (N == 1) : (beat_q == beat_last));
  assign act_inj = front_q == F_ACT_RUN;
  assign act_m = 24'(f_mx) * 24'(f_my);
  assign prm_we = front_q == F_PRM && prm_k_q != 2'd0;
  assign prm_sel = prm_k_q - 2'd1;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      front_q <= F_IDLE;
    end else begin
      unique case (front_q)
        F_IDLE: begin
          if (q_valid_i) begin
            if (op == pulsar_isa_pkg::OpSync) begin
              if (f_wait) front_q <= F_SYNC_WAIT;
              else if (f_sig) front_q <= F_SYNC_DRAIN;
            end else if (op == pulsar_isa_pkg::OpAct || is_pool) begin
              front_q <= F_DRAIN;
            end else if (is_mm) begin
              front_q <= f_act ? F_ACT_WAIT : is_cb ? F_CB0 : F_BURST_WAIT;
            end else if (is_vec) begin
              front_q <= F_VEC_DRAIN;
            end
          end
        end
        F_SYNC_WAIT: begin
          if (d2c_nz_i[f_chan]) front_q <= f_sig ? F_SYNC_DRAIN : F_IDLE;
        end
        F_SYNC_DRAIN: if (drained) front_q <= F_IDLE;
        F_ACT_WAIT: begin
          if (!act_busy) begin
            prm_k_q    <= 2'd0;
            prm_next_q <= is_cb ? F_CB0 : F_BURST_WAIT;
            front_q    <= F_PRM;
          end
        end
        F_DRAIN: begin
          if (drained) begin
            prm_k_q    <= 2'd0;
            prm_next_q <= is_pool ? F_POOL_RUN : F_ACT_RUN;
            act_i_q    <= '0;
            act_m_q    <= act_m;
            front_q    <= F_PRM;
          end
        end
        F_PRM: begin
          prm_k_q <= prm_k_q + 2'd1;
          if (prm_k_q == 2'd3) front_q <= prm_next_q;
        end
        F_BURST_WAIT: begin
          if (burst_start) begin
            wptr_q  <= WbAw'(f_w) + WbAw'(1);
            beat_q  <= 1;
            front_q <= (N == 1) ? F_IDLE : F_BURST;
          end
        end
        F_BURST: begin
          wptr_q <= wptr_q + 1'b1;
          beat_q <= beat_q + 1'b1;
          if (burst_last_now) front_q <= F_IDLE;
        end
        F_ACT_RUN: begin
          act_i_q <= act_i_q + 24'd1;
          if (act_i_q == act_m_q - 24'd1) front_q <= F_IDLE;
        end
        F_POOL_RUN: if (pl_last_all) front_q <= F_IDLE;
        F_CB0: front_q <= F_CB1;
        F_CB1: front_q <= F_BURST_WAIT;
        F_VEC_DRAIN: if (drained) front_q <= F_VEC_RUN;
        F_VEC_RUN: if (vec_done_i) front_q <= F_IDLE;
        default: front_q <= F_IDLE;
      endcase
    end
  end

  // POOL window walk: taps j (columns, +1) and i (rows, +tap_dy) of pixel (x, y).
  always_ff @(posedge clk_i) begin
    if (front_q == F_DRAIN) begin
      pl_j_q <= '0;
      pl_i_q <= '0;
      pl_x_q <= '0;
      pl_y_q <= '0;
      pl_tap_q <= f_abase;
      pl_tline_q <= f_abase;
      pl_pix_q <= f_abase;
      pl_line_q <= f_abase;
      pl_oaddr_q <= f_accaddr;
    end else if (pl_iss) begin
      if (!pl_tap_last) begin
        if (pl_j_q != f_kx) begin
          pl_j_q   <= pl_j_q + 3'd1;
          pl_tap_q <= pl_tap_q + 16'd1;
        end else begin
          pl_j_q     <= '0;
          pl_i_q     <= pl_i_q + 3'd1;
          pl_tline_q <= pl_tline_q + f_w;
          pl_tap_q   <= pl_tline_q + f_w;
        end
      end else begin
        pl_j_q     <= '0;
        pl_i_q     <= '0;
        pl_oaddr_q <= pl_oaddr_q + 16'd1;
        if (pl_x_q != f_mx - 12'd1) begin
          pl_x_q     <= pl_x_q + 12'd1;
          pl_pix_q   <= pl_pix_q + f_sx;
          pl_tline_q <= pl_pix_q + f_sx;
          pl_tap_q   <= pl_pix_q + f_sx;
        end else begin
          pl_x_q     <= '0;
          pl_y_q     <= pl_y_q + 12'd1;
          pl_line_q  <= pl_line_q + f_sy;
          pl_pix_q   <= pl_line_q + f_sy;
          pl_tline_q <= pl_line_q + f_sy;
          pl_tap_q   <= pl_line_q + f_sy;
        end
      end
    end
  end

  logic is_sync, is_act;
  assign is_sync = op == pulsar_isa_pkg::OpSync;
  assign is_act = op == pulsar_isa_pkg::OpAct;

  assign q_pop_o = (front_q == F_IDLE && q_valid_i && is_sync && !f_wait && !f_sig) ||
                   (front_q == F_IDLE && q_valid_i && !is_sync && !is_act && !is_mm && !is_pool &&
                    !is_vec) ||
                   (front_q == F_VEC_RUN && vec_done_i) ||
                   (front_q == F_SYNC_WAIT && d2c_nz_i[f_chan] && !f_sig) ||
                   (front_q == F_SYNC_DRAIN && drained) ||
                   burst_start ||
                   (act_inj && act_i_q == act_m_q - 24'd1) ||
                   pl_last_all;
  assign d2c_dec_o = front_q == F_SYNC_WAIT && d2c_nz_i[f_chan];
  assign c2d_inc_o = front_q == F_SYNC_DRAIN && drained;
  assign chan_o = f_chan;

  assign wb_re_o = w_iss;
  // The side row of a codebook / affine tile: F_CB0, or under the first beat (W_PAR > 1).
  logic side_rd;
  assign side_rd = W_PACK && W_PAR != 1 && burst_start && f_kx[2];
  assign pb_re_o = (front_q == F_PRM && prm_k_q != 2'd3) || front_q == F_CB0 || side_rd;
  assign pb_raddr_o = PbAw'(f_paddr) + ((front_q == F_CB0 || side_rd) ? PbAw'(3) : PbAw'(prm_k_q));

  // Weight path to the array: direct (W_PACK = 0) or through the decoder.
  logic arr_w_valid, arr_w_last;
  logic [N*8-1:0] arr_w_row;
  logic [N-1:0] arr_wp_valid;
  logic [W_PAR*N*8-1:0] arr_wp_row;
  logic w_valid_q, w_last_q;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      w_valid_q <= 1'b0;
      w_last_q  <= 1'b0;
    end else begin
      w_valid_q <= w_iss;
      w_last_q  <= burst_last_now;
    end
  end

  if (W_PACK && W_PAR != 1) begin : g_wpar
    // One WBUF row per beat; the beats of a tile by its format.
    localparam int unsigned BeatW = $clog2(2 * N / W_PAR);
    logic [2:0] fmt, fmt_q, sh, sh_q;
    logic [1:0] land_q, side_sel_q;
    logic cb_we_q;
    logic [$clog2(N)-1:0] last_q;

    assign fmt = burst_start ? f_kx : fmt_q;
    assign sh = burst_start ? f_ky : sh_q;
    assign beat_last = last_q;
    assign wb_raddr_o = burst_start ? WbAw'(f_w) : wptr_q;

    always_ff @(posedge clk_i) begin
      if (burst_start) begin
        fmt_q      <= f_kx;
        sh_q       <= f_ky;
        side_sel_q <= f_ky[1:0];
        last_q     <= $clog2(N)'((f_kx == 3'd0) ? 2 * N / W_PAR - 1 : N / W_PAR - 1);
      end
    end

    always_ff @(posedge clk_i) begin
      if (rst_i) begin
        land_q  <= '0;
        cb_we_q <= 1'b0;
      end else begin
        land_q  <= {land_q[0], burst_last_now};
        cb_we_q <= side_rd;
      end
    end
    assign land = land_q[1];

    pulsar_wdec_par #(
        .N    (N),
        .W_PAR(W_PAR),
        .W_AFF(W_AFF),
        .W_ZP (W_ZP)
    ) u_wdec (
        .clk_i,
        .rst_i,
        .iss_i     (w_iss),
        .beat_i    (burst_start ? '0 : BeatW'(beat_q)),
        .fmt_i     (fmt),
        .shift_i   (sh),
        .row_i     (wb_rdata_i),
        .cb_we_i   (cb_we_q),
        .cb_row_i  (pb_rdata_i),
        .side_sel_i(side_sel_q),
        .w_valid_o (arr_wp_valid),
        .w_row_o   (arr_wp_row)
    );

    assign arr_w_valid = 1'b0;
    assign arr_w_last  = 1'b0;
    assign arr_w_row   = '0;
    logic unused_wpar;
    assign unused_wpar = &{1'b0, w_valid_q, w_last_q};
  end else if (W_PACK) begin : g_wdec
    assign beat_last    = $clog2(N)'(N - 1);
    assign arr_wp_valid = '0;
    assign arr_wp_row   = '0;
    // Bit position of the beat inside the packed tile, in units of N bits (= bits per
    // lane): beat k starts at k * b. The row read is the one holding the beat's last bit.
    localparam int unsigned PosW = $clog2(N) + 4;
    logic [2:0] fmt, fmt_q, sh, sh_q;
    logic [3:0] bits;
    logic [PosW-1:0] pos, pos_q, pos_hi;
    logic [WbAw-1:0] wbase_q;
    logic [1:0] land_q;

    assign fmt = burst_start ? f_kx : fmt_q;
    assign sh  = burst_start ? f_ky : sh_q;
    always_comb begin
      unique case (fmt)
        3'd0: bits = 4'd8;
        3'd1, 3'd4: bits = 4'd4;
        3'd2, 3'd5: bits = 4'd3;
        3'd7: bits = sh[2] ? 4'd3 : 4'd4;  // affine (W_AFF): w_shift[2] = 3-bit codes
        default: bits = 4'd2;
      endcase
    end
    assign pos = burst_start ? '0 : pos_q;
    assign pos_hi = pos + PosW'(bits) - PosW'(1);
    assign wb_raddr_o = (burst_start ? WbAw'(f_w) : wbase_q) + WbAw'(pos_hi[PosW-1:3]);

    always_ff @(posedge clk_i) begin
      if (burst_start) begin
        fmt_q   <= f_kx;
        sh_q    <= f_ky;
        wbase_q <= WbAw'(f_w);
      end
      if (w_iss) pos_q <= pos + PosW'(bits);
    end

    always_ff @(posedge clk_i) begin
      if (rst_i) land_q <= '0;
      else land_q <= {land_q[0], burst_last_now};
    end
    assign land = land_q[1];

    pulsar_wdec #(
        .N    (N),
        .W_AFF(W_AFF),
        .W_ZP (W_ZP)
    ) u_wdec (
        .clk_i,
        .rst_i,
        .iss_i     (w_iss),
        .last_i    (burst_last_now),
        .osel_i    ({pos[PosW-1:3] == pos_hi[PosW-1:3], pos[2:0]}),
        .fmt_i     (fmt),
        .shift_i   (sh),
        .row_i     (wb_rdata_i),
        .cb_we_i   (front_q == F_CB1),
        .cb_row_i  (pb_rdata_i),
        .side_sel_i(f_ky[1:0]),
        .w_valid_o (arr_w_valid),
        .w_last_o  (arr_w_last),
        .w_row_o   (arr_w_row)
    );

    logic unused_wdec;
    assign unused_wdec = &{1'b0, wptr_q, w_valid_q, w_last_q, pos_hi[2:0]};
  end else begin : g_raw
    assign beat_last    = $clog2(N)'(N - 1);
    assign arr_wp_valid = '0;
    assign arr_wp_row   = '0;
    assign wb_raddr_o   = burst_start ? WbAw'(f_w) : wptr_q;
    assign land         = burst_last_now;
    assign arr_w_valid  = w_valid_q;
    assign arr_w_last   = w_last_q;
    assign arr_w_row    = wb_rdata_i;
  end

  // ------------------------------------------------------------------ slot + A-seq
  logic as_last, take, as_iss;
  assign as_iss = as_busy_q;
  assign as_last = as_busy_q && as_x_q == as_mx_q - 12'd1 && as_y_q == as_my_q - 12'd1;
  assign take = slot_valid_q && (slot_bdone_q || land) && (!as_busy_q || as_last);

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      slot_valid_q <= 1'b0;
      as_busy_q    <= 1'b0;
    end else begin
      // Slot.
      if (burst_start) begin
        slot_valid_q   <= 1'b1;
        slot_bdone_q   <= N == 1 && !W_PACK;
        slot_acc_q     <= f_acc;
        slot_act_q     <= f_act;
        slot_abase_q   <= f_abase;
        slot_sx_q      <= f_sx;
        slot_sy_q      <= f_sy;
        slot_mx_q      <= f_mx;
        slot_my_q      <= f_my;
        slot_accaddr_q <= f_accaddr;
      end else if (take) begin
        slot_valid_q <= 1'b0;
      end else if (land) begin
        slot_bdone_q <= 1'b1;
      end
      // A-seq.
      if (take) begin
        as_busy_q    <= 1'b1;
        as_first_q   <= 1'b1;
        as_acc_q     <= slot_acc_q;
        as_act_q     <= slot_act_q;
        as_x_q       <= '0;
        as_y_q       <= '0;
        as_mx_q      <= slot_mx_q;
        as_my_q      <= slot_my_q;
        as_sx_q      <= slot_sx_q;
        as_sy_q      <= slot_sy_q;
        as_row_q     <= slot_abase_q;
        as_line_q    <= slot_abase_q;
        as_accaddr_q <= slot_accaddr_q;
      end else if (as_iss) begin
        if (as_last) begin
          as_busy_q <= 1'b0;
        end else begin
          as_first_q   <= 1'b0;
          as_accaddr_q <= as_accaddr_q + 16'd1;
          if (as_x_q == as_mx_q - 12'd1) begin
            as_x_q    <= '0;
            as_y_q    <= as_y_q + 12'd1;
            as_line_q <= as_line_q + as_sy_q;
            as_row_q  <= as_line_q + as_sy_q;
          end else begin
            as_x_q   <= as_x_q + 12'd1;
            as_row_q <= as_row_q + as_sx_q;
          end
        end
      end
    end
  end

  assign ab_re_o = as_iss || pl_iss;
  assign ab_raddr_o = pl_iss ? AbAw'(pl_tap_q) : AbAw'(as_row_q);

  // ------------------------------------------------------------------ POOL reduction
  // t: read of a tap issued; t+1: ABUF data, reduced into pl_red_q; t+2 (after the last
  // tap): result row valid for WB0. 16-bit lanes hold any sum of <= 64 INT8 values.
  localparam int unsigned TagWp = AccAw + 2;
  logic pl_rd_q, pl_first_q, pl_last_q, pl_sum_q, pl_out_q;
  logic [TagWp-1:0] pl_tag1_q, pl_tag_q;
  logic [N*16-1:0] pl_red_q;
  logic [N*32-1:0] pl_row;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      pl_rd_q  <= 1'b0;
      pl_out_q <= 1'b0;
    end else begin
      pl_rd_q  <= pl_iss;
      pl_out_q <= pl_rd_q && pl_last_q;
    end
  end
  always_ff @(posedge clk_i) begin
    pl_first_q <= pl_j_q == '0 && pl_i_q == '0;
    pl_last_q  <= pl_tap_last;
    pl_sum_q   <= f_acc;
    pl_tag1_q  <= {f_act, 1'b0, AccAw'(pl_oaddr_q)};
    pl_tag_q   <= pl_tag1_q;
  end

  for (genvar c = 0; c < N; c++) begin : g_pool
    logic signed [15:0] d, r;
    assign d = 16'(signed'(ab_rdata_i[c*8+:8]));
    assign r = signed'(pl_red_q[c*16+:16]);
    always_ff @(posedge clk_i) begin
      if (pl_rd_q) begin
        if (pl_first_q) pl_red_q[c*16+:16] <= d;
        else if (pl_sum_q) pl_red_q[c*16+:16] <= r + d;
        else pl_red_q[c*16+:16] <= (d > r) ? d : r;
      end
    end
    assign pl_row[c*32+:32] = 32'(r);
  end

  // ------------------------------------------------------------------ array
  logic a_valid_q, a_flip_q;
  logic arr_valid, arr_flip;
  logic [N*32-1:0] arr_row;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      a_valid_q <= 1'b0;
      a_flip_q  <= 1'b0;
    end else begin
      a_valid_q <= as_iss;
      a_flip_q  <= as_iss && as_first_q;
    end
  end

  if (W_PAR == 1) begin : g_arr
    pulsar_systolic_array #(
        .N        (N),
        .IN_W     (8),
        .ACC_W    (32),
        .DSP_CHAIN(DSP_CHAIN),
        .USE_DSP  (USE_DSP)
    ) u_array (
        .clk_i,
        .rst_i,
        .w_valid_i  (arr_w_valid),
        .w_last_i   (arr_w_last),
        .w_row_i    (arr_w_row),
        .a_valid_i  (a_valid_q),
        .a_flip_i   (a_flip_q),
        .a_row_i    (ab_rdata_i),
        .out_valid_o(arr_valid),
        .out_flip_o (arr_flip),
        .out_row_o  (arr_row)
    );
    logic unused_wp;
    assign unused_wp = &{1'b0, arr_wp_valid, arr_wp_row};
  end else begin : g_arr_par
    pulsar_systolic_array_par #(
        .N        (N),
        .IN_W     (8),
        .ACC_W    (32),
        .DSP_CHAIN(DSP_CHAIN),
        .USE_DSP  (USE_DSP),
        .W_PAR    (W_PAR)
    ) u_array (
        .clk_i,
        .rst_i,
        .wp_valid_i (arr_wp_valid),
        .wp_row_i   (arr_wp_row),
        .a_valid_i  (a_valid_q),
        .a_flip_i   (a_flip_q),
        .a_row_i    (ab_rdata_i),
        .out_valid_o(arr_valid),
        .out_flip_o (arr_flip),
        .out_row_o  (arr_row)
    );
    logic unused_w;
    assign unused_w = &{1'b0, arr_w_valid, arr_w_last, arr_w_row};
  end

  // ------------------------------------------------------------------ tags
  localparam int unsigned TagW = AccAw + 2;  // {act, acc, addr}
  localparam int unsigned TagDepth = 2 ** $clog2(2 * N + 4);
  logic [TagW-1:0] tag_in, tag_head;
  logic tag_empty, tag_full;
  logic [$clog2(TagDepth):0] tag_cnt;

  assign tag_in = {as_act_q, as_acc_q, AccAw'(as_accaddr_q)};

  pulsar_fifo #(
      .WIDTH(TagW),
      .DEPTH(TagDepth)
  ) u_tags (
      .clk_i,
      .rst_i,
      .flush_i(1'b0),
      .push_i (as_iss),
      .data_i (tag_in),
      .full_o (tag_full),
      .pop_i  (arr_valid),
      .data_o (tag_head),
      .empty_o(tag_empty),
      .count_o(tag_cnt)
  );

  // ------------------------------------------------------------------ write-back
  logic wb0_valid;
  logic [TagW-1:0] wb0_tag;
  logic [N*32-1:0] wb0_row;
  // Sources are mutually exclusive: ACT and POOL start only on a drained pipeline, and
  // a GEMM/CONV after a POOL reaches WB0 >= 3N cycles after its first row was issued.
  assign wb0_valid = arr_valid || act_inj || pl_out_q;
  assign wb0_tag   = arr_valid ? tag_head :
                     act_inj ? {1'b1, 1'b1, AccAw'(f_accaddr) + AccAw'(act_i_q)} : pl_tag_q;
  assign wb0_row = arr_valid ? arr_row : act_inj ? '0 : pl_row;

  logic wb1_valid_q;
  logic [TagW-1:0] wb1_tag_q;
  logic [N*32-1:0] wb1_row_q, acc_rdata, wb1_sum;
  logic wb1_acc, wb1_act;
  logic [AccAw-1:0] wb1_addr;
  assign {wb1_act, wb1_acc, wb1_addr} = wb1_tag_q;

  always_ff @(posedge clk_i) begin
    if (rst_i) wb1_valid_q <= 1'b0;
    else wb1_valid_q <= wb0_valid;
  end
  always_ff @(posedge clk_i) begin
    wb1_tag_q <= wb0_tag;
    wb1_row_q <= wb0_row;
  end

  for (genvar c = 0; c < N; c++) begin : g_sum
    assign wb1_sum[c*32+:32] = wb1_row_q[c*32+:32] + (wb1_acc ? acc_rdata[c*32+:32] : 32'd0);
  end

  logic acc_we;
  assign acc_we = wb1_valid_q && !wb1_act;

  pulsar_sram_1r1w #(
      .WIDTH(N * 32),
      .DEPTH(ACC_ROWS)
  ) u_acc (
      .clk_i,
      .we_i   (acc_we),
      .waddr_i(wb1_addr),
      .wdata_i(wb1_sum),
      .wmask_i(1'b1),
      .re_i   ((wb0_valid && wb0_tag[AccAw]) || (front_q == F_VEC_RUN && vec_acc_re_i)),
      .raddr_i((front_q == F_VEC_RUN) ? vec_acc_raddr_i : wb0_tag[AccAw-1:0]),
      .rdata_o(acc_rdata)
  );

  // ------------------------------------------------------------------ post-processing
  // RQ_LANES = N: one lane per channel, rows go straight from WB1 into the unit.
  // RQ_LANES < N (ADR-0013): act rows are parked in a requantization buffer (RQB); a
  // small engine feeds them group by group (N / RQ_LANES cycles per row) through a
  // shared unit while the array keeps computing; OBUF is written per group.
  localparam int unsigned Groups = N / RQ_LANES;
  localparam int unsigned GW = (Groups > 1) ? $clog2(Groups) : 1;

  logic pp_in_valid, pp_valid, row_done;
  logic [AccAw-1:0] pp_in_tag, pp_tag;
  logic [GW-1:0] pp_in_grp, pp_grp;
  logic [RQ_LANES*32-1:0] pp_in_acc;
  logic [ RQ_LANES*8-1:0] pp_row;

  if (Groups == 1) begin : g_inline
    assign pp_in_valid = wb1_valid_q && wb1_act;
    assign pp_in_tag   = wb1_addr;
    assign pp_in_grp   = '0;
    assign pp_in_acc   = wb1_sum;
    assign row_done    = pp_valid;
    assign ob_wmask_o  = 1'b1;
    logic unused_grp;
    assign unused_grp = &{1'b0, pp_grp};
  end else begin : g_shared
    logic rq_empty, rq_full, start, e_busy_q;
    logic [AccAw-1:0] rq_head, e_addr_q;
    logic [GW-1:0] e_g_q;
    logic [$clog2(ACC_ROWS):0] rq_cnt;
    logic [N*32-1:0] rqb_rdata;

    pulsar_sram_1r1w #(
        .WIDTH(N * 32),
        .DEPTH(ACC_ROWS)
    ) u_rqb (
        .clk_i,
        .we_i   (wb1_valid_q && wb1_act),
        .waddr_i(wb1_addr),
        .wdata_i(wb1_sum),
        .wmask_i(1'b1),
        .re_i   (start),
        .raddr_i(rq_head),
        .rdata_o(rqb_rdata)
    );

    pulsar_fifo #(
        .WIDTH(AccAw),
        .DEPTH(ACC_ROWS)
    ) u_rqq (
        .clk_i,
        .rst_i,
        .flush_i(1'b0),
        .push_i (wb1_valid_q && wb1_act),
        .data_i (wb1_addr),
        .full_o (rq_full),
        .pop_i  (start),
        .data_o (rq_head),
        .empty_o(rq_empty),
        .count_o(rq_cnt)
    );

    assign start = !rq_empty && (!e_busy_q || e_g_q == GW'(Groups - 1));

    always_ff @(posedge clk_i) begin
      if (rst_i) begin
        e_busy_q <= 1'b0;
        e_g_q    <= '0;
      end else if (start) begin
        e_busy_q <= 1'b1;
        e_g_q    <= '0;
      end else if (e_busy_q) begin
        e_busy_q <= e_g_q != GW'(Groups - 1);
        e_g_q    <= e_g_q + 1'b1;
      end
    end
    always_ff @(posedge clk_i) begin
      if (start) e_addr_q <= rq_head;
    end

    assign pp_in_valid = e_busy_q;
    assign pp_in_tag   = e_addr_q;
    assign pp_in_grp   = e_g_q;
    assign pp_in_acc   = rqb_rdata[e_g_q*RQ_LANES*32+:RQ_LANES*32];
    assign row_done    = pp_valid && pp_grp == GW'(Groups - 1);
    assign ob_wmask_o  = Groups'(1) << pp_grp;

    logic unused_rq;
    assign unused_rq = &{1'b0, rq_full, rq_cnt};
  end

  pulsar_postproc #(
      .N      (N),
      .LANES  (RQ_LANES),
      .TAG_W  (AccAw),
      .LUT_W  (AXI_DATA_W),
      .HAS_LUT(ACT_LUT)
  ) u_post (
      .clk_i,
      .rst_i,
      .prm_we_i   (prm_we),
      .prm_sel_i  (prm_sel),
      .prm_row_i  (pb_rdata_i),
      .lut_we_i,
      .lut_row_i,
      .lut_data_i,
      .in_valid_i (pp_in_valid),
      .in_tag_i   (pp_in_tag),
      .in_grp_i   (pp_in_grp),
      .in_acc_i   (pp_in_acc),
      .out_valid_o(pp_valid),
      .out_tag_o  (pp_tag),
      .out_grp_o  (pp_grp),
      .out_row_o  (pp_row)
  );

  assign ob_we_o = pp_valid;
  assign ob_waddr_o = pp_tag;
  assign ob_wdata_o = {Groups{pp_row}};

  // ------------------------------------------------------------------ occupancy
  logic row_in, act_row_in;
  logic pl_row_in;
  assign pl_row_in = pl_iss && pl_tap_last;
  assign row_in = as_iss || act_inj || pl_row_in;
  assign act_row_in = (as_iss && as_act_q) || act_inj || (pl_row_in && f_act);

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      inflight_q     <= '0;
      act_inflight_q <= '0;
    end else begin
      inflight_q <= inflight_q + 16'(row_in) - 16'(acc_we) - 16'(row_done);
      act_inflight_q <= act_inflight_q + 16'(act_row_in) - 16'(row_done);
    end
  end

  // ------------------------------------------------------------------ status
  assign vec_start_o = front_q == F_VEC_DRAIN && drained;
  assign acc_rdata_o = acc_rdata;

  assign idle_o = front_q == F_IDLE && !q_valid_i && drained;
  assign perf_row_o = as_iss;
  assign perf_wait_data_o = front_q == F_SYNC_WAIT && !d2c_nz_i[f_chan];
  assign perf_wait_drain_o = (front_q == F_SYNC_DRAIN && !drained) || front_q == F_ACT_WAIT ||
                             front_q == F_DRAIN || front_q == F_PRM ||
                             front_q == F_CB0 || front_q == F_CB1 ||
                             front_q == F_VEC_DRAIN || front_q == F_VEC_RUN;
  assign perf_starve_o = front_q == F_IDLE && !q_valid_i;

  logic unused_ok;
  assign unused_ok = &{1'b0, arr_flip, tag_empty, tag_full, tag_cnt};

endmodule
