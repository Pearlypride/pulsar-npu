// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_tfm — the transformer unit (stage 18, ADR-0030): the operations of a decoder
// block that are not a weight tile. One VEC instruction = one operation; the bit-exact
// model with the arithmetic of every operation is sw/pulsar/golden/tfm.py.
//
// Timing: an operation is SETUP, then passes (PREP, ISSUE of one element or row per
// cycle, FLUSH of a fixed length) and fixed-length iterations (square root, division).
// Every length depends on the instruction and the shape registers only, never on data:
// pulsar.perf.tfm.cycles() is the same sum.
//
//   element pipe   s1 RAM data, s2 / s3 select (LUT, exponent, shift), s4 / s5 18 x 18
//                  pre-multiply, s6 .. s8 34 x 34 multiply, s9 round, s10 shift,
//                  s11 saturate (+ residual add), s12 write
//   dot pipe       KV row and query row (or probability) -> 16 products -> sum tree
//                  (scores) or per-lane accumulators (mix)
//   rope pipe      two elements of a pair, four products, two sums
//
// N must be 16 (rows of 128 bit); head_dim a multiple of 16 and at most 16 * MaxR.

module pulsar_tfm #(
    parameter int unsigned N = 16,
    parameter int unsigned AXI_DATA_W = 128,
    parameter int unsigned ACC_ROWS = 1024,
    parameter int unsigned ABUF_ROWS = 4096,
    parameter int unsigned KV_ROWS = 65536,  // rows of N bytes: blocks * context * 2 * d / N
    parameter int unsigned KV_LAT = 3,  // read latency of the KV memory (>= 2)
    // Logits compared per cycle by ARGMAX (ADR-0032): 1, or N with a port of N words of
    // 32 bit (a LOAD V beat is then also kept whole, as the multipliers of N logits).
    parameter int unsigned AMAX_PAR = 1,
    // Elements of a vector (the scratch vectors TA / TB of an MLP): 2**VEC_AW (stage 23).
    parameter int unsigned VEC_AW = 10,
    parameter bit KV_BRAM = 1'b0,  // the key / value memory in block RAM slices (KV_LAT >= 8)
    localparam int unsigned AccAw = $clog2(ACC_ROWS),
    localparam int unsigned AbAw = $clog2(ABUF_ROWS),
    localparam int unsigned KvAw = $clog2(KV_ROWS),
    localparam int unsigned LutAw = $clog2(256 / (AXI_DATA_W / 8))
) (
    input logic clk_i,
    input logic rst_i,
    // One operation: start_i with the instruction, done_o one cycle when it has finished.
    input logic start_i,
    /* verilator lint_off UNUSEDSIGNAL */
    input logic [pulsar_isa_pkg::InsnW-1:0] insn_i,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic done_o,
    // Registers of the host.
    /* verilator lint_off UNUSEDSIGNAL */
    input logic [15:0] token_i,
    input logic [15:0] pos_i,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [15:0] next_o,
    // ACC read port (the array is drained while an operation runs).
    output logic acc_re_o,
    output logic [AccAw-1:0] acc_raddr_o,
    input logic [N*32-1:0] acc_rdata_i,
    // ABUF write port.
    output logic ab_we_o,
    output logic [AbAw-1:0] ab_waddr_o,
    output logic [N*8-1:0] ab_wdata_o,
    // Parameter memory writes (LOAD V) and activation table writes (LOAD L), from the DMA.
    input logic vp_we_i,
    input logic [9:0] vp_row_i,
    input logic [AXI_DATA_W-1:0] vp_data_i,
    input logic lut_we_i,
    input logic [LutAw-1:0] lut_row_i,
    input logic [AXI_DATA_W-1:0] lut_data_i
);

  localparam int unsigned SetupC = 6;  // cycles of SETUP
  localparam int unsigned FlushC = 24;  // cycles of FLUSH (the longest pipe is 17)
  localparam int unsigned SqrtC = 31;
  localparam int unsigned DivC = 49;
  localparam int unsigned MaxR = 4;  // rows of N per head
  localparam int unsigned TAw = VEC_AW;  // elements per vector

  // ------------------------------------------------------------------ instruction, shape
  typedef enum logic [3:0] {
    SubEmb  = 4'd0,
    SubRq   = 4'd1,
    SubNorm = 4'd2,
    SubRope = 4'd3,
    SubAttn = 4'd4,
    SubMlp  = 4'd5,
    SubAmax = 4'd6,
    SubCfg  = 4'd7
  } sub_e;

  logic [3:0] sub_q;
  logic [15:0] n_q, src_q, dst_q, p_q, aux_q, aux2_q;
  logic [10:0] d_q;  // shape registers (CFG)
  logic [ 5:0] heads_q;
  logic [ 6:0] hd_q;
  logic [ 8:0] ctx_q;
  logic [ 6:0] dr;  // rows per vector
  logic [ 2:0] hr;  // rows per head
  logic [ 5:0] h2;  // pairs per head
  assign dr = d_q[10:4];
  assign hr = hd_q[6:4];
  assign h2 = hd_q[6:1];

  // ------------------------------------------------------------------ sequencer
  typedef enum logic [2:0] {
    S_IDLE,
    S_SETUP,
    S_PREP,
    S_ISSUE,
    S_FLUSH,
    S_ITER,
    S_DONE
  } state_e;
  typedef enum logic [3:0] {
    P_EMB,
    P_RQ,
    P_N1,
    P_N2,
    P_N3,
    P_ROPE,
    P_COPY,
    P_SCORE,
    P_EXP,
    P_PROB,
    P_MIX,
    P_MRQ,
    P_MLP,
    P_AMAX,
    P_SQRT,
    P_DIV
  } pass_e;

  state_e st_q;
  pass_e pass_q, pass_nxt;
  logic pass_last;  // no pass follows pass_q
  logic [15:0] cnt_q, len, len1_q;  // len1_q: length of the pass - 1 (registered in S_PREP)
  logic [5:0] w_q;  // SETUP / FLUSH / ITER counter
  logic [5:0] h_q;  // head (ATTN)
  logic [9:0] hbase_q;  // h * head_dim
  logic [6:0] hrow_q;  // h * rows per head
  logic iter_pass, issue, issue_last, flush_last, iter_last;

  assign iter_pass = pass_q == P_SQRT || pass_q == P_DIV;
  assign issue = st_q == S_ISSUE;
  assign issue_last = issue && cnt_q == len1_q;
  assign flush_last = st_q == S_FLUSH && w_q == 6'(FlushC - 1);
  assign iter_last = st_q == S_ITER && w_q == ((pass_q == P_SQRT) ? 6'(SqrtC - 1) : 6'(DivC - 1));

  always_comb begin
    unique case (pass_q)
      P_EMB, P_N1, P_N2, P_N3, P_ROPE, P_COPY: len = 16'(d_q);
      P_SCORE, P_MIX: len = 16'(ctx_q) * 16'(hr);
      P_EXP, P_PROB: len = 16'(ctx_q);
      P_MRQ: len = 16'(hd_q);
      P_AMAX: len = (AMAX_PAR > 1) ? 16'(n_q[15:4]) : n_q;
      default: len = n_q;  // P_RQ, P_MLP
    endcase
  end

  always_comb begin
    pass_nxt  = pass_q;
    pass_last = 1'b0;
    unique case (pass_q)
      P_N1: pass_nxt = P_N2;
      P_N2: pass_nxt = P_SQRT;
      P_SQRT: pass_nxt = P_DIV;
      P_DIV: pass_nxt = (sub_q == SubNorm) ? P_N3 : P_PROB;
      P_ROPE: pass_nxt = P_COPY;
      P_SCORE: pass_nxt = P_EXP;
      P_EXP: pass_nxt = P_DIV;
      P_PROB: pass_nxt = P_MIX;
      P_MIX: pass_nxt = P_MRQ;
      P_MRQ: begin
        pass_nxt  = P_SCORE;
        pass_last = h_q == heads_q - 6'd1;
      end
      default: pass_last = 1'b1;  // P_EMB, P_RQ, P_N3, P_COPY, P_MLP, P_AMAX
    endcase
  end

  logic pass_end, pass_start;
  assign pass_end   = flush_last || iter_last;
  assign pass_start = st_q == S_PREP;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      st_q <= S_IDLE;
    end else begin
      unique case (st_q)
        S_IDLE: begin
          if (start_i) begin
            st_q <= (insn_i[7:4] == SubCfg) ? S_DONE : S_SETUP;
            w_q  <= '0;
          end
        end
        S_SETUP: begin
          w_q <= w_q + 6'd1;
          if (w_q == 6'(SetupC - 1)) st_q <= S_PREP;
        end
        S_PREP: begin
          cnt_q <= '0;
          len1_q <= len - 16'd1;
          w_q <= '0;
          st_q <= iter_pass ? S_ITER : S_ISSUE;
        end
        S_ISSUE: begin
          cnt_q <= cnt_q + 16'd1;
          if (issue_last) st_q <= S_FLUSH;
        end
        S_FLUSH, S_ITER: begin
          w_q <= w_q + 6'd1;
          if (pass_end) st_q <= pass_last ? S_DONE : S_PREP;
        end
        S_DONE:  st_q <= S_IDLE;
        default: st_q <= S_IDLE;
      endcase
    end
  end

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      d_q     <= '0;
      heads_q <= '0;
      hd_q    <= '0;
      ctx_q   <= '0;
    end else if (st_q == S_IDLE && start_i && insn_i[7:4] == SubCfg) begin
      d_q     <= insn_i[8+:11];
      heads_q <= insn_i[24+:6];
      hd_q    <= insn_i[40+:7];
      ctx_q   <= insn_i[56+:9];
    end
  end

  always_ff @(posedge clk_i) begin
    if (st_q == S_IDLE && start_i) begin
      sub_q  <= insn_i[7:4];
      n_q    <= insn_i[8+:16];
      src_q  <= insn_i[24+:16];
      dst_q  <= insn_i[40+:16];
      p_q    <= insn_i[56+:16];
      aux_q  <= insn_i[72+:16];
      aux2_q <= insn_i[88+:16];
      unique case (insn_i[7:4])
        SubEmb:  pass_q <= P_EMB;
        SubRq:   pass_q <= P_RQ;
        SubNorm: pass_q <= P_N1;
        SubRope: pass_q <= P_ROPE;
        SubAttn: pass_q <= P_SCORE;
        SubMlp:  pass_q <= P_MLP;
        default: pass_q <= P_AMAX;
      endcase
      h_q     <= '0;
      hbase_q <= '0;
      hrow_q  <= '0;
    end else if (pass_end && !pass_last) begin
      pass_q <= pass_nxt;
      if (pass_q == P_MRQ) begin
        h_q     <= h_q + 6'd1;
        hbase_q <= hbase_q + 10'(hd_q);
        hrow_q  <= hrow_q + 7'(hr);
      end
    end
  end

  assign done_o = st_q == S_DONE;

  // ------------------------------------------------------------------ memories
  logic x_we;
  logic [TAw-1:0] x_waddr, x_raddr;
  logic [15:0] x_wdata, x_rd;
  logic ta_we, tb_we;
  logic [TAw-1:0] ta_waddr, ta_raddr, tb_waddr;
  logic [7:0] ta_wdata, ta_rd, tb_wdata, tb_rd;
  logic qb_we;
  logic [5:0] qb_waddr, qb_raddr;
  logic [N*8-1:0] qb_rd, row_data;
  logic zr_we;
  logic [8:0] zr_waddr, zr_raddr;
  logic [31:0] zr_wdata, zr_rd;
  logic kv_we;
  logic [KvAw-1:0] kv_waddr, kv_raddr;
  logic [N*8-1:0] kv_rd;
  logic [9:0] vp_raddr;
  logic [N*8-1:0] vp_rd;
  logic [LutAw-1:0] lut_raddr;
  logic [AXI_DATA_W-1:0] lut_rd;

  pulsar_sram_1r1w #(
      .WIDTH(16),
      .DEPTH(2 ** TAw)
  ) u_x (
      .clk_i,
      .we_i(x_we),
      .waddr_i(x_waddr),
      .wdata_i(x_wdata),
      .wmask_i(1'b1),
      .re_i(1'b1),
      .raddr_i(x_raddr),
      .rdata_o(x_rd)
  );
  pulsar_sram_1r1w #(
      .WIDTH(8),
      .DEPTH(2 ** TAw)
  ) u_ta (
      .clk_i,
      .we_i(ta_we),
      .waddr_i(ta_waddr),
      .wdata_i(ta_wdata),
      .wmask_i(1'b1),
      .re_i(1'b1),
      .raddr_i(ta_raddr),
      .rdata_o(ta_rd)
  );
  pulsar_sram_1r1w #(
      .WIDTH(8),
      .DEPTH(2 ** TAw)
  ) u_tb (
      .clk_i,
      .we_i(tb_we),
      .waddr_i(tb_waddr),
      .wdata_i(tb_wdata),
      .wmask_i(1'b1),
      .re_i(1'b1),
      .raddr_i(cnt_q[TAw-1:0]),
      .rdata_o(tb_rd)
  );
  pulsar_sram_1r1w #(
      .WIDTH(N * 8),
      .DEPTH(64)
  ) u_qb (
      .clk_i,
      .we_i(qb_we),
      .waddr_i(qb_waddr),
      .wdata_i(row_data),
      .wmask_i(1'b1),
      .re_i(1'b1),
      .raddr_i(qb_raddr),
      .rdata_o(qb_rd)
  );
  pulsar_sram_1r1w #(
      .WIDTH(32),
      .DEPTH(512)
  ) u_zr (
      .clk_i,
      .we_i(zr_we),
      .waddr_i(zr_waddr),
      .wdata_i(zr_wdata),
      .wmask_i(1'b1),
      .re_i(1'b1),
      .raddr_i(zr_raddr),
      .rdata_o(zr_rd)
  );
  pulsar_sram_1r1w #(
      .WIDTH(N * 8),
      .DEPTH(1024)
  ) u_vp (
      .clk_i,
      .we_i(vp_we_i),
      .waddr_i(vp_row_i),
      .wdata_i(vp_data_i[N*8-1:0]),
      .wmask_i(1'b1),
      .re_i(1'b1),
      .raddr_i(vp_raddr),
      .rdata_o(vp_rd)
  );
  pulsar_sram_1r1w #(
      .WIDTH(AXI_DATA_W),
      .DEPTH(256 / (AXI_DATA_W / 8))
  ) u_lut (
      .clk_i,
      .we_i(lut_we_i),
      .waddr_i(lut_row_i),
      .wdata_i(lut_data_i),
      .wmask_i(1'b1),
      .re_i(1'b1),
      .raddr_i(lut_raddr),
      .rdata_o(lut_rd)
  );
  pulsar_sram_pipe #(
      .WIDTH (N * 8),
      .DEPTH (KV_ROWS),
      .RD_LAT(KV_LAT),
      .BRAM  (KV_BRAM)
  ) u_kv (
      .clk_i,
      .we_i(kv_we),
      .waddr_i(kv_waddr),
      .wdata_i(row_data),
      .raddr_i(kv_raddr),
      .rdata_o(kv_rd)
  );

  // ------------------------------------------------------------------ SETUP
  // The operation's own parameter word (EMB: the multiplier of the token's table row;
  // ATTN: multiplier and shift of the scores) and the KV addresses of this block / position.
  logic [31:0] opw_q;
  logic [24:0] m1_q, m2_q, m3_q;
  logic [KvAw-1:0] kblk_q, kpos_q, vpos_q;
  logic [ 7:0] dr2;
  logic [15:0] opw_idx;
  assign dr2 = {dr, 1'b0};
  assign opw_idx = p_q + ((sub_q == SubEmb) ? 16'(token_i[1:0]) : 16'd0);

  always_ff @(posedge clk_i) begin
    if (st_q == S_SETUP) begin
      if (w_q == 6'd1) opw_q <= vp_rd[opw_idx[1:0]*32+:32];
      m1_q   <= 25'(aux2_q[7:0]) * 25'(ctx_q);
      m2_q   <= 25'(m1_q[16:0] * 17'(dr2));
      m3_q   <= 25'(pos_i[8:0]) * 25'(dr2);
      kblk_q <= KvAw'(m2_q);
      kpos_q <= KvAw'(m2_q + m3_q);
      vpos_q <= kpos_q + KvAw'(dr);
    end
  end

  // ------------------------------------------------------------------ issue
  // Sub-counters of the passes that are not one element per cycle.
  logic [8:0] t_q;  // position (SCORE, MIX)
  logic [2:0] r_q;  // row of the head
  logic [KvAw-1:0] kvt_q;  // first KV row of position t (this head, K or V)
  logic [5:0] ri_q;  // pair of the head (ROPE)
  logic [9:0] rbase_q;  // first element of the head (ROPE)
  logic r_last;
  assign r_last = r_q == hr - 3'd1;

  always_ff @(posedge clk_i) begin
    if (pass_start) begin
      t_q     <= '0;
      r_q     <= '0;
      kvt_q   <= kblk_q + KvAw'(hrow_q) + ((pass_q == P_MIX) ? KvAw'(dr) : '0);
      ri_q    <= '0;
      rbase_q <= '0;
    end else if (issue) begin
      if (pass_q == P_SCORE || pass_q == P_MIX) begin
        r_q <= r_last ? 3'd0 : r_q + 3'd1;
        if (r_last) begin
          t_q   <= t_q + 9'd1;
          kvt_q <= kvt_q + KvAw'(dr2);
        end
      end
      if (pass_q == P_ROPE && cnt_q[0]) begin
        if (ri_q == h2 - 6'd1) begin
          ri_q    <= '0;
          rbase_q <= rbase_q + 10'(hd_q);
        end else begin
          ri_q <= ri_q + 6'd1;
        end
      end
    end
  end

  logic [15:0] widx;  // parameter word of the element issued now
  logic [TAw-1:0] rope_a;
  assign rope_a = TAw'(rbase_q) + TAw'(ri_q);
  always_comb begin
    unique case (pass_q)
      P_EMB:   widx = p_q + 16'd4 + cnt_q;
      P_MRQ:   widx = p_q + 16'd1 + 16'(hbase_q) + cnt_q;
      P_ROPE:  widx = p_q + 16'(ri_q);
      default: widx = p_q + cnt_q;
    endcase
  end
  assign vp_raddr = (st_q == S_SETUP) ? opw_idx[11:2] : widx[11:2];
  assign acc_re_o = issue && (pass_q == P_EMB || pass_q == P_RQ || pass_q == P_AMAX);
  assign acc_raddr_o = AccAw'(src_q) + ((pass_q == P_EMB || (pass_q == P_AMAX && AMAX_PAR > 1)) ?
                                        AccAw'(cnt_q) : AccAw'(cnt_q[15:4]));
  assign ta_raddr = (pass_q == P_ROPE) ? (cnt_q[0] ? rope_a + TAw'(h2) : rope_a) : cnt_q[TAw-1:0];
  assign qb_raddr = 6'(hrow_q) + 6'(r_q);
  assign kv_raddr = kvt_q + KvAw'(r_q);

  // ------------------------------------------------------------------ element pipe, tags
  typedef enum logic [3:0] {
    K_NONE,
    K_EMB,
    K_RQ,
    K_N1,
    K_N2,
    K_N3,
    K_COPY,
    K_EXP,
    K_PROB,
    K_MRQ,
    K_MLP,
    K_AMAX,
    K_Z
  } kind_e;

  kind_e k_iss;
  always_comb begin
    unique case (pass_q)
      P_EMB: k_iss = K_EMB;
      P_RQ: k_iss = K_RQ;
      P_N1: k_iss = K_N1;
      P_N2: k_iss = K_N2;
      P_N3: k_iss = K_N3;
      P_COPY: k_iss = K_COPY;
      P_EXP: k_iss = K_EXP;
      P_PROB: k_iss = K_PROB;
      P_MRQ: k_iss = K_MRQ;
      P_MLP: k_iss = K_MLP;
      P_AMAX: k_iss = K_AMAX;
      default: k_iss = K_NONE;  // P_ROPE, P_SCORE, P_MIX: their own pipes
    endcase
  end

  kind_e tk_q[13];  // tk_q[s]: kind of the element in stage s (1 .. 12)
  logic [15:0] tj_q[13];  // its index
  logic [1:0] tw1_q;  // word of the parameter row (stage 1)
  logic score_v;  // a score enters stage 4 (from the dot pipe)
  logic [8:0] score_t;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      for (int s = 1; s <= 12; s++) tk_q[s] <= K_NONE;
    end else begin
      tk_q[1] <= (issue && st_q == S_ISSUE) ? k_iss : K_NONE;
      for (int s = 2; s <= 12; s++) tk_q[s] <= tk_q[s-1];
      if (score_v) tk_q[4] <= K_Z;
    end
  end
  always_ff @(posedge clk_i) begin
    tj_q[1] <= cnt_q;
    tw1_q   <= widx[1:0];
    for (int s = 2; s <= 12; s++) tj_q[s] <= tj_q[s-1];
    if (score_v) tj_q[4] <= 16'(score_t);
  end

  // ---- s1: RAM data -> s2
  logic [31:0] acc1, word1;
  logic [3:0] lane1;
  assign lane1 = (tk_q[1] == K_EMB) ? token_i[3:0] : tj_q[1][3:0];
  assign acc1  = acc_rdata_i[lane1*32+:32];
  assign word1 = vp_rd[tw1_q*32+:32];
  localparam int unsigned LutBw = $clog2(AXI_DATA_W / 8);  // byte of the table row
  assign lut_raddr = LutAw'(ta_rd[7:LutBw]);

  logic signed [23:0] mix_q[MaxR*N];  // mix accumulators (row of the head, lane)
  logic [31:0] acc2_q, word2_q, zr2_q;
  logic [15:0] x2_q;
  logic [7:0] tb2_q, ta2_q;
  logic signed [23:0] mix2_q;
  always_ff @(posedge clk_i) begin
    acc2_q  <= acc1;
    word2_q <= word1;
    zr2_q   <= zr_rd;
    x2_q    <= x_rd;
    ta2_q   <= ta_rd;
    tb2_q   <= tb_rd;
    mix2_q  <= mix_q[tj_q[1][5:0]];
  end

  // ---- s2: activation table byte, residual exponent, exp argument -> s3
  logic signed [31:0] zmax_q;
  logic signed [32:0] zdiff;
  logic [10:0] zclamp;
  logic [7:0] lutv;
  assign lutv   = lut_rd[32'(ta2_q[LutBw-1:0])*8+:8];
  assign zdiff  = 33'(zmax_q) - 33'(signed'(zr2_q));
  assign zclamp = (zdiff > 33'sd1152) ? 11'd1152 : zdiff[10:0];

  logic [31:0] acc3_q, word3_q;
  logic signed [31:0] xe3_q;
  logic signed [7:0] lut3_q, tb3_q, ta3_q;
  logic signed [23:0] mix3_q;
  logic [10:0] zd3_q;
  logic [31:0] zr3_q;
  always_ff @(posedge clk_i) begin
    acc3_q  <= acc2_q;
    word3_q <= word2_q;
    xe3_q   <= 32'(signed'(x2_q)) <<< word2_q[19:16];
    lut3_q  <= lutv;
    tb3_q   <= tb2_q;
    ta3_q   <= ta2_q;
    mix3_q  <= mix2_q;
    zd3_q   <= zclamp;
    zr3_q   <= zr2_q;
  end

  // ---- s3: norm value, exp value, operand select -> s4
  logic [30:0] nmax_q;  // NORM pass 1: largest |x << e|
  logic signed [5:0] nsh_q;  // msb - 16 (msb = -1 for an all-zero vector)
  logic [31:0] xabs3;
  logic signed [31:0] v3w;
  logic signed [17:0] v3;
  assign xabs3 = xe3_q[31] ? 32'(-xe3_q) : 32'(xe3_q);
  assign v3w = nsh_q[5] ? (xe3_q <<< (-nsh_q)) : (xe3_q >>> nsh_q);
  assign v3 = v3w[17:0];

  // rint(2^16 * 2^(-i / 64)), EXP2 of the model
  // (one packed vector, entry i at bits 17 * i +: 17: Yosys reads no unpacked parameters)
  localparam logic [64 * 17 - 1:0] ExpRom = {
    17'd33125,
    17'd33486,
    17'd33850,
    17'd34219,
    17'd34591,
    17'd34968,
    17'd35349,
    17'd35734,
    17'd36123,
    17'd36516,
    17'd36914,
    17'd37316,
    17'd37722,
    17'd38133,
    17'd38548,
    17'd38968,
    17'd39392,
    17'd39821,
    17'd40255,
    17'd40693,
    17'd41136,
    17'd41584,
    17'd42037,
    17'd42495,
    17'd42958,
    17'd43425,
    17'd43898,
    17'd44376,
    17'd44859,
    17'd45348,
    17'd45842,
    17'd46341,
    17'd46846,
    17'd47356,
    17'd47871,
    17'd48393,
    17'd48920,
    17'd49452,
    17'd49991,
    17'd50535,
    17'd51085,
    17'd51642,
    17'd52204,
    17'd52773,
    17'd53347,
    17'd53928,
    17'd54515,
    17'd55109,
    17'd55709,
    17'd56316,
    17'd56929,
    17'd57549,
    17'd58176,
    17'd58809,
    17'd59449,
    17'd60097,
    17'd60751,
    17'd61413,
    17'd62081,
    17'd62757,
    17'd63441,
    17'd64132,
    17'd64830,
    17'd65536
  };
  logic [16:0] e3;
  logic emask3;  // position after the current one
  assign emask3 = tj_q[3][8:0] > pos_i[8:0];
  assign e3 = emask3 ? 17'd0 : (ExpRom[17*zd3_q[5:0]+:17] >> zd3_q[10:6]);

  logic signed [17:0] pa4_q, pb4_q;
  logic signed [33:0] byp4_q;
  logic [31:0] word4_q;
  logic [16:0] e4_q;
  logic signed [21:0] score_val;
  always_ff @(posedge clk_i) begin
    word4_q <= word3_q;
    e4_q    <= e3;
    unique case (tk_q[3])
      K_EMB: begin
        pa4_q <= 18'(signed'(acc3_q[15:0]));
        pb4_q <= 18'({2'b00, word3_q[15:0]});
      end
      K_MLP: begin
        pa4_q <= 18'(lut3_q);
        pb4_q <= 18'(tb3_q);
      end
      K_N2: begin
        pa4_q <= v3;
        pb4_q <= v3;
      end
      default: begin  // K_N3
        pa4_q <= v3;
        pb4_q <= 18'(signed'(word3_q[15:0]));
      end
    endcase
    unique case (tk_q[3])
      K_PROB:  byp4_q <= 34'(zr3_q[16:0]);
      K_MRQ:   byp4_q <= 34'(mix3_q);
      K_COPY:  byp4_q <= 34'(ta3_q);
      default: byp4_q <= 34'(signed'(acc3_q));  // K_RQ, K_AMAX
    endcase
    if (score_v) byp4_q <= 34'(score_val);
  end

  always_ff @(posedge clk_i) begin
    if (pass_start && pass_q == P_N1) nmax_q <= '0;
    else if (tk_q[3] == K_N1 && xabs3[30:0] > nmax_q) nmax_q <= xabs3[30:0];
  end
  logic signed [5:0] nmsb;
  always_comb begin
    nmsb = -6'sd1;
    for (int b = 0; b < 31; b++) if (nmax_q[b]) nmsb = 6'(b);
  end
  always_ff @(posedge clk_i) begin
    if (pass_start && pass_q == P_N2) nsh_q <= nmsb - 6'sd16;
  end

  // ---- s4 / s5: pre-multiply
  logic signed [35:0] pm5_q;
  logic signed [33:0] byp5_q;
  logic [31:0] word5_q;
  always_ff @(posedge clk_i) begin
    pm5_q   <= pa4_q * pb4_q;
    byp5_q  <= byp4_q;
    word5_q <= word4_q;
  end

  // ---- iterative units: square root of {sumsq, 16'b0}, division
  logic [45:0] sumsq_q;
  logic [61:0] sq_s_q;
  logic [32:0] sq_rem_q;
  logic [30:0] sq_root_q;
  logic [32:0] sq_rem_in, sq_trial;
  assign sq_rem_in = {sq_rem_q[30:0], sq_s_q[61:60]};
  assign sq_trial  = {sq_root_q, 2'b01};

  logic [25:0] esum_q;  // sum of the exp values of a row
  logic [48:0] dv_n_q, dv_q_q;
  logic [31:0] dv_rem_q, dv_d_q;
  logic [32:0] dv_rem_in;
  assign dv_rem_in = {dv_rem_q, dv_n_q[48]};

  always_ff @(posedge clk_i) begin
    if (pass_start && pass_q == P_N2) sumsq_q <= '0;
    else if (tk_q[5] == K_N2) sumsq_q <= sumsq_q + 46'(pm5_q);
    if (pass_start && pass_q == P_SQRT) begin
      sq_s_q    <= {sumsq_q, 16'd0};
      sq_rem_q  <= '0;
      sq_root_q <= '0;
    end else if (st_q == S_ITER && pass_q == P_SQRT) begin
      sq_s_q <= {sq_s_q[59:0], 2'b00};
      if (sq_rem_in >= sq_trial) begin
        sq_rem_q  <= sq_rem_in - sq_trial;
        sq_root_q <= {sq_root_q[29:0], 1'b1};
      end else begin
        sq_rem_q  <= sq_rem_in;
        sq_root_q <= {sq_root_q[29:0], 1'b0};
      end
    end
    if (pass_start && pass_q == P_DIV) begin
      dv_n_q   <= (sub_q == SubNorm) ? (49'd1 << 48) : (49'd1 << 40);
      dv_d_q   <= (sub_q == SubNorm) ? 32'(sq_root_q) : 32'(esum_q);
      dv_rem_q <= '0;
      dv_q_q   <= '0;
    end else if (st_q == S_ITER && pass_q == P_DIV) begin
      dv_n_q <= {dv_n_q[47:0], 1'b0};
      if (dv_d_q != '0 && dv_rem_in >= 33'(dv_d_q)) begin
        dv_rem_q <= 32'(dv_rem_in - 33'(dv_d_q));
        dv_q_q   <= {dv_q_q[47:0], 1'b1};
      end else begin
        dv_rem_q <= dv_rem_in[31:0];
        dv_q_q   <= {dv_q_q[47:0], 1'b0};
      end
    end
  end

  // ---- s5: operands of the main multiply -> s6
  typedef enum logic [1:0] {
    SatS8,
    SatS16,
    SatU8,
    SatNone
  } sat_e;
  logic signed [33:0] ma5, mb5;
  logic [6:0] sh5;
  sat_e sat5;
  always_comb begin
    ma5  = byp5_q;
    mb5  = 34'({1'b0, word5_q[15:0]});
    sh5  = word5_q[28:22];
    sat5 = SatS8;
    unique case (tk_q[5])
      K_EMB: begin
        ma5  = pm5_q[33:0];
        mb5  = 34'({1'b0, opw_q});
        sat5 = SatS16;
      end
      K_RQ: sat5 = (aux_q[2:0] == 3'd1) ? SatS16 : SatS8;
      K_N3: begin
        ma5 = pm5_q[33:0];
        mb5 = 34'({1'b0, dv_q_q[24:0]});
      end
      K_MLP: ma5 = pm5_q[33:0];
      K_COPY: begin
        mb5 = 34'sd1;
        sh5 = '0;
      end
      K_PROB: begin
        mb5  = 34'({1'b0, dv_q_q[24:0]});
        sh5  = 7'd32;
        sat5 = SatU8;
      end
      K_AMAX: begin
        mb5  = 34'({1'b0, word5_q});
        sh5  = '0;
        sat5 = SatNone;
      end
      K_Z: begin
        mb5  = 34'({1'b0, opw_q[15:0]});
        sh5  = opw_q[28:22];
        sat5 = SatNone;
      end
      default: ;
    endcase
  end

  logic [16:0] a0_q, b0_q;
  logic signed [16:0] a1_q, b1_q;
  logic [6:0] sh_q[6:10];
  sat_e sat_q[6:11];
  always_ff @(posedge clk_i) begin
    a0_q <= ma5[16:0];
    a1_q <= ma5[33:17];
    b0_q <= mb5[16:0];
    b1_q <= mb5[33:17];
    sh_q[6] <= sh5;
    sat_q[6] <= sat5;
    for (int s = 7; s <= 10; s++) sh_q[s] <= sh_q[s-1];
    for (int s = 7; s <= 11; s++) sat_q[s] <= sat_q[s-1];
  end

  // ---- s6 .. s8: 34 x 34 signed multiply from four 18 x 18 products
  logic signed [35:0] p00_q, p01_q, p10_q, p11_q;
  logic signed [53:0] lo_q, hi_q;
  logic signed [70:0] prod_q, rnd_q, shf_q;
  always_ff @(posedge clk_i) begin
    p00_q  <= $signed({1'b0, a0_q}) * $signed({1'b0, b0_q});
    p01_q  <= $signed({1'b0, a0_q}) * 18'(b1_q);
    p10_q  <= 18'(a1_q) * $signed({1'b0, b0_q});
    p11_q  <= 18'(a1_q) * 18'(b1_q);
    lo_q   <= 54'(p00_q) + (54'(p01_q) <<< 17);
    hi_q   <= 54'(p10_q) + (54'(p11_q) <<< 17);
    prod_q <= 71'(lo_q) + (71'(hi_q) <<< 17);
    // s9 round, s10 shift
    rnd_q  <= prod_q + ((sh_q[9] == '0) ? 71'sd0 : (71'sd1 <<< (sh_q[9] - 7'd1)));
    shf_q  <= rnd_q >>> sh_q[10];
  end

  // ---- s11: saturate; residual add -> s12
  logic signed [15:0] y11;
  logic signed [16:0] xsum;
  logic [15:0] val11;
  always_comb begin
    unique case (sat_q[11])
      SatS8: y11 = (shf_q > 71'sd127) ? 16'sd127 : (shf_q < -71'sd128) ? -16'sd128 : shf_q[15:0];
      SatU8: y11 = (shf_q > 71'sd255) ? 16'sd255 : (shf_q < 71'sd0) ? 16'sd0 : shf_q[15:0];
      default:
      y11 = (shf_q > 71'sd32767) ? 16'sd32767 : (shf_q < -71'sd32768) ? -16'sd32768 : shf_q[15:0];
    endcase
  end
  assign xsum = 17'(signed'(x_rd)) + 17'(y11);
  assign val11 = (tk_q[11] == K_RQ && aux_q[2:0] == 3'd1) ?
      ((xsum > 17'sd32767) ? 16'h7FFF : (xsum < -17'sd32768) ? 16'h8000 : xsum[15:0]) : y11;

  logic [15:0] val12_q;
  /* verilator lint_off UNUSEDSIGNAL */
  logic signed [70:0] raw12_q;  // the high bits: the serial ARGMAX only
  /* verilator lint_on UNUSEDSIGNAL */
  always_ff @(posedge clk_i) begin
    val12_q <= val11;
    raw12_q <= shf_q;
  end

  // X read: the norm passes at issue, the residual add one stage before it is needed.
  assign x_raddr = (sub_q == SubNorm) ? cnt_q[TAw-1:0] : tj_q[10][TAw-1:0];

  // ---- s12: destinations
  kind_e k12;
  logic [15:0] j12;
  logic rq12;
  assign k12 = tk_q[12];
  assign j12 = tj_q[12];
  assign rq12 = k12 == K_RQ;

  assign x_we = k12 == K_EMB || (rq12 && aux_q[2:0] == 3'd1);
  assign x_waddr = j12[TAw-1:0];
  assign x_wdata = val12_q;

  // Row assembler: bytes of consecutive elements; the row is written when its lane 15 came.
  logic to_row, row_we_q;
  logic [N*8-1:0] row_q;
  logic [11:0] row_idx_q;
  kind_e row_k_q;
  assign to_row = (rq12 && (aux_q[2:0] == 3'd0 || aux_q[2:0] == 3'd4)) || k12 == K_N3 ||
                  k12 == K_MLP || k12 == K_MRQ || k12 == K_COPY;
  always_ff @(posedge clk_i) begin
    if (rst_i) row_we_q <= 1'b0;
    else row_we_q <= to_row && j12[3:0] == 4'd15;
  end
  always_ff @(posedge clk_i) begin
    if (to_row) row_q[j12[3:0]*8+:8] <= val12_q[7:0];
    row_idx_q <= j12[15:4];
    row_k_q   <= k12;
  end
  assign row_data = row_q;

  logic row_kv, row_qb;
  assign row_kv = (row_k_q == K_RQ && aux_q[2:0] == 3'd4) || (row_k_q == K_COPY && aux_q[0]);
  assign row_qb = row_k_q == K_COPY && !aux_q[0];
  assign ab_we_o = row_we_q && !row_kv && !row_qb;
  assign ab_waddr_o = AbAw'(dst_q) + AbAw'(row_idx_q) + ((row_k_q == K_MRQ) ? AbAw'(hrow_q) : '0);
  assign ab_wdata_o = row_q;
  assign qb_we = row_we_q && row_qb;
  assign qb_waddr = row_idx_q[5:0];
  assign kv_we = row_we_q && row_kv;
  assign kv_waddr = ((row_k_q == K_COPY) ? kpos_q : vpos_q) + KvAw'(row_idx_q);

  // Scratch vectors: RQ results; the rotation writes ta in place (below).
  logic rope_we;
  logic [TAw-1:0] rope_waddr;
  logic [7:0] rope_wdata;
  assign ta_we = (rq12 && aux_q[2:0] == 3'd2) || rope_we;
  assign ta_waddr = rope_we ? rope_waddr : j12[TAw-1:0];
  assign ta_wdata = rope_we ? rope_wdata : val12_q[7:0];
  assign tb_we = rq12 && aux_q[2:0] == 3'd3;
  assign tb_waddr = j12[TAw-1:0];
  assign tb_wdata = val12_q[7:0];

  // Score row memory: z (SCORE), then the exp values (EXP, in place), then the probabilities.
  assign zr_we = tk_q[4] == K_EXP || k12 == K_Z || k12 == K_PROB;
  assign zr_waddr = (tk_q[4] == K_EXP) ? tj_q[4][8:0] : j12[8:0];
  assign zr_wdata = (tk_q[4] == K_EXP) ? 32'(e4_q) : (k12 == K_Z) ? raw12_q[31:0] :
      32'(val12_q[7:0]);
  assign zr_raddr = (pass_q == P_MIX) ? t_q : cnt_q[8:0];

  logic zhave_q;
  always_ff @(posedge clk_i) begin
    if (pass_start && pass_q == P_SCORE) begin
      zhave_q <= 1'b0;
    end else if (k12 == K_Z && j12[8:0] <= pos_i[8:0]) begin
      if (!zhave_q || signed'(raw12_q[31:0]) > zmax_q) zmax_q <= raw12_q[31:0];
      zhave_q <= 1'b1;
    end
    if (pass_start && pass_q == P_EXP) esum_q <= '0;
    else if (tk_q[4] == K_EXP) esum_q <= esum_q + 26'(e4_q);
  end

  // Arg-max: a strictly larger product replaces the best.
  if (AMAX_PAR == 1) begin : g_amax
    logic best_v_q;
    logic signed [70:0] best_q;
    logic [15:0] next_q;
    always_ff @(posedge clk_i) begin
      if (rst_i) begin
        best_v_q <= 1'b0;
        next_q   <= '0;
      end else if (st_q == S_SETUP && sub_q == SubAmax && aux_q[0]) begin
        best_v_q <= 1'b0;
      end else if (k12 == K_AMAX && (!best_v_q || raw12_q > best_q)) begin
        best_v_q <= 1'b1;
        best_q   <= raw12_q;
        next_q   <= aux2_q + j12;
      end
    end
    assign next_o = next_q;
    if (AXI_DATA_W > N * 8) begin : g_unused
      logic unused_vp;
      assign unused_vp = &{1'b0, vp_data_i[AXI_DATA_W-1:N*8]};
    end
  end else begin : g_amax_par
    // A row of N logits per cycle: ACC row src + i against the whole beat of V row p / 4 + i.
    logic [AXI_DATA_W-1:0] vw_rd;
    pulsar_sram_1r1w #(
        .WIDTH(AXI_DATA_W),
        .DEPTH(1024)
    ) u_vw (
        .clk_i,
        .we_i(vp_we_i),
        .waddr_i(vp_row_i),
        .wdata_i(vp_data_i),
        .wmask_i(1'b1),
        .re_i(1'b1),
        .raddr_i(p_q[11:2] + cnt_q[9:0]),
        .rdata_o(vw_rd)
    );
    pulsar_tfm_amax #(
        .LANES(AMAX_PAR)
    ) u_amax (
        .clk_i,
        .rst_i,
        .clear_i  (st_q == S_SETUP && sub_q == SubAmax),
        .restart_i(aux_q[0]),
        .base_i   (aux2_q),
        .row_v_i  (tk_q[1] == K_AMAX),
        .acc_i    (acc_rdata_i),
        .word_i   (vw_rd),
        .next_o
    );
  end

  // ------------------------------------------------------------------ rope pipe
  // Issue a (even cycle) and b (odd cycle) of a pair. Cycle 1 / 2 after the issue of a:
  // a / b registered; 3: four products; 4: two sums, rounded and saturated; 5 / 6: the two
  // results written back in place.
  logic rp_v_q[1:6];
  logic [TAw-1:0] rp_addr_q[1:6];
  logic signed [7:0] rp_a_q, rp_b_q;
  logic signed [15:0] rp_c_q, rp_s_q;
  logic signed [23:0] rp_ac_q, rp_bs_q, rp_bc_q, rp_as_q;
  logic signed [24:0] rp_oa, rp_ob;
  logic signed [7:0] rp_ya_q, rp_yb_q;

  function automatic logic signed [7:0] rope_sat(input logic signed [24:0] v);
    logic signed [24:0] r;
    r = (v + 25'sd8192) >>> 14;
    if (r > 25'sd127) rope_sat = 8'sd127;
    else if (r < -25'sd128) rope_sat = -8'sd128;
    else rope_sat = r[7:0];
  endfunction

  assign rp_oa = 25'(rp_ac_q) - 25'(rp_bs_q);
  assign rp_ob = 25'(rp_bc_q) + 25'(rp_as_q);

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      for (int s = 1; s <= 6; s++) rp_v_q[s] <= 1'b0;
    end else begin
      rp_v_q[1] <= issue && pass_q == P_ROPE && !cnt_q[0];
      for (int s = 2; s <= 6; s++) rp_v_q[s] <= rp_v_q[s-1];
    end
  end
  always_ff @(posedge clk_i) begin
    rp_addr_q[1] <= rope_a;
    for (int s = 2; s <= 6; s++) rp_addr_q[s] <= rp_addr_q[s-1];
    if (rp_v_q[1]) begin
      rp_a_q <= ta_rd;
      rp_c_q <= vp_rd[tw1_q*32+:16];
      rp_s_q <= vp_rd[tw1_q*32+16+:16];
    end
    if (rp_v_q[2]) rp_b_q <= ta_rd;
    if (rp_v_q[3]) begin
      rp_ac_q <= rp_a_q * rp_c_q;
      rp_as_q <= rp_a_q * rp_s_q;
      rp_bc_q <= rp_b_q * rp_c_q;
      rp_bs_q <= rp_b_q * rp_s_q;
    end
    rp_ya_q <= rope_sat(rp_oa);
    rp_yb_q <= rope_sat(rp_ob);
  end
  assign rope_we = rp_v_q[5] || rp_v_q[6];
  assign rope_waddr = rp_v_q[5] ? rp_addr_q[5] : rp_addr_q[6] + TAw'(h2);
  assign rope_wdata = rp_v_q[5] ? rp_ya_q : rp_yb_q;

  // ------------------------------------------------------------------ dot pipe
  // d0 = issue of a KV row; the row is there KV_LAT cycles later, the query row / the
  // probability (1-cycle memories) wait KV_LAT - 1 stages for it.
  localparam int unsigned DL = KV_LAT;  // stage of the products
  logic dv_score_q[DL+4], dv_mix_q[DL+2];
  logic [2:0] dr_q[DL+4];
  logic drl_q[DL+4];
  logic [8:0] dt_q[DL+4];
  logic [N*8-1:0] qd_q[DL];
  logic [7:0] pd_q[DL];

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      for (int s = 0; s < DL + 4; s++) dv_score_q[s] <= 1'b0;
      for (int s = 0; s < DL + 2; s++) dv_mix_q[s] <= 1'b0;
    end else begin
      dv_score_q[0] <= issue && pass_q == P_SCORE;
      dv_mix_q[0]   <= issue && pass_q == P_MIX;
      for (int s = 1; s < DL + 4; s++) dv_score_q[s] <= dv_score_q[s-1];
      for (int s = 1; s < DL + 2; s++) dv_mix_q[s] <= dv_mix_q[s-1];
    end
  end
  always_ff @(posedge clk_i) begin
    dr_q[0]  <= r_q;
    drl_q[0] <= r_last;
    dt_q[0]  <= t_q;
    for (int s = 1; s < DL + 4; s++) begin
      dr_q[s]  <= dr_q[s-1];
      drl_q[s] <= drl_q[s-1];
      dt_q[s]  <= dt_q[s-1];
    end
    qd_q[1] <= qb_rd;
    pd_q[1] <= zr_rd[7:0];
    for (int s = 2; s < DL; s++) begin
      qd_q[s] <= qd_q[s-1];
      pd_q[s] <= pd_q[s-1];
    end
  end
  // dv_*_q[s] is 1 in cycle issue + 1 + s; the KV row is visible in cycle issue + DL, that
  // is with dv_*_q[DL-1]; qb_rd / zr_rd are visible in issue + 1 and are delayed DL - 1.
  logic [N*8-1:0] q_al;
  logic [7:0] p_al;
  assign q_al = (DL == 1) ? qb_rd : qd_q[DL-1];
  assign p_al = (DL == 1) ? zr_rd[7:0] : pd_q[DL-1];

  logic signed [16:0] dprod_q [N];
  logic signed [18:0] dsum1_q [4];
  logic signed [20:0] dsum2_q;
  logic signed [21:0] sacc_q;
  for (genvar l = 0; l < N; l++) begin : g_dot
    logic signed [7:0] kb;
    logic signed [8:0] ob;
    assign kb = kv_rd[l*8+:8];
    assign ob = dv_mix_q[DL-1] ? {1'b0, p_al} : 9'(signed'(q_al[l*8+:8]));
    always_ff @(posedge clk_i) dprod_q[l] <= kb * ob;
  end
  always_ff @(posedge clk_i) begin
    for (int g = 0; g < 4; g++) begin
      dsum1_q[g] <= 19'(dprod_q[4*g]) + 19'(dprod_q[4*g+1]) + 19'(dprod_q[4*g+2]) +
          19'(dprod_q[4*g+3]);
    end
    dsum2_q <= 21'(dsum1_q[0]) + 21'(dsum1_q[1]) + 21'(dsum1_q[2]) + 21'(dsum1_q[3]);
    if (dv_score_q[DL+2]) sacc_q <= ((dr_q[DL+2] == '0) ? 22'sd0 : sacc_q) + 22'(dsum2_q);
  end
  assign score_v   = dv_score_q[DL+3] && drl_q[DL+3];
  assign score_t   = dt_q[DL+3];
  assign score_val = sacc_q;

  always_ff @(posedge clk_i) begin
    for (int i = 0; i < int'(MaxR * N); i++) begin
      if (pass_start && pass_q == P_MIX) mix_q[i] <= '0;
      else if (dv_mix_q[DL] && 3'(i / int'(N)) == dr_q[DL])
        mix_q[i] <= mix_q[i] + 24'(dprod_q[i%int'(N)]);
    end
  end

  logic unused_ok;
  assign unused_ok = &{1'b0, pm5_q[35:34], word5_q[31:29], word5_q[21:16], word2_q[31:20],
                       opw_q[21:16], opw_q[31:29], m1_q[24:17], dv_q_q[48:25], sq_rem_q[32],
                       zdiff[32:11], v3w[31:18], xabs3[31], insn_i[127:104], insn_i[3:0],
                       dst_q[15:AbAw], src_q[15:AccAw], aux_q[15:3], opw_idx[15:12], widx[15:12],
                       zr3_q[31:17], sq_rem_q[31]};

endmodule
