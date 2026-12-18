// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_f2_sram_bank — one bank of pulsar_f2_sram (ADR-0028 / 0029): 2**AW beats of 64 bytes, simple dual port, byte write
// enables; read data RPIPE + 3 register stages after ra_i.
//
// Stage 23 (ADR-0033): the bank is eight columns of 64 bit, each a cascade of UltraRAM
// blocks with its own copy of the write port and of the read address, registered once
// more next to the column. In the build of stage 22 one address register drove all eight
// columns of a bank, which lie in different places (some across an SLR boundary): those
// nets were the critical paths of the design. The extra stage is on both ports, so the
// order of a write and a later read is kept.
//
// BRAM = 1 (stage 23, step 2): the same bank from block RAM, for the part of the memory that
// has no UltraRAM left: 16 columns of 32 bit, each 2**(AW - 10) blocks of 1,024 words (one
// RAMB36 with four byte enables). The stages are those of the UltraRAM bank: the ports per
// column, the read address per block, the block, its output register, and the mux of the
// blocks in two stages where the UltraRAM bank has its cascade registers. The write lands
// and the block is read at the same edges as there. RPIPE must be 3, AW from 12 to 14.
module pulsar_f2_sram_bank #(
    parameter int unsigned AW    = 14,
    parameter int unsigned RPIPE = 3,
    parameter bit          BRAM  = 1'b0
) (
    input  logic          clk_i,
    input  logic          we_i,
    input  logic [AW-1:0] wa_i,
    input  logic [ 511:0] wd_i,
    input  logic [  63:0] ws_i,
    input  logic [AW-1:0] ra_i,
    output logic [ 511:0] rd_o
);

  if (!BRAM) begin : g_ultra
    for (genvar c = 0; c < 8; c++) begin : g_col
      (* ram_style = "ultra" *) logic [63:0] mem[2**AW];
      (* dont_touch = "true" *) logic c_we_q;
      (* dont_touch = "true" *) logic [AW-1:0] c_wa_q;
      (* dont_touch = "true" *) logic [63:0] c_wd_q;
      (* dont_touch = "true" *) logic [7:0] c_ws_q;
      (* dont_touch = "true" *) logic [AW-1:0] c_ra_q;
      logic [AW-1:0] ra2_q;
      logic [63:0] rd_q;
      logic [63:0] rp_q[RPIPE];

      always_ff @(posedge clk_i) begin
        c_we_q <= we_i;
        c_wa_q <= wa_i;
        c_wd_q <= wd_i[64*c+:64];
        c_ws_q <= ws_i[8*c+:8];
        c_ra_q <= ra_i;
      end

      always_ff @(posedge clk_i) begin
        if (c_we_q) begin
          for (int b = 0; b < 8; b++) begin
            if (c_ws_q[b]) mem[c_wa_q][8*b+:8] <= c_wd_q[8*b+:8];
          end
        end
      end

      always_ff @(posedge clk_i) begin
        ra2_q   <= c_ra_q;
        rd_q    <= mem[ra2_q];
        rp_q[0] <= rd_q;
        for (int i = 1; i < int'(RPIPE); i++) rp_q[i] <= rp_q[i-1];
      end

      assign rd_o[64*c+:64] = rp_q[RPIPE-1];
    end
  end else begin : g_bram
    localparam int unsigned RAW = 10;  // words of a block
    localparam int unsigned NR = 2 ** (AW - RAW);  // blocks of a column
    localparam int unsigned RW = AW - RAW;

    if (RPIPE != 3 || AW < RAW + 2 || AW > RAW + 4) begin : g_bad
      $error("pulsar_f2_sram_bank: BRAM needs RPIPE = 3 and AW of 12 .. 14");
    end

    for (genvar c = 0; c < 16; c++) begin : g_col
      (* dont_touch = "true" *) logic c_we_q;
      (* dont_touch = "true" *) logic [AW-1:0] c_wa_q;
      (* dont_touch = "true" *) logic [31:0] c_wd_q;
      (* dont_touch = "true" *) logic [3:0] c_ws_q;
      (* dont_touch = "true" *) logic [AW-1:0] c_ra_q;
      logic [RW-1:0] sel_q[4];  // block of the read: stages 2 .. 5
      logic [31:0] bo_q[16];  // stage 4
      logic [31:0] m4_q[4];  // stage 5
      logic [31:0] out_q;  // stage 6

      always_ff @(posedge clk_i) begin
        c_we_q   <= we_i;
        c_wa_q   <= wa_i;
        c_wd_q   <= wd_i[32*c+:32];
        c_ws_q   <= ws_i[4*c+:4];
        c_ra_q   <= ra_i;
        sel_q[0] <= c_ra_q[AW-1:RAW];
        for (int i = 1; i < 4; i++) sel_q[i] <= sel_q[i-1];
      end

      for (genvar r = 0; r < 16; r++) begin : g_blk
        if (r < int'(NR)) begin : g_mem
          (* ram_style = "block" *) logic [31:0] mem[2**RAW];
          (* dont_touch = "true" *) logic [RAW-1:0] r_ra_q;
          logic [31:0] rd_q;
          always_ff @(posedge clk_i) begin
            if (c_we_q && c_wa_q[AW-1:RAW] == RW'(r)) begin
              for (int b = 0; b < 4; b++) begin
                if (c_ws_q[b]) mem[c_wa_q[RAW-1:0]][8*b+:8] <= c_wd_q[8*b+:8];
              end
            end
          end
          always_ff @(posedge clk_i) begin
            r_ra_q  <= c_ra_q[RAW-1:0];
            rd_q    <= mem[r_ra_q];
            bo_q[r] <= rd_q;
          end
        end else begin : g_none
          assign bo_q[r] = '0;
        end
      end

      always_ff @(posedge clk_i) begin
        for (int g = 0; g < 4; g++) m4_q[g] <= bo_q[4*g+int'(2'(sel_q[2]))];
        out_q <= m4_q[2'(4'(sel_q[3])>>2)];
      end
      assign rd_o[32*c+:32] = out_q;
    end
  end

endmodule
