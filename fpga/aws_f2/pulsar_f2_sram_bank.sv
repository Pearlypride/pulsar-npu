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
module pulsar_f2_sram_bank #(
    parameter int unsigned AW    = 14,
    parameter int unsigned RPIPE = 3
) (
    input  logic          clk_i,
    input  logic          we_i,
    input  logic [AW-1:0] wa_i,
    input  logic [ 511:0] wd_i,
    input  logic [  63:0] ws_i,
    input  logic [AW-1:0] ra_i,
    output logic [ 511:0] rd_o
);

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

endmodule
