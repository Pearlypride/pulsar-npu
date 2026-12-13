// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_f2_sram_bank — one bank of pulsar_f2_sram (ADR-0028 / 0029): 2**AW beats of 64 bytes, simple dual port, byte write
// enables; read data RPIPE + 2 register stages after ra_i.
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

  (* ram_style = "ultra" *) logic [511:0] mem[2**AW];
  logic [AW-1:0] ra2_q;
  logic [511:0] rd_q;
  logic [511:0] rp_q[RPIPE];

  always_ff @(posedge clk_i) begin
    if (we_i) begin
      for (int b = 0; b < 64; b++) begin
        if (ws_i[b]) mem[wa_i][8*b+:8] <= wd_i[8*b+:8];
      end
    end
  end

  always_ff @(posedge clk_i) begin
    ra2_q   <= ra_i;
    rd_q    <= mem[ra2_q];
    rp_q[0] <= rd_q;
    for (int i = 1; i < int'(RPIPE); i++) rp_q[i] <= rp_q[i-1];
  end

  assign rd_o = rp_q[RPIPE-1];

endmodule

