// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_sram_1r1w — simple dual-port RAM: one write port, one read port,
// registered read data (1-cycle latency), optional write lanes.
//
// Written in the inference template recognised by Vivado, Radiant and Yosys
// (ADR-0002): maps to RAMB18/36 / URAM, DP16KD / EBR, depending on the target.
// Reading and writing the same address in the same cycle returns undefined data;
// the PULSAR datapath never does that (ADR-0009).

module pulsar_sram_1r1w #(
    parameter int unsigned WIDTH = 32,
    parameter int unsigned DEPTH = 256,
    parameter int unsigned LANES = 1,  // write-enable granularity: WIDTH/LANES bits
    localparam int unsigned AW = $clog2(DEPTH)
) (
    input  logic             clk_i,
    input  logic             we_i,
    input  logic [   AW-1:0] waddr_i,
    input  logic [WIDTH-1:0] wdata_i,
    input  logic [LANES-1:0] wmask_i,
    input  logic             re_i,
    input  logic [   AW-1:0] raddr_i,
    output logic [WIDTH-1:0] rdata_o
);

  localparam int unsigned LaneW = WIDTH / LANES;

  logic [WIDTH-1:0] mem[DEPTH];
  logic [WIDTH-1:0] rdata_q;

  always_ff @(posedge clk_i) begin
    for (int unsigned l = 0; l < LANES; l++) begin
      if (we_i && wmask_i[l]) mem[waddr_i][l*LaneW+:LaneW] <= wdata_i[l*LaneW+:LaneW];
    end
  end

  always_ff @(posedge clk_i) begin
    if (re_i) rdata_q <= mem[raddr_i];
  end

  assign rdata_o = rdata_q;

endmodule
