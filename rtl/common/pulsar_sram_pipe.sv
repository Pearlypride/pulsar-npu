// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_sram_pipe — simple dual-port RAM for large memories: the read address is
// registered, then the array is read, then RD_LAT - 2 more register stages follow
// (read latency RD_LAT >= 2 cycles, constant). The extra stages are what lets a tool
// build the memory from many cascaded blocks at a high clock (ADR-0029). Whole-word
// writes. A read of the word written in the same or the previous cycle is undefined;
// the users never do that.

module pulsar_sram_pipe #(
    parameter int unsigned WIDTH = 128,
    parameter int unsigned DEPTH = 65536,
    parameter int unsigned RD_LAT = 3,
    localparam int unsigned AW = $clog2(DEPTH)
) (
    input  logic             clk_i,
    input  logic             we_i,
    input  logic [   AW-1:0] waddr_i,
    input  logic [WIDTH-1:0] wdata_i,
    input  logic [   AW-1:0] raddr_i,
    output logic [WIDTH-1:0] rdata_o
);

  localparam int unsigned Pipe = (RD_LAT > 2) ? RD_LAT - 2 : 1;

  (* ram_style = "ultra" *) logic [WIDTH-1:0] mem[DEPTH];
  logic [AW-1:0] ra_q;
  logic [WIDTH-1:0] rd_q;
  logic [WIDTH-1:0] rp_q[Pipe];

  always_ff @(posedge clk_i) begin
    if (we_i) mem[waddr_i] <= wdata_i;
  end

  always_ff @(posedge clk_i) begin
    ra_q    <= raddr_i;
    rd_q    <= mem[ra_q];
    rp_q[0] <= rd_q;
    for (int i = 1; i < int'(Pipe); i++) rp_q[i] <= rp_q[i-1];
  end

  assign rdata_o = (RD_LAT > 2) ? rp_q[Pipe-1] : rd_q;

endmodule
