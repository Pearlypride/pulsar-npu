// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_sram_pipe — simple dual-port RAM for large memories: the read address is
// registered, then the array is read, then RD_LAT - 2 more register stages follow
// (read latency RD_LAT >= 2 cycles, constant). The extra stages are what lets a tool
// build the memory from many cascaded blocks at a high clock (ADR-0029). Whole-word
// writes. A read of the word written in the same or the previous cycle is undefined;
// the users never do that.
//
// BRAM = 1 (stage 23, ADR-0033): the memory is DEPTH / 4096 slices of block RAM in groups
// of 8. The write port and the read address reach a slice through three register stages
// (common, per group, per slice: the slices lie far from the user and from each other);
// the read data comes back through the slice's output register and two mux stages.
// RD_LAT >= 8:
//   1 common   2 group   3 slice   4 array   5 output register of the slice
//   6 mux of the 8 slices of a group   7 mux of the groups   8 .. RD_LAT register stages
// The write lands two cycles later than with BRAM = 0 and so does the read of the array:
// the order of a write and a later read of the same word is the same.

module pulsar_sram_pipe #(
    parameter int unsigned WIDTH = 128,
    parameter int unsigned DEPTH = 65536,
    parameter int unsigned RD_LAT = 3,
    parameter bit BRAM = 1'b0,
    localparam int unsigned AW = $clog2(DEPTH)
) (
    input  logic             clk_i,
    input  logic             we_i,
    input  logic [   AW-1:0] waddr_i,
    input  logic [WIDTH-1:0] wdata_i,
    input  logic [   AW-1:0] raddr_i,
    output logic [WIDTH-1:0] rdata_o
);

  if (!BRAM) begin : g_ultra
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
  end else begin : g_bram
    localparam int unsigned SAW = 12;  // words of a slice: 4,096
    localparam int unsigned NSL = DEPTH >> SAW;  // slices
    localparam int unsigned SW = AW - SAW;
    localparam int unsigned NGR = (NSL + 7) / 8;  // groups of 8 slices
    localparam int unsigned GW = (SW > 3) ? SW - 3 : 1;
    localparam int unsigned Tail = RD_LAT - 6;  // the mux of the groups and the stages after it

    if (RD_LAT < 8 || SW < 3 || DEPTH != NSL << SAW) begin : g_bad
      $error("pulsar_sram_pipe: BRAM needs RD_LAT >= 8 and DEPTH a multiple of 4096, at least 32768");
    end

    // stage 1: common
    (* shreg_extract = "no" *) logic c_we_q;
    (* shreg_extract = "no" *) logic [AW-1:0] c_wa_q;
    (* shreg_extract = "no" *) logic [WIDTH-1:0] c_wd_q;
    (* shreg_extract = "no" *) logic [AW-1:0] c_ra_q;
    (* shreg_extract = "no" *) logic [SW-1:0] sel_q[5];  // slice of the read, stages 2 .. 6
    logic [WIDTH-1:0] gm_q[NGR];  // stage 6
    (* shreg_extract = "no" *) logic [WIDTH-1:0] tp_q[Tail];  // stage 7 ..

    always_ff @(posedge clk_i) begin
      c_we_q   <= we_i;
      c_wa_q   <= waddr_i;
      c_wd_q   <= wdata_i;
      c_ra_q   <= raddr_i;
      sel_q[0] <= c_ra_q[AW-1:SAW];
      for (int i = 1; i < 5; i++) sel_q[i] <= sel_q[i-1];
    end

    for (genvar g = 0; g < int'(NGR); g++) begin : g_grp
      // stage 2: one copy per group
      (* dont_touch = "true" *) logic g_we_q;
      (* dont_touch = "true" *) logic [AW-1:0] g_wa_q;
      (* dont_touch = "true" *) logic [WIDTH-1:0] g_wd_q;
      (* dont_touch = "true" *) logic [SAW-1:0] g_ra_q;
      logic [WIDTH-1:0] so_q[8];  // stage 5

      always_ff @(posedge clk_i) begin
        g_we_q <= c_we_q && GW'(c_wa_q[AW-1:SAW] >> 3) == GW'(g);
        g_wa_q <= c_wa_q;
        g_wd_q <= c_wd_q;
        g_ra_q <= c_ra_q[SAW-1:0];
      end

      for (genvar k = 0; k < 8; k++) begin : g_slice
        if (g * 8 + k < int'(NSL)) begin : g_mem
          (* ram_style = "block" *) logic [WIDTH-1:0] mem[2**SAW];
          // stage 3: one copy per slice
          (* dont_touch = "true" *) logic s_we_q;
          (* dont_touch = "true" *) logic [SAW-1:0] s_wa_q;
          (* dont_touch = "true" *) logic [WIDTH-1:0] s_wd_q;
          (* dont_touch = "true" *) logic [SAW-1:0] s_ra_q;
          logic [WIDTH-1:0] rd_q;

          always_ff @(posedge clk_i) begin
            s_we_q <= g_we_q && g_wa_q[SAW+:3] == 3'(k);
            s_wa_q <= g_wa_q[SAW-1:0];
            s_wd_q <= g_wd_q;
            s_ra_q <= g_ra_q;
          end
          always_ff @(posedge clk_i) begin
            if (s_we_q) mem[s_wa_q] <= s_wd_q;
          end
          always_ff @(posedge clk_i) begin
            rd_q    <= mem[s_ra_q];
            so_q[k] <= rd_q;
          end
        end else begin : g_none
          assign so_q[k] = '0;
        end
      end

      // so_q is at stage 5: it belongs to the read whose slice is in sel_q[3]
      always_ff @(posedge clk_i) gm_q[g] <= so_q[sel_q[3][2:0]];
    end

    always_ff @(posedge clk_i) begin
      tp_q[0] <= gm_q[GW'(sel_q[4]>>3)];
      for (int i = 1; i < int'(Tail); i++) tp_q[i] <= tp_q[i-1];
    end
    assign rdata_o = tp_q[Tail-1];
  end

endmodule
