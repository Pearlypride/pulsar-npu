// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_csr — AXI4-Lite control/status registers (32-bit, byte addresses):
//
//   0x00 CTRL       W: bit0 START (pulse, ignored while busy), bit1 IRQ_EN (R/W)
//   0x04 STATUS     R: bit0 BUSY, bit1 DONE (sticky, W1C), bit2 ERROR (sticky, W1C)
//   0x08 PROG_ADDR  R/W: DRAM byte address of the first instruction
//   0x0C ID         R: {16'h5053 "PS", 8'(version), 8'(N)}
//   0x10 + 4*i      R: performance counter i (cleared on START, count while BUSY):
//                     0 CYCLES        1 ARRAY_ROWS      2 ARRAY_WAIT_DATA
//                     3 ARRAY_WAIT_DRAIN 4 ARRAY_STARVE 5 DMA_BUSY
//                     6 DMA_WAIT_SYNC 7 INSNS          8 PROLOGUE
//                     9 ARRAY_WAIT_DATA_STEADY
//   0x40 TOKEN      R/W: 16 bit, index register of LOAD and the transformer unit (ADR-0030)
//   0x44 POS        R/W: 16 bit, position of the token
//   0x48 NEXT       R: 16 bit, the token the last run chose
//
// ARRAY_WAIT_* count cycles in which no activation row enters the array and the
// compute queue is blocked: on a DMA->compute token (data not loaded yet), on a
// pipeline drain / parameter load, or on an empty instruction queue. PROLOGUE counts
// the cycles before the first activation row; ARRAY_WAIT_DATA_STEADY is the part of
// ARRAY_WAIT_DATA after it (data not ready although the program is already running).

module pulsar_csr #(
    parameter int unsigned N = 16,
    parameter int unsigned NCNT = 10
) (
    input  logic            clk_i,
    input  logic            rst_i,
    // AXI4-Lite slave.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [     7:0] s_awaddr_i,
    input  logic            s_awvalid_i,
    output logic            s_awready_o,
    input  logic [    31:0] s_wdata_i,
    input  logic [     3:0] s_wstrb_i,
    input  logic            s_wvalid_i,
    output logic            s_wready_o,
    output logic [     1:0] s_bresp_o,
    output logic            s_bvalid_o,
    input  logic            s_bready_i,
    input  logic [     7:0] s_araddr_i,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic            s_arvalid_i,
    output logic            s_arready_o,
    output logic [    31:0] s_rdata_o,
    output logic [     1:0] s_rresp_o,
    output logic            s_rvalid_o,
    input  logic            s_rready_i,
    // Core.
    output logic            start_o,
    output logic [    31:0] prog_addr_o,
    output logic [    15:0] token_o,
    output logic [    15:0] pos_o,
    input  logic [    15:0] next_i,
    input  logic            busy_i,
    input  logic            done_i,
    input  logic            error_i,
    input  logic [NCNT-1:0] cnt_inc_i,
    output logic            irq_o
);

  localparam logic [7:0] Version = 8'd1;

  logic irq_en_q, done_q, error_q, bvalid_q, rvalid_q;
  logic [31:0] prog_q, rdata_q;
  logic [15:0] token_q, pos_q;
  logic [31:0] cnt_q[NCNT];
  logic wr, rd, start;

  assign wr = s_awvalid_i && s_wvalid_i && !bvalid_q;
  assign rd = s_arvalid_i && !rvalid_q;
  assign start = wr && s_awaddr_i[7:2] == 6'h00 && s_wdata_i[0] && !busy_i;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      irq_en_q <= 1'b0;
      done_q   <= 1'b0;
      error_q  <= 1'b0;
      bvalid_q <= 1'b0;
      rvalid_q <= 1'b0;
      prog_q   <= '0;
      token_q  <= '0;
      pos_q    <= '0;
    end else begin
      if (wr) begin
        bvalid_q <= 1'b1;
        unique case (s_awaddr_i[7:2])
          6'h00:   irq_en_q <= s_wdata_i[1];
          6'h01: begin
            if (s_wdata_i[1]) done_q <= 1'b0;
            if (s_wdata_i[2]) error_q <= 1'b0;
          end
          6'h02:   prog_q <= s_wdata_i;
          6'h10:   token_q <= s_wdata_i[15:0];
          6'h11:   pos_q <= s_wdata_i[15:0];
          default: ;
        endcase
      end else if (s_bready_i) begin
        bvalid_q <= 1'b0;
      end
      if (start) begin
        done_q  <= 1'b0;
        error_q <= 1'b0;
      end
      if (done_i) done_q <= 1'b1;
      if (error_i) error_q <= 1'b1;

      if (rd) begin
        rvalid_q <= 1'b1;
      end else if (s_rready_i) begin
        rvalid_q <= 1'b0;
      end
    end
  end

  always_ff @(posedge clk_i) begin
    if (rd) begin
      unique case (s_araddr_i[7:2])
        6'h00: rdata_q <= {30'd0, irq_en_q, 1'b0};
        6'h01: rdata_q <= {29'd0, error_q, done_q, busy_i};
        6'h02: rdata_q <= prog_q;
        6'h03: rdata_q <= {16'h5053, Version, 8'(N)};
        6'h10: rdata_q <= {16'd0, token_q};
        6'h11: rdata_q <= {16'd0, pos_q};
        6'h12: rdata_q <= {16'd0, next_i};
        default: begin
          rdata_q <= '0;
          for (int unsigned i = 0; i < NCNT; i++) begin
            if (s_araddr_i[7:2] == 6'(4 + i)) rdata_q <= cnt_q[i];
          end
        end
      endcase
    end
  end

  for (genvar i = 0; i < NCNT; i++) begin : g_cnt
    always_ff @(posedge clk_i) begin
      if (rst_i || start) cnt_q[i] <= '0;
      else if (busy_i && cnt_inc_i[i]) cnt_q[i] <= cnt_q[i] + 32'd1;
    end
  end

  assign s_awready_o = wr;
  assign s_wready_o = wr;
  assign s_bresp_o = 2'b00;
  assign s_bvalid_o = bvalid_q;
  assign s_arready_o = rd;
  assign s_rdata_o = rdata_q;
  assign s_rresp_o = 2'b00;
  assign s_rvalid_o = rvalid_q;
  assign start_o = start;
  assign token_o = token_q;
  assign pos_o = pos_q;
  assign prog_addr_o = prog_q;
  assign irq_o = irq_en_q && done_q;

endmodule
