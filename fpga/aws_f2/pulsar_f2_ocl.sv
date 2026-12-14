// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_f2_ocl — the OCL AXI-Lite port (AppPF BAR0) of the F2 shell:
//   0x0000 - 0x0FFF   PULSAR's CSRs (pulsar_csr, 8-bit offsets; above 0xFF they alias)
//   0x1000 - 0x1FFF   CL registers (below), read-only except SCRATCH
// (addresses repeat every 8 KiB of the 64 MiB BAR).
//
// CL registers (offset from 0x1000):
//   0x00 MAGIC      0x50463201 ("PF2", layout 1)
//   0x04 CONFIG     [7:0] N, [22:8] AXI_DATA_W, [23] TFM (transformer unit, ADR-0030), [24] W_PACK, [25] W_AFF, [26] W_ZP (weight
//                   decoder, ADR-0024 / ADR-0027), [27] the stage-14 registers below are
//                   present, [31:28] on-chip memory: 0 none, else log2(bytes) - 16
//   0x08 STATUS     [0] DDR4 calibrated (sh_cl_ddr_is_ready), [1] PULSAR IRQ line,
//                   [2] PULSAR busy, [3] memory in use (0 DDR4, 1 on-chip),
//                   [4] sticky: a request met a full queue of the on-chip memory (never
//                   expected; its timing contract did not hold if set)
//   0x0C CLK_MHZ    nominal clk_main_a0 frequency of the build
//   0x10 CYCLES_LO  free-running clk_main_a0 counter; reading LO latches HI
//   0x14 CYCLES_HI
//   0x18 GLOBAL_LO  shell global counter sh_cl_glcount0 (4 ns ticks); reading LO latches HI
//   0x1C GLOBAL_HI  (CYCLES vs GLOBAL measures the CL clock from the host)
//   0x20 SCRATCH    read / write
//   0x24 PCIS_WR    PCIS write bursts accepted by the CL whose response has not been sent
//                   (the host waits for 0 after loading, before START: PCIe writes are
//                   posted and the OCL and PCIS paths are independent)
//   0x28 MEM_SEL    W [0] requested memory: 0 DDR4, 1 on-chip (ignored without one).
//                   R [0] requested, [1] in use. A request takes effect when PULSAR is
//                   idle and nothing is in flight (pulsar_f2_memsel); the host waits for
//                   [1] == [0]. PCIS (BAR4) reaches the memory in use as well.
//   0x30 RUN_T_LO   CYCLES at the first busy cycle of the last run (where a run started
//   0x34 RUN_T_HI   on the free-running counter: refresh phase, time between runs)
//   0x80 - 0xBC     probe of the sh_ddr port, 16 registers (pulsar_f2_probe: counts and
//   0xC0 - 0xFC     times of the last run); the same for the on-chip memory's port
// One transaction at a time per direction (the host's MMIO accesses are serial).

module pulsar_f2_ocl #(
    parameter int unsigned N          = 16,
    parameter int unsigned AXI_DATA_W = 128,
    parameter int unsigned CLK_MHZ    = 250,
    parameter bit          W_PACK     = 1'b0,
    parameter bit          W_AFF      = 1'b0,
    parameter bit          W_ZP       = 1'b0,
    parameter bit          TFM        = 1'b0,
    parameter int unsigned SRAM_AW    = 0      // on-chip memory of 2**SRAM_AW x 64 bytes
) (
    input  logic              clk_i,
    input  logic              rst_i,
    input  logic              ddr_ready_i,
    input  logic              irq_i,
    input  logic [63:0]       glcount_i,
    input  logic [15:0]       pcis_wr_pend_i,
    input  logic              busy_i,
    input  logic              mem_sel_i,
    output logic              mem_sel_req_o,
    input  logic              sram_qfull_i,
    input  logic [15:0][31:0] probe_ddr_i,
    input  logic [15:0][31:0] probe_sram_i,
    // OCL slave (address bits 31:13 and 11:8 are ignored)
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [31:0]       s_awaddr,
    input  logic              s_awvalid,
    output logic              s_awready,
    input  logic [31:0]       s_wdata,
    input  logic [ 3:0]       s_wstrb,
    input  logic              s_wvalid,
    output logic              s_wready,
    output logic [ 1:0]       s_bresp,
    output logic              s_bvalid,
    input  logic              s_bready,
    input  logic [31:0]       s_araddr,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic              s_arvalid,
    output logic              s_arready,
    output logic [31:0]       s_rdata,
    output logic [ 1:0]       s_rresp,
    output logic              s_rvalid,
    input  logic              s_rready,
    // PULSAR CSR master
    output logic [ 7:0]       m_awaddr,
    output logic              m_awvalid,
    input  logic              m_awready,
    output logic [31:0]       m_wdata,
    output logic [ 3:0]       m_wstrb,
    output logic              m_wvalid,
    input  logic              m_wready,
    input  logic [ 1:0]       m_bresp,
    input  logic              m_bvalid,
    output logic              m_bready,
    output logic [ 7:0]       m_araddr,
    output logic              m_arvalid,
    input  logic              m_arready,
    input  logic [31:0]       m_rdata,
    input  logic [ 1:0]       m_rresp,
    input  logic              m_rvalid,
    output logic              m_rready
);

  localparam logic [31:0] Magic = 32'h5046_3201;

  localparam logic [3:0] SramCode = SRAM_AW == 0 ? 4'd0 : 4'(SRAM_AW - 10);

  logic [63:0] cycles_q, run_t_q;
  logic [31:0] cycles_hi_q, global_hi_q, scratch_q;
  logic busy_d_q, sel_req_q;

  assign mem_sel_req_o = sel_req_q;

  always_ff @(posedge clk_i) begin
    if (rst_i) cycles_q <= '0;
    else cycles_q <= cycles_q + 1'b1;
  end

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      busy_d_q <= 1'b0;
      run_t_q  <= '0;
    end else begin
      busy_d_q <= busy_i;
      if (busy_i && !busy_d_q) run_t_q <= cycles_q;
    end
  end

  // ================================================================ write
  logic aw_v_q, w_v_q, wbusy_q, maw_q, mw_q;
  logic [ 8:0] aw_q;  // {CL select (address bit 12), offset[7:0]}
  logic [31:0] wd_q;
  logic [ 3:0] ws_q;

  assign s_awready = !aw_v_q;
  assign s_wready  = !w_v_q;
  assign m_awaddr  = aw_q[7:0];
  assign m_awvalid = maw_q;
  assign m_wdata   = wd_q;
  assign m_wstrb   = ws_q;
  assign m_wvalid  = mw_q;
  assign m_bready  = wbusy_q && !s_bvalid;

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      aw_v_q <= 1'b0;
      w_v_q <= 1'b0;
      wbusy_q <= 1'b0;
      maw_q <= 1'b0;
      mw_q <= 1'b0;
      s_bvalid <= 1'b0;
      s_bresp <= '0;
      scratch_q <= '0;
      sel_req_q <= 1'b0;
    end else begin
      if (s_awvalid && s_awready) begin
        aw_v_q <= 1'b1;
        aw_q   <= {s_awaddr[12], s_awaddr[7:0]};
      end
      if (s_wvalid && s_wready) begin
        w_v_q <= 1'b1;
        wd_q  <= s_wdata;
        ws_q  <= s_wstrb;
      end
      if (aw_v_q && w_v_q && !wbusy_q && !s_bvalid) begin
        if (aw_q[8]) begin
          if (aw_q[7:0] == 8'h20) begin
            for (int b = 0; b < 4; b++) if (ws_q[b]) scratch_q[8*b+:8] <= wd_q[8*b+:8];
          end
          if (aw_q[7:0] == 8'h28 && ws_q[0] && SRAM_AW != 0) sel_req_q <= wd_q[0];
          s_bvalid <= 1'b1;
          s_bresp  <= 2'b00;
        end else begin
          wbusy_q <= 1'b1;
          maw_q   <= 1'b1;
          mw_q    <= 1'b1;
        end
      end
      if (maw_q && m_awready) maw_q <= 1'b0;
      if (mw_q && m_wready) mw_q <= 1'b0;
      if (m_bvalid && m_bready) begin
        wbusy_q  <= 1'b0;
        s_bvalid <= 1'b1;
        s_bresp  <= m_bresp;
      end
      if (s_bvalid && s_bready) begin
        s_bvalid <= 1'b0;
        aw_v_q   <= 1'b0;
        w_v_q    <= 1'b0;
      end
    end
  end

  // ================================================================ read
  logic ar_v_q, rbusy_q, mar_q;
  logic [ 8:0] ar_q;
  logic [31:0] cl_rdata;

  assign s_arready = !ar_v_q;
  assign m_araddr  = ar_q[7:0];
  assign m_arvalid = mar_q;
  assign m_rready  = rbusy_q && !s_rvalid;

  always_comb begin
    unique case (ar_q[7:0])
      8'h00: cl_rdata = Magic;
      8'h04: cl_rdata = {SramCode, 1'b1, W_ZP, W_AFF, W_PACK, TFM, 15'(AXI_DATA_W), 8'(N)};
      8'h08: cl_rdata = {27'h0, sram_qfull_i, mem_sel_i, busy_i, irq_i, ddr_ready_i};
      8'h0C: cl_rdata = 32'(CLK_MHZ);
      8'h10: cl_rdata = cycles_q[31:0];
      8'h14: cl_rdata = cycles_hi_q;
      8'h18: cl_rdata = glcount_i[31:0];
      8'h1C: cl_rdata = global_hi_q;
      8'h20: cl_rdata = scratch_q;
      8'h24: cl_rdata = 32'(pcis_wr_pend_i);
      8'h28: cl_rdata = {30'h0, mem_sel_i, sel_req_q};
      8'h30: cl_rdata = run_t_q[31:0];
      8'h34: cl_rdata = run_t_q[63:32];
      default: begin
        cl_rdata = 32'h0;
        if (ar_q[7:6] == 2'b10) cl_rdata = probe_ddr_i[ar_q[5:2]];
        if (ar_q[7:6] == 2'b11) cl_rdata = probe_sram_i[ar_q[5:2]];
      end
    endcase
  end

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      ar_v_q <= 1'b0;
      rbusy_q <= 1'b0;
      mar_q <= 1'b0;
      s_rvalid <= 1'b0;
      s_rresp <= '0;
      s_rdata <= '0;
      cycles_hi_q <= '0;
      global_hi_q <= '0;
    end else begin
      if (s_arvalid && s_arready) begin
        ar_v_q <= 1'b1;
        ar_q   <= {s_araddr[12], s_araddr[7:0]};
      end
      if (ar_v_q && !rbusy_q && !s_rvalid) begin
        if (ar_q[8]) begin
          s_rvalid <= 1'b1;
          s_rresp  <= 2'b00;
          s_rdata  <= cl_rdata;
          if (ar_q[7:0] == 8'h10) cycles_hi_q <= cycles_q[63:32];
          if (ar_q[7:0] == 8'h18) global_hi_q <= glcount_i[63:32];
        end else begin
          rbusy_q <= 1'b1;
          mar_q   <= 1'b1;
        end
      end
      if (mar_q && m_arready) mar_q <= 1'b0;
      if (m_rvalid && m_rready) begin
        rbusy_q  <= 1'b0;
        s_rvalid <= 1'b1;
        s_rresp  <= m_rresp;
        s_rdata  <= m_rdata;
      end
      if (s_rvalid && s_rready) begin
        s_rvalid <= 1'b0;
        ar_v_q   <= 1'b0;
      end
    end
  end

endmodule
