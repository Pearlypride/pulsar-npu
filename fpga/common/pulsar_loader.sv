// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_loader — UART command interpreter: loads programs / tensors into the board
// memory, reads results back and drives PULSAR's AXI4-Lite CSRs. The host side is
// sw/pulsar/board/protocol.py. All multi-byte fields are little-endian.
//
//   'P'                         -> "PLSR" + ID register (4 bytes)        ping
//   'E' b                       -> b                                     echo
//   'W' addr(4) len(4) data*len -> 'K'                                   memory write
//   'R' addr(4) len(4)          -> data*len                              memory read
//   'C' reg(1) value(4)         -> 'K'                                   CSR write
//   'c' reg(1)                  -> value(4)                              CSR read
//   anything else               -> '?'
//
// Memory is accessed bytewise through the BRAM's loader port; the host must not
// access memory while PULSAR is busy (it polls STATUS through 'c').

module pulsar_loader #(
    parameter int unsigned DIV = 868,  // clock cycles per UART bit
    parameter int unsigned DW = 128,  // memory word width
    parameter int unsigned WORDS = 16384,
    parameter bit EXT_CSR = 1'b0,  // 'X' / 'x': 32-bit address space on m_ext_o (phase B)
    localparam int unsigned AW = $clog2(WORDS),
    localparam int unsigned BB = DW / 8
) (
    input  logic          clk_i,
    input  logic          rst_i,
    input  logic          uart_rx_i,
    output logic          uart_tx_o,
    output logic          rx_activity_o,  // one-cycle pulse per received byte
    // Memory loader port.
    output logic          ld_we_o,
    output logic [AW-1:0] ld_waddr_o,
    output logic [DW-1:0] ld_wdata_o,
    output logic [BB-1:0] ld_wmask_o,
    output logic          ld_re_o,
    output logic [AW-1:0] ld_raddr_o,
    input  logic [DW-1:0] ld_rdata_i,
    input  logic          ld_rvalid_i,    // read data valid (block RAM: ld_re_o delayed)
    // AXI4-Lite master to the CSRs (PULSAR: 8-bit addresses; m_ext_o: extended space).
    output logic          m_ext_o,
    output logic [  31:0] m_awaddr_o,
    output logic          m_awvalid_o,
    input  logic          m_awready_i,
    output logic [  31:0] m_wdata_o,
    output logic          m_wvalid_o,
    input  logic          m_wready_i,
    input  logic          m_bvalid_i,
    output logic [  31:0] m_araddr_o,
    output logic          m_arvalid_o,
    input  logic          m_arready_i,
    input  logic [  31:0] m_rdata_i,
    input  logic          m_rvalid_i
);

  localparam int unsigned BW = $clog2(BB);

  // ---------------------------------------------------------------- UART
  logic rx_valid, tx_valid, tx_ready;
  logic [7:0] rx_data, tx_data;
  pulsar_uart_rx #(
      .DIV(DIV)
  ) u_rx (
      .clk_i,
      .rst_i,
      .rx_i   (uart_rx_i),
      .valid_o(rx_valid),
      .data_o (rx_data)
  );
  pulsar_uart_tx #(
      .DIV(DIV)
  ) u_tx (
      .clk_i,
      .rst_i,
      .valid_i(tx_valid),
      .data_i (tx_data),
      .ready_o(tx_ready),
      .tx_o   (uart_tx_o)
  );
  assign rx_activity_o = rx_valid;

  // ---------------------------------------------------------------- command FSM
  typedef enum logic [3:0] {
    SIdle,
    SArgs,
    SExec,
    SWrData,
    SRdIssue,
    SRdWait,
    SCsrWr,
    SCsrWrResp,
    SCsrRd,
    SCsrRdResp,
    SSend
  } state_e;

  state_e st_q, after_send_q;
  logic [7:0] cmd_q;
  logic [3:0] nargs_q, argi_q;
  logic [63:0] arg_q;  // up to 8 argument bytes
  logic [31:0] addr_q, len_q;
  logic [63:0] txbuf_q;
  logic [ 3:0] txn_q;
  logic aw_done_q, w_done_q;

  // Number of argument bytes per command (0xF: unknown command).
  function automatic logic [3:0] nargs(input logic [7:0] c);
    unique case (c)
      8'h50:   nargs = 4'd0;  // P
      8'h45:   nargs = 4'd1;  // E
      8'h57:   nargs = 4'd8;  // W
      8'h52:   nargs = 4'd8;  // R
      8'h43:   nargs = 4'd5;  // C
      8'h63:   nargs = 4'd1;  // c
      8'h58:   nargs = EXT_CSR ? 4'd8 : 4'hF;  // X
      8'h78:   nargs = EXT_CSR ? 4'd4 : 4'hF;  // x
      default: nargs = 4'hF;
    endcase
  endfunction

  logic [7:0] rd_byte;
  logic [BW-1:0] rd_lane_q;
  assign rd_byte = ld_rdata_i[8*rd_lane_q+:8];

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      st_q      <= SIdle;
      txn_q     <= '0;
      aw_done_q <= 1'b0;
      w_done_q  <= 1'b0;
    end else begin
      unique case (st_q)
        SIdle: begin
          if (rx_valid) begin
            cmd_q   <= rx_data;
            nargs_q <= nargs(rx_data);
            argi_q  <= '0;
            st_q    <= nargs(rx_data) == 4'd0 ? SExec : SArgs;
            if (nargs(rx_data) == 4'hF) begin
              txbuf_q      <= 64'(8'h3F);  // '?'
              txn_q        <= 4'd1;
              after_send_q <= SIdle;
              st_q         <= SSend;
            end
          end
        end
        SArgs: begin
          if (rx_valid) begin
            arg_q[8*argi_q+:8] <= rx_data;
            argi_q <= argi_q + 4'd1;
            if (argi_q + 4'd1 == nargs_q) st_q <= SExec;
          end
        end
        SExec: begin
          addr_q <= arg_q[31:0];
          len_q  <= arg_q[63:32];
          unique case (cmd_q)
            8'h50:        st_q <= SCsrRd;  // P: read ID
            8'h45: begin
              txbuf_q      <= 64'(arg_q[7:0]);
              txn_q        <= 4'd1;
              after_send_q <= SIdle;
              st_q         <= SSend;
            end
            8'h57:        st_q <= arg_q[63:32] == '0 ? SCsrWrResp : SWrData;
            8'h52:        st_q <= SRdIssue;
            8'h43, 8'h58: st_q <= SCsrWr;  // C, X
            default:      st_q <= SCsrRd;  // c, x
          endcase
        end
        SWrData: begin  // one received byte per memory write
          if (rx_valid) begin
            addr_q <= addr_q + 32'd1;
            len_q  <= len_q - 32'd1;
            if (len_q == 32'd1) st_q <= SCsrWrResp;  // reuse: send 'K'
          end
        end
        SRdIssue: begin
          if (len_q == '0) begin
            st_q <= SIdle;
          end else begin
            rd_lane_q <= addr_q[BW-1:0];
            st_q <= SRdWait;
          end
        end
        SRdWait: begin  // memory data valid
          if (ld_rvalid_i) begin
            txbuf_q      <= 64'(rd_byte);
            txn_q        <= 4'd1;
            addr_q       <= addr_q + 32'd1;
            len_q        <= len_q - 32'd1;
            after_send_q <= SRdIssue;
            st_q         <= SSend;
          end
        end
        SCsrWr: begin
          if (m_awready_i) aw_done_q <= 1'b1;
          if (m_wready_i) w_done_q <= 1'b1;
          if ((aw_done_q || m_awready_i) && (w_done_q || m_wready_i)) st_q <= SCsrWrResp;
        end
        SCsrWrResp: begin  // also the end of 'W'
          if (cmd_q == 8'h57 || m_bvalid_i) begin
            aw_done_q    <= 1'b0;
            w_done_q     <= 1'b0;
            txbuf_q      <= 64'(8'h4B);  // 'K'
            txn_q        <= 4'd1;
            after_send_q <= SIdle;
            st_q         <= SSend;
          end
        end
        SCsrRd: begin
          if (m_arready_i) st_q <= SCsrRdResp;
        end
        SCsrRdResp: begin
          if (m_rvalid_i) begin
            after_send_q <= SIdle;
            st_q         <= SSend;
            if (cmd_q == 8'h50) begin
              txbuf_q <= {m_rdata_i, 32'h52534C50};  // "PLSR" then ID
              txn_q   <= 4'd8;
            end else begin
              txbuf_q <= 64'(m_rdata_i);
              txn_q   <= 4'd4;
            end
          end
        end
        SSend: begin
          if (txn_q == '0) begin
            st_q <= after_send_q;
          end else if (tx_valid) begin  // byte accepted by the transmitter
            txbuf_q <= txbuf_q >> 8;
            txn_q   <= txn_q - 4'd1;
          end
        end
        default: st_q <= SIdle;
      endcase
    end
  end

  // One byte is handed to the transmitter in the cycle it is idle.
  logic tx_hold_q;
  always_ff @(posedge clk_i) begin
    if (rst_i) tx_hold_q <= 1'b0;
    else tx_hold_q <= st_q == SSend && txn_q != '0 && tx_ready && !tx_hold_q;
  end
  assign tx_valid    = tx_hold_q;
  assign tx_data     = txbuf_q[7:0];

  // ---------------------------------------------------------------- memory port
  assign ld_we_o     = st_q == SWrData && rx_valid;
  assign ld_waddr_o  = AW'(addr_q >> BW);
  assign ld_wdata_o  = {BB{rx_data}};
  assign ld_wmask_o  = BB'(1) << addr_q[BW-1:0];
  assign ld_re_o     = st_q == SRdIssue && len_q != '0;  // one pulse per byte
  assign ld_raddr_o  = AW'(addr_q >> BW);

  // ---------------------------------------------------------------- CSR master
  assign m_ext_o     = cmd_q == 8'h58 || cmd_q == 8'h78;
  assign m_awaddr_o  = m_ext_o ? arg_q[31:0] : 32'(arg_q[7:0]);
  assign m_wdata_o   = m_ext_o ? arg_q[63:32] : arg_q[39:8];
  assign m_awvalid_o = st_q == SCsrWr && !aw_done_q;
  assign m_wvalid_o  = st_q == SCsrWr && !w_done_q;
  assign m_araddr_o  = cmd_q == 8'h50 ? 32'h0C : m_ext_o ? arg_q[31:0] : 32'(arg_q[7:0]);
  assign m_arvalid_o = st_q == SCsrRd;

  logic unused_ok;
  assign unused_ok = &{1'b0, addr_q[31:AW+BW]};

endmodule
