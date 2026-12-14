// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// pulsar_isa_pkg — PULSAR ISA v1 opcodes and field positions (docs/isa.md, ADR-0006).
// Must stay in sync with sw/pulsar/isa/encoding.py (checked by the top-level tests,
// which execute programs encoded by the Python assembler).

package pulsar_isa_pkg;

  // Not every module uses every constant.
  /* verilator lint_off UNUSEDPARAM */

  localparam int unsigned InsnW = 128;

  localparam logic [3:0] OpNop = 4'd0;
  localparam logic [3:0] OpLoad = 4'd1;
  localparam logic [3:0] OpStore = 4'd2;
  localparam logic [3:0] OpGemm = 4'd3;
  localparam logic [3:0] OpConv = 4'd4;
  localparam logic [3:0] OpAct = 4'd5;
  localparam logic [3:0] OpSync = 4'd6;
  localparam logic [3:0] OpEnd = 4'd7;
  localparam logic [3:0] OpPool = 4'd8;
  localparam logic [3:0] OpVec = 4'd9;  // transformer unit (ADR-0030)

  localparam logic [2:0] BufW = 3'd0;
  localparam logic [2:0] BufA = 3'd1;
  localparam logic [2:0] BufP = 3'd2;
  localparam logic [2:0] BufL = 3'd3;
  localparam logic [2:0] BufV = 3'd4;  // parameter memory of the transformer unit

  // LOAD / STORE
  localparam int unsigned FBufLsb = 4;  // 3 bits
  localparam int unsigned FSpadLsb = 8;  // 16
  localparam int unsigned FDramLsb = 24;  // 32
  localparam int unsigned FSegCntLsb = 56;  // 16
  localparam int unsigned FSegRowsLsb = 72;  // 16
  localparam int unsigned FStrideLsb = 88;  // 32
  // 2: address index of a LOAD: 0 none, 1 TOKEN >> 4, 2 TOKEN >> 2, 3 POS
  localparam int unsigned FIdxLsb = 120;

  // GEMM / CONV / ACT
  localparam int unsigned FAccBit = 4;
  localparam int unsigned FActBit = 5;
  localparam int unsigned FWAddrLsb = 6;  // 16
  localparam int unsigned FABaseLsb = 22;  // 16
  localparam int unsigned FAStrXLsb = 38;  // 16
  localparam int unsigned FAStrYLsb = 54;  // 16
  localparam int unsigned FMxLsb = 70;  // 12
  localparam int unsigned FMyLsb = 82;  // 12
  localparam int unsigned FAccAddrLsb = 94;  // 16
  localparam int unsigned FPAddrLsb = 110;  // 12

  // POOL (ADR-0017): [4] sum (else max), [5] act, tap_dy in the w_addr field, a_base ..
  // p_addr as CONV, kernel size - 1 in the top bits.
  localparam int unsigned FPoolSumBit = 4;
  localparam int unsigned FTapDyLsb = 6;  // 16
  localparam int unsigned FKxLsb = 122;  // 3 (k_x - 1)
  localparam int unsigned FKyLsb = 125;  // 3 (k_y - 1)

  // GEMM / CONV weight format (ADR-0024, W_PACK builds; zero = INT8): the same bits as
  // the POOL kernel size.
  localparam int unsigned FWFmtLsb = 122;  // 3: 0 INT8, 1 INT4, 2 INT3, 3 INT2, 4..6 codebook
  localparam int unsigned FWShiftLsb = 125;  // 3: left shift of the integer formats

  // SYNC
  localparam int unsigned FQueueBit = 4;  // 0: DMA queue, 1: compute queue
  localparam int unsigned FWaitBit = 5;
  localparam int unsigned FSignalBit = 6;
  localparam int unsigned FChanLsb = 8;  // 2 bits
  localparam int unsigned NumChan = 4;

  // Post-processing activation functions (PBUF cfg row, bits [17:16]).
  localparam logic [1:0] FuncNone = 2'd0;
  localparam logic [1:0] FuncRelu = 2'd1;
  localparam logic [1:0] FuncLut = 2'd2;

  /* verilator lint_on UNUSEDPARAM */

endpackage
