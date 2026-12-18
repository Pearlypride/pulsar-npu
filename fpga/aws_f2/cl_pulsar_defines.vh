// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// PULSAR configuration of the F2 build. This file is the default (configuration "n16");
// scripts/f2_build.sh writes the one of the selected configuration (pulsar.f2.configs).
`ifndef CL_PULSAR_DEFINES
`define CL_PULSAR_DEFINES
`define PULSAR_N 16
`define PULSAR_AXI_DATA_W 128
`define PULSAR_WBUF_ROWS 1024
`define PULSAR_ABUF_ROWS 4096
`define PULSAR_ACC_ROWS 1024
`define PULSAR_PBUF_ROWS 192
`define PULSAR_DMA_MAX_OUT 4
`define PULSAR_RQ_LANES 16
`define PULSAR_DSP_CHAIN 0
`define PULSAR_ACT_LUT 1
`define PULSAR_USE_DSP 0
`define PULSAR_W_PACK 0
`define PULSAR_W_AFF 0
`define PULSAR_W_ZP 0
`define PULSAR_W_PAR 1
`define PULSAR_TFM 0
`define PULSAR_KV_ROWS 65536
`define PULSAR_KV_LAT 3
`define PULSAR_AMAX_PAR 1
`define PULSAR_SRAM_AW 0
`define PULSAR_SRAM_RD_LAT 10
`define PULSAR_SRAM_B_LAT 4
`define PULSAR_SRAM_NBANK 0
`define PULSAR_SRAM_NBRAM 0
`define PULSAR_KV_BRAM 0
`define PULSAR_VEC_AW 10
`endif
