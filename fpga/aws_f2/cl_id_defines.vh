// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// PCIe IDs of the PULSAR AFI (read by the HDK's aws_build_dcp_from_cl.py for the
// manifest; keep the `define <name> 32'hXXXX_XXXX format).
//   CL_SH_ID0  [31:16] device ID (Amazon vendor 0x1D0F allows 0xF000-0xF0FF), [15:0] vendor
//   CL_SH_ID1  [31:16] subsystem ID, [15:0] subsystem vendor (neither may be 0)
`ifndef CL_ID_DEFINES
`define CL_ID_DEFINES
`define CL_SH_ID0 32'hF0AA_1D0F
`define CL_SH_ID1 32'h5053_1D0F
`endif
