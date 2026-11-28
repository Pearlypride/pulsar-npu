// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// Phase B board top for synthesis (scripts/build_qmtech.sh ddr3): A7DDRPHY + PLL.
// The generated core (build/litedram/hw/pulsar_litedram_hw.v) is added by the build
// script after running fpga/litedram/gen_litedram.py --target hw.
-F ../../rtl/pulsar.f
../common/pulsar_uart_rx.sv
../common/pulsar_uart_tx.sv
../common/pulsar_loader.sv
../common/pulsar_wb_bridge.sv
../xilinx/pulsar_ddr3_mem.sv
pulsar_qmtech_ddr3_top.sv
