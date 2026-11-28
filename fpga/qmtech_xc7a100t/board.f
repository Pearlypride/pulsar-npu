// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// PULSAR on the QMTECH XC7A100T board (synthesis): core + board wrapper.
-F ../../rtl/pulsar.f
../common/pulsar_uart_rx.sv
../common/pulsar_uart_tx.sv
../common/pulsar_axi_bram.sv
../common/pulsar_loader.sv
../xilinx/pulsar_clkgen.sv
pulsar_qmtech_top.sv
