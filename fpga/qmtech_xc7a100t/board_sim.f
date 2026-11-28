// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// Same as board.f, with the simulation clock model instead of the PLL.
-F ../../rtl/pulsar.f
../common/pulsar_uart_rx.sv
../common/pulsar_uart_tx.sv
../common/pulsar_axi_bram.sv
../common/pulsar_loader.sv
../sim/pulsar_clkgen.sv
pulsar_qmtech_top.sv
