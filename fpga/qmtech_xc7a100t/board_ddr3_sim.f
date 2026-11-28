// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// Phase B board top in simulation (sim/board_ddr3): LiteDRAM PHY model.
// The generated core (build/litedram/sim/pulsar_litedram_sim.v) is added by the
// testbench / Makefile after running fpga/litedram/gen_litedram.py --target sim.
-F ../../rtl/pulsar.f
../common/pulsar_uart_rx.sv
../common/pulsar_uart_tx.sv
../common/pulsar_loader.sv
../common/pulsar_wb_bridge.sv
../sim/pulsar_ddr3_mem.sv
pulsar_qmtech_ddr3_top.sv
