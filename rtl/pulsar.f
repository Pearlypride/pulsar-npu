// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// PULSAR RTL filelist (synthesizable sources only), in compile order.
// Paths are relative to this file (use `verilator -F` / `syn/run_yosys.py`).
// Syntax: one file per line, +incdir+<dir>, // comments (Verilator -F compatible).

common/pulsar_delay.sv
pe/pulsar_pe.sv
array/pulsar_systolic_array.sv
