// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// PULSAR RTL filelist (synthesizable sources only), in compile order.
// Paths are relative to this file (use `verilator -F` / `syn/run_yosys.py`).
// Syntax: one file per line, +incdir+<dir>, // comments (Verilator -F compatible).

common/pulsar_isa_pkg.sv
common/pulsar_delay.sv
common/pulsar_sram_1r1w.sv
common/pulsar_sram_pipe.sv
common/pulsar_chain_break.sv
common/pulsar_fifo.sv
pe/pulsar_pe.sv
array/pulsar_systolic_array.sv
array/pulsar_systolic_array_par.sv
post/pulsar_lut_lane.sv
post/pulsar_postproc.sv
wdec/pulsar_wunpack.sv
wdec/pulsar_wcodebook.sv
wdec/pulsar_wdec.sv
wdec/pulsar_wdec_par.sv
dma/pulsar_dma.sv
dma/pulsar_axi_rd_arb.sv
dma/pulsar_dma_queue.sv
tfm/pulsar_tfm_amax.sv
tfm/pulsar_tfm.sv
ctrl/pulsar_sem.sv
ctrl/pulsar_fetch.sv
ctrl/pulsar_compute.sv
ctrl/pulsar_csr.sv
top/pulsar_top.sv
