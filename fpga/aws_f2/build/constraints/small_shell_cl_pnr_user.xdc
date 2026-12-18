# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Floorplan of PULSAR on the F2 Small Shell (VU47P, 3 SLRs; ADR-0021). Clock-region ranges
# of the CL regions as in the HDK's cl_mem_perf example (aws-fpga f2, HDK 2.4.0):
#   SLR2  sh_ddr (the DDR4 controller sits in SLR2) and ALL of PULSAR: the systolic array,
#         scratchpads, DMA, the upsizer, the PULSAR/PCIS mux and the DDR pipe. The hot path
#         PULSAR <-> DDR4 never crosses an SLR boundary; the array is in one SLR.
#   SLR1  the shell side of the OCL and PCIS links (their first pipeline stage): the
#         shell's PCIS / OCL ports are in SLR1, so each link crosses SLR1 -> SLR2 between
#         two register stages (pulsar_f2_axi_pipe2 / pulsar_f2_axil_pipe STAGES = 2).
# Resource check (Yosys estimates, ADR-0021): one SLR has about 9,024 / 3 = 3,008 DSP48E2;
# PULSAR needs 323 at N = 16 and 1,155 at N = 32 (array + requantization): one SLR.

create_pblock pblock_CL_SLR2
resize_pblock pblock_CL_SLR2 -add {CLOCKREGION_X0Y8:CLOCKREGION_X7Y11}
set_property parent pblock_CL [get_pblocks pblock_CL_SLR2]
add_cells_to_pblock pblock_CL_SLR2 [get_cells [list WRAPPER/CL/SH_DDR \
                                                    WRAPPER/CL/PIPE_DDR_STAT* \
                                                    WRAPPER/CL/CDC_ASYNC_RST_N_DDR \
                                                    WRAPPER/CL/CORE/u_pulsar \
                                                    WRAPPER/CL/CORE/u_path \
                                                    WRAPPER/CL/CORE/u_ocl \
                                                    WRAPPER/CL/CORE/u_pcis_pipe/u_b]]
add_cells_to_pblock pblock_CL_SLR2 [get_cells -hierarchical -filter \
    {NAME =~ WRAPPER/CL/CORE/u_ocl_pipe/g_stage[1]*}]
# Stage 14 (ADR-0028): the on-chip memory (UltraRAM), the memory select and the port probes
# sit with the path they serve. -quiet: a configuration without the memory has no such cells.
add_cells_to_pblock -quiet pblock_CL_SLR2 [get_cells -quiet -hierarchical -filter \
    {(IS_PRIMITIVE && NAME =~ WRAPPER/CL/CORE/g_sram.* && NAME !~ *g_banks*) || \
     NAME =~ WRAPPER/CL/CORE/u_probe_ddr* || NAME =~ WRAPPER/CL/CORE/g_sram_probe.*}]
# The 16 banks of the 16 MiB memory (stage 15) do not fit one SLR: they and the register
# tree around them (pulsar_f2_sram g_banks) are left to the placer inside pblock_CL.

# Stage 23, step 2 (ADR-0033): the key / value memory in block RAM (512 blocks) does not fit
# SLR2 next to everything else. Its groups of slices, with their own registers on both
# ports, go wherever the placer finds block RAM in pblock_CL; the common registers of the
# memory and the stages after its last mux stay with the transformer unit in SLR2.
add_cells_to_pblock -quiet pblock_CL [get_cells -quiet -hierarchical -filter \
    {IS_PRIMITIVE && NAME =~ WRAPPER/CL/CORE/u_pulsar/*u_tfm/u_kv/g_bram.g_grp*}]

create_pblock pblock_CL_SLR1
resize_pblock pblock_CL_SLR1 -add {CLOCKREGION_X0Y4:CLOCKREGION_X3Y7}
resize_pblock pblock_CL_SLR1 -add {CLOCKREGION_X5Y4:CLOCKREGION_X5Y7}
resize_pblock pblock_CL_SLR1 -add {CLOCKREGION_X4Y6:CLOCKREGION_X4Y7}
resize_pblock pblock_CL_SLR1 -add {CLOCKREGION_X4Y4:CLOCKREGION_X4Y4}
resize_pblock pblock_CL_SLR1 -add {SLICE_X122Y300:SLICE_X145Y359 \
                                   DSP48E2_X16Y114:DSP48E2_X19Y137 \
                                   RAMB18_X9Y120:RAMB18_X9Y143 \
                                   RAMB36_X9Y60:RAMB36_X9Y71 \
                                   URAM288_X2Y80:URAM288_X2Y95}
resize_pblock pblock_CL_SLR1 -add {RAMB18_X8Y120:RAMB18_X8Y143 \
                                   RAMB36_X8Y60:RAMB36_X8Y71}
set_property SNAPPING_MODE ON [get_pblocks pblock_CL_SLR1]
set_property parent pblock_CL [get_pblocks pblock_CL_SLR1]
add_cells_to_pblock pblock_CL_SLR1 [get_cells [list WRAPPER/CL/CORE/u_pcis_pipe/u_a]]
add_cells_to_pblock pblock_CL_SLR1 [get_cells -hierarchical -filter \
    {NAME =~ WRAPPER/CL/CORE/u_ocl_pipe/g_stage[0]*}]

# Stage 23 (ADR-0033): place and route against a clock 0.12 ns tighter than 250 MHz. Vivado
# stops improving a path once it meets timing; the build of stage 22 ended with 346 paths
# under +0.1 ns (worst +0.001). The uncertainty stays in the checkpoint: a slack of 0 in the
# reports of this build is +0.12 ns at 250 MHz.
set_clock_uncertainty -setup 0.120 [get_clocks clk_main_a0]
