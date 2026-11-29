# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Synthesis of the PULSAR CL inside the HDK flow (sourced by build_all.tcl as
# synth_${CL}.tcl; aws-fpga f2, HDK 2.4.0). Follows the HDK's CL_TEMPLATE / cl_mem_perf.

source ${HDK_SHELL_DIR}/build/scripts/synth_cl_header.tcl

print "Reading PULSAR sources (the ISA package first)"
read_verilog -sv [glob ${src_post_enc_dir}/pulsar_isa_pkg.sv]
read_verilog -sv [lsearch -all -inline -not [glob ${src_post_enc_dir}/*.{s,}v] *pulsar_isa_pkg.sv]
foreach h {cl_pulsar_defines.vh cl_id_defines.vh} {
  read_verilog -sv [glob ${src_post_enc_dir}/$h]
  set_property file_type {Verilog Header} [get_files ${src_post_enc_dir}/$h]
  set_property is_global_include true [get_files ${src_post_enc_dir}/$h]
}

print "Reading the DDR4 controller IP (64 GB DIMM, as sh_ddr.sv selects it)"
read_ip [list \
  ${HDK_IP_SRC_DIR}/cl_ddr4_32g/cl_ddr4_32g.xci \
  ${HDK_IP_SRC_DIR}/cl_ddr4_32g_ap/cl_ddr4_32g_ap.xci \
  ${HDK_IP_SRC_DIR}/cl_ddr4/cl_ddr4.xci \
  ${HDK_IP_SRC_DIR}/cl_ddr4_64g_ap/cl_ddr4_64g_ap.xci
]

print "Reading user constraints"
read_xdc [list \
  ${constraints_dir}/cl_synth_user.xdc \
  ${constraints_dir}/cl_timing_user.xdc
]
set_property PROCESSING_ORDER LATE [get_files cl_synth_user.xdc]
set_property PROCESSING_ORDER LATE [get_files cl_timing_user.xdc]

print "Starting synthesizing customer design ${CL}"
update_compile_order -fileset sources_1
synth_design -mode out_of_context \
             -top ${CL} \
             -verilog_define XSDB_SLV_DIS \
             -part ${DEVICE_TYPE} \
             -keep_equivalent_registers

print "Connecting debug network"
source ${HDK_SHELL_DIR}/build/scripts/synth_cl_footer.tcl
