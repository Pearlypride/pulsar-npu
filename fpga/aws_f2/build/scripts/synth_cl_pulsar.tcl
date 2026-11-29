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

print "Reading the IP sh_ddr depends on (as the HDK's cl_mem_perf example does)"
# sh_ddr.sv is encrypted: which IP it instantiates inside is not visible, and with only the
# DDR4 core read its elaboration fails ("Error generated from encrypted envelope"). The HDK
# example that synthesises sh_ddr reads the DDR4 cores, the AXI register slices, clock
# converters and interconnects; the same list here (no HBM, clocking, debug or BD IP: unused).
read_ip [list \
  ${HDK_IP_SRC_DIR}/cl_ddr4_32g/cl_ddr4_32g.xci \
  ${HDK_IP_SRC_DIR}/cl_ddr4_32g_ap/cl_ddr4_32g_ap.xci \
  ${HDK_IP_SRC_DIR}/cl_ddr4/cl_ddr4.xci \
  ${HDK_IP_SRC_DIR}/cl_ddr4_64g_ap/cl_ddr4_64g_ap.xci \
  ${HDK_IP_SRC_DIR}/axi_register_slice/axi_register_slice.xci \
  ${HDK_IP_SRC_DIR}/axi_register_slice_light/axi_register_slice_light.xci \
  ${HDK_IP_SRC_DIR}/cl_axi_register_slice_light/cl_axi_register_slice_light.xci \
  ${HDK_IP_SRC_DIR}/cl_axi3_256b_reg_slice/cl_axi3_256b_reg_slice.xci \
  ${HDK_IP_SRC_DIR}/cl_axi_clock_converter/cl_axi_clock_converter.xci \
  ${HDK_IP_SRC_DIR}/cl_axi_clock_converter_light/cl_axi_clock_converter_light.xci \
  ${HDK_IP_SRC_DIR}/cl_axi_interconnect/cl_axi_interconnect.xci \
  ${HDK_IP_SRC_DIR}/cl_axi_interconnect_64G_ddr/cl_axi_interconnect_64G_ddr.xci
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
