# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# XSIM of the PULSAR CL in the AWS HDK test bench (copied into $CL_DIR/verif/scripts by
# scripts/f2_xsim.sh; the HDK's common makefiles do the rest). C_FILES: the HDK's DPI
# helpers only, the test is pure SystemVerilog.
ifndef HDK_COMMON_DIR
  $(error Environment variable HDK_COMMON_DIR not set. Please source hdk_setup.sh)
endif

include $(HDK_COMMON_DIR)/verif/tb/scripts/Makefile.header.inc

C_FILES = $(C_SDK_USR_UTILS_DIR)/sh_dpi_tasks.c $(C_COMMON_DIR)/src/fpga_pci_sv.c
C_INCLUDE_DIRS = $(C_SDK_USR_INC_DIR) $(C_SDK_USR_UTILS_DIR) $(C_COMMON_DIR)/include $(C_COMMON_DIR)/src $(C_INC_DIR) $(C_HEADER_INCLUDE_DIR)

REGRESSION_TEST_LIST = ${DEFAULT_REGRESSION_TEST_LIST_COLLECTION}
regression: run_regression log_regression_results print_regression_results

include $(HDK_COMMON_DIR)/verif/tb/scripts/Makefile.common.inc
