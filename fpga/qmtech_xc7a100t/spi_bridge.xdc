# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# SPI-flash pins of the XC7A100T-FGG676 (bank 14 dual-purpose configuration pins) for
# openFPGALoader's spiOverJtag bridge. Balls: prjxray-db package_pins.csv
# (IO_L6P_T0_FCS_B_14, IO_L1P_T0_D00_MOSI_14, IO_L1N_T0_D01_DIN_14, IO_L2P_T0_D02_14,
# IO_L2N_T0_D03_14); on the QMTECH board they are the nets FPGA_CSO_B / FPGA_DQ0..3 of
# the N25Q064A flash (official schematic). CCLK is driven through STARTUPE2.
set_property PACKAGE_PIN P18 [get_ports csn]
set_property IOSTANDARD LVCMOS33 [get_ports csn]
set_property PACKAGE_PIN R14 [get_ports sdi_dq0]
set_property IOSTANDARD LVCMOS33 [get_ports sdi_dq0]
set_property PACKAGE_PIN R15 [get_ports sdo_dq1]
set_property IOSTANDARD LVCMOS33 [get_ports sdo_dq1]
set_property PACKAGE_PIN P14 [get_ports wpn_dq2]
set_property IOSTANDARD LVCMOS33 [get_ports wpn_dq2]
set_property PACKAGE_PIN N14 [get_ports hldn_dq3]
set_property IOSTANDARD LVCMOS33 [get_ports hldn_dq3]
