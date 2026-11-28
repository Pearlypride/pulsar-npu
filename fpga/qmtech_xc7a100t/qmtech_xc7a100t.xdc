# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# QMTECH XC7A100T DDR3 core board (XC7A100T-FGG676). Pins from the official
# ChinaQMTECH repository: LED_KEY.xdc of the vendor test project (clock, LEDs, key)
# and the core-board schematic, header U2: pins 7 / 8 = BANK15_D26 / BANK15_E26,
# pins 1, 2, 5, 6 = GND, 3, 4 = 3V3, 63, 64 = VIN (5 V). Balls cross-checked with
# prjxray-db package_pins.csv for xc7a100tfgg676.
# All banks used here are powered at 3.3 V (user manual 2.2.1).

set_property PACKAGE_PIN U22 [get_ports sys_clk_i]
set_property IOSTANDARD LVCMOS33 [get_ports sys_clk_i]
create_clock -period 20.000 -name sys_clk [get_ports sys_clk_i]

set_property PACKAGE_PIN P4 [get_ports key_n_i]
set_property IOSTANDARD LVCMOS33 [get_ports key_n_i]

set_property PACKAGE_PIN T23 [get_ports {led_n_o[0]}]
set_property IOSTANDARD LVCMOS33 [get_ports {led_n_o[0]}]
set_property PACKAGE_PIN R23 [get_ports {led_n_o[1]}]
set_property IOSTANDARD LVCMOS33 [get_ports {led_n_o[1]}]

# UART to the CH347 (header U2): FPGA TX on pin 7, FPGA RX on pin 8.
set_property PACKAGE_PIN D26 [get_ports uart_tx_o]
set_property IOSTANDARD LVCMOS33 [get_ports uart_tx_o]
set_property PACKAGE_PIN E26 [get_ports uart_rx_i]
set_property IOSTANDARD LVCMOS33 [get_ports uart_rx_i]
set_property PULLUP true [get_ports uart_rx_i]
