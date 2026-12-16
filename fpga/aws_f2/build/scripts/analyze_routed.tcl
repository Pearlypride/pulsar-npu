# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
#   vivado -mode batch -source analyze_routed.tcl -tclargs <SH_CL_routed.dcp> [plain]
# "plain": the over-constraint of small_shell_cl_pnr_user.xdc removed before the timing queries.
# Stage 23, step 1: sites of the CL region and the near-critical paths of a routed checkpoint.
open_checkpoint [lindex $argv 0]
if {[llength $argv] > 1} {
  # the build's own over-constraint removed: slack at the plain 250 MHz clock
  set_clock_uncertainty -setup 0 [get_clocks clk_main_a0]
  puts "UNCERTAINTY user part of clk_main_a0 set to 0"
}
set pb [get_pblocks pblock_CL]
foreach t {URAM288 RAMB36 RAMB18 DSP48E2} {
  set all [llength [get_sites -filter "SITE_TYPE =~ ${t}*"]]
  set cl  [llength [get_sites -of_objects $pb -filter "SITE_TYPE =~ ${t}*"]]
  set used [llength [get_sites -of_objects $pb -filter "SITE_TYPE =~ ${t}* && IS_USED"]]
  puts "SITES $t device $all pblock_CL $cl used_in_pblock $used"
}
puts "CELLS URAM288 [llength [get_cells -hier -filter {REF_NAME == URAM288}]]"
report_utilization -pblocks $pb -file util_pblock.rpt
set ps [get_timing_paths -group clk_main_a0 -max_paths 20000 -slack_lesser_than 0.6 -setup]
puts "PATHS [llength $ps]"
set f [open paths.csv w]
foreach p $ps {
  set s [get_property STARTPOINT_PIN $p]; set e [get_property ENDPOINT_PIN $p]
  set sc [get_property REF_NAME [get_cells -of_objects $s]]; set ec [get_property REF_NAME [get_cells -of_objects $e]]
  puts $f "[get_property SLACK $p],$sc,[get_property REF_PIN_NAME $s],$ec,[get_property REF_PIN_NAME $e],[get_property LOGIC_LEVELS $p],[get_property DATAPATH_NET_DELAY $p],[get_property LOC [get_cells -of_objects $s]],[get_property LOC [get_cells -of_objects $e]]"
}
close $f
report_timing_summary -no_detailed_paths -file summary.rpt
puts "WNS_ALL [get_property SLACK [get_timing_paths -setup]]"
puts "WNS_MAIN [get_property SLACK [get_timing_paths -group clk_main_a0 -setup]]"
puts "WHS_ALL [get_property SLACK [get_timing_paths -hold]]"
foreach g {mmcm_clkout0 mmcm_clkout6} { puts "WNS_$g [get_property SLACK [get_timing_paths -group $g -setup]]" }
