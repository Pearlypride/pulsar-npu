// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The PULSAR Authors
//
// PULSAR in the AWS HDK test bench with the shell's real DDR4 controller (encrypted sh_ddr,
// 64 GB RDIMM model). Replays a host trace written by `python -m pulsar.f2.xsim`
// (sw/pulsar/f2/xsim.py documents the operations) through the shell BFM: OCL reads and
// writes, PCIS bursts, polls, compares. Counters of every PULSAR run are printed as
//   PULSAR_COUNTER <run> <index> <hex value>
// and checked against the F2 bound afterwards (scripts/f2_xsim.sh).
//
// Trace file: build/f2/<config>/xsim/trace.txt, reached from the simulation directory
// ($CL_DIR/verif/sim/xsim/<test>_sv) as below; `define PULSAR_TRACE_PATH overrides it. (Not an
// environment variable: the HDK test bench already imports getenv, and a second DPI import of
// it breaks XSIM's generated C++.)

`include "common_base_test.svh"

module test_pulsar_trace ();
  import tb_type_defines_pkg::*;
`ifndef PULSAR_TRACE_PATH
  `define PULSAR_TRACE_PATH "../../../../../xsim/trace.txt"
`endif

  int fd, run_no, line_no;
  string op, path, text;
  logic [63:0] addr, rdata;
  logic [31:0] val, expv, mask, n, idx;
  logic [511:0] beat;
  logic [ 31:0] dws        [$];
  bit           done_trace;
  int           rc;

  task automatic skip_line();
    string rest;
    rc = $fgets(rest, fd);
  endtask

  task automatic ocl_rd(input logic [63:0] a, output logic [31:0] v);
    logic [63:0] d;
    tb.peek_ocl(.addr(a), .data(d));
    v = d[31:0];
  endtask

  initial begin
    path = `PULSAR_TRACE_PATH;
    tb.power_up(.clk_recipe_a(ClockRecipe::A0));
    // DDR4 calibration: on F2 the shell starts it when the AFI loads; in the HDK's BFM the
    // test does, through the DDR stat bus (as initialize_ddr() of the HDK examples). The
    // trace then polls the CL's STATUS bit 0 (sh_cl_ddr_is_ready) like the host does.
    tb.poke_stat(.addr(8'h0c), .intf("ddr"), .data(32'h0000_0000));
    tb.poke_stat(.addr(8'h0c), .intf("ddr"), .data(32'h0000_0001));
    tb.poke_stat(.addr(8'h0c), .intf("ddr"), .data(32'h0000_0000));

    fd = $fopen(path, "r");
    if (fd == 0) begin
      $error("cannot open trace %s", path);
      error_count++;
      done_trace = 1;
    end
    run_no  = 0;
    line_no = 0;
    while (!done_trace && !$feof(
        fd
    )) begin
      line_no++;
      if ($fscanf(fd, " %s", op) != 1) break;
      case (op)
        "#": skip_line();
        "M": begin
          rc = $fgets(text, fd);
          $display("[%t] PULSAR_MARK%s", $realtime, text.substr(0, text.len() - 2));
        end
        "W": begin
          rc = $fscanf(fd, " %h %h", addr, val);
          tb.poke_ocl(.addr(addr), .data(val));
        end
        "R": begin
          rc = $fscanf(fd, " %h %h %h", addr, expv, mask);
          ocl_rd(addr, val);
          if ((val & mask) !== expv) begin
            $error("[%t] ***ERROR*** OCL %0h reads %0h, expected %0h (mask %0h)", $realtime, addr,
                   val, expv, mask);
            error_count++;
          end
        end
        "P": begin
          int k;
          rc = $fscanf(fd, " %h %h %h %h", addr, expv, mask, n);
          for (k = 0; k < n; k++) begin
            ocl_rd(addr, val);
            if ((val & mask) === expv) break;
            #100ns;
          end
          if (k == n) begin
            $error("[%t] ***ERROR*** OCL poll %0h timed out: %0h, want %0h (mask %0h)", $realtime,
                   addr, val, expv, mask);
            error_count++;
            done_trace = 1;  // later steps depend on this one
          end
        end
        "K": begin
          rc = $fscanf(fd, " %h %h", idx, addr);
          ocl_rd(addr, val);
          $display("[%t] PULSAR_COUNTER %0d %0d %0h", $realtime, run_no, idx, val);
          if (idx == 9) run_no++;
        end
        "B": begin
          rc = $fscanf(fd, " %h %h", addr, n);
          dws.delete();
          for (int k = 0; k < n; k++) begin
            rc = $fscanf(fd, " %h", val);
            dws.push_back(val);
          end
          tb.poke_pcis_wc(.addr(addr), .data(dws));
        end
        "X": begin
          rc = $fscanf(fd, " %h", addr);
          tb.peek_pcis(.addr(addr), .data(beat));
        end
        "C": begin
          rc = $fscanf(fd, " %h %h", addr, n);
          tb.peek_pcis(.addr(addr), .data(beat));
          for (int k = 0; k < n; k++) begin
            rc = $fscanf(fd, " %h", expv);
            if (beat[k*32+:32] !== expv) begin
              $error("[%t] ***ERROR*** PCIS %0h dword %0d reads %0h, expected %0h", $realtime,
                     addr, k, beat[k*32+:32], expv);
              error_count++;
            end
          end
        end
        "E": done_trace = 1;
        default: begin
          $error("trace: unknown operation '%s' (operation %0d)", op, line_no);
          error_count++;
          done_trace = 1;
        end
      endcase
    end
    if (fd != 0) $fclose(fd);
    $display("[%t] PULSAR_TRACE_END runs=%0d", $realtime, run_no);

    tb.power_down();
    report_pass_fail_status();
    $finish;
  end
endmodule
