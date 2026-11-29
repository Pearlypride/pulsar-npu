# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Lint of the HDK wrapper fpga/aws_f2/cl_pulsar.sv against the real shell port list
(cl_ports.vh) and sh_ddr stub of aws-fpga (branch f2). Skipped when the HDK is not checked
out ($AWS_FPGA_REPO_DIR, else ~/tools/aws-fpga-f2): it is not part of this repository."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

import simlib

HDK = Path(os.environ.get("AWS_FPGA_REPO_DIR", Path.home() / "tools" / "aws-fpga-f2")) / "hdk"


def test_cl_pulsar_against_hdk_ports(tmp_path):
    common = HDK / "common"
    if not (common / "shell_stable" / "design" / "interfaces" / "cl_ports.vh").exists():
        pytest.skip("aws-fpga (branch f2) not checked out")
    if not shutil.which("verilator"):
        pytest.skip("verilator not on PATH")
    stub = tmp_path / "xpm_stub.sv"    # Vivado's XPM library is not available to Verilator
    stub.write_text("module xpm_cdc_async_rst (input logic src_arst, input logic dest_clk,\n"
                    "    output logic dest_arst);\n  always_ff @(posedge dest_clk) dest_arst <= src_arst;\n"
                    "endmodule\n")
    f2 = simlib.ROOT / "fpga" / "aws_f2"
    cmd = ["verilator", "--lint-only", "-Wno-fatal", "-Wall",
           f"+incdir+{common / 'shell_stable' / 'design' / 'interfaces'}", f"+incdir+{f2}",
           str(stub), str(common / "lib" / "lib_pipe.sv"),
           str(common / "shell_stable" / "design" / "sh_ddr" / "sh_ddr.stub.sv"),
           "-F", str(f2 / "cl_core.f"), str(f2 / "cl_pulsar.sv"), "--top-module", "cl_pulsar"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    ours = [ln for ln in r.stderr.splitlines() if ln.startswith("%") and "cl_pulsar.sv" in ln
            and "UNUSEDSIGNAL" not in ln]   # unused shell inputs are expected in a CL
    assert r.returncode == 0, r.stderr[-2000:]
    assert not ours, "\n".join(ours)
