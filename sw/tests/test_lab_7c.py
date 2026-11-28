# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Stage 7c backends of the Lab: Evolution (architecture per commit from git objects),
build layers (netlist / placement / FASM / report of a build), virtual bench (VCD
parsing, AXI decoding, clock measurement)."""
import json
import subprocess
from pathlib import Path

from pulsar.lab import bench as B
from pulsar.lab.evolution import Evolution
from pulsar.lab.layers import layers

ROOT = Path(__file__).resolve().parents[2]


def _git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)


def test_evolution_tracks_blocks_and_n(tmp_path):
    r = tmp_path
    _git(r, "init", "-q")
    _git(r, "config", "user.email", "t@t")
    _git(r, "config", "user.name", "t")
    (r / "rtl" / "pe").mkdir(parents=True)
    (r / "rtl" / "pe" / "pulsar_pe.sv").write_text("module pulsar_pe; endmodule\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "pe")
    (r / "rtl" / "top").mkdir()
    (r / "rtl" / "top" / "pulsar_top.sv").write_text(
        "module pulsar_top #(parameter int unsigned N = 8, parameter int unsigned WBUF_ROWS = 64);\n"
        "  sram u_wbuf (); sram u_abuf ();\nendmodule\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "top")
    s = Evolution(r).snapshot()
    a, b = s["points"][0]["arch"], s["points"][1]["arch"]
    assert a["n"] == 1 and a["blocks"] == ["pe"]
    assert b["n"] == 8 and {"wbuf", "abuf"} <= set(b["blocks"]) and b["params"]["WBUF_ROWS"] == "64"
    (r / "rtl" / "top" / "pulsar_top.sv").write_text("module pulsar_top #(parameter int unsigned N = 12); endmodule\n")
    s = Evolution(r).snapshot()
    assert s["points"][-1]["hash"] == "worktree" and s["points"][-1]["arch"]["n"] == 12


VCD = """$timescale 1ps $end
$scope module TOP $end
$scope module dut $end
$var wire 1 ! clk_i $end
$var wire 1 " m_axi_arvalid $end
$var wire 1 # m_axi_arready $end
$var wire 8 $ m_axi_arlen $end
$var wire 32 % m_axi_araddr $end
$var wire 1 & m_axi_arid $end
$var wire 1 ' m_axi_rvalid $end
$var wire 1 ( m_axi_rready $end
$var wire 1 ) m_axi_rlast $end
$var wire 1 * m_axi_rid $end
$upscope $end
$upscope $end
$enddefinitions $end
#0
0!
0"
1#
b0 $
b0 %
0&
0'
1(
0)
0*
"""


def test_vcd_axi_decode(tmp_path):
    lines = [VCD]
    # clock period 10 ps; AR at cycle 2 (len 1 -> 2 beats), R beats at cycles 5 and 6
    for cyc in range(10):
        t = cyc * 10
        lines.append(f"#{t}\n1!\n")
        lines.append(f"#{t + 5}\n0!\n")
        if cyc == 1:
            lines.append("1\"\nb1 $\nb10000 %\n")
        if cyc == 2:
            lines.append("0\"\n")
        if cyc == 4:
            lines.append("1'\n")
        if cyc == 5:
            lines.append("1)\n")
        if cyc == 6:
            lines.append("0'\n0)\n")
    f = tmp_path / "dump.vcd"
    f.write_text("".join(lines))
    v = B.parse_vcd(f)
    assert B.find(v["signals"], "clk_i") == "dut.clk_i"
    assert round(B.clock(v)["mhz"]) == 100000          # 10 ps period
    a = B.axi(v)
    assert a["reads"] == 1
    tr = a["transactions"][0]
    assert (tr["addr"], tr["beats"], tr["cycle"], tr["first"], tr["last"]) == (16, 2, 2, 5, 6)
    assert tr["latency"] == 3
    w = B.waves(v, ["dut.m_axi_arvalid"], 0, 40)
    assert [c[1] for c in w["signals"]["dut.m_axi_arvalid"]["changes"]][:3] == ["0", "1", "0"]


def test_layers_of_a_build(tmp_path):
    d = tmp_path / "build" / "fpga" / "x"
    (d / "snapshots").mkdir(parents=True)
    net = {"modules": {"top": {"cells": {
        "u_pulsar.u_compute.u_array.pe": {"type": "DSP48E1", "attributes": {}},
        "u_pulsar.u_dma.q": {"type": "LUT6", "attributes": {}}}}}}
    (d / "top.json").write_text(json.dumps(net))
    placed = {"modules": {"top": {"cells": {
        "u_pulsar.u_compute.u_array.pe": {"type": "DSP48E1_DSP48E1", "attributes": {"NEXTPNR_BEL": "X5Y7/DSP48_X0Y0.DSP48E1"}},
        "u_pulsar.u_dma.q": {"type": "SLICE_LUTX", "attributes": {"NEXTPNR_BEL": "X1Y2/SLICE_X0.A6LUT"}}}}}}
    (d / "snapshots" / "placed_seed1.json").write_text(json.dumps(placed))
    (d / "top.fasm").write_text("# routing for net u_pulsar.u_dma.q\nINT_L_X2Y5.EE2BEG0.LOGIC_OUTS_L0\n")
    (d / "nextpnr.log").write_text("Info:     iter=1 wires=10 overused=4 overuse=4 archfail=NA\n")
    (d / "report.json").write_text(json.dumps({"fmax": {"clk": {"achieved": 50.0, "constraint": 40}},
        "critical_paths": [{"from": "a", "to": "b", "path": [
            {"type": "logic", "delay": 1.0, "from": {"cell": "u_pulsar.u_dma.q"}, "to": {"cell": "u_pulsar.u_compute.u_array.pe"}}]}]}))
    L = layers(d)
    assert L["synth"]["totals"] == {"array": 1, "dma": 1}
    assert sorted(c[3] for c in L["place"]["cells"]) == ["array", "dma"]
    assert L["route"]["iters"] == [[1, 10, 4, 4]] and L["route"]["tiles"] == [[2, 5, 1]]
    pts = L["timing"]["paths"][0]["points"]
    assert [(p["x"], p["y"]) for p in pts] == [(1, 2), (5, 7)]


def test_openlane_monitor(tmp_path):
    """Phases from step names (monotonic), running step, metrics and routing progress."""
    import json as _json
    import time as _time
    from pulsar.lab import openlane as O
    run = tmp_path / "asic" / "d" / "runs" / "RUN_1"
    steps = ["01-verilator-lint", "11-odb-checkmacroantennaproperties", "13-openroad-floorplan",
             "27-openroad-globalplacement", "34-openroad-cts", "35-openroad-stamidpnr-1",
             "43-openroad-detailedrouting"]
    for s in steps:
        (run / s).mkdir(parents=True)
        (run / s / "config.json").write_text("{}")
    for s in steps[:-1]:
        (run / s / "state_out.json").write_text(_json.dumps({"metrics": {"design__instance__count": 42}}))
    (run / steps[3] / "gpl.log").write_text("[NesterovSolve] Iter:    1 overflow: 0.9 HPWL: 1\n"
                                            "[NesterovSolve] Iter:   10 overflow: 0.5 HPWL: 2\n")
    (run / steps[-1] / "drt.log").write_text("[INFO DRT-0195] Start 0th optimization iteration.\n"
                                             "[INFO DRT-0199]   Number of violations = 120.\n"
                                             "[INFO DRT-0195] Start 1st optimization iteration.\n"
                                             "[INFO DRT-0199]   Number of violations = 3.\n")
    (run / "flow.log").write_text("Starting…\n")
    st = O.run_status(run)
    assert [s["phase"] for s in st["steps"]] == ["synthesis", "synthesis", "floorplan", "place", "cts", "cts", "route"]
    assert st["state"] == "running" and st["phase"] == "route" and st["current"]["name"] == "openroad-detailedrouting"
    assert st["metrics"] == [("экземпляров", 42)]
    assert st["progress"]["kind"] == "violations" and st["progress"]["points"] == [[0, 120], [1, 3]]
    assert st["elapsed_s"] is not None and st["elapsed_s"] < _time.time()
    (run / "final").mkdir()
    (run / "final" / "metrics.json").write_text("{}")
    (run / "flow.log").write_text("Starting…\nDone\n")
    assert O.run_status(run)["state"] == "done"
