# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Stage 8 (AWS F2) without AWS: configurations, the cycle model of the F2 memory path,
the host software against the Python model of the card and against fake sysfs BARs, and
the Lab's Vivado log / report parsers."""
from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path

import numpy as np

from pulsar.board.session import board_network
from pulsar.compiler.predict import predict
from pulsar.f2 import cli
from pulsar.f2 import session as ses
from pulsar.f2 import spec as S
from pulsar.f2.device import Mmio, ModelCard, find_devices
from pulsar.lab import parsers as P
from pulsar.lab.collect import Collector
from pulsar.perf.axi_mem import AxiMasterSignals, MemTiming
from pulsar.perf.f2 import F2_DDR4, F2Path

ROOT = Path(__file__).resolve().parents[2]


def test_specs_and_defines():
    n16, n32 = S.CONFIGS["n16"], S.CONFIGS["n32"]
    assert (n16.cfg.n, n16.cfg.axi_w, n32.cfg.n, n32.cfg.axi_w) == (16, 128, 32, 256)
    d = n32.defines()
    assert "`define PULSAR_N 32" in d and "`define PULSAR_AXI_DATA_W 256" in d
    # the checked-in default must equal the n16 configuration
    ref = (ROOT / "fpga" / "aws_f2" / "cl_pulsar_defines.vh").read_text()
    for line in n16.defines().splitlines():
        if line.startswith("`define PULSAR_"):
            assert line in ref, line


def test_f2_path_adds_cl_latency():
    """The CL path (upsizer, mux, pipe) adds 6 cycles to the latency of a lone read."""
    for bb in (16, 32, 64):
        t = MemTiming(rd_latency=10)
        path = F2Path(t, bb)
        c = 0
        path.edge(AxiMasterSignals(arvalid=True, araddr=0x1000, arlen=0))
        while True:
            c += 1
            o = path.outputs()
            if o.rvalid:
                break
            path.edge(AxiMasterSignals(rready=True))
        # three register stages each way: AR through upsizer, mux, pipe; R back through
        # pipe, mux, upsizer
        assert c == 10 + 6, (bb, c)


def test_cli_selftest_on_model(capsys):
    """pulsar-f2 --model: load through 'PCIS', run, output exact, cycles in the set."""
    rc = cli.main(["--model", "run", "selftest", "--image", "3", "--phases", "4"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "bit-exact" in out and "INSIDE THE SET" in out and "within" in out


def test_session_on_model_card():
    spec = S.CONFIGS["n16"]
    net = board_network("selftest", ROOT)
    cm = cli.compile_for(spec, net)
    card = ModelCard(spec, cm)
    info = ses.run(ses.probe(), card)
    assert info["n"] == 16 and info["ddr_ready"]
    assert abs(ses.run(ses.measure_clock(), card)["mhz"] - 250.0) < 0.01
    assert not ses.run(ses.loaded(cm), card)
    ses.run(ses.load(cm), card)
    assert ses.run(ses.loaded(cm), card)
    xq = np.random.default_rng(1).integers(-128, 128, (net.input.h, net.input.w, net.input.c))
    res = ses.run(ses.infer(cm, xq), card)
    assert res["cycles"] == predict(cm, spec.path()).total_cycles


def test_mmio_on_fake_sysfs(tmp_path):
    """Device discovery by PCIe IDs and BAR access through mmap of resource files."""
    dev = tmp_path / "0000:34:00.0"
    dev.mkdir()
    (dev / "vendor").write_text("0x1d0f\n")
    (dev / "device").write_text("0xf0aa\n")
    other = tmp_path / "0000:35:00.0"
    other.mkdir()
    (other / "vendor").write_text("0x1d0f\n")
    (other / "device").write_text("0x9048\n")
    (dev / "resource0").write_bytes(bytes(0x2000))
    (dev / "resource4").write_bytes(bytes(1 << 16))
    assert find_devices(tmp_path) == [dev]
    m = Mmio(0, root=tmp_path, window=1 << 16)
    m.do(("wr", S.CL_SCRATCH, 0xCAFEF00D))
    assert m.do(("rd", S.CL_SCRATCH)) == 0xCAFEF00D
    m.do(("mem_wr", 0x100, b"pulsar"))
    assert m.do(("mem_rd", 0x100, 6)) == b"pulsar"
    m.close()
    raw = (dev / "resource0").read_bytes()
    assert struct.unpack_from("<I", raw, S.CL_SCRATCH)[0] == 0xCAFEF00D
    assert mmap.PAGESIZE > 0


VIVADO_LOG = """AWS FPGA: (10:00:01) - Running synthesis
Command: synth_design -mode out_of_context -top cl_pulsar -part xcvu47p
synth_design completed successfully
synth_design: Time (s): cpu = 00:40:12 ; elapsed = 00:21:05 . Memory (MB): peak = 7123.4 ; gain = 100.0
Command: place_design -directive SSI_SpreadLogic_high
INFO: [Place 30-746] Post Placement Timing Summary WNS=0.123. For the most accurate timing information please run report_timing.
place_design: Time (s): cpu = 00:30:00 ; elapsed = 00:12:00 . Memory (MB): peak = 9000.0 ; gain = 1.0
Command: route_design -directive AggressiveExplore
Number of Nodes with overlaps = 1234
Number of Nodes with overlaps = 12
INFO: [Route 35-416] Intermediate Timing Summary | WNS=0.050  | TNS=0.000  | WHS=-0.012 | THS=-0.034 |
CRITICAL WARNING: [Route 35-1] something
"""

UTIL_RPT = """+----------------------------+--------+-------+------------+-----------+-------+
|          Site Type         |  Used  | Fixed | Prohibited | Available | Util% |
+----------------------------+--------+-------+------------+-----------+-------+
| CLB LUTs                   | 123456 |     0 |          0 |   1303680 |  9.47 |
| CLB Registers              | 234567 |     0 |          0 |   2607360 |  9.00 |
| DSPs                       |    272 |     0 |          0 |      9024 |  3.01 |
"""

TIMING_RPT = """Design Timing Summary
| -----------------------
    WNS(ns)      TNS(ns)  TNS Failing Endpoints  TNS Total Endpoints      WHS(ns)      THS(ns)  THS Failing Endpoints  THS Total Endpoints
    -------      -------  ---------------------  -------------------      -------      -------  ---------------------  -------------------
      0.041        0.000                      0               912345        0.010        0.000                      0               912345

Slack (MET) :             0.041ns  (required time - arrival time)
  Source:                 WRAPPER/CL/CORE/u_pulsar/u_dma/q_reg[3]/C
  Destination:            WRAPPER/CL/CORE/u_pulsar/u_compute/u_array/pe_reg/D
  Data Path Delay:        3.800ns  (logic 1.100ns (28.947%)  route 2.700ns (71.053%))
  Logic Levels:           6  (LUT6=3 CARRY8=3)
"""


def test_vivado_parsers():
    v = P.parse_vivado_log(VIVADO_LOG)
    assert v["running"] == "route_design"
    assert [(s["cmd"], s["elapsed_s"], s["done"]) for s in v["stages"]] == [
        ("synth_design", 1265, True), ("place_design", 720, True), ("route_design", None, False)]
    assert [t["wns"] for t in v["timing"]] == [0.123, 0.05] and v["timing"][1]["whs"] == -0.012
    assert v["route_overlaps"] == [1234, 12] and v["critical_warnings"] == 1
    assert v["aws"] == [["10:00:01", "Running synthesis"]]
    u = P.parse_vivado_utilization(UTIL_RPT)
    assert u == {"CLB LUTs": (123456, 1303680), "CLB Registers": (234567, 2607360), "DSPs": (272, 9024)}
    t = P.parse_vivado_timing(TIMING_RPT)
    assert (t["wns"], t["tns"], t["whs"], t["ths"]) == (0.041, 0.0, 0.010, 0.0)
    cp = t["critical_path"]
    assert cp["met"] and cp["levels"] == 6 and cp["from_block"] == "dma" and cp["to_block"] == "array"


def test_collector_shows_f2_build(tmp_path):
    d = tmp_path / "build" / "f2" / "n16"
    rep = d / "cl_pulsar" / "build" / "reports"
    rep.mkdir(parents=True)
    (d / "build.log").write_text(VIVADO_LOG)
    (d / "build_record.json").write_text(json.dumps({"config": "n16", "start": 1, "state": "running"}))
    (rep / "x.SH_CL_utilization.rpt").write_text(UTIL_RPT)
    (rep / "x.SH_CL_final_timing_summary.rpt").write_text(TIMING_RPT)
    c = Collector(tmp_path)
    b = next(x for x in c.builds() if x["dir"] == "build/f2/n16")
    assert b["vivado"]["running"] == "route_design"
    assert b["vivado"]["utilization"]["DSPs"] == (272, 9024)
    assert b["vivado"]["timing_report"]["wns"] == 0.041
    assert b["vivado"]["record"]["state"] == "running"


def test_f2_ddr4_bound_dominates_phases():
    """The guaranteed-bound timing is above every sampled refresh phase (selftest)."""
    spec = S.CONFIGS["n16"]
    cm = cli.compile_for(spec, board_network("selftest", ROOT))
    d = cli.bounds(spec, cm, phases=8, workers=2)
    assert d["ideal"] <= d["set"][0] <= d["set"][1] <= d["bound"]
    assert F2_DDR4.t_refi == 1950 and F2_DDR4.t_rfc == 138


def test_xsim_trace_replays_on_the_card_model():
    """The trace that test_pulsar_trace.sv replays under XSIM: on the card model every read,
    poll and output compare holds, and the counters are the model's."""
    import pytest
    from pulsar.compiler.predict import predict
    from pulsar.f2 import xsim
    from pulsar.f2.device import ModelCard
    from pulsar.f2.session import run
    if not (ROOT / "benchmarks" / "models" / "mnist_cnn_int8.onnx").exists():
        pytest.skip("MNIST model not built (make models)")
    text, runs = xsim.build(S.N16, ROOT)
    card = ModelCard(S.N16)
    by_prog = {r["cm"].prog_addr: r["cm"] for r in runs}

    class Dev:
        def do(self, req):
            if req[0] == "wr" and req[1] == S.CSR_PROG:
                card.cm = by_prog[req[2]]
            return card.do(req)

    got = run(xsim.replay(text), Dev())
    assert len(got) == len(runs) == 2
    for r, c in zip(runs, got):
        assert c == dict(predict(r["cm"], S.N16.path()).sim.counters)
    # the log parser reads what the SV test prints
    log = "".join(f"[1 ps] PULSAR_COUNTER {k} {i} {c[n]:x}\n"
                  for k, c in enumerate(got) for i, n in enumerate(S.COUNTERS))
    log += "[2 ps] : Detected   0 errors\n*** TEST PASSED ***\n"
    res = xsim.parse_log(log)
    assert res["runs"] == got and res["errors"] == 0 and res["passed"]


def test_lab_parses_xsim_log(tmp_path):
    from pulsar.lab import parsers as P
    log = ("cd /x/sim && xvlog --sv -m64 ...\nINFO: [VRFC 10-2263] Analyzing\n"
           "cd /x/sim && xelab -m64 ...\ncd /x/sim && xsim -log t.log tb\n"
           "[      6000000] PULSAR_MARK probe\n[ 412000000] PULSAR_MARK RUN 0 selftest random:0\n"
           "[ 450000000] PULSAR_COUNTER 0 0 1010\n[ 450000000] PULSAR_COUNTER 0 1 5\n")
    x = P.parse_xsim_log(log)
    assert x["phase"] == "симуляция" and x["cycles"] == [0x1010] and x["result"] is None
    assert x["marks"][-1] == {"t_us": 412.0, "text": "RUN 0 selftest random:0"}
    x = P.parse_xsim_log(log + "[1 ps] : Detected   0 errors\n*** TEST PASSED ***\n")
    assert x["phase"] == "готово" and x["result"] == "PASS" and x["tb_errors"] == 0
    d = tmp_path / "build" / "f2" / "n16"
    d.mkdir(parents=True)
    (d / "xsim.log").write_text(log)
    (d / "xsim.json").write_text(json.dumps({"config": "n16", "state": "running", "start": 1}))
    b = next(x for x in Collector(tmp_path).builds() if x["dir"] == "build/f2/n16")
    assert b["xsim"]["record"]["state"] == "running" and "vivado" not in b
