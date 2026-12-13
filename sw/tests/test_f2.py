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
from pulsar.perf.f2 import F2_DDR4, F2_DDR4_ASSUMED, F2Path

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
    (dev / "enable").write_text("0\n")
    assert find_devices(tmp_path) == [dev]
    m = Mmio(0, root=tmp_path, window=1 << 16)
    assert (dev / "enable").read_text() == "1"      # memory decoding turned on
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
    # the measured timing (stage 13) and the assumptions it replaced
    assert (F2_DDR4.t_refi, F2_DDR4.t_rfc, F2_DDR4.cmd_refresh) == (870, 106, True)
    assert (F2_DDR4_ASSUMED.t_refi, F2_DDR4_ASSUMED.t_rfc, F2_DDR4_ASSUMED.cmd_refresh) == (1950, 138, False)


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


# ------------------------------------------------------------------ stage 13: measurements
def _selftest_card(**kw):
    from pulsar.f2 import hw
    spec = S.CONFIGS["n16"]
    net = board_network("selftest", ROOT)
    cm = cli.compile_for(spec, net)
    card = ModelCard(spec, cm, **kw)
    ses.run(ses.load(cm), card)
    xs, _ = cli._inputs("selftest", net, 3)
    return spec, cm, card, xs, hw.golden_outputs(cm, xs, workers=1)


def test_hw_bench_on_model_card():
    """Every run checked against the golden model; with the refresh phase following time the
    cycle counts differ between runs and stay between the ideal and the bound."""
    from pulsar.f2 import hw
    spec, cm, card, xs, ys = _selftest_card(phase_from_time=True)
    res = ses.run(hw.bench(cm, xs, ys, 7), card)
    cyc = res["counters"]["cycles"]
    assert res["runs"] == 7 == len(cyc) and not res["wrong_output"] and not res["bad_status"]
    ideal = predict(cm, spec.path(spec.mem.ideal())).total_cycles
    bound = predict(cm, spec.path(spec.mem.wcet())).total_cycles
    assert all(ideal <= c <= bound for c in cyc) and len(set(cyc)) > 1
    sm = hw.summary(cyc)
    assert sm["runs"] == 7 and sm["min"] == min(cyc) and sum(c for _, c in sm["hist"]) == 7
    assert hw.summary(sm["hist"])["max"] == max(cyc)


def test_hw_bench_reports_a_wrong_output():
    from pulsar.f2 import hw
    spec, cm, card, xs, ys = _selftest_card()
    y = cm.y_buf

    class Flip:
        n = 0

        def do(self, req):
            out = card.do(req)
            if req[0] == "mem_rd" and req[1] == y.addr:
                self.n += 1
                if self.n == 3:                       # one bit of the third output read
                    k = (y.pad * y.wp + y.pad) * cm.cfg.beat_bytes
                    out = out[:k] + bytes([out[k] ^ 1]) + out[k + 1:]
            return out

    res = ses.run(hw.bench(cm, xs, ys, 5), Flip())
    assert res["wrong_output"] == [2] and not res["bad_status"]


def test_hw_soak_counts_and_checks_memory():
    from pulsar.f2 import hw
    spec, cm, card, xs, ys = _selftest_card(phase_from_time=True)
    t = [0.0]

    def clock():
        t[0] += 0.4
        return t[0]

    res = ses.run(hw.soak(cm, xs, ys, 10.0, bound=10 ** 9, check_s=2.0, clock=clock), card)
    assert res["runs"] > 5 and res["memory_checks"] >= 2
    assert (res["wrong_output"], res["bad_status"], res["above_bound"],
            res["memory_bytes_differ"], res["memory_bytes_differ_final_full"]) == (0, 0, 0, 0, 0)
    assert sum(c for _, c in res["hist"]["cycles"]) == res["runs"]
    # a corrupted weight is found by the final full compare
    addr, n = max(ses.constant_regions(cm), key=lambda r: r[1])
    card.dram[addr + n - 1] ^= 0x10
    assert ses.run(hw.verify_constants(cm, full=True), card) == 1


def test_hw_micro_programs_on_model_card():
    """The micro programs are valid programs for the cycle model, sit in their own pages
    above the networks, and the card model returns the model's counters for them."""
    from pulsar.f2 import hw
    from pulsar.isa.encoding import Load, Store
    spec = S.CONFIGS["n16"]
    progs = hw.micro_programs(spec.cfg)
    names = [m.name for m in progs]
    assert len(set(names)) == len(names) and {"end", "load1", "store1", "stride17"} <= set(names)
    for m in progs:
        for i in m.insns:
            rows = i.seg_count * i.seg_rows
            assert rows <= (spec.cfg.wbuf_rows if isinstance(i, Load) else spec.cfg.acc_rows)
            assert isinstance(i, (Load, Store)) and i.dram_addr % 64 == 0
            assert i.dram_addr + (i.seg_count - 1) * i.dram_stride + i.seg_rows * 16 <= spec.dram_bytes
    card = ModelCard(spec, mem_bytes=1 << 30)
    few = [m for m in progs if m.name in ("end", "load1", "load64", "store16", "stride13")]
    res = ses.run(hw.micro(few, 2), card)
    for i, m in enumerate(few):
        want = hw.micro_counters(spec, m, i)
        assert res[m.name]["bad_status"] == 0
        assert [res[m.name]["counters"]["cycles"][r] for r in range(2)] == [want["cycles"]] * 2
        assert all(res[m.name]["counters"][k][0] == want[k] for k in S.COUNTERS)
    # more rows cost more cycles; a lone read costs the DDR4 latency over the fetch alone
    c = {m.name: hw.micro_counters(spec, m, 0)["cycles"] for m in progs}
    assert c["end"] < c["load1"] < c["load16"] < c["load256"] < c["load1024"]
    assert c["store1"] < c["store64"] < c["store1024"]
    slow = hw.micro_counters(spec, progs[1], 1, MemTiming(rd_latency=F2_DDR4.rd_latency + 5,
                                                          b_latency=F2_DDR4.b_latency))
    fast = hw.micro_counters(spec, progs[1], 1, MemTiming(rd_latency=F2_DDR4.rd_latency,
                                                          b_latency=F2_DDR4.b_latency))
    assert slow["cycles"] - fast["cycles"] == 10       # the fetch burst and the LOAD burst
    inter = ses.run(hw.micro_interleaved(few, 2), card)
    assert all(len(v) == 2 for v in inter.values())


def test_hw_micro_sets_2_and_3():
    """The later program sets: unique names over all sets, one page each, inside the card's
    memory window, and the card model runs them with the model's counters."""
    from pulsar.f2 import hw
    from pulsar.isa.encoding import Load, Store
    spec = S.CONFIGS["n16"]
    sets = [hw.micro_programs(spec.cfg), hw.micro_programs2(spec.cfg), hw.micro_programs3(spec.cfg)]
    names = [m.name for progs in sets for m in progs]
    assert len(set(names)) == len(names)
    for progs in sets[1:]:
        for m in progs:
            assert len(m.words()) * 8 <= hw.PAGE, m.name
            for i in m.insns:
                if isinstance(i, (Load, Store)):
                    rows = i.seg_count * i.seg_rows
                    assert i.dram_addr % 64 == 0 and rows >= 1, m.name
                    assert i.dram_addr + (i.seg_count - 1) * i.dram_stride + i.seg_rows * 16 <= spec.dram_bytes
    card = ModelCard(spec, mem_bytes=1 << 30)
    for progs, pick in ((sets[1], ("pair17", "back17", "segs8_12", "loads8")),
                        (sets[2], ("nop16", "loadP16", "ld_st16", "mix4", "segrow4"))):
        few = [m for m in progs if m.name in pick]
        assert len(few) == len(pick)
        res = ses.run(hw.micro(few, 1, cycles_only=True), card)
        for i, m in enumerate(few):
            assert res[m.name]["bad_status"] == 0
            assert res[m.name]["counters"]["cycles"] == [hw.micro_counters(spec, m, i)["cycles"]]


def test_hw_micro_sets_4_and_5():
    """The diagnostic sets (a LOAD after a STORE, bursts off the 64-byte beat): unique
    names over all five sets, one page each, inside the card's memory window; the card model
    runs them with the model's cycle count."""
    from pulsar.f2 import hw
    from pulsar.isa.encoding import Load, Store
    spec = S.CONFIGS["n16"]
    sets = [f(spec.cfg) for f in (hw.micro_programs, hw.micro_programs2, hw.micro_programs3,
                                  hw.micro_programs4, hw.micro_programs5)]
    names = [m.name for progs in sets for m in progs]
    assert len(set(names)) == len(names)
    off_beat = 0
    for progs in sets[3:]:
        for m in progs:
            assert len(m.words()) * 8 <= hw.PAGE, m.name
            for i in m.insns:
                if isinstance(i, (Load, Store)):
                    assert i.seg_count * i.seg_rows >= 1, m.name
                    assert i.dram_addr + (i.seg_count - 1) * i.dram_stride + i.seg_rows * 16 <= spec.dram_bytes
                    off_beat += i.dram_addr % 64 != 0
    assert off_beat > 20                       # the sets do leave the beat grid
    card = ModelCard(spec, mem_bytes=1 << 30)
    for progs in sets[3:]:
        few = progs[:: max(1, len(progs) // 5)][:5]
        res = ses.run(hw.micro(few, 1, cycles_only=True), card)
        for i, m in enumerate(few):
            assert res[m.name]["bad_status"] == 0
            assert res[m.name]["counters"]["cycles"] == [hw.micro_counters(spec, m, i)["cycles"]]


def test_cli_prefix_on_model(tmp_path, capsys):
    """`pulsar-f2 prefix`: the first k instructions of a network plus END, every counter of
    every run; cycles and executed instructions grow with k, the whole program last."""
    from pulsar.f2 import hw
    f = tmp_path / "p.json"
    rc = cli.main(["--model", "prefix", "selftest", "--runs", "2", "--step", "40", "--out", str(f)])
    assert rc == 0, capsys.readouterr().out
    d = json.loads(f.read_text())
    assert d["kind"] == "prefix" and d["net"] == "selftest" and d["addr"] == hw.PREFIX_PROG
    ks = sorted(int(k) for k in d["prefixes"])
    assert ks[0] == 0 and ks[-1] == d["insns"] - 1 and len(ks) >= 4
    med = [min(d["prefixes"][str(k)]["counters"]["cycles"]) for k in ks]
    assert med == sorted(med) and med[0] < 200 < med[-1]
    for k in ks:
        p = d["prefixes"][str(k)]
        assert p["bad_status"] == 0 and set(p["counters"]) == set(S.COUNTERS)
        assert p["counters"]["insns"] == [k] * 2              # END itself is not counted


def test_cli_bench_and_micro_on_model(tmp_path, capsys):
    f = tmp_path / "b.json"
    rc = cli.main(["--model", "bench", "selftest", "--runs", "5", "--inputs", "2", "--phases", "4",
                   "--out", str(f)])
    out = capsys.readouterr().out
    assert rc == 0 and "all bit-exact" in out, out
    d = json.loads(f.read_text())
    assert d["kind"] == "bench" and d["runs"] == 5 and d["device"] == "model"
    assert len(d["counters"]["cycles"]) == 5 and d["above_bound"] == 0
    assert d["predicted"]["bound"] >= d["cycles"]["max"] >= d["cycles"]["min"] >= d["predicted"]["ideal"]
    f = tmp_path / "m.json"
    rc = cli.main(["--model", "micro", "--runs", "2", "--rounds", "1", "--only", "end,load1",
                   "--out", str(f)])
    d = json.loads(f.read_text())
    assert rc == 0 and set(d["programs"]) == {"end", "load1"} and d["ddr4_model"]["rd_latency"] == F2_DDR4.rd_latency
    assert len(d["interleaved"]["load1"]) == 1


def test_calibration_recovers_a_known_ddr4_timing():
    """Micro results made by the card model with another DDR4 timing: the latency fit finds
    that timing from the minima (zero residual), starting from the assumptions of ADR-0021."""
    from dataclasses import replace
    from pulsar.f2 import calib, hw
    spec = S.CONFIGS["n16"]
    true = replace(spec.mem, rd_latency=37, b_latency=20, row_miss=11)
    card = ModelCard(spec, timing=true, mem_bytes=1 << 30, phase_from_time=True)
    names = ("end", "load1", "load16", "store1", "store16", "stride10", "stride14", "stride20")
    progs = [m for m in hw.micro_programs(spec.cfg) if m.name in names]
    res = ses.run(hw.micro(progs, 12), card)
    table = calib.micro_table(spec, {"programs": res})
    fit = calib.fit_latency(spec, table, params=("rd_latency", "b_latency", "row_miss"),
                            steady=False, stat=min)
    assert fit["params"] == {"rd_latency": 37, "b_latency": 20, "row_miss": 11}, fit
    assert fit["abs_error"] == 0 and fit["abs_error_start"] > 0
    m, addr, c = table[1]
    cmp_ = calib.compare(c, calib.phase_cycles(spec, m, addr, true, step=64))
    assert cmp_["min_diff"] == 0 and cmp_["measured"]["runs"] == 12


def test_calibration_finds_the_stall_from_one_burst_runs():
    """Runs of the one-burst program at every stall phase of a known timing: the tail of
    the cycle counts gives the period exactly and the length within a cycle."""
    from dataclasses import replace
    from pulsar.f2 import calib, hw
    spec = S.CONFIGS["n16"]
    t = replace(spec.mem, cmd_refresh=True, rd_cmd=10, t_refi=600, t_rfc=80)
    end = hw.micro_programs(spec.cfg)[0]
    c = calib.phase_cycles(spec, end, hw.micro_addr(0), t, step=1)
    fit = calib.fit_stall(c)
    assert fit["max_delay"] == 80 and abs(fit["period"] - 600) < 1 and abs(fit["length"] - 80) <= 1.01
    # a command that arrives during the stall waits for its end: every delay 1 .. 80
    e = c - calib.mode(c)
    assert set(e[e > 0].tolist()) == set(range(1, 81)) and (e > 0).sum() <= 82


# ------------------------------------------------------------------ stage 14: on-chip memory
def test_n16v2_config_word_and_defines():
    sp = S.CONFIGS["n16v2"]
    w = sp.config_word()
    assert w & 0xFF == 16 and (w >> 8) & 0xFFFF == 128
    assert (w >> 24) & 0xF == 0b1111                      # W_PACK, W_AFF, W_ZP, stage-14 registers
    assert 1 << ((w >> 28) + 16) == sp.sram_bytes == 1 << 20
    assert S.N16.config_word() >> 28 == 0 and S.N16.sram_bytes == 0
    d = sp.defines()
    for row in ("PULSAR_W_PACK 1", "PULSAR_W_AFF 1", "PULSAR_W_ZP 1", "PULSAR_SRAM_AW 14",
                "PULSAR_SRAM_RD_LAT 10", "PULSAR_SRAM_B_LAT 4"):
        assert f"`define {row}\n" in d
    assert "`define PULSAR_SRAM_AW 0\n" in S.N16.defines()
    on = sp.on_sram()
    assert on.memory == S.MEM_SRAM and on.mem == sp.sram and on.dram_bytes == sp.sram_bytes
    # no rows, no refresh, no second clock: the bound is the run
    assert (on.mem.row_miss, on.mem.t_refi, on.mem.t_rfc, on.mem.wc_extra) == (0, 0, 0, 0)


def test_n16v3_is_n16v2_with_16_mib(tmp_path):
    """Stage 15: 16 MiB of on-chip memory, read latency 16; ResNet-18 with AF4 weights fits,
    and a program from it takes the model's cycles in every run on the model card."""
    sp, old = S.CONFIGS["n16v3"], S.CONFIGS["n16v2"]
    assert sp.cfg == old.cfg and sp.mem == old.mem                  # the same PULSAR, the same DDR4
    assert 1 << ((sp.config_word() >> 28) + 16) == sp.sram_bytes == 16 << 20
    assert (sp.sram.rd_latency, sp.sram.b_latency) == (16, 4) and old.sram.rd_latency == 10
    d = sp.defines()
    assert "`define PULSAR_SRAM_AW 18\n" in d and "`define PULSAR_SRAM_RD_LAT 16\n" in d
    on = sp.on_sram()
    assert on.dram_bytes == 16 << 20 and on.mem.rd_latency == 16
    out = tmp_path / "b.json"
    rc = cli.main(["--model", "--config", "n16v3", "--mem", "sram", "bench", "selftest", "--runs", "6",
                   "--inputs", "2", "--probes", "--out", str(out)])
    assert rc == 0
    r = json.loads(out.read_text())
    assert len(set(r["counters"]["cycles"])) == 1 and r["predicted"]["set"][0] == r["predicted"]["bound"]
    # more read latency, more cycles than from the 1 MiB memory
    cm = cli.compile_for(on, cli.network_for(on, "selftest", ""))
    from pulsar.compiler.predict import predict
    assert predict(cm, on.path()).total_cycles == r["counters"]["cycles"][0]
    assert predict(cm, old.on_sram().path()).total_cycles < r["counters"]["cycles"][0]


def test_sram_mode_is_exact_on_model_card():
    """Stage 14: from the on-chip memory every run takes the same cycles, the model's, at any
    start time; through the DDR4 the same program on the same card does not. The port
    probes of the memory in use equal the model's, the other port's stay 0."""
    from pulsar.f2 import hw
    sp = S.CONFIGS["n16v2"]
    net = board_network("selftest", ROOT)
    cm = cli.compile_for(sp, net)
    assert cm.dram.top <= sp.sram_bytes
    xs, _ = cli._inputs("selftest", net, 3)
    ys = hw.golden_outputs(cm, xs, workers=1)
    card = ModelCard(sp, cm, phase_from_time=True)
    info = ses.run(ses.probe(), card)
    assert info["stage14"] and info["sram_bytes"] == 1 << 20 and info["memory"] == S.MEM_DDR4
    assert info["w_pack"] and info["w_aff"] and info["w_zp"]

    ses.run(ses.select_mem(S.MEM_SRAM), card)
    ses.run(ses.load(cm), card)
    res = ses.run(hw.bench(cm, xs, ys, 9, probes=True), card)
    want = predict(cm, sp.on_sram().path(probe=S.PortProbe()))
    assert set(res["counters"]["cycles"]) == {want.total_cycles}
    assert not res["wrong_output"] and not res["bad_status"] and not res["probes"]["sram_qfull"]
    for name in S.PROBE:
        assert set(res["probes"]["sram"][name]) == {want.sim.mem.probe.v[name]}, name
        assert set(res["probes"]["ddr"][name]) == {0}, name
    b = cli.bounds(sp.on_sram(), cm)
    assert b["ideal"] == b["bound"] == want.total_cycles and tuple(b["set"]) == (b["ideal"],) * 2

    ses.run(ses.select_mem(S.MEM_DDR4), card)
    ses.run(ses.load(cm), card)
    res = ses.run(hw.bench(cm, xs, ys, 9, probes=True), card)
    assert len(set(res["counters"]["cycles"])) > 1 and not res["wrong_output"]
    assert min(res["counters"]["cycles"]) > want.total_cycles
    assert set(res["probes"]["sram"]["ar"]) == {0} and min(res["probes"]["ddr"]["ar"]) > 0


def test_mem_sel_is_ignored_without_the_memory():
    card = ModelCard(S.N16)
    card.do(("wr", S.CL_MEM_SEL, 1))
    assert card.do(("rd", S.CL_MEM_SEL)) == 0
    assert card.do(("rd", S.CL_STATUS)) & S.ST_MEM_SEL == 0


def test_xsim_trace_with_the_on_chip_memory():
    """The n16v2 trace: DDR4 runs, MEM_SEL, MNIST INT8 and AF4 from the on-chip memory with
    the counters and both port probes compared inside the trace, and back."""
    import pytest
    from pulsar.f2 import xsim
    if not (ROOT / "benchmarks" / "models" / "mnist_cnn_int8.onnx").exists():
        pytest.skip("MNIST model not built (make models)")
    sp = S.CONFIGS["n16v2"]
    text, runs = xsim.build(sp, ROOT)
    assert [r["memory"] for r in runs] == [S.MEM_DDR4, S.MEM_DDR4, S.MEM_SRAM, S.MEM_SRAM]
    card = ModelCard(sp)
    by_prog = [r["cm"] for r in runs]
    n = [0]

    class Dev:
        def do(self, req):
            if req[0] == "wr" and req[1] == S.CSR_PROG:
                card.cm = by_prog[n[0]]
                n[0] += 1
            return card.do(req)

    got = ses.run(xsim.replay(text), Dev())
    assert len(got) == 4
    log = "".join(f"[1 ps] PULSAR_COUNTER {k} {i} {c[name]:x}\n"
                  for k, c in enumerate(got) for i, name in enumerate(S.COUNTERS))
    ok, lines = xsim.check(log + "[2 ps] : Detected   0 errors\n*** TEST PASSED ***\n", sp, runs)
    assert ok and sum("EQUAL" in x for x in lines) == 2, lines
    # one cycle more from the on-chip memory is a failure
    bad = log.replace(f"PULSAR_COUNTER 2 0 {got[2]['cycles']:x}", f"PULSAR_COUNTER 2 0 {got[2]['cycles'] + 1:x}")
    assert bad != log
    ok, lines = xsim.check(bad + "[2 ps] : Detected   0 errors\n*** TEST PASSED ***\n", sp, runs)
    assert not ok and any("DIFFERENT" in x for x in lines)


def test_store_alignment_layouts():
    """--store-align: every STORE segment starts on a 64-byte word and the lines are a whole
    number of words apart (beat), an odd number (groups); the network computes the same."""
    from dataclasses import replace

    from pulsar.golden.machine import Machine
    from pulsar.isa.encoding import Store
    net = board_network("selftest", ROOT)
    x = net.input
    xq = np.random.default_rng(3).integers(-128, 128, (x.h, x.w, x.c))
    ref = None
    for sb, sg in ((0, 0), (64, 0), (64, 4)):
        sp = replace(S.N16, store_beat=sb, store_groups=sg)
        cm = cli.compile_for(sp, net)
        st = [i for i in cm.program if isinstance(i, Store)]
        assert st
        if sb:
            assert all(i.dram_addr % 64 == 0 for i in st)
            assert all(i.dram_stride % 64 == 0 for i in st if i.seg_count > 1)
        else:
            assert any(i.dram_addr % 64 for i in st)
        if sg:
            assert all((i.dram_stride // 64) % 2 == 1 for i in st if i.seg_count > 1)
        y = cm.read_tensor(Machine(cm.cfg, cm.image_with_input(xq)).run(cm.program, max_insns=10 ** 7).dram)
        ref = y if ref is None else ref
        assert np.array_equal(y, ref)
        # exact from the on-chip memory whatever the layout
        on = replace(S.CONFIGS["n16v2"], store_beat=sb, store_groups=sg).on_sram()
        b = cli.bounds(on, cli.compile_for(on, net))
        assert b["ideal"] == b["bound"]


def test_f2_det_report_from_model_results(tmp_path, monkeypatch):
    """benchmarks/f2_det.py on bench results of the card model: pack, the verdict (every
    on-chip run equal to the model, probes too, the other port silent), the report and the
    two figures."""
    import sys
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import f2_det as D
    raw = tmp_path / "raw"
    raw.mkdir()
    for mem, name in ((S.MEM_SRAM, "sram_mnist"), (S.MEM_DDR4, "ddr_mnist")):
        rc = cli.main(["--model", "--config", "n16v2", "--mem", mem, "bench", "selftest", "--runs", "12",
                       "--inputs", "3", "--probes", "--afi", "agfi-model", "--out", str(raw / f"{name}.json")])
        assert rc == 0
    monkeypatch.setattr(D, "DATA", tmp_path / "data")
    monkeypatch.setattr(D, "OUT", tmp_path)
    monkeypatch.setattr(D, "IMG", tmp_path / "img")
    D.pack(raw)
    (D.DATA / "session.json").write_text(json.dumps(
        {"instance": "model", "zone": "-", "afi": "agfi-model", "config": "n16v2", "date": "2026-12-11"}))
    res = D.run(2)
    v = res["verdict"]
    assert v["cycle_exact"] and v["counters_exact"] and v["probes_exact"] and v["sram_runs"] == 12
    a, b = res["series"]["sram_mnist"], res["series"]["ddr_mnist"]
    assert a["measured"]["distinct"] == 1 and a["other_port_silent"] and not a["sram_qfull"]
    assert b["measured"]["distinct"] > 1 and b["other_port_silent"] and b["model"]["bus"]["phases"] > 1
    text = D.report(res)
    assert "equal in every run" in text and "no request at all" in text
    svg = D.figure(res, "ru")
    assert svg.startswith("<svg") and "измерено на AWS F2 (VU47P)" in svg and "agfi-model" in svg
    assert "measured on AWS F2 (VU47P)" in D.figure(res, "en")
    # one run off by a cycle: the verdict says so
    d = json.loads((raw / "sram_mnist.json").read_text())
    d["counters"]["cycles"][5] += 1
    (raw / "sram_mnist.json").write_text(json.dumps(d))
    D.pack(raw)
    assert not D.run(2)["verdict"]["cycle_exact"]
