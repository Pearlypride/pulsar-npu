# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""The Lab tab (pulsar.lab): log / report parsers on synthetic inputs, the action hook's
redaction, and the server end to end (HTTP state, WebSocket push) on a temp project."""
import base64
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from pulsar.lab import parsers as P
from pulsar.lab.collect import Collector
from pulsar.lab.server import serve

ROOT = Path(__file__).resolve().parents[2]

NEXTPNR = """Info: Packing carries..
Info: Running HeAP placer
Info:     at iteration #1, type ALL: wirelen solved = 100, spread = 900, legal = 1200; time = 1s
Info:     at iteration #2, type ALL: wirelen solved = 150, spread = 800, legal = 1000; time = 1s
Info: HeAP Placer Time: 3.0s
Info: Running simulated annealing placer for refinement.
Info:   at iteration #1: temp = 0.000000, timing cost = 1015, wirelen = 872938
Info: Max frequency for clock 'clk': 83.51 MHz (PASS at 55.00 MHz)
Info: Slack histogram:
Info: [  -626,    377) |+
Info: Running router2...
Info:     iter=1 wires=642829 overused=32691 overuse=36865 archfail=NA
Info:     iter=2 wires=673064 overused=16032 overuse=16478 archfail=NA
Info: Routing complete.
Info: Max frequency for clock 'clk': 70.15 MHz (PASS at 55.00 MHz)
Info: Critical path report for clock 'clk' (posedge -> posedge):
Info: curr total
Info:  0.4  0.4 Source a.Q

Info: Slack histogram:
Info: [  1000,   2000) |**+
Info: 	          SLICE_LUTX:   13997/ 126800    11%
Info: Program finished normally.
"""


def test_parse_nextpnr():
    d = P.parse_nextpnr(NEXTPNR)
    assert d["stage"] == "done"
    assert d["heap"] == [[1, 100, 900, 1200], [2, 150, 800, 1000]]
    assert [r[2] for r in d["router"]] == [32691, 16032]
    assert d["fmax_pre"][0]["mhz"] == 83.51 and d["fmax_post"][0]["mhz"] == 70.15
    assert d["slack_hist"] == [[1000, 2000, 3]]            # the last histogram only
    assert d["utilization"]["SLICE_LUTX"] == [13997, 126800]
    assert d["critical_path"][0].startswith("Critical path report")
    partial = P.parse_nextpnr(NEXTPNR[:NEXTPNR.index("Info: Routing complete")])
    assert partial["stage"] == "route" and not partial["fmax_post"]


def test_parse_fasm_and_junit_and_ci():
    m = P.parse_fasm(["CLBLM_R_X3Y191.SLICEM_X0.ALUT.INIT[63:0] = 64'b1",
                      "DSP_R_X9Y10.DSP48.DSP_0.ZADREG[0]", "INT_L_X2Y5.EE2BEG0.LOGIC_OUTS_L0",
                      "INT_L_X2Y5.WW2BEG0.LOGIC_OUTS_L1", "# routing for net x"])
    assert m["logic"] == [[3, 191, 1]] and m["dsp"] == [[9, 10, 1]] and m["route"] == [[2, 5, 2]]
    j = P.parse_junit('<testsuites><testsuite><testcase classname="a" name="t1" time="1.5"/>'
                      '<testcase classname="a" name="t2"><failure message="boom"/></testcase>'
                      '<testcase classname="a" name="t3"><skipped/></testcase></testsuite></testsuites>')
    assert (j["tests"], j["passed"], j["failed"], j["skipped"]) == (3, 1, 1, 1)
    assert j["failures"][0] == {"name": "a::t2", "kind": "failed", "message": "boom"}
    ci = P.parse_ci_log("missing SPDX\nmake: *** [Makefile:122: spdx-check] Ошибка 1\n")
    assert ci["failed_step"] == "spdx-check"


def test_action_hook_redacts(tmp_path):
    hook = ROOT / ".claude" / "hooks" / "lab_action.py"
    ev = {"tool_name": "Bash", "session_id": "abcdef1234",
          "tool_input": {"command": "export GITHUB_TOKEN=ghp_abcdefghijklmnopqrstuvwxyz12 && make ci\nrm -rf x",
                         "description": "Run CI"}}
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(tmp_path)}
    subprocess.run([sys.executable, str(hook)], input=json.dumps(ev), text=True, env=env, check=True)
    ev2 = {"tool_name": "Edit", "tool_input": {"file_path": str(tmp_path / "sw" / "a.py"),
                                              "old_string": "SECRET BODY", "new_string": "X"}}
    subprocess.run([sys.executable, str(hook)], input=json.dumps(ev2), text=True, env=env, check=True)
    lines = [json.loads(x) for x in (tmp_path / ".lab" / "claude_actions.jsonl").read_text().splitlines()]
    assert "ghp_" not in lines[0]["target"] and "make ci" in lines[0]["target"]
    assert "rm -rf" not in lines[0]["target"]                 # first command line only
    assert lines[1] == {**lines[1], "tool": "Edit", "target": "sw/a.py"}
    assert "SECRET" not in json.dumps(lines)


def _ws_frames(port: int, n: int, timeout: float = 10.0) -> list[dict]:
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall(f"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
              f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
    buf = b""
    while b"\r\n\r\n" not in buf:
        buf += s.recv(4096)
    assert b" 101 " in buf.split(b"\r\n")[0]
    buf = buf.split(b"\r\n\r\n", 1)[1]
    out = []

    def need(k):
        nonlocal buf
        while len(buf) < k:
            buf += s.recv(65536)
    while len(out) < n:
        need(2)
        ln, off = buf[1] & 0x7F, 2
        if ln == 126:
            need(4)
            ln, off = int.from_bytes(buf[2:4], "big"), 4
        elif ln == 127:
            need(10)
            ln, off = int.from_bytes(buf[2:10], "big"), 10
        need(off + ln)
        out.append(json.loads(buf[off:off + ln]))
        buf = buf[off + ln:]
    s.close()
    return out


def test_server_pushes_changes(tmp_path):
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "demo.status").write_text("start\n")
    httpd, hub = serve(tmp_path, port=0, period=0.2, synth=False)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        time.sleep(0.6)
        first = _ws_frames(port, 1)[0]
        assert first["type"] == "update" and first["sections"]["pipelines"][0]["name"] == "demo"
        import urllib.request
        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read()
        assert b"PULSAR Lab" in page
        state = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state").read())
        assert "machine" in state["sections"]
    finally:
        httpd.shutdown()


def test_collector_on_repo():
    s = Collector(ROOT).snapshot()
    assert s["timeline"]["adrs"] and s["metrics"]["current"]["resnet_cycles"]["value"] > 0


def test_collector_cloud(tmp_path):
    """Cloud worker card (stage 8d): status.json + job records from scripts/cloud.sh."""
    assert Collector(tmp_path).cloud() == {}
    d = tmp_path / "build" / "cloud"
    (d / "jobs").mkdir(parents=True)
    now = time.time()
    (d / "status.json").write_text(json.dumps({
        "time": now - 30, "state": "running", "instance": "i-0abc", "type": "c7a.4xlarge",
        "market": "spot", "price": 0.4, "launched": now - 1800, "watchdog": {"idle_min": 3},
        "month": {"worker_estimate": 1.5, "budget_actual": 0, "limit": 50}}))
    for jid, end, rc in (("a", now - 60, 0), ("b", None, None)):
        (d / "jobs" / f"{jid}.json").write_text(json.dumps({
            "id": jid, "cmd": "make ci-local", "start": now - 600, "end": end, "rc": rc,
            "log": f"build/cloud/jobs/{jid}.log"}))
    (d / "jobs" / "b.log").write_text("collected 37 items\n")
    c = Collector(tmp_path).cloud()
    assert c["state"] == "running" and 25 <= c["age_s"] <= 40
    assert 0.19 <= c["session_cost"] <= 0.21            # 0.5 h x $0.4/h
    jobs = {j["id"]: j for j in c["jobs"]}
    assert jobs["b"]["running"] and not jobs["a"]["running"] and jobs["a"]["rc"] == 0
    assert "build/cloud/jobs/b.log" in [str(p.relative_to(tmp_path)) for p in Collector(tmp_path).log_files()]


def test_collector_wfmt(tmp_path):
    """Weight-format section (stage 9): rows and the bits of every layer from wfmt.json."""
    import json
    assert Collector(tmp_path).wfmt() == {}
    res = tmp_path / "benchmarks" / "results"
    res.mkdir(parents=True)
    row = lambda f, layers=None, **kw: {"format": f, "weight_bytes": 100, "agree_int8": 1.0,  # noqa: E731
                                        "nmse": 0.0, "cycles": 10, "layers": layers, **kw}
    (res / "wfmt.json").write_text(json.dumps({"quick": True, "synth": [{"N": 16, "W_PACK": 1}], "mnist": {
        "model": "MNIST-CNN", "test_images": 5, "calibration_images": 2,
        "rows": [row("INT8", accuracy=0.9), row("INT4", accuracy=0.8),
                 row("AUTO (weights <= 30 % of INT8)", {"a": "CB3", "b": "TERN"}, accuracy=0.7),
                 row("INT4 + GPTQ", accuracy=0.85, method="gptq"),
                 row("AUTO (weights <= 30 % of INT8) + GPTQ", {"a": "INT2", "b": "CB3"},
                     accuracy=0.75, method="gptq")],
        "int8_no_decoder": {"cycles": 9}, "configs": {"x": {"layers": {"a": "CB3", "b": "TERN"}}}}}))
    w = Collector(tmp_path).wfmt()
    m = w["models"][0]
    assert w["quick"] and w["synth"] and m["name"] == "MNIST-CNN" and len(m["rows"]) == 4
    # GPTQ (stage 10): a uniform row joins its rounding twin, an automatic one stays a row
    assert m["has_gptq"] and m["rows"][1]["gptq"]["accuracy"] == 0.85 and "gptq" not in m["rows"][0]
    assert m["rows"][3]["method"] == "gptq" and m["rows"][3]["layers"][0] == ["a", "INT2", 2]
    assert m["rows"][1]["layers"] == [["a", "INT4", 4], ["b", "INT4", 4]] and not m["rows"][1]["auto"]
    assert m["rows"][2]["layers"] == [["a", "CB3", 3], ["b", "TERN", 2]] and m["rows"][2]["auto"]
    assert m["no_decoder"]["cycles"] == 9


def test_collector_llm(tmp_path):
    """Language-model section (stage 11): rows, sensitivities by layer kind, estimates."""
    import json
    assert Collector(tmp_path).llm() == {}
    res = tmp_path / "benchmarks" / "results"
    res.mkdir(parents=True)
    bits = {"g": 16, "u": 16, "sg": 16, "m": 16}
    row = lambda n, p, **kw: {"name": n, "test_ppl": p, "arc_easy": 0.5, **kw}  # noqa: E731
    (res / "llm_SmolLM2-135M.json").write_text(json.dumps({
        "model": "SmolLM2-135M", "hf_repo": "x/y", "weights": 10, "quick": False, "window": 512,
        "test_tokens_scored": 99, "calibration_windows": 2, "held_out_windows": 1, "arc_questions": 4,
        "arc_std_error_pp": 1.0, "held_ppl_fp": 16.0, "ablation_held_ppl": {"A8": 20.0},
        "diagnostic_held_ppl": {"W4 GPTQ, table INT8": 18.0},
        "rows": [row("FP", 20.0), row("W4 GPTQ", 30.0, weight_bits=4.0, act_bits=bits),
                 row("W8, all A8", 24.0, weight_bits=8.0, act_bits={k: 8 for k in bits})],
        "sensitivity": {"0.q": {"weights": 4, "INT4": 0.1, "INT3": 0.2}, "1.q": {"weights": 4, "INT4": 0.1, "INT3": 0.3},
                        "head": {"weights": 8, "INT4": 0.5, "INT3": 1.0}},
        "auto_formats": {"0.q": "INT3", "1.q": "INT4", "head": "INT8"}}))
    (res / "llm_capacity.json").write_text(json.dumps({"bits": {"on_chip_total": 8}, "fpgas": {"1": {}}, "models": {}}))
    m = Collector(tmp_path).llm()
    assert m["fp"]["ppl"] == 20.0 and [r["name"] for r in m["rows"]] == ["W4 GPTQ", "W8, all A8"]
    assert m["rows"][0]["ratio"] == 1.5 and m["rows"][0]["mlp16"] and not m["rows"][1]["mlp16"]
    assert ["q", 8, 0.2, 0.5] in m["sens"] and ["table", 8, 0.5, 1.0] in m["sens"]
    assert m["auto"] == {"INT8": 0.5, "INT4": 0.25, "INT3": 0.25}
    assert m["capacity"]["bits"]["on_chip_total"] == 8 and "cycles" not in m
    assert m["grids"] == [] and "causes" not in m
    grow = lambda n, p: {"name": n, "held_ppl": p, "test_ppl": p, "arc_easy": 0.5, "extra_bits": 0.0}  # noqa: E731
    (res / "llm_grid_SmolLM2-135M.json").write_text(json.dumps({"model": "SmolLM2-135M", "weights": 10, "rows": [
        {"name": "FP", "held_ppl": 16.0, "test_ppl": 20.0, "arc_easy": 0.6}, grow("W8 rounding, row scale", 21.0),
        grow("W4 GPTQ, tile shift (the PULSAR format)", 40.0)]}))
    (res / "llm_SmolLM2-135M.json").touch()
    import os
    os.utime(res / "llm_SmolLM2-135M.json", (2e9, 2e9))                # a new mtime: the cache is dropped
    m = Collector(tmp_path).llm()
    assert len(m["grids"][0]["rows"]) == 2 and m["grids"][0]["rows"][1]["ratio"] == 2.0
    assert m["causes"][0][1]["ppl"] == 21.0 and m["causes"][1][2]["ppl"] == 30.0 and m["causes"][0][2] is None
    assert m["causes"][2][0].startswith("INT4") and m["causes"][2][1] is None
    # stage 12: the decoder-v2 table with the held-out choice
    (res / "llm_v2_SmolLM2-135M.json").write_text(json.dumps({
        "model": "SmolLM2-135M", "weights": 10, "max_bits_for_choice": 4.5,
        "rows": [{"name": "FP", "held_ppl": 16.0, "test_ppl": 20.0, "arc_easy": 0.6},
                 {"name": "AF4 GPTQ, G = 1 (16 inputs)", "weight_bits": 4.5, "held_ppl": 19.0,
                  "test_ppl": 24.0, "arc_easy": 0.55, "chosen": True}]}))
    os.utime(res / "llm_SmolLM2-135M.json", (2.1e9, 2.1e9))
    v = Collector(tmp_path).llm()["v2"][0]
    assert v["rows"][0]["chosen"] and v["rows"][0]["ratio"] == 1.2 and v["max_bits"] == 4.5


def test_collector_f2hw(tmp_path):
    """benchmarks/results/f2_hw.json -> the Lab's hardware section: measured numbers next to
    the model's, each kind kept apart; nothing without the file, nothing from a broken one."""
    res = tmp_path / "benchmarks" / "results"
    res.mkdir(parents=True)
    assert Collector(tmp_path).f2hw() == {}
    side = {"set": [100, 120], "bound": 200, "inside_share": 0.9, "median_diff_pct": 1.5}
    net = {"measured": {"runs": 10, "wrong_output": 0, "bad_status": 0, "min": 101, "p50": 111, "p99": 119, "max": 121},
           "model": side, "assumed": {**side, "set": [90, 110]}, "xsim": 112,
           "exact_counters": {"insns": {"measured": [7], "model": 7}},
           "series": {"soak_mnist": {"seconds": 1920, "runs": 5, "wrong_output": 0, "bad_status": 0, "min": 101,
                                     "max": 121, "memory_checks": 3, "memory_bytes_differ": 0,
                                     "memory_bytes_differ_final_full": 0}}}
    timing = {"rd_latency": 35, "b_latency": 15, "row_miss": 9, "miss_serial": 12, "t_refi": 870, "t_rfc": 106}
    d = {"source": "measured on AWS F2 (VU47P)", "session": {"instance": "f2.6xlarge", "clock_mhz": 250.0},
         "networks": {"mnist": net}, "ddr4": {"measured": timing, "assumed": {**timing, "rd_latency": 32}},
         "micro": {"fit": {"programs": 85, "mean_abs_error": 2.0, "max_abs_error": 22, "assumed_mean_abs_error": 9.0},
                   "stall": {"period": 869.8, "length": 106.4, "runs": 200000},
                   "tails": {"end": {"runs": 200000, "mode": 51, "within_1_of_mode": 0.84, "max_over_mode": 107}}}}
    (res / "f2_hw.json").write_text(json.dumps(d))
    h = Collector(tmp_path).f2hw()
    assert h["source"] == "measured on AWS F2 (VU47P)" and h["session"]["instance"] == "f2.6xlarge"
    n = h["nets"][0]
    assert (n["net"], n["runs"], n["wrong"], n["p50"], n["xsim"], n["exact"]) == ("mnist", 10, 0, 111, 112, True)
    assert n["model"]["set"] == [100, 120] and n["assumed"]["set"] == [90, 110] and n["model"]["bound"] == 200
    assert h["params"][0] == ["rd_latency", 32, 35] and h["soak"]["minutes"] == 32 and h["soak"]["bytes_differ"] == 0
    assert h["tails"] == [["end", 200000, 51, 0.84, 107]] and h["fit"]["programs"] == 85
    assert "f2hw" in Collector(tmp_path).snapshot()
    (res / "f2_hw.json").write_text("{broken")
    os.utime(res / "f2_hw.json", (2e9, 2e9))
    assert Collector(tmp_path).f2hw() == {}


def test_collector_f2det(tmp_path):
    """benchmarks/results/f2_det.json -> the Lab's "determinism on hardware" block: one row
    per series, the on-chip series with the model's number and the verdict, and the two
    MNIST histograms on one cycle axis."""
    res = tmp_path / "benchmarks" / "results"
    res.mkdir(parents=True)
    assert Collector(tmp_path).f2det() == {}
    sram = {"net": "mnist", "memory": "sram", "wfmt": "INT8", "store_beat": 0, "store_groups": 0,
            "wrong_output": 0, "bad_status": 0, "cycle_exact": True, "model": {"cycles": 25212, "exact": True},
            "measured": {"runs": 5000, "distinct": 1, "min": 25212, "median": 25212, "max": 25212},
            "hist": [[25212, 5000]]}
    ddr = {"net": "mnist", "memory": "ddr4", "wfmt": "INT8", "store_beat": 64, "store_groups": 4,
           "wrong_output": 0, "bad_status": 0,
           "model": {"stage13": {"min": 26437, "max": 26784}, "ideal": 26105, "bound": 37435,
                     "bus": {"min": 26809, "max": 27153, "inside_share": 0.93}},
           "measured": {"runs": 3, "distinct": 3, "min": 26624, "median": 26894, "max": 27174},
           "hist": [[26624, 1], [26894, 1], [27174, 1]]}
    d = {"source": "measured on AWS F2 (VU47P)", "session": {"afi": "agfi-x", "instance": "f2.6xlarge"},
         "verdict": {"cycle_exact": True, "sram_runs": 5000, "sram_series": 1},
         "series": {"sram_mnist": sram, "ddr_mnist": ddr}}
    (res / "f2_det.json").write_text(json.dumps(d))
    h = Collector(tmp_path).f2det()
    a, b = h["rows"]
    assert (a["memory"], a["model"], a["exact"], a["distinct"], a["set"]) == ("sram", 25212, True, 1, None)
    assert (b["memory"], b["layout"], b["set"], b["bound"], b["exact"]) == ("ddr4", "groups", [26809, 27153], 37435, None)
    assert b["inside"] == 0.93 and a["inside"] is None
    g = h["hist"]
    assert (g["lo"], g["hi"], g["step"]) == (25100, 27300, 10) and len(g["sram"]) == len(g["ddr"]) == 220
    assert sum(g["sram"]) == 5000 and g["sram"][(25212 - 25100) // 10] == 5000 and sum(g["ddr"]) == 3
    assert h["verdict"]["cycle_exact"] and "f2det" in Collector(tmp_path).snapshot()
    (res / "f2_det.json").write_text("{broken")
    os.utime(res / "f2_det.json", (2e9, 2e9))
    assert Collector(tmp_path).f2det() == {}


def test_collector_f2llm(tmp_path):
    """benchmarks/results/f2_llm.json -> the Lab's "LLM on F2" block: a row per series, the
    text from the card, and the two histograms of cycles per token, each from its own
    fastest token."""
    res = tmp_path / "benchmarks" / "results"
    res.mkdir(parents=True)
    assert Collector(tmp_path).f2llm() == {}

    def ser(mem, hist, model, exact):
        c = [v for v, n in hist for _ in range(n)]
        return {"memory": mem, "prompts": 2, "repeats": 1, "token_runs": len(c), "wrong": 0,
                "cycles": {"distinct": len(hist), "min": min(c), "median": sorted(c)[len(c) // 2], "max": max(c)},
                "hist": hist, "model_cycles": model, "equals_model": exact, "clock_mhz": 250.0,
                "tokens_per_s": 250e6 * len(c) / sum(c)}
    d = {"source": "measured on AWS F2 (VU47P)", "session": {"afi": "agfi-x", "instance": "f2.6xlarge"},
         "model": "stories15M", "shape": {"d": 288, "layers": 6, "heads": 6, "ctx": 256}, "info": {"bytes": 11 << 20},
         "verdict": {"equals_model": True, "sram_wrong": 0, "sram_distinct_cycles": 1, "sram_cycles": 1000000},
         "series": {"sram_llm": ser("sram", [[1000000, 6]], 1000000, True),
                    "ddr_llm": ser("ddr4", [[1200000, 1], [1200450, 2], [1203999, 3]], 1190000, False)},
         "texts": [{"prompt": "Once", "text": "Once upon", "tokens": 3, "tokens_wrong": 0, "sram_cycles": [1000000]}]}
    (res / "f2_llm.json").write_text(json.dumps(d))
    h = Collector(tmp_path).f2llm()
    a, b = h["rows"]
    assert (a["memory"], a["model"], a["exact"], a["distinct"]) == ("sram", 1000000, True, 1)
    assert (b["memory"], b["model"], b["exact"], b["distinct"]) == ("ddr4", None, None, 3)
    g = h["hist"]
    assert g["step"] == 100 and len(g["sram"]) == len(g["ddr"]) == 40
    assert g["sram"][0] == 6 and sum(g["sram"]) == 6 and (g["ddr"][0], g["ddr"][4], g["ddr"][39]) == (1, 2, 3)
    assert h["texts"] == [{"prompt": "Once", "text": "Once upon", "tokens": 3, "tokens_wrong": 0}]
    assert "f2llm" in Collector(tmp_path).snapshot()
    (res / "f2_llm.json").write_text("{broken")
    os.utime(res / "f2_llm.json", (2e9, 2e9))
    assert Collector(tmp_path).f2llm() == {}
