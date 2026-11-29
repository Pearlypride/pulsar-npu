# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Chip 3D "Live" mode backend (pulsar.lab.live): file -> block map, edit events from the
Claude Code hook log with measured line counts, test results -> blocks, block sizes from a
coarse Yosys netlist, the persistent event log."""
from __future__ import annotations

import json
import subprocess
import time

from pulsar.lab import live as L


def test_file_block_map():
    assert L.blocks_for("rtl/dma/pulsar_dma.sv") == ["dma"]
    assert L.blocks_for("rtl/pe/pulsar_pe.sv") == ["array"]
    assert L.blocks_for("rtl/ctrl/pulsar_compute.sv") == ["acc"]
    assert L.blocks_for("rtl/ctrl/pulsar_fetch.sv") == ["control"]
    assert L.blocks_for("rtl/common/pulsar_sram_1r1w.sv") == ["wbuf", "abuf", "obuf", "pbuf"]
    assert L.blocks_for("sw/pulsar/compiler/backend.py") == ["control"]
    assert L.blocks_for("fpga/aws_f2/pulsar_f2_mux.sv") == ["memory"]
    assert L.blocks_for("sim/post/test_postproc.py") == ["postproc"]
    assert L.blocks_for("sw/tests/test_dma_queue.py") == ["dma"]
    assert L.blocks_for("docs/lab.md") == []
    assert L.blocks_for_name("network_mnist") == ["array"]


def _git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)


def test_edit_test_and_grow_events(tmp_path):
    r = tmp_path
    _git(r, "init", "-q")
    _git(r, "config", "user.email", "t@t")
    _git(r, "config", "user.name", "t")
    (r / "rtl" / "dma").mkdir(parents=True)
    (r / "rtl" / "dma" / "pulsar_dma.sv").write_text("module pulsar_dma;\nendmodule\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "x")
    lv = L.Live(r, synth=False)
    # the hook logs an edit of the DMA (3 lines added) and a new RTL module
    (r / "rtl" / "dma" / "pulsar_dma.sv").write_text("module pulsar_dma;\n a\n b\n c\nendmodule\n")
    (r / "rtl" / "pe").mkdir()
    (r / "rtl" / "pe" / "pulsar_new.sv").write_text("module pulsar_new;\nendmodule\n")
    (r / ".lab").mkdir(exist_ok=True)
    now = time.time()
    with open(r / ".lab" / "claude_actions.jsonl", "w") as f:
        for tool, path in (("Edit", "rtl/dma/pulsar_dma.sv"), ("Write", "rtl/pe/pulsar_new.sv"),
                           ("Edit", "docs/x.md"), ("Bash", "make ci")):
            f.write(json.dumps({"ts": now, "tool": tool, "target": path}) + "\n")
    # a cocotb result: one passing DMA case, one failing array case
    d = r / "build" / "sim" / "top" / "N4"
    d.mkdir(parents=True)
    (d / "test_top[N4].result.xml").write_text(
        '<testsuites><testsuite name="t"><testcase classname="test_top" name="dma_boundaries">'
        f'<properties><property name="file" value="{r}/sim/dma/test_dma.py"/></properties>'
        '</testcase><testcase classname="test_top" name="gemm_layers"><failure message="x"/>'
        '</testcase></testsuite></testsuites>')
    import os
    old = time.time() - 10
    os.utime(d / "test_top[N4].result.xml", (old, old))
    lv.poll()
    ev = lv.events
    kinds = [(e["kind"], e.get("path")) for e in ev if e["kind"] != "test"]
    assert kinds == [("edit", "rtl/dma/pulsar_dma.sv"), ("grow", "rtl/pe/pulsar_new.sv")]
    assert (ev[0]["blocks"], ev[0]["plus"], ev[0]["minus"]) == (["dma"], 3, 0)
    t = next(e for e in ev if e["kind"] == "test")
    assert not t["ok"] and t["blocks_bad"] == ["array"] and t["blocks_ok"] == ["dma"]
    assert (t["passed"], t["total"], t["label"]) == (1, 2, "test_top[N4]")
    # nothing new: no new events; the log survives a restart
    lv.poll()
    assert len(lv.events) == len(ev)
    lv2 = L.Live(r, synth=False)
    assert len(lv2.events) == len(ev)
    lv2.poll()
    assert len(lv2.events) == len(ev)


def test_synth_blocks():
    net = {"modules": {"pulsar_top": {"cells": {
        "$a": {"type": "$macc_v2", "parameters": {"Y_WIDTH": "00000000000000000000000000100000"},
               "attributes": {"src": "/x/rtl/pe/pulsar_pe.sv:10.1-10.9"}},
        "u_wbuf.mem": {"type": "$mem_v2", "parameters": {"SIZE": "10000000000", "WIDTH": "10000000"},
                       "attributes": {"hdlname": "u_wbuf mem", "src": "/x/rtl/common/pulsar_sram_1r1w.sv:30"}},
        "$b": {"type": "$add", "parameters": {"Y_WIDTH": "1000"}, "attributes": {"src": "/x/rtl/dma/pulsar_dma.sv:5"}},
        "u_x": {"type": "$scopeinfo", "attributes": {}}}}}}
    s = L.synth_blocks(net)
    assert s["cells"] == {"array": 1, "wbuf": 1, "dma": 1}
    assert s["bits"] == {"array": 32, "wbuf": 1024 * 128, "dma": 8}
    assert s["muls"] == {"array": 1}
