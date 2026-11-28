# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Stage 7b, item 6: the Chip 3D tab's events (pulsar.lab.chipsim) agree with the
models they come from. Per-sample activity summed over a run equals the cycle model's
counters (cycles, array rows, DMA busy, instructions, memory beats) and the golden
machine's event statistics (rows, weight / activation / ACC / OBUF / scratchpad accesses,
DRAM bytes); the per-block energy sums to pulsar.perf.energy.estimate (ADR-0014); the
probe does not change the timing; windows (res > 1) keep every total."""
import numpy as np
import pytest

from pulsar.compiler.backend import compile_network
from pulsar.compiler.testnets import random_net, random_resnet
from pulsar.config import PulsarConfig
from pulsar.golden.machine import Machine
from pulsar.lab import chipsim as cs
from pulsar.perf import energy
from pulsar.perf.axi_mem import KV260_DDR, MemTiming
from pulsar.perf.cyclesim import simulate
from pulsar.perf.litedram import idle_at


def _nets():
    yield "chain", compile_network(random_net(np.random.default_rng(3), name="t"), PulsarConfig())
    yield "resnet", compile_network(random_resnet(np.random.default_rng(4)), PulsarConfig(n=8, axi_w=64))


@pytest.mark.parametrize("name,cm", list(_nets()))
@pytest.mark.parametrize("res", [1, 7])
def test_events_equal_model_counters(name, cm, res):
    timing = KV260_DDR if cm.cfg.n == 16 else MemTiming(rd_latency=2, b_latency=2)
    chunks = []
    rec = cs.Recorder(cm.cfg, chunks.append, res=res, chunk=64)
    r = cs.run_image(cm, timing, rec)
    assert dict(simulate(cm.words, cm.cfg, timing, cm.prog_addr).counters) == dict(r.counters)
    tot = {f: sum(sum(c[f]) for c in chunks) for f in cs.FLAGS}
    assert tot == {f: rec.totals[f] for f in cs.FLAGS}
    c = r.counters
    assert sum(c_["n"] for c_ in chunks) * res >= c["cycles"] > (sum(c_["n"] for c_ in chunks) - 1) * res
    assert tot["row"] == c["array_rows"] and tot["busy"] == c["dma_busy"]
    assert rec.totals["insn"] == c["insns"]
    assert tot["dmar"] + tot["dmaw"] + tot["fetch"] == r.mem_beats
    # golden machine statistics of the same program
    x = cm.net.input
    m = Machine(cm.cfg, cm.image_with_input(np.zeros((x.h, x.w, x.c), np.int64))).run(cm.program).stats
    n = cm.cfg.n
    assert m["rows"] == tot["row"] and m["macs"] == tot["row"] * n * n
    assert m["w_reads"] == tot["wbeat"] * 1 and m["a_reads"] == tot["row"] + tot["poolrd"]
    assert m["acc_writes"] == tot["acc"] and m["acc_reads"] == tot["accrd"] + tot["actinj"]
    assert m["o_writes"] == tot["ppout"] and m["o_reads"] == tot["obre"]
    assert m["spad_writes"] == tot["dmar"]
    assert m["dram_bytes"] == (tot["dmar"] + tot["dmaw"]) * cm.cfg.beat_bytes
    for case in energy.CASES:
        est = energy.estimate(m, n, case)
        e = rec.energy[case]
        assert sum(e.values()) == pytest.approx(est.total_pj, rel=1e-9)
        assert e["dram"] == pytest.approx(est.dram_pj, rel=1e-9)
    # read bursts: one first-beat latency per AR, all at least the memory's read latency
    lat = [x[1] for c_ in chunks for x in c_["rdlat"]]
    assert len(lat) == tot["ar"] and min(lat) >= timing.rd_latency


def test_litedram_refresh_events():
    cm = compile_network(random_net(np.random.default_rng(3), name="t"), PulsarConfig(n=8, axi_w=128))
    rec = cs.Recorder(cm.cfg, lambda c: None, res=16)
    r = cs.run_image(cm, idle_at(100), rec)
    assert r.counters["cycles"] == simulate(cm.words, cm.cfg, idle_at(100), cm.prog_addr).counters["cycles"]
    assert rec.totals["refresh"] > 0


def test_stream_flow_control():
    """A stream sends start, image and chunk messages only while it has credit."""
    import threading
    msgs = []
    cm = compile_network(random_net(np.random.default_rng(3), name="t"), PulsarConfig())
    cs.compiled.cache_clear()
    st = cs.Stream(cs.StreamParams(config="kv260", net="selftest", images=2, rate=1e6, res=4), msgs.append)
    th = threading.Thread(target=st.run, daemon=True)
    th.start()
    th.join(1.5)
    assert th.is_alive() and not any(m["type"] == "chip_chunk" for m in msgs)
    for _ in range(10_000):
        st.credit.release()
    th.join(60)
    types = [m["type"] for m in msgs if m["type"] != "chip_bound"]   # bound arrives any time
    assert types[0] == "chip_start" and types[-1] == "chip_done"
    done = [m for m in msgs if m["type"] == "chip_image_done"]
    assert len(done) == 2 and done[1]["start"] >= done[0]["end"]       # queued behind image 0
    assert all(d["latency"] >= d["service"] for d in done)
    del cm
