# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""DetAxiMem with ``cmd_refresh`` (the DDR4 controller of the AWS F2 shell as measured in
stage 13): a refresh holds back DRAM commands, not AXI beats."""
from __future__ import annotations

from dataclasses import replace

from pulsar.perf.axi_mem import AxiMasterSignals, DetAxiMem, MemTiming

BB = 64


def read_beats(t: MemTiming, bursts: list[tuple[int, int, int]], limit: int = 4000) -> list[int]:
    """Cycles at which R beats are transferred; ``bursts``: (cycle of the AR, address, beats)."""
    mem = DetAxiMem(t, BB)
    out = []
    want = sum(b[2] for b in bursts)
    while len(out) < want:
        assert mem.cycle < limit
        o = mem.outputs()
        m = AxiMasterSignals(rready=True)
        for c, addr, beats in bursts:
            if c == mem.cycle:
                m.arvalid, m.araddr, m.arlen = True, addr, beats - 1
        if o.rvalid:
            out.append(mem.cycle)
        mem.edge(m)
    return out


def write_done(t: MemTiming, start: int, beats: int, limit: int = 4000) -> tuple[list[int], int]:
    """Cycles of the W beats of one burst whose AW is at ``start``, and the cycle BVALID rises."""
    mem = DetAxiMem(t, BB, bytearray(1 << 16))
    w, sent = [], 0
    while True:
        assert mem.cycle < limit
        o = mem.outputs()
        if o.bvalid:
            return w, mem.cycle
        m = AxiMasterSignals(bready=True)
        if mem.cycle == start:
            m.awvalid, m.awaddr, m.awlen = True, 0, beats - 1
        if mem.cycle > start and sent < beats:
            m.wvalid, m.wlast, m.wstrb = True, sent == beats - 1, (1 << BB) - 1
            if o.wready:
                w.append(mem.cycle)
                sent += 1
        mem.edge(m)


def test_without_refresh_it_is_the_plain_model():
    plain = MemTiming(rd_latency=20, row_miss=5, row_bits=12, banks=1)
    fifo = MemTiming(rd_latency=20, row_miss=5, row_bits=12, banks=1, cmd_refresh=True, rd_cmd=7)
    bursts = [(3, 0, 8), (4, 64 * 8, 8), (40, 1 << 13, 4)]
    assert read_beats(plain, bursts) == read_beats(fifo, bursts)
    w, b = write_done(fifo, 2, 8)
    assert b == w[-1] + fifo.b_latency              # the response does not wait for the row
    assert write_done(plain, 2, 8) == (w, b + plain.row_miss)


def test_read_data_keeps_flowing_through_a_refresh():
    """Beats commanded before the window are delivered during it; a command inside the
    window waits for its end. The plain model stops the beats themselves."""
    base = dict(rd_latency=20, t_refi=1000, t_rfc=50, refresh_phase=1000 - 30)  # window: 30 .. 79
    plain = read_beats(MemTiming(**base), [(0, 0, 40)])
    fifo = read_beats(MemTiming(**base, cmd_refresh=True, rd_cmd=4), [(0, 0, 40)])
    # commands at 4, 5, ... : beat k is commanded at 4 + k, the window starts at 30
    before = 30 - 4
    assert fifo[:before] == [20 + k for k in range(before)]          # not disturbed
    assert fifo[before] == 80 + (20 - 4)                             # first command after the window
    assert fifo[before:] == list(range(96, 96 + 40 - before))
    assert plain[:10] == list(range(20, 30)) and plain[10] == 80     # beats blocked at once
    assert fifo[-1] == plain[-1]                                     # the same 50 cycles lost


def test_row_miss_holds_the_next_command():
    t = MemTiming(rd_latency=20, row_miss=6, row_bits=12, banks=1, cmd_refresh=True, rd_cmd=4,
                  miss_serial=3)
    a = read_beats(t, [(0, 0, 2), (0 + 1, 1 << 12, 2), (2, 2 << 12, 2)])
    # burst 0: miss, commands at 4, 5 -> data 26, 27; next command not before 6 + 3 = 9
    # burst 1: miss, commands at 9, 10 -> data 31, 32; next not before 11 + 3 = 14
    assert a == [26, 27, 31, 32, 36, 37]
    hit = read_beats(t, [(0, 0, 2), (1, 128, 2), (2, 256, 2)])
    assert hit == [26, 27, 28, 29, 30, 31]                           # one miss, then a stream


def test_write_beats_are_accepted_during_a_refresh():
    base = dict(b_latency=5, t_refi=1000, t_rfc=50, refresh_phase=1000 - 10)   # window: 10 .. 59
    w0, b0 = write_done(MemTiming(**base), 0, 30)
    w1, b1 = write_done(MemTiming(**base, cmd_refresh=True), 0, 30)
    assert w1 == list(range(1, 31))                 # W beats are not stopped
    assert w0[:9] == list(range(1, 10)) and w0[9] == 60
    assert b1 == 60 + 5                             # the response waits for the end of the window
    assert b0 == w0[-1] + 5


# ------------------------------------------------------------------ stage 14: shared command path
def _writes_then_read(t: MemTiming, words: list[tuple[int, int]], rd_addr: int, limit: int = 4000):
    """One single-beat write burst per (address, strobes) as fast as the memory takes them,
    then one single-beat read: cycles of the W beats and of the R beat."""
    mem = DetAxiMem(t, BB)
    w, k, aw_sent, ar_sent = [], 0, 0, False
    while True:
        assert mem.cycle < limit
        o = mem.outputs()
        m = AxiMasterSignals(rready=True, bready=True)
        if aw_sent < len(words):
            m.awvalid, m.awaddr, m.awlen = True, words[aw_sent][0], 0
        if k < aw_sent:
            m.wvalid, m.wstrb, m.wlast = True, words[k][1], True
        if k == len(words) and not ar_sent:
            m.arvalid, m.araddr, m.arlen = True, rd_addr, 0
        if o.rvalid:
            return w, mem.cycle
        if m.awvalid and o.awready:
            aw_sent += 1
        if m.wvalid and o.wready:
            w.append(mem.cycle)
            k += 1
        if m.arvalid and o.arready:
            ar_sent = True
        mem.edge(m)


def test_partly_written_words_queue_in_their_bank_group():
    full, part = (1 << BB) - 1, 0xFFFF
    base = MemTiming(rd_latency=20, b_latency=4, cmd_refresh=True, rd_cmd=5)
    far = 0x10000                                   # word 1024: machine 0
    # off: the read comes as if nothing had been written
    w0, r0 = _writes_then_read(base, [(k * 256, part) for k in range(4)], far)
    bus = replace(base, wr_part=30, wr_groups=4)
    # fully written words cost nothing
    assert _writes_then_read(bus, [(k * 256, full) for k in range(4)], far) == (w0, r0)
    # four partly written words of ONE machine (256 bytes apart): taken one after another,
    # 30 cycles each; the read waits for the last to be taken and for its machine
    w, r = _writes_then_read(bus, [(k * 256, part) for k in range(4)], far)
    assert w == w0 and r == w[0] + 4 * 30 + (20 - 5)
    # the same words in FOUR machines (64 bytes apart) work side by side
    w, r = _writes_then_read(bus, [(k * 64, part) for k in range(4)], far + 64)
    assert r == max(r0, w[1] + 30 + 15)
    # a machine that holds one more word (wr_gq) lets later commands pass sooner: the read is
    # taken when the 4th word is (the 2nd done), and then waits for its own machine
    w, r = _writes_then_read(replace(bus, wr_gq=1), [(k * 256, part) for k in range(4)], far + 64)
    assert r == w[0] + 2 * 30 + 15
    # at most wq_depth words wait to be taken: WREADY holds the next one back
    w, _ = _writes_then_read(replace(bus, wq_depth=1), [(k * 256, part) for k in range(4)], far)
    assert w[2] - w[1] >= 29 and w[3] - w[2] == 30
