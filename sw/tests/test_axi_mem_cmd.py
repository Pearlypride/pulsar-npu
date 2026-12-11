# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""DetAxiMem with ``cmd_refresh`` (the DDR4 controller of the AWS F2 shell as measured in
stage 13): a refresh holds back DRAM commands, not AXI beats."""
from __future__ import annotations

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
