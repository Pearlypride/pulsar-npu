# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Host board protocol (sw/pulsar/board) against a Python model of pulsar_loader.sv:
byte-exact command parsing, memory access and a CSR block whose START runs the golden
machine and the cycle model. The RTL loader itself is tested in sim/board."""
from __future__ import annotations

import struct

import numpy as np

from pulsar.board import protocol as p
from pulsar.board import session as s
from pulsar.compiler.testnets import random_net
from pulsar.golden.machine import Machine
from pulsar.perf.cyclesim import simulate


class FakeLoader:
    def __init__(self, spec):
        self.spec, self.mem = spec, bytearray(spec.mem_bytes)
        self.csr = {p.CSR_STATUS: 0, p.CSR_PROG: 0, p.CSR_ID: 0x50530000 | spec.cfg.n}

    def do(self, cmd: p.Cmd) -> bytes:
        tx = cmd.tx
        op = tx[:1]
        if op == b"P":
            out = p.MAGIC + struct.pack("<I", self.csr[p.CSR_ID])
        elif op == b"E":
            out = tx[1:2]
        elif op == b"W":
            addr, n = struct.unpack("<II", tx[1:9])
            assert len(tx) == 9 + n
            self.mem[addr:addr + n] = tx[9:]
            out = b"K"
        elif op == b"R":
            addr, n = struct.unpack("<II", tx[1:9])
            out = bytes(self.mem[addr:addr + n])
        elif op == b"C":
            reg, v = struct.unpack("<BI", tx[1:6])
            if reg == p.CSR_CTRL and v & 1:
                self._run()
            elif reg == p.CSR_STATUS:
                self.csr[reg] &= ~(v & 0b110)
            else:
                self.csr[reg] = v
            out = b"K"
        elif op == b"c":
            out = struct.pack("<I", self.csr.get(tx[1], 0))
        else:
            out = b"?"
        assert len(out) == cmd.rx_len, (op, len(out), cmd.rx_len)
        return out

    def _run(self):
        cfg, prog = self.spec.cfg, self.csr[p.CSR_PROG]
        # the program words are taken from the compiled model the test installed
        n = 16 * len(self.words)
        assert bytes(self.mem[prog:prog + n]) == b"".join(w.to_bytes(16, "little")
                                                          for w in self.words)
        img = np.frombuffer(bytes(self.mem), np.uint8).copy()
        sim = simulate(self.words, cfg, self.spec.mem, prog)
        mach = Machine(cfg, img).run(self.program)
        self.mem[:] = bytes(mach.dram[:len(self.mem)])
        for i, name in enumerate(p.COUNTERS):
            self.csr[p.CSR_CNT0 + 4 * i] = sim.counters[name]
        self.csr[p.CSR_STATUS] = 0b010

    def execute(self, seq):
        try:
            cmd = next(seq)
            while True:
                cmd = seq.send(self.do(cmd))
        except StopIteration as stop:
            return stop.value


def test_session_on_fake_loader():
    spec = s.QMTECH_A
    cm = s.compile_for(spec, random_net(np.random.default_rng(3), name="t"))
    fake = FakeLoader(spec)
    fake.words, fake.program = cm.words, cm.program  # what START decodes from memory
    assert fake.execute(s.check_link(4))["n"] == spec.cfg.n
    fake.execute(s.load(cm))
    assert bytes(fake.mem[:cm.dram.top]) == bytes(cm.dram.data[:cm.dram.top])
    rng = np.random.default_rng(0)
    for _ in range(2):
        xq = rng.integers(-128, 128, (cm.net.input.h, cm.net.input.w, cm.net.input.c))
        res = fake.execute(s.infer(cm, xq))
        assert s.compare(res, s.expected(spec, cm, xq)) == []


def test_memh_layout():
    data = np.arange(40, dtype=np.uint8)
    lines = s.memh(data, 16, 3).split()
    assert lines[0] == bytes(range(15, -1, -1)).hex()
    assert lines[2] == (bytes(8) + bytes(range(39, 31, -1))).hex()


def test_board_network_fits():
    cm = s.compile_for(s.QMTECH_A, s.board_network("selftest", None))
    assert cm.dram.top <= s.QMTECH_A.mem_bytes


def test_board_spec_matches_rtl_top():
    """QMTECH_A (host / compiler) and pulsar_qmtech_top.sv defaults must agree."""
    import re
    from pathlib import Path
    sv = (Path(__file__).resolve().parents[2] / "fpga" / "qmtech_xc7a100t"
          / "pulsar_qmtech_top.sv").read_text()
    prm = {k: int(v) for k, v in re.findall(r"parameter int unsigned (\w+) = (\d+)", sv)}
    spec = s.QMTECH_A
    rtl = spec.cfg.rtl_params()
    for k in ("N", "AXI_DATA_W", "WBUF_ROWS", "ABUF_ROWS", "ACC_ROWS", "PBUF_ROWS"):
        assert prm[k] == rtl[k], k
    assert ("ACT_LUT" in rtl) == (re.search(r"parameter bit ACT_LUT = 1'b0", sv) is not None)
    assert prm["MEM_WORDS"] * prm["AXI_DATA_W"] // 8 == spec.mem_bytes
    assert prm["MEM_RD_LAT"] == spec.mem.rd_latency and prm["MEM_B_LAT"] == spec.mem.b_latency
    assert abs(1000 / prm["PLL_DIV"] - spec.clock_mhz) < 0.01
