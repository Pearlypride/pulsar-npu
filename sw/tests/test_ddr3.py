# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Host-side DDR3 bring-up (pulsar.board.ddr3) against a behavioural model of
LiteDRAM's DFII + A7DDRPHY delay CSRs: the init sequence reaches the DFI, and read
leveling finds the known working bitslip and centres the IDELAY in the known window
for each byte lane. (The RTL simulation's PHY model has no delay lines, so this is the
only pre-board test of the leveling algorithm.)"""
import pytest

from pulsar.board import ddr3
from pulsar.board import protocol as p

PHASES, NB = 4, 4


def _map(read_leveling=True):
    regs = {"sdram_dfii_control": 0x1000}
    a = 0x1004
    for ph in range(PHASES):
        for r in ("command", "command_issue", "address", "baddress", "wrdata", "rddata"):
            regs[f"sdram_dfii_pi{ph}_{r}"] = a
            a += 4
    for i, r in enumerate(("rst", "dly_sel", "rdly_dq_rst", "rdly_dq_inc",
                           "rdly_dq_bitslip_rst", "rdly_dq_bitslip")):
        regs[f"ddrphy_{r}"] = 4 * i
    csr = {"csr_registers": {k: {"addr": v} for k, v in regs.items()},
           "csr_bases": {}, "memories": {},
           "pulsar": {"sys_hz": 100e6, "read_leveling": read_leveling, "modules": 2,
                      "delays": 32, "bitslips": 8, "dfii_phases": PHASES, "dfi_bytes": NB,
                      "phy": {"wrphase": 3, "rdphase": 3},
                      "init_sequence": [["Release reset", 0, 0, "DFII_CONTROL_ODT|DFII_CONTROL_RESET_N", 50000],
                                        ["MR0", 0x920, 0, "DFII_COMMAND_RAS|DFII_COMMAND_CAS|DFII_COMMAND_WE|DFII_COMMAND_CS", 200]]}}
    return ddr3.Ddr3Map(csr)


class FakeDfii:
    """Read data of lane m is correct only at bitslip good[m][0] and IDELAY taps in
    good[m][1] (inclusive range); otherwise that lane's bytes come back inverted."""

    def __init__(self, m, good):
        self.m, self.good = m, good
        self.addr = {v: k for k, v in m.regs.items()}
        self.v = {}
        self.sel, self.bs, self.dly = 0, [0, 0], [0, 0]
        self.mem = None
        self.issued = []

    def do(self, cmd):
        if isinstance(cmd, p.Wait):
            return b""
        op = cmd.tx[:1]
        addr = int.from_bytes(cmd.tx[1:5], "little")
        name = self.addr[addr]
        if op == b"x":
            return self.v.get(name, 0).to_bytes(4, "little")
        val = int.from_bytes(cmd.tx[5:9], "little")
        self.v[name] = val
        lanes = [k for k in range(2) if self.sel >> k & 1]
        if name == "ddrphy_dly_sel":
            self.sel = val
        for k in lanes:
            if name == "ddrphy_rdly_dq_rst":
                self.dly[k] = 0
            elif name == "ddrphy_rdly_dq_inc":
                self.dly[k] = (self.dly[k] + 1) % 32
            elif name == "ddrphy_rdly_dq_bitslip_rst":
                self.bs[k] = 0
            elif name == "ddrphy_rdly_dq_bitslip":
                self.bs[k] = (self.bs[k] + 1) % 8
        if name.endswith("command_issue"):
            ph = int(name.split("_pi")[1][0])
            c = self.v.get(f"sdram_dfii_pi{ph}_command", 0)
            self.issued.append((ph, c, self.v.get(f"sdram_dfii_pi{ph}_address", 0)))
            if c & ddr3.DFII_COMMAND["WRDATA"]:
                self.mem = [self.v.get(f"sdram_dfii_pi{q}_wrdata", 0) for q in range(PHASES)]
            if c & ddr3.DFII_COMMAND["RDDATA"]:
                for q in range(PHASES):
                    w = bytearray((self.mem[q] if self.mem else 0).to_bytes(NB, "little"))
                    for k in range(2):
                        bs, (lo, hi) = self.good[k]
                        if not (self.bs[k] == bs and lo <= self.dly[k] <= hi):
                            w[k] ^= 0xFF
                            w[k + NB // 2] ^= 0xFF
                    self.v[f"sdram_dfii_pi{q}_rddata"] = int.from_bytes(w, "little")
        return b"K"

    def run(self, seq):
        try:
            cmd = next(seq)
            while True:
                cmd = seq.send(self.do(cmd))
        except StopIteration as stop:
            return stop.value


def test_read_leveling_finds_window():
    m = _map()
    dfii = FakeDfii(m, [(3, (9, 20)), (5, (2, 7))])
    res = dfii.run(ddr3.init(m, log=None))
    assert res == {0: {"bitslip": 3, "delay": 14, "window": 12},
                   1: {"bitslip": 5, "delay": 4, "window": 6}}
    assert dfii.bs == [3, 5] and dfii.dly == [14, 4]
    assert dfii.v["sdram_dfii_control"] == ddr3.HARDWARE
    # the MR0 command of the init sequence reached phase 0
    assert (0, 0x0F, 0x920) in dfii.issued


def test_read_leveling_without_window_fails():
    m = _map()
    dfii = FakeDfii(m, [(3, (9, 20)), (5, (40, 41))])        # lane 1 never works
    with pytest.raises(IOError, match="lane 1"):
        dfii.run(ddr3.init(m, log=None))


def test_lfsr_matches_litex_c():
    # liblitedram's pattern for seed 42 (4 phases x 4 bytes), computed with LiteX's lfsr.h
    assert [b.hex() for b in ddr3.pattern(42, 4, 4)] == ["07004000", "01b06ddb", "79ceb31a",
                                                         "eea00abb"]


def test_sim_map_skips_leveling():
    m = _map(read_leveling=False)
    dfii = FakeDfii(m, [(0, (0, 31)), (0, (0, 31))])
    assert dfii.run(ddr3.init(m, log=None)) == {}
