# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Deterministic AXI4 memory slave (timing + optional data), shared by the RTL
testbench (sim/top) and the cycle-exact performance model (pulsar.perf.cyclesim).

Cycle semantics: ``outputs()`` are the slave's signals during the current cycle c
(they only depend on state after edge c-1, like registered outputs); ``edge(m)``
applies the handshakes of the rising edge that ends cycle c, where ``m`` holds the
master's signals during cycle c, then advances to cycle c+1.

Timing model (ADR-0011, DDR effects ADR-0012):
  * AR / AW are always accepted (arready = awready = 1); bursts are served in order.
  * The first R beat of a burst accepted at edge c is valid from cycle c + rd_latency;
    consecutive R beats are at least rd_gap cycles apart (1 = one beat per cycle).
  * W beats are accepted at most every wr_gap cycles once their AW was accepted.
  * BVALID rises b_latency cycles after the last W beat of a burst.
  * DDR (optional): a burst whose row is not open in its bank pays ``row_miss`` extra
    latency (B latency for writes); during refresh windows no R beat is returned and
    no W beat accepted.
The prediction is exact for a given timing; ``MemTiming.wcet()`` gives the timing used
for the guaranteed-latency bound.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class MemTiming:
    """Memory timing. The first four fields describe an ideal memory; the DDR fields add
    open-row state per bank and periodic refresh (ADR-0012)."""
    rd_latency: int = 8
    rd_gap: int = 1
    wr_gap: int = 1
    b_latency: int = 4
    # DDR effects (all 0 = ideal memory)
    row_miss: int = 0          # extra latency of a burst whose row is not open in its bank
    row_bits: int = 11         # bytes per row = 2**row_bits
    banks: int = 4
    t_refi: int = 0            # refresh period (cycles); 0 = no refresh
    t_rfc: int = 0             # refresh duration: no R beats / W beats accepted
    refresh_phase: int = 0     # cycles into the refresh period at cycle 0
    all_miss: bool = False     # treat every burst as a row miss (worst case)
    # Bound only: extra latency per burst for controller effects the model does not
    # describe (command-bus queueing of row misses in several banks, clock-domain
    # crossings); calibrated as max measured latency - (rd_latency + row_miss + t_rfc).
    wc_extra: int = 0

    def __post_init__(self) -> None:
        if min(self.rd_latency, self.rd_gap, self.wr_gap, self.b_latency) < 1:
            raise ValueError("all timing parameters must be >= 1")
        if self.t_refi and not 0 < self.t_rfc < self.t_refi:
            raise ValueError("need 0 < t_rfc < t_refi")

    def ideal(self) -> "MemTiming":
        """The same memory without DDR effects (the 'ideal' prediction)."""
        return MemTiming(self.rd_latency, self.rd_gap, self.wr_gap, self.b_latency)

    def wcet(self) -> "MemTiming":
        """Pessimistic timing for the latency bound: every burst misses its row and pays
        one full refresh on top of its latency, refresh windows still steal bandwidth
        (phase 0). Validated, not proven, to dominate every refresh phase (ADR-0012)."""
        return replace(self, rd_latency=self.rd_latency + self.t_rfc + self.wc_extra,
                       b_latency=self.b_latency + self.t_rfc + self.wc_extra, all_miss=True,
                       refresh_phase=0)

    def refreshing(self, cycle: int) -> bool:
        return bool(self.t_refi) and (cycle + self.refresh_phase) % self.t_refi < self.t_rfc


# DDR4 as seen from the PL of a KV260 at an assumed 250 MHz accelerator clock
# (assumptions, not measurements; ADR-0012): ~128 ns read latency through the PS DDR
# controller and HP port = 32 cycles; tREFI 7.8 us = 1950 cycles; tRFC 350 ns (8 Gb
# devices) = 88 cycles; row miss (tRP + tRCD) ~28 ns = 8 cycles; 16 banks; 2 KiB rows.
KV260_DDR = MemTiming(rd_latency=32, rd_gap=1, wr_gap=1, b_latency=16, row_miss=8,
                      row_bits=11, banks=16, t_refi=1950, t_rfc=88)

# QMTECH XC7A100T board, phase B (ADR-0018): one x16 MT41K128M16JT-125 (2 Gb DDR3L,
# 8 banks, 2 KiB pages, DDR3-800) behind LiteDRAM (controller 100 MHz, 1:4), PULSAR at
# 50 MHz on a 128-bit AXI port; in PULSAR cycles. MEASURED in simulation (LiteDRAM RTL +
# its PHY model with the A7DDRPHY settings, sim/board_ddr3 `characterize`): read row
# hit 12, row miss +4 (tRP + tRCD + bank machine), refresh every 391 cycles (tREFI
# 7.8 us) blocking 18 cycles, write response 3, worst read latency 45 = 12 + 4 + 18 +
# 11 (queueing of row misses in several banks). To be re-calibrated on the board
# (docs/board-bringup.md, ADR-0018 "assumptions").
QMTECH_DDR3 = MemTiming(rd_latency=12, rd_gap=1, wr_gap=1, b_latency=3, row_miss=4,
                        row_bits=11, banks=8, t_refi=391, t_rfc=18, wc_extra=11)


@dataclass
class AxiMasterSignals:
    arvalid: bool = False
    arid: int = 0
    araddr: int = 0
    arlen: int = 0
    rready: bool = False
    awvalid: bool = False
    awid: int = 0
    awaddr: int = 0
    awlen: int = 0
    wvalid: bool = False
    wlast: bool = False
    wdata: int = 0
    wstrb: int = 0
    bready: bool = False


@dataclass
class AxiSlaveSignals:
    arready: bool = True
    awready: bool = True
    rvalid: bool = False
    rid: int = 0
    rdata: int = 0
    rlast: bool = False
    wready: bool = False
    bvalid: bool = False
    bid: int = 0


@dataclass
class _RBurst:
    rid: int
    addr: int
    beats: int
    ready: int  # first cycle the first beat may be valid


@dataclass
class DetAxiMem:
    timing: MemTiming
    beat_bytes: int
    data: bytearray | None = None  # None: timing only
    cycle: int = 0
    _rq: deque = field(default_factory=deque)
    _r_next: int = 0
    _awq: deque = field(default_factory=deque)  # [addr, beats_left, extra B latency]
    _w_next: int = 0
    _bq: deque = field(default_factory=deque)   # cycles at which BVALID rises
    _open: dict = field(default_factory=dict)   # bank -> open row
    beats: int = 0                              # R + W beats transferred (bandwidth)

    def _miss(self, addr: int) -> int:
        t = self.timing
        if not t.row_miss:
            return 0
        row = addr >> t.row_bits
        bank = row % t.banks
        miss = t.all_miss or self._open.get(bank) != row
        self._open[bank] = row
        return t.row_miss if miss else 0

    def outputs(self) -> AxiSlaveSignals:
        o = AxiSlaveSignals()
        refresh = self.timing.refreshing(self.cycle)
        if self._rq and not refresh:
            b = self._rq[0]
            if self.cycle >= max(b.ready, self._r_next):
                o.rvalid, o.rid, o.rlast = True, b.rid, b.beats == 1
                if self.data is not None:
                    o.rdata = int.from_bytes(self.data[b.addr:b.addr + self.beat_bytes], "little")
        o.wready = bool(self._awq) and self.cycle >= self._w_next and not refresh
        o.bvalid = bool(self._bq) and self.cycle >= self._bq[0]
        return o

    def edge(self, m: AxiMasterSignals) -> None:
        o = self.outputs()
        c, t, bb = self.cycle, self.timing, self.beat_bytes
        if o.rvalid and m.rready:
            b = self._rq[0]
            b.addr += bb
            b.beats -= 1
            self._r_next = c + t.rd_gap
            self.beats += 1
            if b.beats == 0:
                self._rq.popleft()
        if m.arvalid:
            self._rq.append(_RBurst(m.arid, m.araddr, m.arlen + 1,
                                    c + t.rd_latency + self._miss(m.araddr)))
        if o.wready and m.wvalid:
            aw = self._awq[0]
            if self.data is not None:
                for k in range(bb):
                    if (m.wstrb >> k) & 1:
                        self.data[aw[0] + k] = (m.wdata >> (8 * k)) & 0xFF
            aw[0] += bb
            aw[1] -= 1
            self._w_next = c + t.wr_gap
            self.beats += 1
            if aw[1] == 0:
                self._awq.popleft()
                self._bq.append(c + t.b_latency + aw[2])
        if m.awvalid:
            self._awq.append([m.awaddr, m.awlen + 1, self._miss(m.awaddr)])
        if o.bvalid and m.bready:
            self._bq.popleft()
        self.cycle += 1
