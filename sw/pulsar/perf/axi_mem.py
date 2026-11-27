# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Deterministic AXI4 memory slave (timing + optional data), shared by the RTL
testbench (sim/top) and the cycle-exact performance model (pulsar.perf.cyclesim).

Cycle semantics: ``outputs()`` are the slave's signals during the current cycle c
(they only depend on state after edge c-1, like registered outputs); ``edge(m)``
applies the handshakes of the rising edge that ends cycle c, where ``m`` holds the
master's signals during cycle c, then advances to cycle c+1.

Timing model (ADR-0011):
  * AR / AW are always accepted (arready = awready = 1); bursts are served in order.
  * The first R beat of a burst accepted at edge c is valid from cycle c + rd_latency;
    consecutive R beats are at least rd_gap cycles apart (1 = one beat per cycle).
  * W beats are accepted at most every wr_gap cycles once their AW was accepted.
  * BVALID rises b_latency cycles after the last W beat of a burst.
This is a *model*: real DDR adds refresh, bank conflicts and controller queues; the
prediction is exact for this model and becomes a bound when worst-case values are used.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MemTiming:
    rd_latency: int = 8
    rd_gap: int = 1
    wr_gap: int = 1
    b_latency: int = 4

    def __post_init__(self) -> None:
        if min(self.rd_latency, self.rd_gap, self.wr_gap, self.b_latency) < 1:
            raise ValueError("all timing parameters must be >= 1")


@dataclass
class AxiMasterSignals:
    arvalid: bool = False
    arid: int = 0
    araddr: int = 0
    arlen: int = 0
    rready: bool = False
    awvalid: bool = False
    awaddr: int = 0
    awlen: int = 0
    wvalid: bool = False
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
    _awq: deque = field(default_factory=deque)  # [addr, beats_left]
    _w_next: int = 0
    _bq: deque = field(default_factory=deque)   # cycles at which BVALID rises

    def outputs(self) -> AxiSlaveSignals:
        o = AxiSlaveSignals()
        if self._rq:
            b = self._rq[0]
            if self.cycle >= max(b.ready, self._r_next):
                o.rvalid, o.rid, o.rlast = True, b.rid, b.beats == 1
                if self.data is not None:
                    o.rdata = int.from_bytes(self.data[b.addr:b.addr + self.beat_bytes], "little")
        o.wready = bool(self._awq) and self.cycle >= self._w_next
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
            if b.beats == 0:
                self._rq.popleft()
        if m.arvalid:
            self._rq.append(_RBurst(m.arid, m.araddr, m.arlen + 1, c + t.rd_latency))
        if o.wready and m.wvalid:
            aw = self._awq[0]
            if self.data is not None:
                for k in range(bb):
                    if (m.wstrb >> k) & 1:
                        self.data[aw[0] + k] = (m.wdata >> (8 * k)) & 0xFF
            aw[0] += bb
            aw[1] -= 1
            self._w_next = c + t.wr_gap
            if aw[1] == 0:
                self._awq.popleft()
                self._bq.append(c + t.b_latency)
        if m.awvalid:
            self._awq.append([m.awaddr, m.awlen + 1])
        if o.bvalid and m.bready:
            self._bq.popleft()
        self.cycle += 1
