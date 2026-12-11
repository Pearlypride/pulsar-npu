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
  * Controller with data FIFOs (``cmd_refresh``, the DDR4 controller of the AWS F2 shell as
    measured in stage 13): a refresh holds back the *commands* to the DRAM, not the AXI
    beats. Read data whose command was issued before the refresh keeps flowing during it; W
    beats are accepted during it and the write response waits. Every R beat has its own
    command: beat k of a burst accepted at edge c is commanded at c + rd_cmd + k * rd_gap or
    later (commands are issued in order; one that falls into a refresh window waits for its
    end) and is valid rd_latency - rd_cmd cycles after its command. A row miss adds
    ``row_miss`` to the burst's data and holds the next command back by ``miss_serial``.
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
    # Controller with data FIFOs (see the module docstring); all off = the model above.
    cmd_refresh: bool = False  # refresh holds back DRAM commands, not AXI beats
    rd_cmd: int = 0            # cycles from AR acceptance to the first DRAM command
    miss_serial: int = 0       # a row miss holds the next command back by this many cycles
    # Shared command path (stage 14, with cmd_refresh; wr_full = wr_part = 0: off, writes do
    # not delay reads). Every W beat is one memory word and one command to the controller,
    # taken in the order of acceptance, wr_cmd cycles after the beat at the earliest. The
    # controller has wr_groups command machines (the DDR4 bank groups); a word belongs to
    # machine (word index) % wr_groups, which it keeps busy for wr_full cycles, or wr_part
    # when not all its strobes are set (an ECC memory cannot mask bytes: the word is read,
    # merged and written back). A machine holds the word it works on and wr_gq more; a
    # word for a full machine waits and holds every later command behind it. A read is
    # commanded after the writes accepted before it have been taken by their machines and
    # its own machine is free. Write data is accepted and answered as before while at most
    # wq_depth words wait to be taken (0: no limit).
    wr_full: int = 0
    wr_part: int = 0
    wr_cmd: int = 0
    wq_depth: int = 0
    wr_groups: int = 1
    wr_gq: int = 0

    def __post_init__(self) -> None:
        if min(self.rd_latency, self.rd_gap, self.wr_gap, self.b_latency) < 1:
            raise ValueError("all timing parameters must be >= 1")
        if self.t_refi and not 0 < self.t_rfc < self.t_refi:
            raise ValueError("need 0 < t_rfc < t_refi")
        if not 0 <= self.rd_cmd <= self.rd_latency:
            raise ValueError("need 0 <= rd_cmd <= rd_latency")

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
    times: deque | None = None  # cmd_refresh: first valid cycle of every remaining beat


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
    _cmd_free: int = 0                          # cmd_refresh: first cycle of the next read command
    _wq: deque = field(default_factory=deque)   # shared path: cycle every word is taken
    _wends: dict = field(default_factory=dict)  # shared path: machine -> ends of its last words
    _hol: int = 0                               # shared path: cycle the last word was taken

    def _miss(self, addr: int) -> int:
        t = self.timing
        if not t.row_miss:
            return 0
        row = addr >> t.row_bits
        bank = row % t.banks
        miss = t.all_miss or self._open.get(bank) != row
        self._open[bank] = row
        return t.row_miss if miss else 0

    def _after_refresh(self, cmd: int) -> int:
        """The cycle a DRAM command wanted at ``cmd`` is issued (cmd_refresh)."""
        t = self.timing
        if not t.t_refi:
            return cmd
        ph = (cmd + t.refresh_phase) % t.t_refi
        return cmd + t.t_rfc - ph if ph < t.t_rfc else cmd

    def _read_times(self, c: int, addr: int, beats: int) -> deque:
        """First valid cycle of every beat of a read burst accepted at edge ``c``."""
        t = self.timing
        cmd = max(c + t.rd_cmd, self._cmd_free)
        if t.wr_full or t.wr_part:
            q = self._wends.get((addr // self.beat_bytes) % t.wr_groups)
            cmd = max(cmd, self._hol, q[-1] if q else 0)
        miss = self._miss(addr)
        lat = t.rd_latency - t.rd_cmd + miss
        out = deque()
        for _ in range(beats):
            cmd = self._after_refresh(cmd)
            out.append(cmd + lat)
            cmd += t.rd_gap
        self._cmd_free = cmd + (t.miss_serial if miss else 0)
        return out

    def outputs(self) -> AxiSlaveSignals:
        o = AxiSlaveSignals()
        fifo = self.timing.cmd_refresh
        refresh = self.timing.refreshing(self.cycle) and not fifo
        if self._rq and not refresh:
            b = self._rq[0]
            if self.cycle >= max(b.times[0] if fifo else b.ready, self._r_next):
                o.rvalid, o.rid, o.rlast = True, b.rid, b.beats == 1
                if self.data is not None:
                    o.rdata = int.from_bytes(self.data[b.addr:b.addr + self.beat_bytes], "little")
        o.wready = bool(self._awq) and self.cycle >= self._w_next and not refresh
        if o.wready and self.timing.wq_depth:
            o.wready = sum(s > self.cycle for s in self._wq) < self.timing.wq_depth
        o.bvalid = bool(self._bq) and self.cycle >= self._bq[0]
        return o

    def edge(self, m: AxiMasterSignals) -> None:
        o = self.outputs()
        c, t, bb = self.cycle, self.timing, self.beat_bytes
        if o.rvalid and m.rready:
            b = self._rq[0]
            b.addr += bb
            b.beats -= 1
            if b.times is not None:
                b.times.popleft()
            self._r_next = c + t.rd_gap
            self.beats += 1
            if b.beats == 0:
                self._rq.popleft()
        if m.arvalid and t.cmd_refresh:
            times = self._read_times(c, m.araddr, m.arlen + 1)
            self._rq.append(_RBurst(m.arid, m.araddr, m.arlen + 1, times[0], times))
        elif m.arvalid:
            self._rq.append(_RBurst(m.arid, m.araddr, m.arlen + 1,
                                    c + t.rd_latency + self._miss(m.araddr)))
        if o.wready and m.wvalid:
            aw = self._awq[0]
            if self.data is not None:
                for k in range(bb):
                    if (m.wstrb >> k) & 1:
                        self.data[aw[0] + k] = (m.wdata >> (8 * k)) & 0xFF
            if t.wr_full or t.wr_part:          # shared path: the word's command
                part = m.wstrb != (1 << bb) - 1
                q = self._wends.setdefault((aw[0] // bb) % t.wr_groups,
                                           deque(maxlen=t.wr_gq + 1))
                take = max(c + t.wr_cmd, self._hol, q[0] if len(q) == q.maxlen else 0)
                take = self._hol = self._after_refresh(take)
                q.append(max(take, q[-1] if q else 0) + (t.wr_part if part else t.wr_full))
                while self._wq and self._wq[0] <= c:
                    self._wq.popleft()
                self._wq.append(take)
            aw[0] += bb
            aw[1] -= 1
            self._w_next = c + t.wr_gap
            self.beats += 1
            if aw[1] == 0:
                self._awq.popleft()
                # cmd_refresh: the write command waits for the end of a refresh
                done = self._after_refresh(c) if t.cmd_refresh else c
                self._bq.append(done + t.b_latency + aw[2])
        if m.awvalid:
            miss = self._miss(m.awaddr)        # the write opens its row either way
            # cmd_refresh: the response comes when the data is queued, before the DRAM
            # write, so it does not wait for the row
            self._awq.append([m.awaddr, m.awlen + 1, 0 if t.cmd_refresh else miss])
        if o.bvalid and m.bready:
            self._bq.popleft()
        self.cycle += 1
