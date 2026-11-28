# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Backend of the Lab's "Chip 3D" tab (stage 7b): the cycle-exact model of PULSAR
(pulsar.perf.cyclesim, = RTL to the cycle) runs a stream of inferences and reports what
every block does, cycle by cycle or in windows of `res` cycles.

Per sample (one cycle, or `res` cycles summed):
  row      array rows entering the N x N array (PE (r, c) sees row t at t + r + c)
  act      ... of which go to post-processing directly (ACT flag)
  wbeat    weight preload beats (WBUF -> array)
  actinj   ACT rows injected from ACC into post-processing
  pool     POOL result rows
  poolrd   ABUF rows read by POOL (one per window tap)
  acc      ACC write-back rows          accrd  ACC reads of accumulating rows (also when ACT)
  ppout    post-processing output rows (-> OBUF)
  obre     OBUF reads for STORE         dmar / dmaw / fetch   DMA R / W beats, fetch beats
  dmarw / dmara / dmarp  DMA R beats into WBUF / ABUF / PBUF (and LUT)
  ar / aw  bursts issued                busy   DMA busy cycles    refresh  DRAM refresh cycles
  out      DMA bursts in flight (max)   inflight  rows in array / write-back (max)
Events: instructions dispatched (index, opcode), ring semaphores (d2c / c2d per SYNC
channel: tiles loaded-not-taken = real occupancy of the W / A / O rings), first-beat
latency of every read burst, image start / end with its latency (arrival -> done).
Energy per block per sample from the activity estimate of ADR-0014 (an ESTIMATE, not a
measurement and not a temperature): array, WBUF, ABUF, ACC, OBUF, scratchpad writes,
DRAM; optimistic and pessimistic cases.
Every count is a sum of the model's own per-cycle signals, so the totals equal the
model's counters (sw/tests/test_chipsim.py).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ..config import PulsarConfig
from ..isa.encoding import Op
from ..perf import energy
from ..perf.axi_mem import KV260_DDR, MemTiming
from ..perf.cyclesim import Probe, simulate

FLAGS = ("row", "act", "wbeat", "actinj", "pool", "poolrd", "acc", "accrd", "ppin", "ppout", "obre",
         "dmar", "dmarw", "dmara", "dmarp", "dmaw", "fetch", "ar", "aw", "b", "busy", "refresh")
MAXES = ("out", "inflight")
BLOCKS = ("array", "wbuf", "abuf", "acc", "obuf", "spad_dma", "dram")
OPS = {int(o): o.name for o in Op}


@dataclass(frozen=True)
class ChipConfig:
    key: str
    label: str
    clock_mhz: float
    note: str


CONFIGS = {
    "kv260": ChipConfig("kv260", "N = 16 · KV260 (DDR4 model)", 250.0,
                        "assumed 250 MHz; DDR4 timing of ADR-0012 (assumptions)"),
    "qmtech_a": ChipConfig("qmtech_a", "N = 8 · QMTECH phase A (BRAM)", 50.0,
                           "50 MHz board clock; block-RAM memory"),
    "qmtech_b": ChipConfig("qmtech_b", "N = 8 · QMTECH phase B (DDR3, exact LiteDRAM)", 50.0,
                           "frozen board (ADR-0018); exact LiteDRAM model, slow (~75 µs per cycle)"),
}
FUTURE = [{"key": "f2", "label": "F2 · VU47P (stage 8)", "disabled": True}]


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


@lru_cache(maxsize=8)
def compiled(config: str, net: str):
    """(CompiledModel, MemTiming or None for LiteDRAM, guaranteed bound in cycles)."""
    from ..board import session as s
    from ..compiler.backend import compile_network
    netw = s.board_network(net, _root())
    if config == "kv260":
        cm = compile_network(netw, PulsarConfig())
        return cm, KV260_DDR, None
    spec = s.QMTECH_A if config == "qmtech_a" else s.QMTECH_B
    cm = s.compile_for(spec, netw)
    return cm, spec.mem, None


@lru_cache(maxsize=8)
def bound_cycles(config: str, net: str) -> int:
    from ..compiler.predict import predict
    cm, timing, _ = compiled(config, net)
    return predict(cm, timing.wcet() if timing.t_refi else timing).total_cycles


@lru_cache(maxsize=8)
def read_latency_bound(config: str, net: str) -> int:
    """Worst first-beat latency of a read burst (AR -> first R beat, queueing behind
    earlier bursts included) in a run of the bound's memory timing: the line drawn on
    the read-latency histogram. (A single burst alone takes less; in-order DRAM makes a
    burst wait for the beats of the bursts before it.)"""
    from ..perf.axi_mem import QMTECH_DDR3
    cm, timing, _ = compiled(config, net)
    t = QMTECH_DDR3 if config == "qmtech_b" else timing
    w = t.wcet() if t.t_refi else t
    worst = [0]

    def emit(ch):
        worst[0] = max([worst[0]] + [x[1] for x in ch["rdlat"]])
    run_image(cm, w, Recorder(cm.cfg, emit, res=4096, chunk=64))
    return worst[0]


def _energy_pj(cfg: PulsarConfig, c: dict, case: str) -> dict:
    """Activity energy of one sample per block: exactly the terms of
    pulsar.perf.energy.estimate (ADR-0014), split by block (pJ). As there, instruction
    fetch is not counted and DRAM is off chip (no FPGA factor)."""
    k = energy.CASES[case]
    n, bb = cfg.n, cfg.beat_bytes
    sram = k["sram_pj_per_64b"] * k["fpga"] / 8          # pJ per on-chip byte
    return {
        "array": k["fpga"] * energy.MAC_PJ * n * n * c["row"],
        "wbuf": sram * n * c["wbeat"],
        "abuf": sram * n * (c["row"] + c["poolrd"]),
        "acc": sram * 4 * n * (c["acc"] + c["accrd"] + c["actinj"]),
        "obuf": sram * n * (c["ppout"] + c["obre"]),
        "spad_dma": sram * n * c["dmar"],
        "dram": k["dram_pj_per_64b"] / 8 * bb * (c["dmar"] + c["dmaw"]),
    }


class Recorder(Probe):
    """Aggregates the model's per-cycle signals into samples of `res` cycles and chunks
    of `chunk` samples; calls emit(chunk_dict) for each chunk."""

    def __init__(self, cfg: PulsarConfig, emit, res: int = 1, chunk: int = 256, t0: int = 0,
                 image: int = 0, cancel: threading.Event | None = None, res_ref=None):
        self.cfg, self.emit, self.res, self.chunk = cfg, emit, max(1, res), chunk
        self.res_ref = res_ref                   # callable: new res, applied at chunk boundaries
        self.t0, self.image, self.cancel = t0, image, cancel
        self.totals = dict.fromkeys(FLAGS, 0)
        self.totals["insn"] = 0
        self.energy = {case: dict.fromkeys(BLOCKS, 0.0) for case in energy.CASES}
        self._new_chunk(t0)
        self._acc = None
        self._ar = {0: [], 1: []}                # outstanding read bursts per id: [t, beats left, seen]
        self._sem = None

    def _new_chunk(self, t: int) -> None:
        self.cur = {"t0": t, "res": self.res, "image": self.image,
                    **{f: [] for f in FLAGS}, **{m: [] for m in MAXES},
                    "insn": [], "sem": [], "rdlat": [], "energy": {c: dict.fromkeys(BLOCKS, 0.0)
                                                               for c in energy.CASES}}

    def _flush_sample(self) -> None:
        a = self._acc
        for f in FLAGS:
            self.cur[f].append(a[f])
        for m in MAXES:
            self.cur[m].append(a[m])
        for case in energy.CASES:
            e = _energy_pj(self.cfg, a, case)
            for b, v in e.items():
                self.cur["energy"][case][b] += v
                self.energy[case][b] += v
        self._acc = None
        if len(self.cur["row"]) >= self.chunk:
            self.flush()

    def flush(self) -> None:
        if self._acc is not None:
            self._n = 0
            self._flush_sample()
        if self.cur["row"]:
            self.cur["n"] = len(self.cur["row"])
            self.emit(self.cur)
            nxt = self.cur["t0"] + self.cur["n"] * self.res
            if self.res_ref is not None:
                self.res = max(1, int(self.res_ref()))
            self._new_chunk(nxt)

    def cycle(self, t: int, s: dict) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise _Cancelled
        g = self.t0 + t
        if self._acc is None:
            self._acc = dict.fromkeys(FLAGS, 0)
            self._acc.update(dict.fromkeys(MAXES, 0))
        a = self._acc
        mem = s["mem"]
        refresh = (mem.timing.refreshing(mem.cycle) if hasattr(mem, "timing")
                   else (mem.rf != 0 or mem.mx == 2))
        vals = (s["row_in"], s["act_row"], s["w_beat"], s["act_inj"], s["pool_in"], s["pool_rd"],
                s["acc_we"], s["acc_rmw"], s["pp_in"], s["pp_out"], s["ob_re"], s["dma_r"],
                s["dma_r"] and s["dma_buf"] == 0, s["dma_r"] and s["dma_buf"] == 1,
                s["dma_r"] and s["dma_buf"] not in (0, 1),
                s["dma_w"], s["fetch_r"], s["ar"], s["aw"], s["b"], s["dma_busy"], refresh)
        for f, v in zip(FLAGS, vals):
            if v:
                a[f] += 1
                self.totals[f] += 1
        a["out"] = max(a["out"], s["out"])
        a["inflight"] = max(a["inflight"], s["inflight"])
        off = (g - self.cur["t0"])
        if s["insn"]:
            self.totals["insn"] += 1
            self.cur["insn"].append([off, s["insn_idx"], OPS.get(s["op"], "?")])
        sem = s["d2c"] + s["c2d"]
        if sem != self._sem:
            self._sem = sem
            self.cur["sem"].append([off, *sem])
        # read-burst first-beat latency, in order per id (AR handshake -> first R beat)
        if s["ar"]:
            self._ar[s["ar_id"]].append([g, s["ar_len"], False])
        for rid, beat in ((0, s["dma_r"]), (1, s["fetch_r"])):
            if beat and self._ar[rid]:
                q = self._ar[rid][0]
                if not q[2]:
                    q[2] = True
                    self.cur["rdlat"].append([off, g - q[0], rid])
                q[1] -= 1
                if q[1] == 0:
                    self._ar[rid].pop(0)
        self._n = getattr(self, "_n", 0) + 1
        if self._n >= self.res:
            self._n = 0
            self._flush_sample()


class _Cancelled(Exception):
    pass


def run_image(cm, timing, rec: Recorder):
    """One inference of the compiled model with a recorder attached."""
    res = simulate(cm.words, cm.cfg, timing, cm.prog_addr, probe=rec)
    rec.flush()
    return res


@dataclass
class StreamParams:
    config: str = "kv260"
    net: str = "mnist"
    rate: float = 1000.0          # images per second (simulated time)
    images: int = 20
    res: int = 1
    chunk: int = 256


@dataclass
class Stream:
    """A stream of inferences: image k arrives at k / rate; it starts when PULSAR is free
    (queueing), with the DRAM refresh phase given by its start cycle. Pushes messages
    through send(dict); blocks while the client has no credit (flow control)."""
    p: StreamParams
    send: object
    cancel: threading.Event = field(default_factory=threading.Event)
    credit: threading.Semaphore = field(default_factory=lambda: threading.Semaphore(0))
    res_override: list = field(default_factory=list)

    def run(self) -> None:
        from ..perf.litedram import T_REFI, idle_at
        try:
            cm, timing, _ = compiled(self.p.config, self.p.net)
            cc = CONFIGS[self.p.config]
            hz = cc.clock_mhz * 1e6
            self.send({"type": "chip_start", "config": self.p.config, "label": cc.label,
                       "note": cc.note, "net": self.p.net, "n": cm.cfg.n, "clock_mhz": cc.clock_mhz,
                       "beat_bytes": cm.cfg.beat_bytes, "rate": self.p.rate, "images": self.p.images,
                       "bound_cycles": bound_cycles(self.p.config, self.p.net),
                       "burst_bound": None,      # chip_bound, computed alongside (slow for ResNet-18)
                       "blocks": BLOCKS, "flags": FLAGS,
                       "buffers": {"wbuf_rows": cm.cfg.wbuf_rows, "abuf_rows": cm.cfg.abuf_rows,
                                   "acc_rows": cm.cfg.acc_rows}})
            def bound_job():
                try:
                    self.send({"type": "chip_bound",
                               "burst_bound": read_latency_bound(self.p.config, self.p.net)})
                except Exception as e:  # noqa: BLE001 - shown on the page
                    self.send({"type": "chip_error", "error": f"read-latency bound: {e}"})
            threading.Thread(target=bound_job, daemon=True).start()
            free_at = 0
            for k in range(self.p.images):
                arrival = int(round(k / self.p.rate * hz))
                start = max(arrival, free_at)
                if start > free_at:                            # idle gap, no activity
                    self.send({"type": "chip_idle", "from": free_at, "to": start})
                if timing is None or self.p.config == "qmtech_b":
                    t = idle_at((2 * start) % T_REFI)
                else:
                    from dataclasses import replace
                    t = replace(timing, refresh_phase=start % timing.t_refi) if timing.t_refi else timing
                rec = Recorder(cm.cfg, self._emit, res=self._res(), chunk=self.p.chunk, t0=start,
                               image=k, cancel=self.cancel, res_ref=self._res)
                self.send({"type": "chip_image", "image": k, "arrival": arrival, "start": start})
                r = run_image(cm, t, rec)
                end = start + r.counters["cycles"]
                free_at = end
                self.send({"type": "chip_image_done", "image": k, "arrival": arrival, "start": start,
                           "end": end, "latency": end - arrival, "service": r.counters["cycles"],
                           "counters": dict(r.counters), "mem_beats": r.mem_beats,
                           "totals": rec.totals, "energy_pj": rec.energy})
            self.send({"type": "chip_done"})
        except _Cancelled:
            pass
        except Exception as e:  # report to the page
            self.send({"type": "chip_error", "error": f"{type(e).__name__}: {e}"})

    def _res(self) -> int:
        return self.res_override[-1] if self.res_override else self.p.res

    def _emit(self, chunk: dict) -> None:
        while not self.credit.acquire(timeout=0.5):
            if self.cancel.is_set():
                raise _Cancelled
        self.send({"type": "chip_chunk", **chunk})
