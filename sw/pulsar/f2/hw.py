# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Measurements on the F2 hardware (stage 13, docs/f2-bringup.md steps 5 and 6).

bench   a network run ``runs`` times over a set of inputs: every output compared with the
        golden model, all ten hardware counters of every run kept.
soak    the same for a given time, counters kept as histograms, the constant memory
        (program, weights, parameters) read back and compared every ``check_s`` seconds.
micro   small hand-written programs that isolate one property of the DDR4 behind sh_ddr
        (ADR-0021, assumptions A2-A8): fetch only, single bursts, long bursts, strided
        single-beat reads. Each is run many times; the refresh phase is not controlled, so
        the result is a distribution.

All three are host sequences of pulsar.f2.session requests, so they run on device.Mmio (an
F2 instance), on device.ModelCard and in the RTL simulation of the CL (sim/aws_f2), where
the micro programs' counters equal the cycle model. The model side (``micro_cycles``) gives
the cycles of a micro program for a DDR4 timing and refresh phase.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from pulsar.board.session import constant_regions
from pulsar.compiler.backend import CompiledModel
from pulsar.config import PulsarConfig
from pulsar.isa.encoding import Buf, End, Load, Program, Store, encode
from pulsar.perf.axi_mem import MemTiming

from . import session as ses
from . import spec as S

MICRO_PROG = 0x0400_0000        # micro programs: one 4 KiB page each, from 64 MiB
MICRO_DATA = 0x0800_0000        # their data: 128 MiB .. 640 MiB
PAGE = 4096


# ------------------------------------------------------------------ network runs
def input_blob(cm: CompiledModel, xq: np.ndarray) -> bytes:
    """The bytes ``session.infer`` writes for this input (the padded input tensor)."""
    b = cm.x_buf
    n = b.rows() * cm.cfg.beat_bytes
    return bytes(cm.image_with_input(xq)[b.addr:b.addr + n])


def output_tensor(cm: CompiledModel, raw: bytes) -> np.ndarray:
    """Quantized [H, W, C] output from the bytes of the output buffer."""
    b, n, bb = cm.y_buf, cm.cfg.n, cm.cfg.beat_bytes
    t = np.frombuffer(raw, np.uint8).reshape(-1, bb)[:, :n].astype(np.int8).astype(np.int64)
    t = t.reshape(b.cb, b.hp, b.wp, n)[:, b.pad:b.pad + b.spec.h, b.pad:b.pad + b.spec.w, :]
    return np.concatenate(list(t), axis=-1)[:, :, :b.spec.c]


def _golden_one(job):
    from pulsar.golden.machine import Machine
    cm, xq = job
    return cm.read_tensor(Machine(cm.cfg, cm.image_with_input(xq)).run(
        cm.program, max_insns=10 ** 8).dram)


def golden_outputs(cm: CompiledModel, xs: list, workers: int | None = None) -> list:
    """Golden-model outputs of every input (processes: 0.1 s per MNIST image)."""
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor
    workers = workers or min(len(xs), os.cpu_count() or 1)
    if workers <= 1 or len(xs) < 4:
        return [_golden_one((cm, x)) for x in xs]
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        return list(pool.map(_golden_one, [(cm, x) for x in xs], chunksize=8))


def infer_blob(cm: CompiledModel, blob: bytes):
    """``session.infer`` with the input bytes prepared: counters and the output tensor."""
    yield ("mem_wr", cm.x_buf.addr, blob)
    yield from ses.sync_mem(cm.x_buf.addr)
    res = yield from ses.run_program(cm.prog_addr)
    y = cm.y_buf
    raw = yield from ses.read_mem(y.addr, y.rows() * cm.cfg.beat_bytes)
    res["y"] = output_tensor(cm, raw)
    return res


def _status_ok(st: int) -> bool:
    return st & 0b111 == 0b010          # DONE, no ERROR, not busy


def bench(cm: CompiledModel, xs: list, ys: list, runs: int, progress=None):
    """``runs`` inferences cycling over the inputs. Returns the counters of every run
    (lists), the runs whose output differs from the golden model and those with a bad
    STATUS."""
    blobs = [input_blob(cm, x) for x in xs]
    cnt = {k: [] for k in S.COUNTERS}
    wrong, bad_status = [], []
    for i in range(runs):
        k = i % len(xs)
        res = yield from infer_blob(cm, blobs[k])
        for name in S.COUNTERS:
            cnt[name].append(res[name])
        if not np.array_equal(res["y"], ys[k]):
            wrong.append(i)
        if not _status_ok(res["status"]):
            bad_status.append(i)
        if progress and (i + 1) % 100 == 0:
            progress(i + 1, runs)
    return {"runs": runs, "inputs": len(xs), "counters": cnt, "wrong_output": wrong,
            "bad_status": bad_status}


def verify_constants(cm: CompiledModel, full: bool = False):
    """Constant memory (program, weights, parameters) read back and compared: bytes that
    differ. ``full``: every byte, else the first 4 KiB of each region."""
    diff = 0
    for addr, n in constant_regions(cm):
        n = n if full else min(n, PAGE)
        got = yield from ses.read_mem(addr, n)
        want = bytes(cm.dram.data[addr:addr + n])
        if got != want:
            diff += int(np.count_nonzero(np.frombuffer(got, np.uint8)
                                         != np.frombuffer(want, np.uint8)))
    return diff


def soak(cm: CompiledModel, xs: list, ys: list, seconds: float, bound: int,
         check_s: float = 60.0, clock=time.monotonic, progress=None):
    """Inferences for ``seconds`` of wall time. Counters as histograms; every ``check_s``
    seconds the constant memory is sampled, at the end compared in full."""
    blobs = [input_blob(cm, x) for x in xs]
    hist = {k: Counter() for k in S.COUNTERS}
    runs = wrong = bad_status = above = mem_diff = checks = 0
    first_bad: list = []
    t0 = clock()
    t_check = t_prog = t0
    while True:
        now = clock()
        if now - t0 >= seconds:
            break
        k = runs % len(xs)
        res = yield from infer_blob(cm, blobs[k])
        for name in S.COUNTERS:
            hist[name][res[name]] += 1
        ok_y = np.array_equal(res["y"], ys[k])
        ok_st = _status_ok(res["status"])
        wrong += not ok_y
        bad_status += not ok_st
        above += res["cycles"] > bound
        if not (ok_y and ok_st) and len(first_bad) < 20:
            first_bad.append({"run": runs, "input": k, "status": res["status"],
                              "cycles": res["cycles"], "t_s": round(now - t0, 3)})
        runs += 1
        if now - t_check >= check_s:
            mem_diff += yield from verify_constants(cm)
            checks += 1
            t_check = now
        if progress and now - t_prog >= 30.0:
            c = hist["cycles"]
            progress(now - t0, runs, wrong + bad_status + mem_diff, min(c), max(c))
            t_prog = now
    mem_diff_full = yield from verify_constants(cm, full=True)
    return {"seconds": clock() - t0, "runs": runs, "inputs": len(xs), "wrong_output": wrong,
            "bad_status": bad_status, "above_bound": above, "bound": bound,
            "memory_checks": checks, "memory_bytes_differ": mem_diff,
            "memory_bytes_differ_final_full": mem_diff_full, "first_bad": first_bad,
            "hist": {k: sorted(v.items()) for k, v in hist.items()}}


# ------------------------------------------------------------------ micro programs
@dataclass(frozen=True)
class Micro:
    name: str
    insns: tuple                 # without the END
    reads: tuple = ()            # (address, bytes) the program reads: zeroed by the host
    what: str = ""

    def program(self) -> Program:
        return Program([*self.insns, End()])

    def words(self) -> list[int]:
        return [encode(i) for i in self.program()]


STRIDES = (6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 24)
SEGS = 32


def micro_programs(cfg: PulsarConfig) -> list[Micro]:
    """The microbenchmarks. A row of a scratchpad is one AXI beat of PULSAR's port."""
    bb, d = cfg.beat_bytes, MICRO_DATA
    out = [Micro("end", (), what="fetch only: one read burst of the program")]
    for k in (1, 4, 16, 64, 256, 1024):
        k = min(k, cfg.wbuf_rows)
        out.append(Micro(f"load{k}", (Load(Buf.W, 0, d, 1, k),), ((d, k * bb),),
                         f"one LOAD of {k} rows: read latency (A2), bandwidth (A7)"))
    for k in (1, 4, 16, 64, 256, 1024):
        k = min(k, cfg.acc_rows)
        out.append(Micro(f"store{k}", (Store(0, d, 1, k),), (),
                         f"one STORE of {k} rows: write response (A3), bandwidth (A7)"))
    for s in STRIDES:
        reads = tuple((d + (i << s), bb) for i in range(SEGS))
        out.append(Micro(f"stride{s}", (Load(Buf.W, 0, d, SEGS, 1, 1 << s),), reads,
                         f"{SEGS} single-row reads {1 << s} bytes apart: row miss (A4), "
                         "page window (A5)"))
    seen, uniq = set(), []
    for m in out:
        if m.name not in seen:
            seen.add(m.name)
            uniq.append(m)
    return uniq


def micro_addr(index: int) -> int:
    return MICRO_PROG + index * PAGE


def micro_setup(progs: list[Micro]):
    """Programs into their pages (the rest of each page zero) and the data they read."""
    for i, m in enumerate(progs):
        raw = m.program().to_bytes()
        yield ("mem_wr", micro_addr(i), raw + bytes(PAGE - len(raw)))
    done = set()
    for m in progs:
        for addr, n in m.reads:
            lo, hi = addr & ~63, (addr + n + 63) & ~63
            if (lo, hi) not in done:
                done.add((lo, hi))
                yield ("mem_wr", lo, bytes(hi - lo))
    yield from ses.sync_mem(MICRO_PROG)


def micro(progs: list[Micro], runs: int, progress=None):
    """Every micro program ``runs`` times in a row, then the next (so a run starts from the
    state its own previous run left, except the first). Counters of every run."""
    yield from micro_setup(progs)
    out = {}
    for i, m in enumerate(progs):
        cnt = {k: [] for k in S.COUNTERS}
        bad = 0
        for _ in range(runs):
            res = yield from ses.run_program(micro_addr(i))
            bad += not _status_ok(res["status"])
            for name in S.COUNTERS:
                cnt[name].append(res[name])
        out[m.name] = {"what": m.what, "addr": micro_addr(i), "words": [f"{w:032x}" for w in m.words()],
                       "bad_status": bad, "counters": cnt}
        if progress:
            progress(i + 1, len(progs), m.name, min(cnt["cycles"]), max(cnt["cycles"]))
    return out


def micro_interleaved(progs: list[Micro], rounds: int):
    """The programs one after another, ``rounds`` times: a run starts from the state another
    program left. Compared with ``micro`` this shows whether the state at START matters
    (ADR-0021 A10)."""
    yield from micro_setup(progs)
    cyc = {m.name: [] for m in progs}
    for _ in range(rounds):
        for i, m in enumerate(progs):
            res = yield from ses.run_program(micro_addr(i))
            cyc[m.name].append(res["cycles"])
    return cyc


# ------------------------------------------------------------------ model side
def micro_counters(spec: S.F2Spec, m: Micro, index: int, timing: MemTiming | None = None,
                   phase: int = 0) -> dict:
    """Counters of a micro program under the cycle model, started ``phase`` cycles into the
    refresh period from an idle path."""
    from pulsar.perf.cyclesim import simulate
    t = timing or spec.mem
    if t.t_refi:
        t = replace(t, refresh_phase=(t.refresh_phase + phase) % t.t_refi)
    return dict(simulate(m.words(), spec.cfg, spec.path(t), micro_addr(index)).counters)


def micro_cycles(spec: S.F2Spec, m: Micro, index: int, timing: MemTiming | None = None,
                 phases=(0,)) -> list[int]:
    return [micro_counters(spec, m, index, timing, p)["cycles"] for p in phases]


def summary(cycles) -> dict:
    """Distribution of a list (or histogram items) of cycle counts."""
    if cycles and isinstance(cycles[0], (list, tuple)):
        vals = np.repeat([v for v, _ in cycles], [c for _, c in cycles])
    else:
        vals = np.asarray(cycles)
    q = np.percentile(vals, [50, 90, 99, 99.9])
    return {"runs": int(vals.size), "min": int(vals.min()), "max": int(vals.max()),
            "mean": float(vals.mean()), "p50": float(q[0]), "p90": float(q[1]),
            "p99": float(q[2]), "p99_9": float(q[3]),
            "hist": [[int(v), int(c)] for v, c in sorted(Counter(vals.tolist()).items())]}
