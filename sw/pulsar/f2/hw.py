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


def bench(cm: CompiledModel, xs: list, ys: list, runs: int, progress=None,
          probes: bool = False):
    """``runs`` inferences cycling over the inputs. Returns the counters of every run
    (lists), the runs whose output differs from the golden model and those with a bad
    STATUS. ``probes`` (stage-14 AFI): also the port probes of every run, per port and
    register, and the start time of every run on the CL's free-running counter."""
    blobs = [input_blob(cm, x) for x in xs]
    cnt = {k: [] for k in S.COUNTERS}
    pr = {"ddr": {k: [] for k in S.PROBE}, "sram": {k: [] for k in S.PROBE}, "run_t": [],
          "sram_qfull": False}
    wrong, bad_status = [], []
    for i in range(runs):
        k = i % len(xs)
        res = yield from infer_blob(cm, blobs[k])
        if probes:
            p = yield from ses.read_probes()
            for port in ("ddr", "sram"):
                for name in S.PROBE:
                    pr[port][name].append(p[port][name])
            pr["run_t"].append(p["run_t"])
            pr["sram_qfull"] |= p["sram_qfull"]
        for name in S.COUNTERS:
            cnt[name].append(res[name])
        if not np.array_equal(res["y"], ys[k]):
            wrong.append(i)
        if not _status_ok(res["status"]):
            bad_status.append(i)
        if progress and (i + 1) % 100 == 0:
            progress(i + 1, runs)
    return {"runs": runs, "inputs": len(xs), "counters": cnt, "wrong_output": wrong,
            "bad_status": bad_status, **({"probes": pr} if probes else {})}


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


def micro_programs2(cfg: PulsarConfig) -> list[Micro]:
    """Second set (after the first F2 session): how the latency of a burst depends on where
    the previous one went, how bursts in flight add up, and long programs that contain
    several refreshes."""
    bb, d = cfg.beat_bytes, MICRO_DATA
    out = []
    for s in range(6, 30):
        out.append(Micro(f"pair{s}", (Load(Buf.W, 0, d, 2, 1, 1 << s),),
                         ((d, bb), (d + (1 << s), bb)), f"two single-row reads {1 << s} bytes apart"))
    for s in (12, 14, 16, 17, 18, 20, 24, 28):
        out.append(Micro(f"back{s}", (Load(Buf.W, 0, d, 1, 1), Load(Buf.W, 1, d + (1 << s), 1, 1),
                                      Load(Buf.W, 2, d, 1, 1)),
                         ((d, bb), (d + (1 << s), bb)),
                         f"read, read {1 << s} bytes away, read the first again"))
    for s in (6, 12, 17, 24):
        for n in (2, 4, 8, 16, 32, 64):
            if s == 24 and n == 64:
                continue                            # would leave the 1 GiB window
            reads = tuple((d + (i << s), bb) for i in range(n))
            out.append(Micro(f"segs{n}_{s}", (Load(Buf.W, 0, d, n, 1, 1 << s),), reads,
                             f"{n} single-row reads {1 << s} bytes apart"))
    k = min(1024, cfg.wbuf_rows)
    for n in (8, 32):
        out.append(Micro(f"loads{n}", tuple(Load(Buf.W, 0, d, 1, k) for _ in range(n)),
                         ((d, k * bb),), f"{n} LOADs of {k} rows: several refreshes inside"))
        out.append(Micro(f"stores{n}", tuple(Store(0, d + (1 << 20), 1, min(k, cfg.acc_rows))
                                             for _ in range(n)), (),
                         f"{n} STOREs of {k} rows: several refreshes inside"))
    return out


def micro_programs3(cfg: PulsarConfig) -> list[Micro]:
    """Third set: what a network does and the first two sets do not - long instruction
    fetch, LOADs into the other scratchpads, reads and writes together, many short
    transfers from different pages of one 128 KiB window."""
    from pulsar.isa.encoding import Nop
    bb, d = cfg.beat_bytes, MICRO_DATA
    pg = lambda i: d + (i % 32) * PAGE                      # noqa: E731
    out = []
    for n in (16, 64, 240):
        out.append(Micro(f"nop{n}", tuple(Nop() for _ in range(n)), (),
                         f"fetch only: {n} instructions"))
    for k in (1, 16, 64):
        out.append(Micro(f"loadA{k}", (Load(Buf.A, 0, d, 1, k),), ((d, k * bb),),
                         f"LOAD of {k} rows into the activation scratchpad"))
        out.append(Micro(f"loadP{k}", (Load(Buf.P, 0, d, 1, k),), ((d, k * 4 * cfg.n),),
                         f"LOAD of {k} parameter rows"))
    for k in (1, 16, 64, 256):
        out.append(Micro(f"ld_st{k}", (Load(Buf.W, 0, d, 1, k), Store(0, d + (1 << 16), 1, k)),
                         ((d, k * bb),), f"LOAD of {k} rows, then STORE of {k} rows elsewhere"))
        out.append(Micro(f"st_ld{k}", (Store(0, d, 1, k), Load(Buf.W, 0, d, 1, k)),
                         ((d, k * bb),), f"STORE of {k} rows, then LOAD of the same rows"))
    for n in (4, 16, 64):
        out.append(Micro(f"multi{n}", tuple(Load(Buf.W, (16 * i) % 512, pg(i), 1, 16) for i in range(n)),
                         tuple((pg(i), 16 * bb) for i in range(min(n, 32))),
                         f"{n} LOADs of 16 rows from different pages of one window"))
        out.append(Micro(f"multis{n}", tuple(Store((16 * i) % 512, pg(i), 1, 16) for i in range(n)), (),
                         f"{n} STOREs of 16 rows to different pages of one window"))
        mix = tuple(Load(Buf.W, (16 * i) % 512, pg(i), 1, 16) if i % 2 == 0
                    else Store((16 * i) % 512, pg(i + 15), 1, 16) for i in range(n))
        out.append(Micro(f"mix{n}", mix, tuple((pg(i), 16 * bb) for i in range(0, min(n, 32), 2)),
                         f"{n} alternating LOADs and STOREs of 16 rows"))
        out.append(Micro(f"segrow{n}", (Load(Buf.W, 0, d, n, 4, 4 * bb),),
                         ((d, n * 4 * bb),), f"one LOAD of {n} adjacent segments of 4 rows"))
    return out


def micro_programs4(cfg: PulsarConfig) -> list[Micro]:
    """Fourth set (after the prefix runs of stage 13 showed where the networks leave the
    model): a LOAD right after a STORE of several segments, as a layer's output is stored
    and read back. Segment count, segment size, alignment to the 64-byte DDR4 beat, the
    distance of the LOAD (the stored bytes or another window) and idle instructions between
    the two are varied."""
    from pulsar.isa.encoding import Nop
    bb, d = cfg.beat_bytes, MICRO_DATA
    far = d + (1 << 20)

    def parts(n, r, s, off):
        tag = f"{n}x{r}s{s}" + (f"o{off}" if off else "")
        span = ((n - 1) * s + r * bb + off + 63) // 64 * 64 // bb     # rows over the stored bytes
        what = f"STORE of {n} segments of {r} rows, {s} bytes apart" + (f", {off} bytes into a beat" if off else "")
        return tag, Store(0, d + off, n, r, s), span, what

    out = []
    shapes = [(1, 40, 0, 0), (2, 10, 192, 0), (4, 10, 192, 0), (6, 10, 192, 0), (12, 10, 192, 0),
              (24, 10, 192, 0), (12, 10, 192, 208), (12, 12, 192, 0), (12, 4, 64, 0), (12, 1, 64, 0),
              (12, 1, 16, 0), (6, 5, 80, 0), (6, 4, 64, 0), (3, 3, 48, 0), (12, 16, 256, 0), (32, 4, 64, 0)]
    for shape in shapes:
        tag, st, span, what = parts(*shape)
        out.append(Micro(f"ss{tag}", (st,), (), what))
        out.append(Micro(f"ssld{tag}", (st, Load(Buf.A, 0, d, 1, span)), ((d, span * bb),),
                         f"{what}, then LOAD of the {span} rows over them"))
    for shape in ((12, 10, 192, 0), (6, 5, 80, 0)):
        tag, st, span, what = parts(*shape)
        out.append(Micro(f"ssfar{tag}", (st, Load(Buf.A, 0, far, 1, span)), ((far, span * bb),),
                         f"{what}, then LOAD of {span} rows from another window"))
        out.append(Micro(f"ldss{tag}", (Load(Buf.A, 0, d, 1, span), st), ((d, span * bb),),
                         f"LOAD of {span} rows, then {what}"))
        for k in (8, 32, 64, 128):
            out.append(Micro(f"ssnop{k}_{tag}", (st, *(Nop() for _ in range(k)), Load(Buf.A, 0, d, 1, span)),
                             ((d, span * bb),), f"{what}, {k} NOPs, then LOAD of the {span} rows over them"))
    for r in (4, 5, 10, 30, 156):
        out.append(Micro(f"st_ldA{r}", (Store(0, d, 1, r), Load(Buf.A, 0, d, 1, r)), ((d, r * bb),),
                         f"STORE of one segment of {r} rows, then LOAD of the same rows"))
    return out


def micro_programs5(cfg: PulsarConfig) -> list[Micro]:
    """Fifth set: data for a model in which reads and writes share the DRAM bus (set 4 showed
    that they do). Write bursts that start off the 64-byte beat, one at a time and in
    numbers; instruction fetch during a long STORE and during a long LOAD; LOADs that start
    off the beat; partial last beats."""
    from pulsar.isa.encoding import Nop
    bb, d = cfg.beat_bytes, MICRO_DATA
    far = d + (1 << 20)
    ld = Load(Buf.A, 0, far, 1, 16)
    reads = ((far, 16 * bb),)
    nops = lambda k: tuple(Nop() for _ in range(k))        # noqa: E731
    out = []
    for off in (0, 16, 32, 48):
        for r in (1, 4, 5, 10, 40):
            out.append(Micro(f"u{off}r{r}", (Store(0, d + off, 1, r), ld), reads,
                             f"STORE of {r} rows {off} bytes into a beat, then LOAD of 16 rows elsewhere"))
    for off in (0, 16):
        for n in (1, 2, 4, 8, 16, 32):
            out.append(Micro(f"un{n}o{off}", (Store(0, d + off, n, 4, 64), ld), reads,
                             f"STORE of {n} segments of 4 rows {off} bytes into a beat, then LOAD elsewhere"))
            out.append(Micro(f"uns{n}o{off}", (Store(0, d + off, n, 4, 64),), (),
                             f"STORE of {n} segments of 4 rows {off} bytes into a beat"))
    for k in (8, 16, 32, 64, 128):
        out.append(Micro(f"stnop{k}", (Store(0, d, 1, 1024), *nops(k)), (),
                         f"STORE of 1024 rows, then {k} NOPs: instruction fetch during the write"))
        out.append(Micro(f"ldnop{k}", (Load(Buf.A, 0, d, 1, 1024), *nops(k)), ((d, 1024 * bb),),
                         f"LOAD of 1024 rows, then {k} NOPs: instruction fetch during the read"))
        out.append(Micro(f"st16nop{k}", (Store(0, d, 1, 16), *nops(k), ld), reads,
                         f"STORE of 16 rows, {k} NOPs, LOAD of 16 rows elsewhere"))
    for off in (16, 32, 48):
        for n in (1, 4, 12):
            out.append(Micro(f"lu{n}o{off}", (Load(Buf.W, 0, d + off, n, 4, 64),),
                             ((d, (n * 64 + 64)),), f"LOAD of {n} segments of 4 rows {off} bytes into a beat"))
    for r in (2, 3, 6, 7, 8, 12, 16):
        out.append(Micro(f"tail{r}", (Store(0, d, 12, r, 256), ld), reads,
                         f"STORE of 12 segments of {r} rows on the beat, then LOAD elsewhere"))
    for n in (4, 16):
        mix = tuple(Load(Buf.W, (16 * i) % 512, d + (i % 32) * PAGE, 1, 16) if i % 2 == 0
                    else Store((16 * i) % 512, d + ((i + 15) % 32) * PAGE + 16, 1, 16) for i in range(n))
        out.append(Micro(f"umix{n}", mix, tuple((d + i * PAGE, 16 * bb) for i in range(0, min(n, 32), 2)),
                         f"{n} alternating LOADs and STOREs of 16 rows, the STOREs 16 bytes into a beat"))
    return out


def micro_gaps(progs: list[Micro], gaps_s, runs: int):
    """Each program ``runs`` times with the host idle for a given time before every START:
    does what the previous run left (open rows) survive the gap? (ADR-0021 A10)"""
    yield from micro_setup(progs)
    out = {}
    for i, m in enumerate(progs):
        out[m.name] = {}
        for g in gaps_s:
            cyc = []
            for _ in range(runs):
                if g:
                    yield ("sleep", g)
                res = yield from ses.run_program(micro_addr(i))
                cyc.append(res["cycles"])
            out[m.name][str(g)] = cyc
    return out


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


def micro(progs: list[Micro], runs: int, progress=None, cycles_only: bool = False):
    """Every micro program ``runs`` times in a row, then the next (so a run starts from the
    state its own previous run left, except the first). Counters of every run."""
    yield from micro_setup(progs)
    out = {}
    for i, m in enumerate(progs):
        names = ["cycles"] if cycles_only else S.COUNTERS
        cnt = {k: [] for k in names}
        bad = 0
        for _ in range(runs):
            res = yield from ses.run_program(micro_addr(i))
            bad += not _status_ok(res["status"])
            for name in names:
                cnt[name].append(res[name])
        out[m.name] = {"what": m.what, "addr": micro_addr(i), "words": [f"{w:032x}" for w in m.words()],
                       "bad_status": bad, "counters": cnt}
        if progress:
            progress(i + 1, len(progs), m.name, min(cnt["cycles"]), max(cnt["cycles"]))
    return out


PREFIX_PROG = 0x0600_0000   # one program slot for prefixes of a network's program


def prefix_program(cm: CompiledModel, k: int) -> Program:
    """The first ``k`` instructions of a compiled network, then END (END waits for the
    queues and both engines, so every prefix is a valid program)."""
    return Program([*list(cm.program)[:k], End()])


def prefixes(cm: CompiledModel, blob: bytes, ks: list[int], runs: int, progress=None):
    """Counters of every prefix in ``ks`` of a loaded network, ``runs`` times in a row each.
    Shows at which instruction the measured cycles leave the model's."""
    yield ("mem_wr", cm.x_buf.addr, blob)
    out = {}
    for n, k in enumerate(ks):
        raw = prefix_program(cm, k).to_bytes()
        yield ("mem_wr", PREFIX_PROG, raw + bytes(-len(raw) % PAGE))
        yield from ses.sync_mem(PREFIX_PROG)
        cnt = {name: [] for name in S.COUNTERS}
        bad = 0
        for _ in range(runs):
            res = yield from ses.run_program(PREFIX_PROG, max_polls=10 ** 6)
            bad += not _status_ok(res["status"])
            for name in S.COUNTERS:
                cnt[name].append(res[name])
        out[str(k)] = {"bad_status": bad, "counters": cnt}
        if progress:
            progress(n + 1, len(ks), f"prefix {k}", min(cnt["cycles"]), max(cnt["cycles"]))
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
