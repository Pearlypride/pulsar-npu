# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Cycle-exact timing model of ``rtl/top/pulsar_top.sv`` (ADR-0011).

PULSAR has no data-dependent timing, so the control state machines alone determine
when every instruction starts and finishes. This module mirrors them register by
register — fetch + prefetch buffer, read arbiter (fetch priority, locked while an
address waits for ARREADY), DMA queue
executor, DMA engine, semaphores, compute front / slot / A-sequencer, array latency
(2N-1), write-back, post-processing pipeline (5) — together with the deterministic
memory model of ``pulsar.perf.axi_mem`` (or the cycle-exact LiteDRAM model of
``pulsar.perf.litedram`` for the phase-B board). Each simulated cycle first evaluates every
combinational signal from the current registers, then updates all registers at once,
exactly like the RTL.

Contract: for any program and memory timing, ``simulate(...).counters`` equals the
CSR performance counters of the RTL after the same run, and the queue-pop traces are
identical (checked by sim/top/test_top.py).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from ..config import PulsarConfig
from ..isa.encoding import Op, Sub, decode
from .axi_mem import AxiMasterSignals, DetAxiMem, MemTiming
from .litedram import LiteDramAxi, LiteDramState
from .tfm import vec_cycles

COUNTERS = ["cycles", "array_rows", "array_wait_data", "array_wait_drain", "array_starve",
            "dma_busy", "dma_wait_sync", "insns", "prologue", "array_wait_data_steady"]

# Must match the RTL parameters of pulsar_fetch / pulsar_top / pulsar_dma / pulsar_postproc.
FETCH_BURST, PF_DEPTH, QDEPTH, MAX_BURST, PP_LATENCY = 8, 32, 8, 32, 6


def _f(word: int, lsb: int, width: int) -> int:
    return (word >> lsb) & ((1 << width) - 1)


@dataclass
class SimResult:
    counters: dict
    dma_pops: list = field(default_factory=list)  # (busy cycle, insn index) leaving DMA queue
    cmp_pops: list = field(default_factory=list)  # (busy cycle, insn index) leaving compute queue

    mem_beats: int = 0                             # AXI data beats moved (R + W)
    mem: object = None                             # memory model after the run (a copy)

    @property
    def cycles(self) -> int:
        return self.counters["cycles"]

    @property
    def ddr_utilization(self) -> float:
        """Fraction of cycles in which the AXI data port moved a beat (R + W share one
        port's worth of bandwidth in this model)."""
        return self.mem_beats / self.cycles if self.cycles else 0.0


class Probe:
    """Per-cycle observer of simulate() (the Lab's chip view, pulsar.lab.chipsim).
    ``cycle(t, s)`` is called once per cycle with this cycle's signals (a dict, see
    simulate); it must not change anything. Costs one call per cycle when given."""

    def cycle(self, t: int, s: dict) -> None:  # pragma: no cover - interface
        pass


def simulate(words: list[int], cfg: PulsarConfig,
             timing,
             prog_addr: int = 0, max_cycles: int = 100_000_000,
             probe: Probe | None = None, tfm: dict | None = None,
             whatif: dict | None = None) -> SimResult:
    """Run a program (list of 128-bit instruction words, at ``prog_addr``). ``timing``:
    a MemTiming (pulsar.perf.axi_mem), the initial state of the LiteDRAM controller
    of the phase-B board (pulsar.perf.litedram), or a memory model with outputs() /
    edge() / copy() such as pulsar.perf.f2.F2Path (models are copied, not changed).
    ``tfm`` (builds with the transformer unit): the host registers "token" and "pos" and
    the shape "d", "heads", "hd", "ctx" a CFG of an earlier run left (a CFG in this
    program updates the dictionary).
    ``whatif`` (ADR-0032, estimates of hardware that does not exist; None = the RTL as it
    is): "burst" = beats of a weight burst (N in the RTL: one weight row per beat),
    "cb" = False drops the two cycles a codebook / affine tile spends before its burst,
    "argmax_lanes" / "kv_wide": see pulsar.perf.tfm.vec_cycles."""
    tfm = tfm if tfm is not None else {}
    whatif = whatif or {}
    nb = nb_q = whatif.get("burst", cfg.n)      # beats of a weight burst (of the head, of the running one)
    wi_cb = whatif.get("cb", cfg.cb_load_cycles > 0)
    n, bb = cfg.n, cfg.beat_bytes
    beats_per_insn = max(1, 128 // cfg.axi_w)  # AXI beats per instruction (port <= 128 bit)
    ipb = max(1, cfg.axi_w // 128)            # instructions per beat (wider port)
    p_beats = cfg.p_row_beats
    if isinstance(timing, LiteDramAxi):
        mem = timing.copy()
    elif isinstance(timing, LiteDramState):
        mem = LiteDramAxi(timing, bb)
    elif hasattr(timing, "edge"):            # another memory model (e.g. perf.f2.F2Path)
        mem = timing.copy()
    else:
        mem = DetAxiMem(timing, bb)
    cnt = {k: 0 for k in COUNTERS}
    res = SimResult(cnt)

    def insn_at(addr: int) -> tuple[int, int]:
        k = (addr - prog_addr) // 16
        return (words[k] if 0 <= k < len(words) else 0), k

    # fetch
    run, end, out = True, False, False
    arb_lock, arb_sel = False, False         # pulsar_axi_rd_arb
    pc, beat, k_burst, got, burst_addr = prog_addr, 0, 0, 0, prog_addr
    left = 0                                 # instructions still in the unpack register
    pf: deque = deque()                      # (word, index)
    # queues and semaphores
    dmaq: deque = deque()
    cmpq: deque = deque()
    d2c, c2d = [0] * 4, [0] * 4
    # DMA queue executor and engine
    dq = "IDLE"
    ds, ag = "IDLE", "SEG"
    d_store, d_buf = False, 0
    d_segleft = d_segrows = d_stride = d_seg_addr = d_cur = 0
    d_beats_left = d_out = d_rd_left = d_wcnt = 0
    d_rd_pend, d_fifo = False, 0
    d_wl: deque = deque()
    max_out = cfg.dma_outstanding
    # compute
    front, prm_next, prm_k, beat_w, act_i = "IDLE", "IDLE", 0, 0, 0
    vec_left = 0
    slot = None
    as_busy, as_act, as_x, as_y, as_mx, as_my = False, False, 0, 0, 0, 0
    inflight = act_inflight = 0
    arr_pipe: deque = deque([None] * (2 * n))   # act flag of rows on their way to WB0
    # Weight decoder (ADR-0024): a burst lands wdec_latency cycles after its last beat.
    wdec = cfg.wdec_latency
    land_pipe: deque = deque([False] * wdec)
    # Probe only (no effect on timing): accumulate flag of the same rows, and of WB1.
    arr_acc: deque = deque([False] * (2 * n))
    as_acc = wb1_acc = False
    wb1 = None
    pp_pipe: deque = deque([None] * PP_LATENCY)  # group index of the value in each stage
    groups = n // cfg.rq_lanes if cfg.rq_lanes else 1
    rq_q = 0                                     # rows waiting in the requantization FIFO
    e_busy, e_g = False, 0
    seen_row = False
    pl_i = pl_j = pl_x = pl_y = 0              # POOL window walk
    pl_pipe: deque = deque([None] * 2)         # POOL result rows: act flag, 2 cycles to WB0

    while run:
        if cnt["cycles"] > max_cycles:
            raise RuntimeError("timing model did not finish (deadlock?)")
        mo = mem.outputs()

        # ============================ combinational ============================
        # fetch
        k_next = min(FETCH_BURST, (4096 - pc % 4096) >> 4)
        f_arvalid = run and not end and not out and len(pf) + FETCH_BURST <= PF_DEPTH
        f_rfire = mo.rvalid and mo.rid == 1 and out and left == 0
        insn_done = (f_rfire or left > 0) if ipb > 1 else (f_rfire and beat == beats_per_insn - 1)
        pf_push = insn_done and not end
        head = pf[0] if pf else None
        head_ok = run and not end and head is not None
        h_op = head[0] & 0xF if head else 0
        h_q = _f(head[0], 4, 1) if head else 0
        to_dma = h_op in (Op.LOAD, Op.STORE) or (h_op == Op.SYNC and not h_q)
        to_cmp = h_op in (Op.GEMM, Op.CONV, Op.ACT, Op.POOL, Op.VEC) or (h_op == Op.SYNC and h_q)
        known = to_dma or to_cmp or h_op in (Op.NOP, Op.END)
        if head_ok and not known:
            raise RuntimeError(f"unknown opcode at instruction {head[1]}")
        dispatch = (head_ok and known and h_op != Op.END
                    and not (to_dma and len(dmaq) >= QDEPTH)
                    and not (to_cmp and len(cmpq) >= QDEPTH))
        pf_flush = head_ok and h_op == Op.END

        # DMA queue executor
        dq_valid = bool(dmaq)
        dw = dmaq[0][0] if dq_valid else 0
        dop = dw & 0xF
        d_xfer = dop in (Op.LOAD, Op.STORE)
        d_sync = dop == Op.SYNC
        d_wait, d_sig, d_chan = _f(dw, 5, 1), _f(dw, 6, 1), _f(dw, 8, 2)
        d_idx = _f(dw, 120, 2) if d_xfer else 0
        c2d_nz = c2d[d_chan] > 0
        dma_busy = ds != "IDLE"
        sync_go = dq == "IDLE" and dq_valid and d_sync and (not d_wait or c2d_nz)
        dq_pop = (sync_go or (dq == "RUN" and not dma_busy)
                  or (dq == "IDLE" and dq_valid and not d_xfer and not d_sync))
        c2d_dec = sync_go and d_wait
        d2c_inc = sync_go and d_sig
        dq_idle = dq == "IDLE" and not dq_valid
        dq_wait = dq == "WAIT" or (dq == "IDLE" and dq_valid and d_sync and d_wait and not c2d_nz)
        dma_cmd_valid = dq == "ISSUE"

        # DMA engine
        row_beats = p_beats if (not d_store and d_buf == 2) else 1
        to_4k = (4096 - d_cur % 4096) // bb
        blen_next = min(d_beats_left, MAX_BURST, to_4k)
        issue_ok = ds == "RUN" and ag == "ISSUE" and d_beats_left != 0 and d_out < max_out
        d_arvalid = issue_ok and not d_store
        a_sel = arb_sel if arb_lock else f_arvalid          # True: fetch
        m_arvalid = f_arvalid if a_sel else d_arvalid
        f_ar_fire = a_sel and f_arvalid and mo.arready
        d_ar_fire = (not a_sel) and d_arvalid and mo.arready
        d_awvalid = issue_ok and d_store
        d_aw_fire = d_awvalid and mo.awready
        ob_re = ds == "RUN" and d_store and d_rd_left != 0 and d_fifo + int(d_rd_pend) < 4
        w_valid = ds == "RUN" and d_store and d_fifo > 0 and bool(d_wl)
        w_fire = w_valid and mo.wready
        w_last = bool(d_wl) and d_wcnt + 1 == d_wl[0]
        r_fire = ds == "RUN" and not d_store and mo.rvalid and mo.rid == 0
        r_done = r_fire and mo.rlast
        b_fire = ds == "RUN" and d_store and mo.bvalid
        d_done = ds == "RUN" and ag == "DONE" and d_out == 0 and (not d_store or not d_wl)

        # compute
        q_valid = bool(cmpq)
        cw = cmpq[0][0] if q_valid else 0
        op = cw & 0xF
        is_mm = op in (Op.GEMM, Op.CONV)
        is_vec = cfg.tfm and op == Op.VEC
        vec_done = front == "VEC_RUN" and vec_left == 1
        f_act = _f(cw, 5, 1)
        if cfg.w_par != 1:                      # wide decoder: INT8 tiles take twice the beats
            nb = cfg.burst_beats(8 if _f(cw, 122, 3) == 0 else 4)
        is_cb = wi_cb and bool(wdec) and is_mm and bool(_f(cw, 124, 1))   # codebook tile: w_fmt >= 4
        f_wait, f_sig, f_chan = _f(cw, 5, 1), _f(cw, 6, 1), _f(cw, 8, 2)
        f_mx = _f(cw, 70, 12)
        f_my = 1 if op == Op.GEMM else _f(cw, 82, 12)
        nz = d2c[f_chan] > 0
        drained = slot is None and not as_busy and inflight == 0 and front != "BURST"
        act_busy = (slot is not None and slot["act"]) or (as_busy and as_act) or act_inflight != 0
        burst_start = front == "BURST_WAIT" and slot is None
        w_iss = burst_start or front == "BURST"
        burst_last_now = w_iss and ((nb == 1) if burst_start else beat_w == nb_q - 1)
        act_inj = front == "ACT_RUN"
        act_m = f_mx * f_my
        is_pool = op == Op.POOL
        pl_iss = front == "POOL_RUN"
        pl_tap_last = pl_j == _f(cw, 122, 3) and pl_i == _f(cw, 125, 3)
        pl_row_in = pl_iss and pl_tap_last
        pl_last_all = pl_row_in and pl_x == f_mx - 1 and pl_y == f_my - 1
        as_last = as_busy and as_x == as_mx - 1 and as_y == as_my - 1
        land = land_pipe[0] if wdec else burst_last_now
        take = slot is not None and (slot["bdone"] or land) and (not as_busy or as_last)
        c_pop = ((front == "IDLE" and q_valid and op == Op.SYNC and not f_wait and not f_sig)
                 or (front == "IDLE" and q_valid and op not in (Op.SYNC, Op.ACT, Op.POOL)
                     and not is_mm and not is_vec)
                 or vec_done
                 or (front == "SYNC_WAIT" and nz and not f_sig)
                 or (front == "SYNC_DRAIN" and drained)
                 or burst_start
                 or (act_inj and act_i == act_m - 1)
                 or pl_last_all)
        d2c_dec = front == "SYNC_WAIT" and nz
        c2d_inc = front == "SYNC_DRAIN" and drained
        cmp_idle = front == "IDLE" and not q_valid and drained
        p_row = as_busy
        p_wdata = front == "SYNC_WAIT" and not nz
        p_wdrain = ((front == "SYNC_DRAIN" and not drained)
                    or front in ("ACT_WAIT", "DRAIN", "PRM", "CB0", "CB1", "VEC_DRAIN", "VEC_RUN"))
        p_starve = front == "IDLE" and not q_valid
        arr = arr_pipe[0]
        wb0 = arr if arr is not None else (True if act_inj else pl_pipe[0])
        acc_we = wb1 is not None and not wb1
        wb1_act = wb1 is not None and wb1
        if groups == 1:
            pp_in = 0 if wb1_act else None
            e_start = False
        else:
            e_start = rq_q > 0 and (not e_busy or e_g == groups - 1)
            pp_in = e_g if e_busy else None
        pp_valid = pp_pipe[0] is not None
        row_done = pp_valid and pp_pipe[0] == groups - 1

        all_idle = not dmaq and dq_idle and not dma_busy and not cmpq and cmp_idle
        finish = run and end and not out and all_idle

        # ============================ counters ============================
        cnt["cycles"] += 1
        cnt["array_rows"] += p_row
        cnt["array_wait_data"] += (not p_row) and p_wdata
        cnt["array_wait_drain"] += (not p_row) and p_wdrain
        cnt["array_starve"] += (not p_row) and p_starve
        cnt["dma_busy"] += dma_busy
        cnt["dma_wait_sync"] += dq_wait
        cnt["insns"] += dispatch
        cnt["prologue"] += not seen_row
        cnt["array_wait_data_steady"] += seen_row and (not p_row) and p_wdata
        if dq_pop:
            res.dma_pops.append((cnt["cycles"], dmaq[0][1]))
        if c_pop:
            res.cmp_pops.append((cnt["cycles"], cmpq[0][1]))

        if probe is not None:
            probe.cycle(cnt["cycles"] - 1, {
                "row_in": p_row, "act_row": p_row and as_act, "w_beat": w_iss, "act_inj": act_inj,
                "pool_in": pl_row_in, "acc_we": acc_we, "pp_in": wb1_act, "pp_out": row_done,
                "acc_rmw": wb1 is not None and wb1_acc, "pool_rd": pl_iss,
                "ob_re": ob_re, "dma_r": r_fire, "dma_buf": d_buf, "dma_w": w_fire,
                "fetch_r": f_rfire, "ar": f_ar_fire or d_ar_fire,
                "ar_id": 1 if f_ar_fire else 0, "ar_len": ((k_next * beats_per_insn // ipb) if f_ar_fire
                                                          else blen_next),
                "aw": d_aw_fire, "aw_len": blen_next, "b": b_fire, "r_valid": mo.rvalid,
                "r_id": mo.rid, "dma_busy": dma_busy, "out": d_out, "insn": dispatch,
                "insn_idx": head[1] if dispatch else -1, "op": h_op if dispatch else -1,
                "d2c": tuple(d2c), "c2d": tuple(c2d), "inflight": inflight, "front": front,
                "cmp_idx": cmpq[0][1] if q_valid else -1, "dq": dq, "dq_wait": dq_wait,
                "take": take, "slot": slot is not None,
                "mem": mem})

        # ============================ memory edge ============================
        mem.edge(AxiMasterSignals(
            arvalid=m_arvalid, arid=1 if a_sel else 0,
            araddr=pc if a_sel else d_cur,
            arlen=(k_next * beats_per_insn // ipb - 1) if a_sel else (blen_next - 1),
            rready=(out and left == 0) if mo.rid == 1 else (ds == "RUN" and not d_store),
            awvalid=d_awvalid, awaddr=d_cur, awlen=blen_next - 1,
            wvalid=w_valid, wlast=w_last, wstrb=(1 << cfg.beat_bytes) - 1 if w_valid else 0,
            bready=ds == "RUN" and d_store))
        if m_arvalid and mo.arready:
            arb_lock = False
        elif m_arvalid:
            arb_lock, arb_sel = True, a_sel

        # ============================ registers ============================
        # semaphores
        if d2c_inc:
            d2c[d_chan] += 1
        if d2c_dec:
            d2c[f_chan] -= 1
        if c2d_inc:
            c2d[f_chan] += 1
        if c2d_dec:
            c2d[d_chan] -= 1

        # fetch
        if pf_flush:
            pf.clear()
        else:
            if dispatch:
                pf.popleft()
            if pf_push:
                pf.append(insn_at(burst_addr + 16 * got))
        if head_ok and h_op == Op.END:
            end = True
        if f_ar_fire:
            out, k_burst, got, beat, burst_addr = True, k_next, 0, 0, pc
            pc += 16 * k_next
        if ipb > 1:
            left = ipb - 1 if f_rfire else max(0, left - 1)
        elif f_rfire:
            beat = 0 if beat == beats_per_insn - 1 else beat + 1
        if insn_done:
            got += 1
            if got == k_burst:
                out = False
        if finish:
            run = False

        # queues
        dma_head = dmaq[0][0] if dmaq else 0
        if dq_pop:
            dmaq.popleft()
        if c_pop:
            cmpq.popleft()
        if dispatch:
            (dmaq if to_dma else cmpq).append(head)

        # DMA queue executor
        if dq == "IDLE":
            if dq_valid:
                if d_xfer:
                    dq = "IDX0" if d_idx else "ISSUE"
                elif d_sync and d_wait and not c2d_nz:
                    dq = "WAIT"
        elif dq == "IDX0":
            dq = "IDX1"
        elif dq == "IDX1":
            dq = "ISSUE"
        elif dq == "ISSUE":
            if ds == "IDLE":
                dq = "RUN"
        elif dq == "RUN":
            if not dma_busy:
                dq = "IDLE"
        elif dq == "WAIT":
            if c2d_nz:
                dq = "IDLE"

        # DMA engine
        d_fifo += int(d_rd_pend) - int(w_fire)
        d_rd_pend = ob_re
        d_out += int(d_ar_fire or d_aw_fire) - int(r_done or b_fire)
        if w_fire:
            d_wcnt = 0 if w_last else d_wcnt + 1
            if w_last:
                d_wl.popleft()
        if d_aw_fire:
            d_wl.append(blen_next)
        if ob_re:
            d_rd_left -= 1
        ds_run = ds == "RUN"
        if ds == "IDLE":
            if dma_cmd_valid:
                d_store = (dma_head & 0xF) == Op.STORE
                d_buf = _f(dma_head, 4, 3)
                d_seg_addr, d_segleft = _f(dma_head, 24, 32), _f(dma_head, 56, 16)
                d_segrows, d_stride = _f(dma_head, 72, 16), _f(dma_head, 88, 32)
                if _f(dma_head, 120, 2):       # indexed by a host register (ADR-0030)
                    index = (0, tfm["token"] >> 4, tfm["token"] >> 2, tfm["pos"])[_f(dma_head, 120, 2)]
                    d_seg_addr = (d_seg_addr + index * d_stride) & 0xFFFFFFFF
                d_rd_left = d_segleft * d_segrows
                ag, ds = "SEG", "RUN"
        elif d_done:
            ds = "IDLE"
        if ds_run:
            if ag == "SEG":
                if d_segleft == 0:
                    ag = "DONE"
                else:
                    d_cur = d_seg_addr
                    d_beats_left = d_segrows * row_beats
                    ag = "ISSUE"
            elif ag == "ISSUE":
                if d_beats_left == 0:
                    d_segleft -= 1
                    d_seg_addr += d_stride
                    ag = "SEG"
                elif d_ar_fire or d_aw_fire:
                    d_beats_left -= blen_next
                    d_cur += blen_next * bb

        # compute front
        nf = front
        if front == "IDLE":
            if q_valid:
                if op == Op.SYNC:
                    nf = "SYNC_WAIT" if f_wait else ("SYNC_DRAIN" if f_sig else "IDLE")
                elif op in (Op.ACT, Op.POOL):
                    nf = "DRAIN"
                elif is_mm:
                    nf = "ACT_WAIT" if f_act else ("CB0" if is_cb else "BURST_WAIT")
                elif is_vec:
                    nf = "VEC_DRAIN"
        elif front == "SYNC_WAIT":
            if nz:
                nf = "SYNC_DRAIN" if f_sig else "IDLE"
        elif front == "SYNC_DRAIN":
            if drained:
                nf = "IDLE"
        elif front == "ACT_WAIT":
            if not act_busy:
                prm_k, prm_next, nf = 0, ("CB0" if is_cb else "BURST_WAIT"), "PRM"
        elif front == "DRAIN":
            if drained:
                prm_k, act_i, nf = 0, 0, "PRM"
                prm_next = "POOL_RUN" if is_pool else "ACT_RUN"
                pl_i = pl_j = pl_x = pl_y = 0
        elif front == "PRM":
            if prm_k == 3:
                nf = prm_next
            prm_k = (prm_k + 1) & 3
        elif front == "VEC_DRAIN":
            if drained:
                v = decode(cw)
                if Sub(v.sub) == Sub.CFG:
                    tfm.update(d=v.n, heads=v.src, hd=v.dst, ctx=v.p)
                vec_left = vec_cycles(v, tfm["d"], tfm["heads"], tfm["hd"], tfm["ctx"], n,
                                      {"argmax_lanes": cfg.amax_par, **whatif})
                nf = "VEC_RUN"
        elif front == "VEC_RUN":
            if vec_done:
                nf = "IDLE"
            vec_left -= 1
        elif front == "CB0":
            nf = "CB1"
        elif front == "CB1":
            nf = "BURST_WAIT"
        elif front == "BURST_WAIT":
            if burst_start:
                beat_w, nb_q = 1, nb
                nf = "IDLE" if nb == 1 else "BURST"
        elif front == "BURST":
            beat_w += 1
            if burst_last_now:
                nf = "IDLE"
        elif front == "ACT_RUN":
            if act_i == act_m - 1:
                nf = "IDLE"
            act_i += 1
        elif front == "POOL_RUN":
            if pl_last_all:
                nf = "IDLE"
            if not pl_tap_last:
                if pl_j != _f(cw, 122, 3):
                    pl_j += 1
                else:
                    pl_j, pl_i = 0, pl_i + 1
            else:
                pl_i = pl_j = 0
                if pl_x != f_mx - 1:
                    pl_x += 1
                else:
                    pl_x, pl_y = 0, pl_y + 1

        # slot and A-sequencer
        as_act_now = as_act
        as_acc_now = as_acc
        if burst_start:
            new_slot = {"act": bool(f_act), "acc": bool(_f(cw, 4, 1)), "mx": f_mx, "my": f_my,
                        "bdone": nb == 1 and not wdec}
        elif take:
            new_slot = None
        elif land and slot is not None:
            new_slot = dict(slot, bdone=True)
        else:
            new_slot = slot
        if take:
            as_busy, as_act, as_x, as_y = True, slot["act"], 0, 0
            as_acc = slot["acc"]
            as_mx, as_my = slot["mx"], slot["my"]
        elif as_busy:
            if as_last:
                as_busy = False
            elif as_x == as_mx - 1:
                as_x, as_y = 0, as_y + 1
            else:
                as_x += 1

        # occupancy and pipelines
        inflight += int(p_row or act_inj or pl_row_in) - int(acc_we) - int(row_done)
        act_inflight += (int((p_row and as_act_now) or act_inj or (pl_row_in and bool(f_act)))
                         - int(row_done))
        pl_pipe.popleft()
        pl_pipe.append(bool(f_act) if pl_row_in else None)
        if groups > 1:
            rq_q += int(wb1_act) - int(e_start)
            if e_start:
                e_busy, e_g = True, 0
            elif e_busy:
                e_busy, e_g = e_g != groups - 1, e_g + 1
        if probe is not None:
            wb1_acc = arr_acc[0] if arr is not None else False
            arr_acc.popleft()
            arr_acc.append(p_row and as_acc_now)
        arr_pipe.popleft()
        arr_pipe.append(as_act_now if p_row else None)
        if wdec:
            land_pipe.popleft()
            land_pipe.append(burst_last_now)
        pp_pipe.popleft()
        pp_pipe.append(pp_in)
        wb1 = wb0
        if p_row:
            seen_row = True
        front, slot = nf, new_slot
    res.mem_beats = mem.beats
    res.mem = mem                                  # the memory model's state at the end
    return res
