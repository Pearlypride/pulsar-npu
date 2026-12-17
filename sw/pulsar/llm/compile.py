# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Integer language model -> PULSAR programs (stage 18, ADR-0030).

``compile_llm`` turns a ``QModel`` (every activation INT8, residual INT16) into a memory
image with two programs:

  init   run once: the shape of the model to the transformer unit, the one-hot activation
         rows the embedding lookup uses
  token  run once per token: the host writes the registers TOKEN and POS, starts it, and
         reads NEXT (greedy decoding on the chip)

Linear layers are weight tiles on the array with one activation row (M = 1), INT8 or AF4
with one (m, z) pair per 16 inputs. Everything else is a VEC operation of the transformer
unit (pulsar.golden.tfm). The token program is a sequence of steps; a step's LOADs go to
one half of WBUF / PBUF / the parameter memory and the next step's to the other half, so
the DMA loads step k + 1 while the array computes step k:

  DMA queue:      [wait F]  LOAD ...  signal W        (the wait from step 2 on)
  compute queue:  wait W    GEMM / VEC ...  signal F

The embedding is the tied output table read through the array: the 16 x 16 tiles of the
token's output block, multiplied by one-hot activation rows, leave the decoded weights in
ACC; EMB picks the token's lane.

Timing does not depend on the token or the position: a LOAD whose address is indexed by a
host register always starts on a multiple of its burst (512 bytes for tiles and side rows,
64 for the one-row table of multipliers, 128 for the rotary table) and never crosses a
4 KiB boundary inside a burst, so the DMA issues the same bursts for every index.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import wfmt
from ..config import PulsarConfig
from ..golden.tfm import (ROPE_K_DST, ROPE_Q, ROPE_Q_DST, RQ_ABUF, RQ_TA, RQ_TB, RQ_V, RQ_XADD,
                          VP_WORDS, word)
from ..isa.encoding import Buf, End, Gemm, Load, Program, Queue, Sub, Sync, Vec
from ..wfmt.formats import AFF_GROUPS_PER_ROW, Fmt, side_row
from .intref import QModel
from .model import rope_angles

CH_W, CH_F = 2, 1            # d2c "step loaded", c2d "step computed"
BLOCK = 512                  # indexed blocks start on a multiple of the longest burst (32 beats)
P_SIDE0 = 3                  # the decoder reads PBUF row p_addr + 3


@dataclass
class LlmImage:
    cfg: PulsarConfig
    data: np.ndarray                      # the memory image (programs, weights, parameters)
    init_addr: int
    token_addr: int
    init: Program
    token: Program
    context: int
    info: dict = field(default_factory=dict)

    def words(self, which: str) -> list:
        prog = self.init if which == "init" else self.token
        return [int.from_bytes(prog.to_bytes()[k:k + 16], "little") for k in range(0, 16 * len(prog), 16)]


class _Mem:
    def __init__(self, size: int, bb: int):
        self.data, self.top, self.bb = np.zeros(size, np.uint8), 0, bb

    def put(self, raw, align: int = 0) -> int:
        raw = np.frombuffer(bytes(raw), np.uint8) if not isinstance(raw, np.ndarray) else raw.reshape(-1)
        align = align or self.bb
        addr = -(-self.top // align) * align
        size = -(-len(raw) // self.bb) * self.bb
        if addr + size > len(self.data):
            raise MemoryError(f"the model does not fit the memory: {addr + size:,} > {len(self.data):,} bytes")
        self.data[addr:addr + len(raw)] = raw
        self.top = addr + size
        return addr


class _Steps:
    """The token program: steps with their LOADs in alternating halves of the buffers."""

    def __init__(self, cfg: PulsarConfig, early: bool = False):
        self.cfg, self.prog, self.k = cfg, Program(), 0
        # early (ADR-0032, option A): the LOADs of step k + 1 stand before the compute
        # instructions of step k. The fetch unit dispatches in program order, so only then
        # does the DMA fill the other half of the buffers while step k computes.
        self.early, self.held = early, []
        self.cap = {Buf.W: cfg.wbuf_rows // 2, Buf.P: (cfg.pbuf_rows - P_SIDE0) // 2,
                    Buf.V: VP_WORDS // 8, Buf.L: cfg.lut_rows}
        self._new()

    def _new(self) -> None:
        self.loads, self.comp = [], []
        self.used = {b: 0 for b in self.cap}

    def base(self, buf: Buf) -> int:
        par = self.k & 1
        return {Buf.W: par * self.cap[Buf.W], Buf.P: P_SIDE0 + par * self.cap[Buf.P],
                Buf.V: par * self.cap[Buf.V], Buf.L: 0}[buf]

    def room(self, **need) -> None:
        """Start a new step unless the rows asked for (w=, p=, v=) fit the current one."""
        bufs = {"w": Buf.W, "p": Buf.P, "v": Buf.V, "l": Buf.L}
        for k, rows in need.items():
            assert rows <= self.cap[bufs[k]], f"{rows} rows of {k} do not fit half a buffer"
        if any(self.used[bufs[k]] + rows > self.cap[bufs[k]] for k, rows in need.items()):
            self.flush()

    def load(self, buf: Buf, addr: int, rows: int, idx: int = 0, stride: int = 0, segs: int = 1) -> int:
        """LOAD ``rows`` scratchpad rows (``segs`` equal segments ``stride`` bytes apart, or one
        segment at addr + index * stride); returns the first row."""
        assert self.used[buf] + rows <= self.cap[buf]
        row = self.base(buf) + self.used[buf]
        self.used[buf] += rows
        beats = self.cfg.p_row_beats if buf == Buf.P else 1
        last = self.loads[-1] if self.loads else None
        if segs > 1:
            self.loads.append(Load(buf, row, addr, seg_count=segs, seg_rows=rows // segs, dram_stride=stride))
        elif (last is not None and not idx and not last.idx and last.buf == buf and last.seg_count == 1
                and last.spad_addr + last.seg_rows == row
                and last.dram_addr + last.seg_rows * beats * self.cfg.beat_bytes == addr):
            last.seg_rows += rows
        else:
            self.loads.append(Load(buf, row, addr, seg_rows=rows, idx=idx, dram_stride=stride))
        return row

    def flush(self) -> None:
        if not self.loads and not self.comp:
            return
        if self.k >= 2:
            self.prog.append(Sync(Queue.DMA, wait=True, chan=CH_F))
        self.prog += self.loads
        self.prog.append(Sync(Queue.DMA, signal=True, chan=CH_W))
        comp = [Sync(Queue.COMPUTE, wait=True, chan=CH_W), *self.comp, Sync(Queue.COMPUTE, signal=True, chan=CH_F)]
        if self.early:
            # the table (Buf.L) has no second half: its LOAD must not run under the MLP of
            # the step before. Then that step keeps the order of ADR-0030 (compute first),
            # and the MLP must be far from the end of its step: the fetch unit runs at most
            # a compute queue (8 instructions) ahead.
            mlp = [k for k, x in enumerate(self.held) if isinstance(x, Vec) and x.sub == Sub.MLP]
            if mlp and any(x.buf == Buf.L for x in self.loads):
                assert max(mlp) < len(self.held) - 16, "a table LOAD too close to the MLP before it"
                at = len(self.prog) - len(self.loads) - 1 - (self.k >= 2)
                self.prog[at:at] = self.held
            else:
                self.prog += self.held
            self.held = comp
        else:
            self.prog += comp
        self.k += 1
        self._new()

    def end(self) -> None:
        self.flush()
        self.prog += self.held
        self.held = []


def _blocks(mem: _Mem, blocks: list, align: int) -> tuple:
    """Equal byte blocks one after another, each starting on a multiple of ``align``
    (0: packed). Returns (address, stride)."""
    size = len(blocks[0])
    stride = -(-size // align) * align if align else size
    buf = np.zeros((len(blocks), stride), np.uint8)
    buf[:, :size] = np.stack(blocks)
    return mem.put(buf.reshape(-1), align), stride


def _layer_data(mem: _Mem, cfg: PulsarConfig, L, align: int = 0, dense: bool = False) -> dict:
    """Weights of one linear layer in the image: tiles in (output block, input block)
    order; affine layers also their side rows, ceil(kt / 4) PBUF rows per output block.
    ``align``: every output block starts on a multiple of it (the indexed table)."""
    n = cfg.n
    co, ci = L.w8.shape
    assert co % n == 0 and ci % n == 0, "layer sizes must be multiples of N"
    pt, kt = co // n, ci // n
    if L.fmt == "INT8":
        t = L.w8.astype(np.int64).reshape(pt, n, kt, n).transpose(0, 2, 3, 1)              # [pb, kb, in, out]
        w, ws = _blocks(mem, [np.concatenate([wfmt.pack_tile(t[pb, kb], Fmt.INT8) for kb in range(kt)])
                              .astype(np.int8).view(np.uint8).reshape(-1) for pb in range(pt)], align)
        return {"fmt": Fmt.INT8, "pt": pt, "kt": kt, "w": w, "trows": cfg.tile_rows(Fmt.INT8), "srows": 0, "wstride": ws,
                "packed": not align}
    assert L.fmt == "AF4" and L.info.get("group") == 1 and cfg.w_aff, "INT8 or AF4 with G = 1"
    fmt = Fmt.AF4
    codes = L.info["codes"].astype(np.int64).reshape(pt, n, kt, n).transpose(0, 2, 3, 1)   # [pb, kb, in, out]
    side = wfmt.affine.side_bytes(L.info["m"], L.info["z"]).reshape(pt, n, kt)             # [pb, lane, kb]
    trows = cfg.tile_rows(fmt)
    wb = [np.concatenate([wfmt.pack_tile(codes[pb, kb], fmt) for kb in range(kt)])
          .astype(np.uint8).reshape(-1) for pb in range(pt)]
    srows = -(-kt // AFF_GROUPS_PER_ROW)
    sb = [np.stack([side_row(side[pb, :, r * AFF_GROUPS_PER_ROW:(r + 1) * AFF_GROUPS_PER_ROW].T, n)
                    for r in range(srows)]).astype("<u4").view(np.uint8).reshape(-1) for pb in range(pt)]
    wsize = -(-len(wb[0]) // mem.bb) * mem.bb
    if align and cfg.w_par != 1 and wsize + len(sb[0]) <= -(-wsize // align) * align:
        # 64-byte beats (ADR-0032): the side rows of a block lie in the padding after its
        # weights, so the indexed table is one array of blocks, not two
        w, ws = _blocks(mem, [np.concatenate([x, np.zeros(wsize - len(x), np.uint8), y])
                              for x, y in zip(wb, sb)], align)
        s, ss = w + wsize, ws
    else:
        w, ws = _blocks(mem, wb, align)
        # dense (stage 23): the side rows of a block are one short burst of their own; a
        # power of two of bytes never crosses a 4 KiB boundary, whatever the index
        sal = 1 << (len(sb[0]) - 1).bit_length() if dense and align else align
        s, ss = _blocks(mem, sb, min(sal, align) if align else 0)
    # what the decoder makes of it must be the reference's weights
    chk = wfmt.decode_tile(wfmt.pack_tile(codes[0, 0], fmt), n, fmt, 0, None, side[0, :, 0], cfg.w_zp)
    assert np.array_equal(chk, L.w8[:n, :n].T.astype(np.int64)), "decoder and reference disagree"
    return {"fmt": fmt, "pt": pt, "kt": kt, "w": w, "trows": trows, "s": s, "srows": srows,
            "wstride": ws, "sstride": ss, "packed": not align}


# Longest vector of the transformer unit as built (RTL: depth of its vector memories). The
# what-if runs of stage 23 (benchmarks/llm_two_fpga.py) raise it to size a unit not built.
VEC_LEN = 1024


def compile_llm(q: QModel, cfg: PulsarConfig, mem_bytes: int, context: int | None = None,
                early_load: bool = False, dense_table: bool = False) -> LlmImage:
    c, n, bb = q.cfg, cfg.n, cfg.beat_bytes
    ctx = context or c.max_seq
    b = q.bits
    assert cfg.tfm and n == 16 and bb == cfg.wrow_bytes, \
        "a TFM configuration with N = 16 and a WBUF row per beat (128 bit, or 512 with w_par = 8)"
    assert all(b[k] == 8 for k in ("n", "qk", "v", "p", "a", "g", "u", "sg", "m")) and b["res"] == 16, \
        "the transformer unit has INT8 activations and an INT16 residual stream"
    assert c.kv_heads == c.heads and q.emb_table is None and ctx % n == 0
    assert c.layers * ctx * 2 * c.d // n <= cfg.kv_rows, "the key / value memory is too small"
    assert c.head_dim % n == 0 and c.head_dim <= 4 * n and ctx <= 256 and max(c.d, c.ffn) <= VEC_LEN
    assert int(np.max(q.res_e)) <= 15
    d, f, hd, h2 = c.d, c.ffn, c.head_dim, c.head_dim // 2
    mem = _Mem(mem_bytes, bb)
    wpr = n * 8 // 32                                        # parameter words per row

    def beats(rows: np.ndarray) -> np.ndarray:
        """[R, N] bytes -> R beats: a scratchpad row of N bytes is the low bytes of its beat."""
        out = np.zeros((len(rows), bb), np.uint8)
        out[:, :n] = rows
        return out

    def vwords(words) -> tuple:
        words = np.asarray(words, np.uint32)
        rows = -(-len(words) // wpr)
        raw = np.pad(words, (0, rows * wpr - len(words))).astype("<u4").view(np.uint8).reshape(rows, n)
        return mem.put(beats(raw).reshape(-1)), rows

    def rq_words(L) -> tuple:
        return vwords(word(L.m, L.sh))

    # ------------------------------------------------------------------ the image
    prog_room = mem.put(np.zeros(0, np.uint8))               # programs first, filled in at the end
    ident = None
    lay, tops = {}, {}
    for name, L in q.lin.items():
        t0 = mem.top
        lay[name] = _layer_data(mem, cfg, L, BLOCK * bb // n if name == "head" else 0, dense_table)
        tops[name] = mem.top - t0
    head = lay["head"]
    assert head["kt"] * n <= cfg.acc_rows and (head["kt"] + 1) * n <= cfg.abuf_rows
    m_row, m_dim, sh_e = q.emb
    assert int(m_row.max()) < 1 << 31 and int(m_row.min()) >= 0
    apr = cfg.amax_par if cfg.amax_par != 1 else wpr        # tokens per V row of the ARGMAX
    if cfg.amax_par != 1:                                    # a whole beat of multipliers per row
        mrow_addr = mem.put(np.pad(np.asarray(m_row, np.uint32), (0, -len(m_row) % apr)).astype("<u4").view(np.uint8))
    else:
        mrow_addr, _ = vwords(m_row)                         # 4 tokens per row
    # the same once more for the lookup of one row: every row on its own 64-byte beat
    mrow_rows = -(-len(m_row) // wpr)
    mrow_ix, mrow_stride = _blocks(mem, list(np.pad(np.asarray(m_row, np.uint32), (0, mrow_rows * wpr - len(m_row)))
                                             .astype("<u4").view(np.uint8).reshape(mrow_rows, -1)), 64)
    mdim = vwords(word(m_dim, sh_e))
    ang = rope_angles(c, ctx)
    cs = (np.rint(np.cos(ang) * (1 << ROPE_Q)).astype(np.int64) & 0xFFFF) \
        | ((np.rint(np.sin(ang) * (1 << ROPE_Q)).astype(np.int64) & 0xFFFF) << 16)
    rope_rows = -(-h2 // wpr)
    rope_align = 128 * bb // n                               # one burst per position
    rope_addr, rope_stride = _blocks(mem, [beats(r.reshape(rope_rows, n)).reshape(-1) for r in
                                           np.pad(cs, ((0, 0), (0, rope_rows * wpr - h2))).astype("<u4")
                                           .view(np.uint8).reshape(ctx, -1)], rope_align)
    assert rope_rows * bb <= rope_align and head["kt"] * head["trows"] * bb <= 4096

    def norm_words(key) -> tuple:
        m, k = q.norm[key]
        return vwords(word(m, 40 + np.asarray(k, np.int64) * np.ones(d, np.int64), q.res_e))

    par = {"nf": norm_words("nf")}
    for i in range(c.layers):
        mz, shz, ma, sha = q.att[i]
        lut, off, mm, shm = q.mlp[i]
        assert off == 128 and len(lut) == 256
        byte = np.arange(256)
        table = lut[np.where(byte >= 128, byte - 256, byte) + off]          # indexed by the byte of g
        par[i] = {"n1": norm_words(f"{i}.n1"), "n2": norm_words(f"{i}.n2"),
                  **{k: rq_words(q.lin[f"{i}.{k}"]) for k in ("q", "k", "v", "o", "gate", "up", "down")},
                  "att": vwords(np.concatenate([word(mz, shz), word(ma * np.ones(d, np.int64),
                                                                    sha * np.ones(d, np.int64))])),
                  "mlp": vwords(word(mm * np.ones(f, np.int64), shm * np.ones(f, np.int64))),
                  "lut": mem.put(table.astype(np.int8).view(np.uint8))}
    ident = mem.put(beats(np.eye(n, dtype=np.uint8)).reshape(-1))

    # ------------------------------------------------------------------ programs
    a_h, a_a, a_m, a_id = 0, d // n, 0, max(d, f) // n + d // n   # ABUF rows: norm out, mix, MLP, one-hot
    init = Program([Load(Buf.A, a_id, ident, seg_rows=n),
                    Sync(Queue.DMA, signal=True, chan=CH_W), Sync(Queue.COMPUTE, wait=True, chan=CH_W),
                    Vec(Sub.CFG, n=d, src=c.heads, dst=hd, p=ctx, aux=c.layers), End()])
    st = _Steps(cfg, early_load)

    def tile_fields(L, kb):
        if L["fmt"] == Fmt.INT8:
            return 0, 0
        return wfmt.isa_fields(L["fmt"], 0, kb % AFF_GROUPS_PER_ROW)

    def blocks(L, pb0: int, count: int, a_base: int, acc0: int, m: int = 1, idx: int = 0) -> None:
        """LOADs and GEMMs of output blocks pb0 .. pb0 + count - 1 (one step)."""
        kt, tr, sr = L["kt"], L["trows"], L["srows"]
        segs = 1 if (idx or L["packed"]) else count          # padded blocks: one segment each
        w0 = st.load(Buf.W, L["w"] + (0 if idx else pb0 * L["wstride"]), count * kt * tr, idx, L["wstride"], segs)
        p0 = st.load(Buf.P, L["s"] + (0 if idx else pb0 * L["sstride"]), count * sr, idx, L["sstride"],
                     segs) if sr else 0
        for j in range(count):
            for kb in range(kt):
                fm, fs = tile_fields(L, kb)
                side = (p0 + j * sr + kb // AFF_GROUPS_PER_ROW - P_SIDE0) if sr else 0
                w_addr = w0 + (j * kt + kb) * tr
                if m == 1:      # one activation row: output block j accumulates over the input blocks
                    st.comp.append(Gemm(w_addr=w_addr, a_base=a_base + kb, acc_addr=acc0 + j, m=1,
                                        acc=kb > 0, p_addr=side, w_fmt=fm, w_shift=fs))
                else:           # the lookup: m one-hot rows, the decoded tile lands in ACC
                    st.comp.append(Gemm(w_addr=w_addr, a_base=a_base, acc_addr=acc0 + kb * m, m=m,
                                        p_addr=side, w_fmt=fm, w_shift=fs))

    def linear(name: str, a_base: int) -> None:
        L = lay[name]
        per = max(1, min(st.cap[Buf.W] // (L["kt"] * L["trows"]),
                         st.cap[Buf.P] // L["srows"] if L["srows"] else 1 << 30))
        for pb in range(0, L["pt"], per):
            cnt = min(per, L["pt"] - pb)
            st.room(w=cnt * L["kt"] * L["trows"], p=cnt * L["srows"])
            blocks(L, pb, cnt, a_base, pb)

    def vec(sub, pw=None, extra_rows: int = 0, **kw) -> None:
        """A VEC whose parameter words (addr, rows) are loaded in the same step."""
        if pw is not None:
            st.room(v=pw[1] + extra_rows)
            kw["p"] = st.load(Buf.V, pw[0], pw[1]) * wpr
        st.comp.append(Vec(sub, **kw))

    # embedding: the token's output block of the table through the array, one-hot rows
    st.room(w=head["kt"] * head["trows"], p=head["srows"], v=1 + mdim[1])
    blocks(head, 0, 1, a_id, 0, m=n, idx=1)
    p_emb = st.load(Buf.V, mrow_ix, 1, idx=2, stride=mrow_stride) * wpr
    st.load(Buf.V, mdim[0], mdim[1])
    st.comp.append(Vec(Sub.EMB, n=d, src=0, p=p_emb))
    for i in range(c.layers):
        pr = par[i]
        vec(Sub.NORM, pr["n1"], dst=a_h)
        for k, after in (("q", ROPE_Q_DST), ("k", ROPE_K_DST)):
            linear(f"{i}.{k}", a_h)
            vec(Sub.RQ, pr[k], extra_rows=rope_rows, n=d, src=0, aux=RQ_TA)
            p_r = st.load(Buf.V, rope_addr, rope_rows, idx=3, stride=rope_stride) * wpr
            st.comp.append(Vec(Sub.ROPE, n=d, p=p_r, aux=after, aux2=i))
        linear(f"{i}.v", a_h)
        vec(Sub.RQ, pr["v"], n=d, src=0, aux=RQ_V, aux2=i)
        vec(Sub.ATTN, pr["att"], n=d, dst=a_a, aux2=i)
        linear(f"{i}.o", a_a)
        vec(Sub.RQ, pr["o"], n=d, src=0, aux=RQ_XADD)
        vec(Sub.NORM, pr["n2"], dst=a_h)
        linear(f"{i}.gate", a_h)
        vec(Sub.RQ, pr["gate"], n=f, src=0, aux=RQ_TA)
        linear(f"{i}.up", a_h)
        vec(Sub.RQ, pr["up"], n=f, src=0, aux=RQ_TB)
        st.room(v=pr["mlp"][1], l=cfg.lut_rows)
        st.load(Buf.L, pr["lut"], cfg.lut_rows)
        vec(Sub.MLP, pr["mlp"], n=f, dst=a_m)
        linear(f"{i}.down", a_m)
        vec(Sub.RQ, pr["down"], n=d, src=0, aux=RQ_XADD)
    vec(Sub.NORM, par["nf"], dst=a_h)
    per = max(1, min(st.cap[Buf.W] // (head["kt"] * head["trows"]),
                     st.cap[Buf.P] // head["srows"] if head["srows"] else 1 << 30))
    for pb in range(0, head["pt"], per):
        cnt = min(per, head["pt"] - pb)
        st.room(w=cnt * head["kt"] * head["trows"], p=cnt * head["srows"], v=cnt * n // apr)
        blocks(head, pb, cnt, a_h, 0)
        p_m = st.load(Buf.V, mrow_addr + pb * n // apr * bb, cnt * n // apr) * wpr
        st.comp.append(Vec(Sub.ARGMAX, n=cnt * n, src=0, p=p_m, aux=int(pb == 0), aux2=pb * n))
    st.end()
    token = st.prog
    token.append(End())
    weights_end = mem.top
    init_addr = mem.put(init.to_bytes())
    token_addr = mem.put(token.to_bytes())
    del prog_room
    tiles = sum(L["pt"] * L["kt"] for L in lay.values())
    return LlmImage(cfg, mem.data, init_addr, token_addr, init, token, ctx, {
        "bytes": int(mem.top), "weights_and_parameters_bytes": int(weights_end),
        "program_bytes": 16 * (len(init) + len(token)), "instructions": len(token), "steps": st.k,
        "early_load": bool(early_load), "dense_table": bool(dense_table),
        "table_bytes": int(tops["head"]), "layer_weight_bytes": int(sum(v for k, v in tops.items() if k != "head")),
        "tiles": tiles, "kv_bytes": c.layers * ctx * 2 * d,
        "shape": {"d": d, "heads": c.heads, "hd": hd, "ctx": ctx, "layers": c.layers, "ffn": f,
                  "vocab": c.vocab}})


def run_tokens(machine, img: LlmImage, prompt, count: int) -> list:
    """Greedy generation on a machine (golden model): the prompt is fed token by token, then
    ``count`` tokens are generated. Returns prompt + generated tokens."""
    if not machine.tfm.d:
        machine.run(img.init)
    out = [int(t) for t in prompt]
    for pos in range(len(prompt) + count - 1):
        machine.tfm.token, machine.tfm.pos = out[pos], pos
        machine.run(img.token)
        if pos + 1 >= len(out):
            out.append(machine.tfm.next)
    return out
