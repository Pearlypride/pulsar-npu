# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Weight-stationary backend: Network IR -> one PULSAR program + DRAM image (ADR-0010).

Scheduling model: the whole network is a sequence of *units*
(layer, spatial tile, output-channel block, weight chunk). Three global ring buffers
with two slots each hold the data the units need:

  ring  slots                producer -> consumer   tokens (SYNC chan, both directions)
  W     WBUF + PBUF halves   DMA      -> compute    CH_W: d2c "loaded", c2d "free"
  A     ABUF halves          DMA      -> compute    CH_A: d2c "loaded", c2d "free"
  O     ACC/OBUF halves      compute  -> DMA        CH_O: c2d "computed", d2c "stored"

Items of a ring are numbered globally across layers, so the single FIFO-ordered token
channel per ring stays balanced for the whole program: a "free" token is only sent if
the item two places later exists. The loads of the next unit's W/A items are emitted
before the current unit's compute (one item of lookahead = double buffering), which also
prefetches the next layer's weights during the current layer. Input tiles of a layer
are loaded only after the last STORE of every layer producing one of its inputs (true
data dependency through DRAM; the network is a DAG in topological order).

Layer kinds (ADR-0017): convolutions (and fully-connected layers); pooling with the
POOL instruction (max, or sum + post-processing for average pooling); residual Add as
two GEMM passes over the two input tiles with diagonal weight tiles (ma, mb) — the array
computes ma*(a - za) + mb*(b - zb) exactly, post-processing requantizes.

DRAM tensors use the channel-block-outer padded layout of ADR-0007. A tensor's pad is
the largest pad of its consumers (a consumer with a smaller pad reads with an offset);
borders hold the tensor's zero point, or -128 when only a max pool pads it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .. import wfmt
from ..wfmt import affine
from ..config import PulsarConfig
from ..golden.postproc import FUNC_NONE, FUNC_RELU, quantize_multiplier
from ..isa.encoding import Buf, Conv, End, Load, Pool, Program, Queue, Store, Sync, encode
from .ir import AddLayer, ConvLayer, Network, PoolLayer, TensorSpec
from .layers import DramImage, _params_rows, _rows_to_beats, _w_beats, add_multipliers

CH_A, CH_O, CH_W = 0, 1, 2
_FUNCS = {"none": FUNC_NONE, "relu": FUNC_RELU}


@dataclass
class TensorBuf:
    spec: TensorSpec
    pad: int
    addr: int = 0
    fill: int | None = None        # border value (default: the zero point)

    @property
    def border(self) -> int:
        return self.spec.zero_point if self.fill is None else self.fill

    @property
    def cb(self) -> int:
        return self._cb

    def layout(self, n: int, beat_rows: int = 1, groups: int = 1) -> None:
        """``beat_rows`` > 1 (store_beat of the backend): the line pitch is a multiple of
        that many rows and ``lead`` rows are left in front of the tensor, so that the first
        interior pixel of every line starts on a memory beat of beat_rows rows. The extra
        columns on the right hold the border value like the padding. ``groups`` > 1
        (store_groups): the pitch in beats is also coprime with it, so the last beat of
        consecutive lines falls into different groups of beats."""
        self._cb = -(-self.spec.c // n)
        self.hp = self.spec.h + 2 * self.pad
        self.wp = -(-(self.spec.w + 2 * self.pad) // beat_rows) * beat_rows
        while math.gcd(self.wp // beat_rows, groups) != 1:
            self.wp += beat_rows
        self.lead = -self.pad % beat_rows

    def rows(self) -> int:
        return self._cb * self.hp * self.wp

    def row_index(self, cb: int, y: int, x: int) -> int:
        """Row of padded coordinates (y, x) in channel block cb."""
        return (cb * self.hp + y) * self.wp + x


@dataclass
class LayerPlan:
    layer: ConvLayer | PoolLayer | AddLayer
    xin: TensorBuf
    yout: TensorBuf
    cbi: int
    cbo: int
    tile_h: int
    tih: int
    tiles: list                       # (oy0, th)
    chunks: list                      # per pb: list of (first tile, count) in tile order
    whole: bool                       # all weights + params of the layer in one W item
    w_addr: int = 0                   # DRAM: pre-tiled weights
    p_addr: int = 0                   # DRAM: parameter rows
    tiw: int = 0                      # ABUF row stride of a tile (input columns)
    full_width: bool = True
    first_insn: int = 0               # program index where the layer's units start
    last_store: int = -1              # program index of the layer's last STORE
    srcs: list = field(default_factory=list)   # input TensorBufs (Add: two)
    kind: str = "conv"                # "conv" | "pool" | "add"
    deps: tuple = ()                  # indices of the layers producing the inputs
    w_fmt: int = 0                    # weight format of the layer's tiles (ADR-0024)
    trows: int = 0                    # WBUF rows per weight tile (N for INT8)
    prow: int = 3                     # parameter rows per output block (4 with a codebook)
    w_bytes: int = 0                  # packed weights + codebooks in DRAM / WBUF, bytes

    def offset(self, k: int = 0) -> int:
        """Rows/columns to skip in source k: its pad minus the pad this layer uses."""
        return self.srcs[k].pad - self.layer_pad

    @property
    def layer_pad(self) -> int:
        return 0 if self.kind == "add" else self.layer.pad

    def tile_cols(self, k: int, tw: int) -> int:
        """ABUF row stride (input columns) of source k's tile."""
        L = self.layer
        kw, s = (1, 1) if self.kind == "add" else (L.kw, L.stride)
        return self.srcs[k].wp if self.full_width else (tw - 1) * s + kw

    @property
    def a_blocks(self) -> int:
        """Channel blocks per A item: all input blocks for a convolution; pooling and
        Add read only the block of the output channels they compute (one A item per
        tile and channel block)."""
        return self.cbi if self.kind == "conv" else 1

    def a_offsets(self) -> list[int]:
        """ABUF offset of each source inside an A item (sources one after another)."""
        offs, pos = [], 0
        for k in range(len(self.srcs)):
            offs.append(pos)
            pos += self.a_blocks * self.tih * self.tile_cols(k, self.tiles[0][3])
        return offs


@dataclass
class CompiledModel:
    cfg: PulsarConfig
    net: Network
    program: Program
    dram: DramImage
    plans: list
    x_buf: TensorBuf
    y_buf: TensorBuf
    prog_addr: int = 0
    stats: dict = field(default_factory=dict)

    @property
    def words(self) -> list[int]:
        return [encode(i) for i in self.program]

    # ---------------------------------------------------------------- data in / out
    def image_with_input(self, xq: np.ndarray) -> np.ndarray:
        """DRAM image with the quantized input [H, W, C] written into its padded tensor."""
        img = self.dram.data.copy()
        b, n, bb = self.x_buf, self.cfg.n, self.cfg.beat_bytes
        rows = np.full((b.cb, b.hp, b.wp, n), b.border, np.int64)
        full = np.zeros((b.spec.h, b.spec.w, b.cb * n), np.int64)
        full[:, :, :b.spec.c] = xq
        for cb in range(b.cb):
            rows[cb, b.pad:b.pad + b.spec.h, b.pad:b.pad + b.spec.w, :] = full[:, :, cb * n:(cb + 1) * n]
        raw = _rows_to_beats(rows.reshape(-1, n), bb)
        img[b.addr:b.addr + len(raw)] = raw
        return img

    def tensor(self, name: str) -> TensorBuf:
        return self.stats["tensors"][name]

    def read_tensor(self, dram: np.ndarray, buf: TensorBuf | None = None) -> np.ndarray:
        """Quantized [H, W, C] tensor (interior, real channels) from a DRAM image."""
        b = buf or self.y_buf
        n, bb = self.cfg.n, self.cfg.beat_bytes
        raw = np.asarray(dram[b.addr:b.addr + b.rows() * bb], np.uint8).reshape(-1, bb)[:, :n]
        t = raw.astype(np.int8).astype(np.int64).reshape(b.cb, b.hp, b.wp, n)
        t = t[:, b.pad:b.pad + b.spec.h, b.pad:b.pad + b.spec.w, :]
        return np.concatenate(list(t), axis=-1)[:, :, :b.spec.c]


class WsConvBackend:
    """Lowers ConvLayers with the weight-stationary array (the only backend today)."""

    def __init__(self, cfg: PulsarConfig, dram_size: int = 1 << 24, align: int = 4096,
                 store_beat: int = 0, store_groups: int = 0):
        self.cfg = cfg
        self.dram_size = dram_size
        self.align = max(align, cfg.beat_bytes)
        # store_beat (bytes, 0 = off): the beat of the memory behind the AXI port when it is
        # wider than PULSAR's own (64 on F2: sh_ddr is 512 bit). Tensors are then laid out
        # so that every STORE segment starts on such a beat and segments are a whole number
        # of beats apart (stage 14: on the F2 DDR4 a partly written 64-byte word is read,
        # merged and written back, one such word at a time per bank group; the reads behind
        # wait; benchmarks/results/f2_bus.md). store_groups (with store_beat, 0 = off; 4 on
        # F2): beat k belongs to group k % store_groups; the line pitch in beats is made
        # coprime with it, so the partly written last beats of consecutive segments go to
        # different groups.
        if store_beat % cfg.beat_bytes or self.align % (store_beat or 1):
            raise ValueError("store_beat must be a multiple of the AXI beat and divide align")
        if store_groups and not store_beat:
            raise ValueError("store_groups needs store_beat")
        self.beat_rows = store_beat // cfg.beat_bytes if store_beat else 1
        self.store_groups = store_groups or 1
        n = cfg.n
        self.w_half = cfg.wbuf_rows // 2
        self.a_half = cfg.abuf_rows // 2
        self.o_half = cfg.acc_rows // 2
        self.p_half = cfg.pbuf_rows // 2

    # ---------------------------------------------------------------- planning
    def plan(self, layer, srcs: list[TensorBuf], yout: TensorBuf, deps: tuple = ()) -> LayerPlan:
        n = self.cfg.n
        kind = ("pool" if isinstance(layer, PoolLayer) else
                "add" if isinstance(layer, AddLayer) else "conv")
        s, kh, kw = (1, 1, 1) if kind == "add" else (layer.stride, layer.kh, layer.kw)
        if kind == "pool" and layer.k > 8:
            raise NotImplementedError(f"{layer.name}: pooling window {layer.k} > 8 (POOL limit)")
        cbi, cbo = -(-layer.x.c // n), -(-layer.y.c // n)
        oh, ow = layer.y.h, layer.y.w
        # Tile shape: full width if a band of input rows fits half of ABUF, else the
        # widest column tile that does (width tiling with a (kw - 1)-column halo).
        blocks = cbi if kind == "conv" else 1
        def fits(th_, tw_, full):
            cols = sum(b.wp if full else (tw_ - 1) * s + kw for b in srcs)
            return (((th_ - 1) * s + kh) * cols * blocks <= self.a_half
                    and th_ * tw_ <= self.o_half and tw_ <= 4095 and th_ <= 4095)
        th = tw = 0
        for tw_try in range(ow, 0, -1):
            th_try = oh
            while th_try > 0 and not fits(th_try, tw_try, tw_try == ow):
                th_try -= 1
            if th_try:
                th, tw = th_try, tw_try
                break
        if not th:
            raise NotImplementedError(f"{layer.name}: does not fit even as a 1x1 output tile")
        tih = (th - 1) * s + kh
        tiw = srcs[0].wp if tw == ow else (tw - 1) * s + kw     # ABUF row stride of a tile
        tiles = [(oy0, min(th, oh - oy0), ox0, min(tw, ow - ox0))
                 for oy0 in range(0, oh, th) for ox0 in range(0, ow, tw)]
        w_fmt, trows, prow = 0, self.cfg.tile_rows(0), 3
        if kind != "conv":                    # constants: one parameter set (+ 2 tiles)
            whole, chunks = True, [[(0, 1)] for _ in range(cbo)]
        else:
            wq = layer.wq
            if wq is not None:
                if not self.cfg.w_pack:
                    raise NotImplementedError(f"{layer.name}: packed weights "
                                              f"({wq.label}) need a W_PACK configuration")
                assert wq.n == n, f"{layer.name}: weights quantized for N = {wq.n}"
                w_fmt = int(wq.fmt)
            trows = self.cfg.tile_rows(w_fmt)
            per_pb = kh * kw * cbi
            prow = 4 if wfmt.is_codebook(w_fmt) else 3
            if wfmt.is_affine(w_fmt):                         # + the side rows (ADR-0027)
                if not self.cfg.w_aff:
                    raise NotImplementedError(f"{layer.name}: affine weights need a W_AFF build")
                if bool(wq.meta.get("zp", True)) and not self.cfg.w_zp:
                    raise NotImplementedError(f"{layer.name}: zero points need a W_ZP build")
                prow = 3 + affine.layout(per_pb, wq.meta["group"])[0]
                if prow > self.p_half:
                    raise NotImplementedError(f"{layer.name}: {prow} parameter rows per output "
                                              f"block exceed half of PBUF; use a larger group")
            step = self.w_half // trows                       # tiles per W item
            whole = cbo * per_pb <= step and prow * cbo <= self.p_half
            if whole:
                chunks = [[(pb * per_pb, per_pb)] for pb in range(cbo)]
            else:
                chunks = [[(pb * per_pb + k, min(step, per_pb - k)) for k in range(0, per_pb, step)]
                          for pb in range(cbo)]
        return LayerPlan(layer, srcs[0], yout, cbi, cbo, th, tih, tiles, chunks, whole, tiw=tiw,
                         full_width=tw == ow, srcs=list(srcs), kind=kind, deps=tuple(deps),
                         w_fmt=w_fmt, trows=trows, prow=prow)

    # ---------------------------------------------------------------- data
    def _params_set(self, bias, scale, zp, func, lanes: int):
        """Parameter rows of `lanes` output channels sharing one requantization."""
        n = self.cfg.n
        m, sh = quantize_multiplier(float(scale))
        return np.concatenate([_params_rows(self.cfg, np.full(n, bias), np.full(n, m),
                                            np.full(n, sh), np.full(n, zp), func)
                               for _ in range(lanes)])

    def _put_layer_data(self, img: DramImage, p: LayerPlan) -> None:
        n, bb, L = self.cfg.n, self.cfg.beat_bytes, p.layer
        if p.kind == "pool":
            k2 = L.k * L.k
            if L.kind == "max":
                bias, scale = -L.x.zero_point, L.x.scale / L.y.scale
            else:
                bias, scale = -k2 * L.x.zero_point, L.x.scale / (k2 * L.y.scale)
            p.p_addr = img.alloc(3 * 4 * n)
            img.put(p.p_addr, self._params_set(bias, scale, L.y.zero_point, FUNC_NONE, 1))
            L.meta["requant"] = (bias, scale)
            return
        if p.kind == "add":
            ma, mb, scale = add_multipliers(L.x.scale, L.x2.scale, L.y.scale)
            diag = np.concatenate([np.eye(n, dtype=np.int64) * ma, np.eye(n, dtype=np.int64) * mb])
            p.w_addr = img.alloc(2 * p.trows * bb)
            img.put(p.w_addr, _w_beats(self.cfg, diag))
            bias = -(ma * L.x.zero_point + mb * L.x2.zero_point)
            p.p_addr = img.alloc(3 * 4 * n)
            img.put(p.p_addr, self._params_set(bias, scale, L.y.zero_point, _FUNCS[L.func], 1))
            L.meta["add"] = (ma, mb, scale)
            return
        if L.wq is None:
            wpad = np.zeros((L.kh, L.kw, p.cbi * n, p.cbo * n), np.int64)
            wpad[:, :, :L.x.c, :L.y.c] = L.w
        else:
            wpad = L.wq.codes
        order = [(pb, ky, kx, cb) for pb in range(p.cbo) for ky in range(L.kh)
                 for kx in range(L.kw) for cb in range(p.cbi)]
        w_rows = np.concatenate([
            wfmt.pack_tile(wpad[ky, kx, cb * n:(cb + 1) * n, pb * n:(pb + 1) * n], p.w_fmt)
            for pb, ky, kx, cb in order]).reshape(-1, self.cfg.wrow_bytes)
        if L.wq is not None:                  # the packed tiles decode to the IR's weights
            tb = L.wq.tables
            per_pb = L.kh * L.kw * p.cbi
            for i, (pb, ky, kx, cb) in enumerate(order):
                side = None
                if L.wq.side is not None:
                    g = (i - pb * per_pb) // L.wq.meta["group"]
                    side = L.wq.side[pb * n:(pb + 1) * n, g]
                eff = wfmt.decode_tile(w_rows[i * p.trows:(i + 1) * p.trows], n, p.w_fmt,
                                       int(L.wq.shifts[pb, ky, kx, cb]),
                                       None if tb is None else tb[pb], side, self.cfg.w_zp)
                ref = np.zeros((n, n), np.int64)
                blk = np.asarray(L.w)[ky, kx, cb * n:(cb + 1) * n, pb * n:(pb + 1) * n]
                ref[:blk.shape[0], :blk.shape[1]] = blk
                assert np.array_equal(eff, ref), f"{L.name}: packed tile != effective weights"
        p.w_addr = img.alloc(len(w_rows) * bb)
        img.put(p.w_addr, _rows_to_beats(w_rows, bb))
        p.w_bytes = w_rows.size + 4 * n * p.cbo * (p.prow - 3)   # + codebook / side rows
        # bias folds the input zero point (ADR-0007); padded channels get neutral params.
        bias = np.asarray(L.bias, np.int64) - L.x.zero_point * np.asarray(L.w, np.int64).sum(axis=(0, 1, 2))
        qm = [quantize_multiplier(float(sc)) for sc in L.requant_scale]
        co = p.cbo * n
        b_ = np.zeros(co, np.int64)
        b_[:L.y.c] = bias
        m_ = np.full(co, 1 << 23)
        m_[:L.y.c] = [m for m, _ in qm]
        s_ = np.full(co, 24)
        s_[:L.y.c] = [sh for _, sh in qm]
        fn = _FUNCS[L.func]
        p_bytes = np.concatenate([
            np.concatenate([_params_rows(self.cfg, b_[pb * n:(pb + 1) * n],
                                         m_[pb * n:(pb + 1) * n], s_[pb * n:(pb + 1) * n],
                                         np.full(n, L.y.zero_point), fn)]
                           + ([wfmt.table_row(L.wq.tables[pb], n).astype("<u4").view(np.uint8)]
                              if wfmt.is_codebook(p.w_fmt) else [])
                           + ([r.astype("<u4").view(np.uint8) for r in
                               affine.side_rows(L.wq.side[pb * n:(pb + 1) * n], n)]
                              if wfmt.is_affine(p.w_fmt) else []))
            for pb in range(p.cbo)])
        p.p_addr = img.alloc(len(p_bytes))
        img.put(p.p_addr, p_bytes)
        L.meta["mult_shift"] = qm

    def _alloc_tensor(self, img: DramImage, t: TensorBuf) -> None:
        n, bb = self.cfg.n, self.cfg.beat_bytes
        t.layout(n, self.beat_rows, self.store_groups)
        t.addr = img.alloc((t.lead + t.rows()) * bb) + t.lead * bb
        border = np.full((t.rows(), n), t.border, np.int64)
        img.put(t.addr, _rows_to_beats(border, bb))

    def _tensors(self, net: Network) -> dict[str, TensorBuf]:
        """One DRAM tensor per IR tensor: pad = largest consumer pad; border value."""
        bufs = {net.input.name: TensorBuf(net.input, 0)}
        for L in net.layers:
            bufs.setdefault(L.y.name, TensorBuf(L.y, 0))
        prod = net.producers()
        for L in net.layers:
            need = 0 if isinstance(L, AddLayer) else L.pad
            for t in L.inputs:
                bufs[t.name].pad = max(bufs[t.name].pad, need)
        for L in net.layers:
            if not (isinstance(L, PoolLayer) and L.kind == "max" and L.pad):
                continue
            t, b = L.x, bufs[L.x.name]
            pl = net.layers[prod[t.name]] if t.name in prod else None
            if t.zero_point == -128 or (pl is not None and pl.func == "relu"):
                continue                       # every value >= zero point: zp border is safe
            others = [C for C in net.layers if C is not L and t.name in [u.name for u in C.inputs]
                      and not isinstance(C, AddLayer) and C.pad]
            if others:
                raise NotImplementedError(f"{L.name}: max-pool padding conflicts with the zero "
                                          f"padding another layer needs on {t.name}")
            b.fill = -128
        return bufs

    # ---------------------------------------------------------------- lowering
    def compile(self, net: Network) -> CompiledModel:
        net.check()
        if not self.cfg.act_lut and any(L.func == "lut" for L in net.layers):
            raise NotImplementedError("network uses a table activation, this configuration "
                                      "has no activation table (act_lut=False)")
        cfg, n, bb = self.cfg, self.cfg.n, self.cfg.beat_bytes
        img = DramImage(self.dram_size, align=self.align)
        tensors = self._tensors(net)
        for b in tensors.values():
            self._alloc_tensor(img, b)
        prod = net.producers()
        plans = [self.plan(L, [tensors[t.name] for t in L.inputs], tensors[L.y.name],
                           tuple(sorted({prod[t.name] for t in L.inputs if t.name in prod})))
                 for L in net.layers]
        for p in plans:
            self._put_layer_data(img, p)

        # Units and ring items.
        units = []
        for li, p in enumerate(plans):
            for t in range(len(p.tiles)):
                for pb in range(p.cbo):
                    for c in range(len(p.chunks[pb])):
                        w_key = (li,) if p.whole else (li, t, pb, c)
                        a_key = (li, t) if p.kind == "conv" else (li, t, pb)
                        units.append({"li": li, "t": t, "pb": pb, "c": c, "W": w_key,
                                      "A": a_key, "O": (li, t, pb)})
        rings = {}
        for r in ("W", "A", "O"):
            seq = list(dict.fromkeys(u[r] for u in units))
            rings[r] = {k: i for i, k in enumerate(seq)}
        last_use = {r: {} for r in ("W", "A", "O")}
        for ui, u in enumerate(units):
            for r in ("W", "A", "O"):
                last_use[r][u[r]] = ui

        prog = Program()
        produced = {"W": set(), "A": set()}
        stored_layers: set = set()

        def produce_w(key):
            idx = rings["W"][key]
            if idx >= 2:
                prog.append(Sync(Queue.DMA, wait=True, chan=CH_W))
            p = plans[key[0]]
            slot = idx % 2
            if p.kind == "add":
                prog.append(Load(Buf.W, slot * self.w_half, p.w_addr, seg_rows=2 * p.trows))
            if p.kind != "conv":
                prog.append(Load(Buf.P, slot * self.p_half, p.p_addr, seg_rows=3))
            elif p.whole:
                tiles = p.cbo * p.layer.kh * p.layer.kw * p.cbi
                prog.append(Load(Buf.W, slot * self.w_half, p.w_addr,
                                 seg_rows=tiles * p.trows))
                prog.append(Load(Buf.P, slot * self.p_half, p.p_addr,
                                 seg_rows=p.prow * p.cbo))
            else:
                _, t, pb, c = key
                first, cnt = p.chunks[pb][c]
                prog.append(Load(Buf.W, slot * self.w_half, p.w_addr + first * p.trows * bb,
                                 seg_rows=cnt * p.trows))
                prog.append(Load(Buf.P, slot * self.p_half,
                                 p.p_addr + p.prow * pb * cfg.p_row_beats * bb,
                                 seg_rows=p.prow))
            prog.append(Sync(Queue.DMA, signal=True, chan=CH_W))
            produced["W"].add(key)

        def produce_a(key):
            li, t = key[:2]
            p = plans[li]
            blocks = range(p.cbi) if p.kind == "conv" else [key[2]]
            idx = rings["A"][key]
            if idx >= 2:
                prog.append(Sync(Queue.DMA, wait=True, chan=CH_A))
            oy0, th, ox0, tw = p.tiles[t]
            s_, kh_, kw_ = (1, 1, 1) if p.kind == "add" else (p.layer.stride, p.layer.kh, p.layer.kw)
            rows_in = (th - 1) * s_ + kh_
            base = (idx % 2) * self.a_half
            for k, (xb, a_off) in enumerate(zip(p.srcs, p.a_offsets())):
                o = p.offset(k)
                tcols = p.tile_cols(k, p.tiles[0][3])
                for j, cb in enumerate(blocks):
                    if p.full_width:
                        prog.append(Load(Buf.A, base + a_off + j * p.tih * tcols,
                                         xb.addr + xb.row_index(cb, oy0 * s_ + o, 0) * bb,
                                         seg_rows=rows_in * xb.wp))
                    else:
                        cols = (tw - 1) * s_ + kw_
                        prog.append(Load(Buf.A, base + a_off + j * p.tih * tcols,
                                         xb.addr + xb.row_index(cb, oy0 * s_ + o, ox0 * s_ + o) * bb,
                                         seg_count=rows_in, seg_rows=cols,
                                         dram_stride=xb.wp * bb))
            prog.append(Sync(Queue.DMA, signal=True, chan=CH_A))
            produced["A"].add(key)

        def ensure(u):
            if u["W"] not in produced["W"]:
                produce_w(u["W"])
            if u["A"] not in produced["A"]:
                if all(d in stored_layers for d in plans[u["li"]].deps):
                    produce_a(u["A"])

        first_use = {r: set() for r in ("W", "A", "O")}
        for ui, u in enumerate(units):
            p = plans[u["li"]]
            if ui == 0 or units[ui - 1]["li"] != u["li"]:
                p.first_insn = len(prog)
            ensure(u)
            if u["A"] not in produced["A"]:
                produce_a(u["A"])   # layer boundary: input ready only now
            if ui + 1 < len(units):
                ensure(units[ui + 1])

            # compute
            if u["A"] not in first_use["A"]:
                prog.append(Sync(Queue.COMPUTE, wait=True, chan=CH_A))
                first_use["A"].add(u["A"])
            if u["W"] not in first_use["W"]:
                prog.append(Sync(Queue.COMPUTE, wait=True, chan=CH_W))
                first_use["W"].add(u["W"])
            o_idx = rings["O"][u["O"]]
            if u["O"] not in first_use["O"]:
                if o_idx >= 2:
                    prog.append(Sync(Queue.COMPUTE, wait=True, chan=CH_O))
                first_use["O"].add(u["O"])
            L = p.layer
            oy0, th, ox0, tw = p.tiles[u["t"]]
            w_slot = (rings["W"][u["W"]] % 2) * self.w_half
            p_slot = (rings["W"][u["W"]] % 2) * self.p_half + \
                (p.prow * u["pb"] if p.whole and p.kind == "conv" else 0)
            a_slot = (rings["A"][u["A"]] % 2) * self.a_half
            o_slot = (o_idx % 2) * self.o_half
            nchunks = len(p.chunks[u["pb"]])
            if p.kind == "conv":
                o = p.offset() if p.full_width else 0
                cols = p.tiw if p.full_width else (tw - 1) * L.stride + L.kw   # ABUF row stride
                first, cnt = p.chunks[u["pb"]][u["c"]]
                item_first = first if not p.whole else 0
                per_pb = L.kh * L.kw * p.cbi
                aff = affine.layout(per_pb, L.wq.meta["group"])[1] if wfmt.is_affine(p.w_fmt) else None
                for j in range(first, first + cnt):
                    kk = j - u["pb"] * per_pb               # K-tile index within the pb
                    ky, rem = divmod(kk, L.kw * p.cbi)
                    kx, cb = divmod(rem, p.cbi)
                    poff, sel = aff[kk] if aff else (0, 0)
                    isa_f, isa_s = wfmt.isa_fields(
                        p.w_fmt, 0 if L.wq is None else int(L.wq.shifts[u["pb"], ky, kx, cb]), sel)
                    prog.append(Conv(
                        w_fmt=isa_f,
                        w_shift=isa_s,
                        w_addr=w_slot + (j - item_first) * p.trows,
                        a_base=a_slot + cb * p.tih * p.tiw + ky * cols + kx + o,
                        a_stride_x=L.stride, a_stride_y=L.stride * cols,
                        m_x=tw, m_y=th, acc_addr=o_slot,
                        acc=kk > 0, act=(kk == per_pb - 1), p_addr=p_slot + poff))
            elif p.kind == "pool":
                o = p.offset() if p.full_width else 0
                cols = p.tile_cols(0, tw)                     # row stride of this tile
                prog.append(Pool(a_base=a_slot + o,
                                 acc_addr=o_slot, m_x=tw, m_y=th, a_stride_x=L.stride,
                                 a_stride_y=L.stride * cols, k_x=L.k, k_y=L.k, tap_dy=cols,
                                 sum=L.kind == "avg", act=True, p_addr=p_slot))
            else:  # add: two GEMM passes with diagonal weight tiles
                for k, a_off in enumerate(p.a_offsets()):
                    cols = p.tile_cols(k, tw)
                    o = p.offset(k) if p.full_width else 0
                    prog.append(Conv(w_addr=w_slot + k * p.trows,
                                     a_base=a_slot + a_off + o,
                                     a_stride_x=1, a_stride_y=cols, m_x=tw, m_y=th,
                                     acc_addr=o_slot, acc=k > 0, act=k == 1, p_addr=p_slot))
            if last_use["W"][u["W"]] == ui and rings["W"][u["W"]] + 2 < len(rings["W"]):
                prog.append(Sync(Queue.COMPUTE, signal=True, chan=CH_W))
            if u["c"] == nchunks - 1:
                yb = p.yout
                prog += [Sync(Queue.COMPUTE, signal=True, chan=CH_O),
                         Sync(Queue.DMA, wait=True, chan=CH_O),
                         Store(o_slot, yb.addr + yb.row_index(u["pb"], oy0 + yb.pad, ox0 + yb.pad) * bb,
                               seg_count=th, seg_rows=tw, dram_stride=yb.wp * bb)]
                p.last_store = len(prog) - 1
                if o_idx + 2 < len(rings["O"]):
                    prog.append(Sync(Queue.DMA, signal=True, chan=CH_O))
            if last_use["A"][u["A"]] == ui and rings["A"][u["A"]] + 2 < len(rings["A"]):
                prog.append(Sync(Queue.COMPUTE, signal=True, chan=CH_A))
            if ui + 1 == len(units) or units[ui + 1]["li"] != u["li"]:
                stored_layers.add(u["li"])
        prog.append(End())
        prog_addr = img.alloc(16 * (len(prog) + 8))   # + prefetch overrun after END
        img.put(prog_addr, prog.to_bytes())

        convs = [p for p in plans if p.kind == "conv"]
        macs = sum(L.y.h * L.y.w * L.y.c * L.x.c * L.kh * L.kw for L in (p.layer for p in convs))
        issued = sum(p.layer.y.h * p.layer.y.w * p.cbo * p.cbi * p.layer.kh * p.layer.kw * n * n
                     for p in convs)
        issued += sum(2 * p.layer.y.h * p.layer.y.w * p.cbo * n * n for p in plans if p.kind == "add")
        return CompiledModel(cfg, net, prog, img, plans, tensors[net.input.name],
                             tensors[net.output.name], prog_addr,
                             {"macs": macs, "macs_issued": issued, "insns": len(prog),
                              "tensors": tensors,
                              "weight_bytes": sum(p.w_bytes for p in convs)})


def compile_network(net: Network, cfg: PulsarConfig, dram_size: int = 1 << 24,
                    align: int = 4096, store_beat: int = 0, store_groups: int = 0) -> CompiledModel:
    return WsConvBackend(cfg, dram_size, align, store_beat, store_groups).compile(net)
