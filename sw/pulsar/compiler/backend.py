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
prefetches the next layer's weights during the current layer. Input tiles of layer L+1
are loaded only after the last STORE of layer L (true data dependency through DRAM).

DRAM tensors use the channel-block-outer padded layout of ADR-0007; borders hold the
tensor's zero point.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import PulsarConfig
from ..golden.postproc import FUNC_NONE, FUNC_RELU, quantize_multiplier
from ..isa.encoding import Buf, Conv, End, Load, Program, Queue, Store, Sync, encode
from .ir import ConvLayer, Network, TensorSpec
from .layers import DramImage, _params_rows, _rows_to_beats

CH_A, CH_O, CH_W = 0, 1, 2
_FUNCS = {"none": FUNC_NONE, "relu": FUNC_RELU}


@dataclass
class TensorBuf:
    spec: TensorSpec
    pad: int
    addr: int = 0

    @property
    def cb(self) -> int:
        return self._cb

    def layout(self, n: int) -> None:
        self._cb = -(-self.spec.c // n)
        self.hp = self.spec.h + 2 * self.pad
        self.wp = self.spec.w + 2 * self.pad

    def rows(self) -> int:
        return self._cb * self.hp * self.wp

    def row_index(self, cb: int, y: int, x: int) -> int:
        """Row of padded coordinates (y, x) in channel block cb."""
        return (cb * self.hp + y) * self.wp + x


@dataclass
class LayerPlan:
    layer: ConvLayer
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
        rows = np.full((b.cb, b.hp, b.wp, n), b.spec.zero_point, np.int64)
        rows[:, :, :, :] = b.spec.zero_point
        full = np.zeros((b.spec.h, b.spec.w, b.cb * n), np.int64)
        full[:, :, :b.spec.c] = xq
        for cb in range(b.cb):
            rows[cb, b.pad:b.pad + b.spec.h, b.pad:b.pad + b.spec.w, :] = full[:, :, cb * n:(cb + 1) * n]
        raw = _rows_to_beats(rows.reshape(-1, n), bb)
        img[b.addr:b.addr + len(raw)] = raw
        return img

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

    def __init__(self, cfg: PulsarConfig, dram_size: int = 1 << 24, align: int = 4096):
        self.cfg = cfg
        self.dram_size = dram_size
        self.align = max(align, cfg.beat_bytes)
        n = cfg.n
        self.w_half = cfg.wbuf_rows // 2
        self.a_half = cfg.abuf_rows // 2
        self.o_half = cfg.acc_rows // 2
        self.p_half = cfg.pbuf_rows // 2
        self.w_half_tiles = self.w_half // n

    # ---------------------------------------------------------------- planning
    def plan(self, layer: ConvLayer, xin: TensorBuf, yout: TensorBuf) -> LayerPlan:
        n = self.cfg.n
        s, kh, kw = layer.stride, layer.kh, layer.kw
        cbi, cbo = -(-layer.x.c // n), -(-layer.y.c // n)
        oh, ow = layer.y.h, layer.y.w
        # Tile shape: full width if a band of input rows fits half of ABUF, else the
        # widest column tile that does (width tiling with a (kw - 1)-column halo).
        def fits(th_, tw_, cols_in):
            return (((th_ - 1) * s + kh) * cols_in * cbi <= self.a_half
                    and th_ * tw_ <= self.o_half and tw_ <= 4095 and th_ <= 4095)
        th = tw = 0
        for tw_try in range(ow, 0, -1):
            cols = xin.wp if tw_try == ow else (tw_try - 1) * s + kw
            th_try = oh
            while th_try > 0 and not fits(th_try, tw_try, cols):
                th_try -= 1
            if th_try:
                th, tw = th_try, tw_try
                break
        if not th:
            raise NotImplementedError(f"{layer.name}: does not fit even as a 1x1 output tile")
        tih = (th - 1) * s + kh
        tiw = xin.wp if tw == ow else (tw - 1) * s + kw     # ABUF row stride of a tile
        tiles = [(oy0, min(th, oh - oy0), ox0, min(tw, ow - ox0))
                 for oy0 in range(0, oh, th) for ox0 in range(0, ow, tw)]
        per_pb = kh * kw * cbi
        whole = cbo * per_pb <= self.w_half_tiles and 3 * cbo <= self.p_half
        if whole:
            chunks = [[(pb * per_pb, per_pb)] for pb in range(cbo)]
        else:
            step = self.w_half_tiles
            chunks = [[(pb * per_pb + k, min(step, per_pb - k)) for k in range(0, per_pb, step)]
                      for pb in range(cbo)]
        return LayerPlan(layer, xin, yout, cbi, cbo, th, tih, tiles, chunks, whole, tiw=tiw,
                         full_width=tw == ow)

    # ---------------------------------------------------------------- data
    def _put_layer_data(self, img: DramImage, p: LayerPlan) -> None:
        n, bb, L = self.cfg.n, self.cfg.beat_bytes, p.layer
        wpad = np.zeros((L.kh, L.kw, p.cbi * n, p.cbo * n), np.int64)
        wpad[:, :, :L.x.c, :L.y.c] = L.w
        w_rows = np.concatenate([wpad[ky, kx, cb * n:(cb + 1) * n, pb * n:(pb + 1) * n]
                                 for pb in range(p.cbo) for ky in range(L.kh)
                                 for kx in range(L.kw) for cb in range(p.cbi)])
        p.w_addr = img.alloc(len(w_rows) * bb)
        img.put(p.w_addr, _rows_to_beats(w_rows, bb))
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
        p_bytes = np.concatenate([_params_rows(self.cfg, b_[pb * n:(pb + 1) * n],
                                               m_[pb * n:(pb + 1) * n], s_[pb * n:(pb + 1) * n],
                                               np.full(n, L.y.zero_point), fn)
                                  for pb in range(p.cbo)])
        p.p_addr = img.alloc(len(p_bytes))
        img.put(p.p_addr, p_bytes)
        L.meta["mult_shift"] = qm

    def _alloc_tensor(self, img: DramImage, t: TensorBuf) -> None:
        n, bb = self.cfg.n, self.cfg.beat_bytes
        t.layout(n)
        t.addr = img.alloc(t.rows() * bb)
        border = np.full((t.rows(), n), t.spec.zero_point, np.int64)
        img.put(t.addr, _rows_to_beats(border, bb))

    # ---------------------------------------------------------------- lowering
    def compile(self, net: Network) -> CompiledModel:
        net.check()
        if not self.cfg.act_lut and any(L.func == "lut" for L in net.layers):
            raise NotImplementedError("network uses a table activation, this configuration "
                                      "has no activation table (act_lut=False)")
        cfg, n, bb = self.cfg, self.cfg.n, self.cfg.beat_bytes
        img = DramImage(self.dram_size, align=self.align)
        bufs = [TensorBuf(L.x, L.pad) for L in net.layers] + [TensorBuf(net.output, 0)]
        for b in bufs:
            self._alloc_tensor(img, b)
        plans = [self.plan(L, bufs[i], bufs[i + 1]) for i, L in enumerate(net.layers)]
        for p in plans:
            self._put_layer_data(img, p)

        # Units and ring items.
        units = []
        for li, p in enumerate(plans):
            for t in range(len(p.tiles)):
                for pb in range(p.cbo):
                    for c in range(len(p.chunks[pb])):
                        w_key = (li,) if p.whole else (li, t, pb, c)
                        units.append({"li": li, "t": t, "pb": pb, "c": c, "W": w_key,
                                      "A": (li, t), "O": (li, t, pb)})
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
            if p.whole:
                tiles = p.cbo * p.layer.kh * p.layer.kw * p.cbi
                prog.append(Load(Buf.W, slot * self.w_half, p.w_addr, seg_rows=tiles * n))
                prog.append(Load(Buf.P, slot * self.p_half, p.p_addr,
                                 seg_rows=3 * p.cbo))
            else:
                _, t, pb, c = key
                first, cnt = p.chunks[pb][c]
                prog.append(Load(Buf.W, slot * self.w_half, p.w_addr + first * n * bb,
                                 seg_rows=cnt * n))
                prog.append(Load(Buf.P, slot * self.p_half,
                                 p.p_addr + 3 * pb * cfg.p_row_beats * bb, seg_rows=3))
            prog.append(Sync(Queue.DMA, signal=True, chan=CH_W))
            produced["W"].add(key)

        def produce_a(key):
            li, t = key
            p = plans[li]
            idx = rings["A"][key]
            if idx >= 2:
                prog.append(Sync(Queue.DMA, wait=True, chan=CH_A))
            oy0, th, ox0, tw = p.tiles[t]
            s_ = p.layer.stride
            rows_in = (th - 1) * s_ + p.layer.kh
            base = (idx % 2) * self.a_half
            xb = p.xin
            for cb in range(p.cbi):
                if p.full_width:
                    prog.append(Load(Buf.A, base + cb * p.tih * p.tiw,
                                     xb.addr + xb.row_index(cb, oy0 * s_, 0) * bb,
                                     seg_rows=rows_in * xb.wp))
                else:
                    cols = (tw - 1) * s_ + p.layer.kw
                    prog.append(Load(Buf.A, base + cb * p.tih * p.tiw,
                                     xb.addr + xb.row_index(cb, oy0 * s_, ox0 * s_) * bb,
                                     seg_count=rows_in, seg_rows=cols,
                                     dram_stride=xb.wp * bb))
            prog.append(Sync(Queue.DMA, signal=True, chan=CH_A))
            produced["A"].add(key)

        def ensure(u, allow_next_layer_input: bool):
            if u["W"] not in produced["W"]:
                produce_w(u["W"])
            if u["A"] not in produced["A"]:
                li = u["A"][0]
                if allow_next_layer_input or li == 0 or (li - 1) in stored_layers:
                    produce_a(u["A"])

        first_use = {r: set() for r in ("W", "A", "O")}
        for ui, u in enumerate(units):
            p = plans[u["li"]]
            if ui == 0 or units[ui - 1]["li"] != u["li"]:
                p.first_insn = len(prog)
            ensure(u, allow_next_layer_input=False)
            if u["A"] not in produced["A"]:
                produce_a(u["A"])   # layer boundary: input ready only now
            if ui + 1 < len(units):
                ensure(units[ui + 1], allow_next_layer_input=False)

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
            cols = p.tiw if p.full_width else (tw - 1) * L.stride + L.kw   # ABUF row stride
            w_slot = (rings["W"][u["W"]] % 2) * self.w_half
            p_slot = (rings["W"][u["W"]] % 2) * self.p_half + (3 * u["pb"] if p.whole else 0)
            a_slot = (rings["A"][u["A"]] % 2) * self.a_half
            o_slot = (o_idx % 2) * self.o_half
            first, cnt = p.chunks[u["pb"]][u["c"]]
            item_first = first if not p.whole else 0
            per_pb = L.kh * L.kw * p.cbi
            nchunks = len(p.chunks[u["pb"]])
            for j in range(first, first + cnt):
                kk = j - u["pb"] * per_pb               # K-tile index within the pb
                ky, rem = divmod(kk, L.kw * p.cbi)
                kx, cb = divmod(rem, p.cbi)
                prog.append(Conv(
                    w_addr=w_slot + (j - item_first) * n,
                    a_base=a_slot + cb * p.tih * p.tiw + ky * cols + kx,
                    a_stride_x=L.stride, a_stride_y=L.stride * cols,
                    m_x=tw, m_y=th, acc_addr=o_slot,
                    acc=kk > 0, act=(kk == per_pb - 1), p_addr=p_slot))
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

        macs = sum(L.y.h * L.y.w * L.y.c * L.x.c * L.kh * L.kw for L in net.layers)
        issued = sum(p.layer.y.h * p.layer.y.w * p.cbo * p.cbi * p.layer.kh * p.layer.kw * n * n
                     for p in plans)
        return CompiledModel(cfg, net, prog, img, plans, bufs[0], bufs[-1], prog_addr,
                             {"macs": macs, "macs_issued": issued, "insns": len(prog)})


def compile_network(net: Network, cfg: PulsarConfig, dram_size: int = 1 << 24,
                    align: int = 4096) -> CompiledModel:
    return WsConvBackend(cfg, dram_size, align).compile(net)
