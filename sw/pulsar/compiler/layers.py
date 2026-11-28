# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Single-layer program generators (stage 3): quantized GEMM and 2-D convolution.

These are the first pieces of the compiler: they lay tensors out in DRAM, emit a
synchronized PULSAR program and compute the expected output with an independent
NumPy reference (explicit im2col), so that ``golden.machine`` and the RTL can both
be checked against it.

DRAM layouts (ADR-0007):
  * activations: channel-block-outer, padded:  row (cb, y, x) at
    base + ((cb*Hp + y)*Wp + x) * BEAT, each row = N channels (INT8) in one AXI beat;
  * weights: pre-tiled N x N tiles, tile (pb, ky, kx, cb), row c = input channel
    cb*N + c, column p = output channel pb*N + p;
  * parameters: per output block pb, 3 rows (bias, mult, cfg) of N x 32 bit.

Synchronization channels (SYNC.chan), each used FIFO-style in both queues:
  CH_A  activation input tiles      d2c: "tile loaded"     c2d: "tile buffer free"
  CH_O  output tiles                c2d: "tile computed"   d2c: "tile stored, buffer free"
  CH_W  weights + params + LUT      d2c: "constants loaded"
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..config import PulsarConfig
from ..golden.array import wrap_array
from ..golden.postproc import FUNC_LUT, FUNC_NONE, FUNC_RELU, quantize_multiplier, requant
from ..isa.encoding import Buf, Conv, End, Gemm, Load, Program, Queue, Store, Sync

CH_A, CH_O, CH_W = 0, 1, 2
_FUNCS = {"none": FUNC_NONE, "relu": FUNC_RELU, "lut": FUNC_LUT}


# ----------------------------------------------------------------------------- DRAM image
@dataclass
class DramImage:
    """Bump allocator over a byte array; regions are ``align``-byte aligned."""
    size: int = 1 << 20
    align: int = 4096              # region alignment (any multiple of the AXI beat works)
    data: np.ndarray = field(init=False)
    top: int = 0

    def __post_init__(self) -> None:
        self.data = np.zeros(self.size, np.uint8)

    def alloc(self, nbytes: int, align: int | None = None) -> int:
        align = align or self.align
        addr = -(-self.top // align) * align
        if addr + nbytes > self.size:
            raise MemoryError(f"DRAM image too small: need {addr + nbytes} bytes")
        self.top = addr + nbytes
        return addr

    def put(self, addr: int, raw: bytes | np.ndarray) -> None:
        b = np.frombuffer(bytes(raw), np.uint8) if not isinstance(raw, np.ndarray) else raw
        self.data[addr:addr + len(b)] = b


def _rows_to_beats(rows: np.ndarray, beat_bytes: int) -> np.ndarray:
    """[R, N] int -> [R * beat_bytes] uint8, each row in one beat (zero padded)."""
    r, n = rows.shape
    out = np.zeros((r, beat_bytes), np.uint8)
    out[:, :n] = rows.astype(np.int8).view(np.uint8)
    return out.reshape(-1)


def _params_rows(cfg: PulsarConfig, bias, mult, shift, zp, func) -> np.ndarray:
    """3 parameter rows (N lanes of 32 bit) as raw little-endian bytes."""
    n = cfg.n
    rows = np.zeros((3, n), np.uint32)
    rows[0] = np.asarray(bias, np.int64).astype(np.int32).view(np.uint32)
    rows[1] = np.asarray(mult, np.uint32)
    rows[2] = (np.asarray(shift, np.uint32) & 0x3F) \
        | ((np.asarray(zp, np.int64).astype(np.int8).view(np.uint8).astype(np.uint32)) << 8) \
        | (np.uint32(func) << 16)
    return rows.astype("<u4").view(np.uint8).reshape(-1)


@dataclass
class LayerProgram:
    program: Program
    dram: DramImage
    out_addr: int
    expected: np.ndarray          # expected DRAM bytes at out_addr
    meta: dict = field(default_factory=dict)

    def output(self, dram: np.ndarray) -> np.ndarray:
        return dram[self.out_addr:self.out_addr + len(self.expected)]


def add_multipliers(sa: float, sb: float, so: float) -> tuple[int, int, float]:
    """Residual add on the array (ADR-0017): integer weights (ma, mb) <= 127 with
    ma / mb ~= sa / sb (best rational approximation) and the requantization scale of
    ``ma * (a - za) + mb * (b - zb)`` to the output scale ``so``."""
    r = sa / sb
    best = None
    for q in range(1, 128):
        p = round(r * q)
        if 1 <= p <= 127:
            err = abs(p / q - r) / r
            if best is None or err < best[0] - 1e-15 or (abs(err - best[0]) <= 1e-15
                                                          and max(p, q) > max(best[1:])):
                best = (err, p, q)
    if best is None:
        raise NotImplementedError(f"add: scale ratio {r} out of range [1/127, 127]")
    _, ma, mb = best
    scale = 0.5 * (sa / ma + sb / mb) / so
    return ma, mb, scale


def _quant_params(scale, n_out: int):
    scale = np.broadcast_to(np.asarray(scale, float), (n_out,))
    qm = [quantize_multiplier(float(s)) for s in scale]
    return np.array([m for m, _ in qm]), np.array([s for _, s in qm])


# ----------------------------------------------------------------------------- GEMM
def gemm_program(cfg: PulsarConfig, a: np.ndarray, w: np.ndarray, bias, scale, zp_out: int = 0,
                 func: str = "none", lut=None, dram_size: int = 1 << 20) -> LayerProgram:
    """Y[M, P] = requant(A[M, K] @ W[K, P] + bias); M <= acc_rows, everything resident."""
    n, bb = cfg.n, cfg.beat_bytes
    m, k = a.shape
    p = w.shape[1]
    kt, pt = -(-k // n), -(-p // n)
    assert m <= cfg.acc_rows and m * kt <= cfg.abuf_rows and kt * pt * n <= cfg.wbuf_rows
    assert 3 * pt <= cfg.pbuf_rows
    mult, shift = _quant_params(scale, p)
    fn = _FUNCS[func]
    img = DramImage(dram_size)

    a_pad = np.zeros((m, kt * n), np.int64)
    a_pad[:, :k] = a
    w_pad = np.zeros((kt * n, pt * n), np.int64)
    w_pad[:k, :p] = w
    pad = lambda v, fill=0: np.concatenate([np.asarray(v), np.full(pt * n - p, fill)])  # noqa

    # A in K-block-outer order: row (kb, m); W tiles (pb, kb)
    a_rows = np.concatenate([a_pad[:, kb * n:(kb + 1) * n] for kb in range(kt)])
    w_rows = np.concatenate([w_pad[kb * n:(kb + 1) * n, pb * n:(pb + 1) * n]
                             for pb in range(pt) for kb in range(kt)])
    a_addr = img.alloc(len(a_rows) * bb)
    img.put(a_addr, _rows_to_beats(a_rows, bb))
    w_addr = img.alloc(len(w_rows) * bb)
    img.put(w_addr, _rows_to_beats(w_rows, bb))
    p_bytes = np.concatenate([
        _params_rows(cfg, pad(bias)[pb * n:(pb + 1) * n], pad(mult, 1 << 23)[pb * n:(pb + 1) * n],
                     pad(shift, 24)[pb * n:(pb + 1) * n], np.full(n, zp_out), fn)
        for pb in range(pt)])
    p_addr = img.alloc(len(p_bytes))
    img.put(p_addr, p_bytes)
    out_addr = img.alloc(pt * m * bb)

    prog = Program()
    prog += [Load(Buf.W, 0, w_addr, seg_rows=len(w_rows)),
             Load(Buf.A, 0, a_addr, seg_rows=len(a_rows)),
             Load(Buf.P, 0, p_addr, seg_rows=3 * pt)]
    if lut is not None:
        l_addr = img.alloc(256)
        img.put(l_addr, np.asarray(lut, np.int64).astype(np.int8).view(np.uint8))
        prog.append(Load(Buf.L, 0, l_addr, seg_rows=cfg.lut_rows))
    prog += [Sync(Queue.DMA, signal=True, chan=CH_W), Sync(Queue.COMPUTE, wait=True, chan=CH_W)]
    for pb in range(pt):
        if pb >= 1:
            prog.append(Sync(Queue.COMPUTE, wait=True, chan=CH_O))  # single output buffer
        for kb in range(kt):
            prog.append(Gemm(w_addr=(pb * kt + kb) * n, a_base=kb * m, acc_addr=0, m=m,
                             acc=kb > 0, act=kb == kt - 1, p_addr=3 * pb))
        prog += [Sync(Queue.COMPUTE, signal=True, chan=CH_O),
                 Sync(Queue.DMA, wait=True, chan=CH_O),
                 Store(0, out_addr + pb * m * bb, seg_rows=m),
                 Sync(Queue.DMA, signal=True, chan=CH_O)]
    prog.append(End())

    # Independent reference.
    # Padded output channels (p >= P) see acc = 0 with neutral parameters.
    acc = wrap_array(np.asarray(a, np.int64) @ np.asarray(w, np.int64), 32)
    acc_pad = np.zeros((m, pt * n), np.int64)
    acc_pad[:, :p] = acc
    y_pad = requant(acc_pad, pad(bias, 0), pad(mult, 1 << 23), pad(shift, 24), zp_out, fn, lut)
    y = y_pad[:, :p]
    exp = np.concatenate([_rows_to_beats(y_pad[:, pb * n:(pb + 1) * n], bb) for pb in range(pt)])
    return LayerProgram(prog, img, out_addr, exp, {"y": y, "m": m, "k": k, "p": p})


# ----------------------------------------------------------------------------- CONV
@dataclass
class ConvSpec:
    h: int
    w: int
    c_in: int
    c_out: int
    kh: int = 3
    kw: int = 3
    stride: int = 1
    pad: int = 1

    @property
    def oh(self) -> int:
        return (self.h + 2 * self.pad - self.kh) // self.stride + 1

    @property
    def ow(self) -> int:
        return (self.w + 2 * self.pad - self.kw) // self.stride + 1


def conv_reference(x, wt, bias, zp_a: int, spec: ConvSpec) -> np.ndarray:
    """INT32 accumulators of a quantized conv via explicit im2col (independent of tiling)."""
    s, p = spec.stride, spec.pad
    xp = np.pad(np.asarray(x, np.int64) - zp_a, ((p, p), (p, p), (0, 0)))
    cols = np.stack([xp[ky:ky + s * spec.oh:s, kx:kx + s * spec.ow:s, :]
                     for ky in range(spec.kh) for kx in range(spec.kw)], axis=2)
    cols = cols.reshape(spec.oh * spec.ow, -1)                    # [(oy,ox), (ky,kx,c)]
    wm = np.asarray(wt, np.int64).reshape(-1, spec.c_out)          # [(ky,kx,c), p]
    return wrap_array(cols @ wm + np.asarray(bias, np.int64), 32).reshape(spec.oh, spec.ow, -1)


def conv_program(cfg: PulsarConfig, x: np.ndarray, wt: np.ndarray, bias, scale, spec: ConvSpec,
                 zp_a: int = 0, zp_out: int = 0, func: str = "relu", tile_h: int | None = None,
                 nbuf: int = 2, dram_size: int = 1 << 22) -> LayerProgram:
    """Quantized 2-D convolution with implicit im2col and nbuf-deep buffering (1 or 2).

    x: [H, W, C_in] int8 (zero point zp_a); wt: [kh, kw, C_in, C_out] int8 (symmetric);
    bias: [C_out] int32 in the real-zero domain. The output is written into a padded
    channel-block-outer tensor (pad = spec.pad, border = zp_out) ready for the next layer.
    """
    assert nbuf in (1, 2)
    n, bb = cfg.n, cfg.beat_bytes
    s, pd, kh, kw = spec.stride, spec.pad, spec.kh, spec.kw
    cbi, cbo = -(-spec.c_in // n), -(-spec.c_out // n)
    hp, wp = spec.h + 2 * pd, spec.w + 2 * pd
    oh, ow = spec.oh, spec.ow
    ohp, owp = oh + 2 * pd, ow + 2 * pd

    # Tile height: largest that fits nbuf input tiles in ABUF and nbuf output tiles in ACC.
    if tile_h is None:
        tile_h = oh
        while tile_h > 1 and (nbuf * ((tile_h - 1) * s + kh) * wp * cbi > cfg.abuf_rows
                              or nbuf * tile_h * ow > cfg.acc_rows):
            tile_h -= 1
    tih = (tile_h - 1) * s + kh                      # input rows per tile
    a_bank, o_bank = tih * wp * cbi, tile_h * ow
    assert nbuf * a_bank <= cfg.abuf_rows and nbuf * o_bank <= cfg.acc_rows, "tile too large"
    n_wtiles = cbo * kh * kw * cbi
    assert n_wtiles * n <= cfg.wbuf_rows, "layer weights do not fit WBUF (stage-4 tiling)"
    assert 3 * cbo <= cfg.pbuf_rows

    # Fold the activation zero point into the bias (ADR-0007 / architecture §3).
    wt64 = np.asarray(wt, np.int64)
    bias_eff = np.asarray(bias, np.int64) - zp_a * wt64.sum(axis=(0, 1, 2))
    mult, shift = _quant_params(scale, spec.c_out)
    fn = _FUNCS[func]
    img = DramImage(dram_size)

    # Input tensor, channel-block-outer, padded with zp_a (real zero).
    xpad = np.full((hp, wp, cbi * n), zp_a, np.int64)
    xpad[:, :, spec.c_in:] = 0                       # unused channels: weights are 0 there anyway
    xpad[pd:pd + spec.h, pd:pd + spec.w, :spec.c_in] = x
    x_rows = np.concatenate([xpad[:, :, cb * n:(cb + 1) * n].reshape(-1, n) for cb in range(cbi)])
    x_addr = img.alloc(len(x_rows) * bb)
    img.put(x_addr, _rows_to_beats(x_rows, bb))

    wpad = np.zeros((kh, kw, cbi * n, cbo * n), np.int64)
    wpad[:, :, :spec.c_in, :spec.c_out] = wt64
    w_rows = np.concatenate([wpad[ky, kx, cb * n:(cb + 1) * n, pb * n:(pb + 1) * n]
                             for pb in range(cbo) for ky in range(kh) for kx in range(kw)
                             for cb in range(cbi)])
    w_addr = img.alloc(len(w_rows) * bb)
    img.put(w_addr, _rows_to_beats(w_rows, bb))

    padv = lambda v, fill: np.concatenate([np.asarray(v), np.full(cbo * n - spec.c_out, fill)])  # noqa
    b_, m_, s_ = padv(bias_eff, 0), padv(mult, 1 << 23), padv(shift, 24)
    p_bytes = np.concatenate([_params_rows(cfg, b_[pb * n:(pb + 1) * n], m_[pb * n:(pb + 1) * n],
                                           s_[pb * n:(pb + 1) * n], np.full(n, zp_out), fn)
                              for pb in range(cbo)])
    p_addr = img.alloc(len(p_bytes))
    img.put(p_addr, p_bytes)

    y_addr = img.alloc(cbo * ohp * owp * bb)
    border = np.zeros((cbo * ohp * owp, n), np.int64)
    border[:] = zp_out
    img.put(y_addr, _rows_to_beats(border, bb))       # padded output, border = real zero

    tiles = [(oy0, min(tile_h, oh - oy0)) for oy0 in range(0, oh, tile_h)]
    prog = Program()
    prog += [Load(Buf.W, 0, w_addr, seg_rows=len(w_rows)),
             Load(Buf.P, 0, p_addr, seg_rows=3 * cbo),
             Sync(Queue.DMA, signal=True, chan=CH_W)]

    def load_tile(t: int) -> list:
        oy0, th = tiles[t]
        rows_in = (th - 1) * s + kh
        base = (t % nbuf) * a_bank
        return [Load(Buf.A, base + cb * tih * wp, x_addr + ((cb * hp + oy0 * s) * wp) * bb,
                     seg_count=1, seg_rows=rows_in * wp) for cb in range(cbi)]

    prog += load_tile(0) + [Sync(Queue.DMA, signal=True, chan=CH_A),
                            Sync(Queue.COMPUTE, wait=True, chan=CH_W)]
    o = 0
    for t, (oy0, th) in enumerate(tiles):
        nxt = t + 1
        if nxt < len(tiles):
            if nbuf == 2:                              # prefetch the next tile now
                if nxt >= 2:
                    prog.append(Sync(Queue.DMA, wait=True, chan=CH_A))
                prog += load_tile(nxt) + [Sync(Queue.DMA, signal=True, chan=CH_A)]
        prog.append(Sync(Queue.COMPUTE, wait=True, chan=CH_A))
        a_base0 = (t % nbuf) * a_bank
        for pb in range(cbo):
            if o >= nbuf:
                prog.append(Sync(Queue.COMPUTE, wait=True, chan=CH_O))
            acc_addr = (o % nbuf) * o_bank
            ktiles = [(ky, kx, cb) for ky in range(kh) for kx in range(kw) for cb in range(cbi)]
            for j, (ky, kx, cb) in enumerate(ktiles):
                wt_idx = ((pb * kh + ky) * kw + kx) * cbi + cb
                prog.append(Conv(w_addr=wt_idx * n,
                                 a_base=a_base0 + cb * tih * wp + ky * wp + kx,
                                 a_stride_x=s, a_stride_y=s * wp, m_x=ow, m_y=th,
                                 acc_addr=acc_addr, acc=j > 0, act=j == len(ktiles) - 1,
                                 p_addr=3 * pb))
            prog += [Sync(Queue.COMPUTE, signal=True, chan=CH_O),
                     Sync(Queue.DMA, wait=True, chan=CH_O),
                     Store(acc_addr, y_addr + ((pb * ohp + oy0 + pd) * owp + pd) * bb,
                           seg_count=th, seg_rows=ow, dram_stride=owp * bb),
                     Sync(Queue.DMA, signal=True, chan=CH_O)]
            o += 1
        prog.append(Sync(Queue.COMPUTE, signal=True, chan=CH_A))
        if nbuf == 1 and nxt < len(tiles):            # load the next tile only now
            prog += [Sync(Queue.DMA, wait=True, chan=CH_A)] + load_tile(nxt) + \
                    [Sync(Queue.DMA, signal=True, chan=CH_A)]
    prog.append(End())

    # Independent reference: explicit im2col conv, then post-processing.
    acc = conv_reference(x, wt, bias, zp_a, spec).reshape(-1, spec.c_out)
    acc_pad = np.zeros((oh * ow, cbo * n), np.int64)
    acc_pad[:, :spec.c_out] = acc                    # padded channels: acc = 0, neutral params
    y_all = requant(acc_pad, 0, m_, s_, zp_out, fn).reshape(oh, ow, -1)
    y = y_all[:, :, :spec.c_out]
    ypad = np.full((ohp, owp, cbo * n), zp_out, np.int64)  # border written by the host
    ypad[pd:pd + oh, pd:pd + ow, :] = y_all
    y_rows = np.concatenate([ypad[:, :, pb * n:(pb + 1) * n].reshape(-1, n) for pb in range(cbo)])
    expected = _rows_to_beats(y_rows, bb)
    macs = oh * ow * spec.c_out * spec.c_in * kh * kw
    return LayerProgram(prog, img, y_addr, expected,
                        {"y": y, "tiles": len(tiles), "tile_h": tile_h, "macs_useful": macs,
                         "macs_issued": oh * ow * cbo * cbi * kh * kw * n * n})
