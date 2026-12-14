# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""PULSAR ISA v1: fixed 128-bit instructions (docs/isa.md, ADR-0006).

Bit layout (bit 0 = LSB of the little-endian 16-byte word):

  all      [3:0]   opcode
  LOAD     [6:4]   buf (W=0, A=1, P=2, L=3)
  LOAD/STORE
           [23:8]  spad_addr      first scratchpad row
           [55:24] dram_addr      byte address, AXI-beat aligned
           [71:56] seg_count      number of segments (>= 1)
           [87:72] seg_rows       scratchpad rows per segment (>= 1)
           [119:88] dram_stride   bytes between segment starts
  GEMM/CONV/ACT
           [4]     acc            0: overwrite ACC, 1: accumulate into ACC
           [5]     act            fused post-processing: result -> OBUF (not ACC)
           [21:6]  w_addr         first WBUF row of the N x N weight tile
           [37:22] a_base         ABUF row of output pixel (0, 0)
           [53:38] a_stride_x     ABUF row step between output columns
           [69:54] a_stride_y     ABUF row step between output rows
           [81:70] m_x            output columns (>= 1)
           [93:82] m_y            output rows (>= 1)
           [109:94] acc_addr      ACC / OBUF row of output pixel 0 (dense, M rows)
           [121:110] p_addr       PBUF row of the post-processing parameter set
  GEMM/CONV (ADR-0024, only on hardware built with W_PACK; zero = INT8)
           [124:122] w_fmt        weight format: 0 INT8, 1 INT4, 2 INT3, 3 INT2,
                                  4 / 5 / 6 codebook with 4 / 3 / 2-bit indices
           [127:125] w_shift      left shift of the integer formats (group scale); affine
                                  (w_fmt 7): [2] 3-bit codes, [1:0] side-byte select
  POOL     [4]     sum            0: max over the window, 1: sum (INT32)
           [5]     act            result -> post-processing -> OBUF (else raw -> ACC)
           [21:6]  tap_dy         ABUF row step between kernel rows (kernel columns: +1)
           [37:22] .. [121:110]   a_base, a_stride_x/y, m_x, m_y, acc_addr, p_addr as CONV
           [124:122] k_x - 1      kernel width  (1..8)
           [127:125] k_y - 1      kernel height (1..8)
  SYNC     [4]     queue          0: executed by the DMA queue, 1: by the compute queue
           [5]     wait           consume one token sent by the other queue
           [6]     signal         send one token to the other queue
           [9:8]   chan           semaphore channel (4 per direction)
  END      no fields; completes after both queues drain
  LOAD (stage 18, ADR-0030, hardware built with TFM)
           [6:4]   buf = 4 (V): rows of the transformer unit's parameter memory
                   (4 words of 32 bit per row)
           [121:120] idx   0: the address is dram_addr; else dram_addr + index * dram_stride
                   with one segment: 1: TOKEN >> 4, 2: TOKEN >> 2, 3: POS (CSRs)
  VEC      an operation of the transformer unit (compute queue; drains the array first)
           [7:4]   sub     0 EMB, 1 RQ, 2 NORM, 3 ROPE, 4 ATTN, 5 MLP, 6 ARGMAX, 7 CFG
           [23:8]  n       elements
           [39:24] src     first ACC row (EMB, RQ, ARGMAX)
           [55:40] dst     first ABUF row (NORM, ATTN, MLP, RQ to ABUF)
           [71:56] p       first word of the parameter memory
           [87:72] aux     RQ: destination; NORM: -; ROPE: destination; ARGMAX: bit 0 first
           [103:88] aux2   block (KV memory); ARGMAX: token of element 0
           (pulsar.golden.tfm has the operations to the bit)

GEMM is CONV with a_stride_x = 1 and m_y = 1 (the decoder forces them).
ACT reads M = m_x*m_y ACC rows from acc_addr and writes OBUF rows at acc_addr.
POOL reduces, per output pixel (y, x), the k_y x k_x ABUF rows
a_base + y*a_stride_y + x*a_stride_x + i*tap_dy + j lane by lane (ADR-0017).
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from enum import IntEnum


class Op(IntEnum):
    NOP = 0
    LOAD = 1
    STORE = 2
    GEMM = 3
    CONV = 4
    ACT = 5
    SYNC = 6
    END = 7
    POOL = 8
    VEC = 9


class Buf(IntEnum):
    W = 0
    A = 1
    P = 2
    L = 3
    V = 4


class Queue(IntEnum):
    DMA = 0
    COMPUTE = 1


# field name -> (lsb, width), per instruction format
_DMA_FIELDS = {"buf": (4, 3), "spad_addr": (8, 16), "dram_addr": (24, 32),
               "seg_count": (56, 16), "seg_rows": (72, 16), "dram_stride": (88, 32),
               "idx": (120, 2)}
_VEC_FIELDS = {"sub": (4, 4), "n": (8, 16), "src": (24, 16), "dst": (40, 16), "p": (56, 16),
               "aux": (72, 16), "aux2": (88, 16)}
_CMP_FIELDS = {"acc": (4, 1), "act": (5, 1), "w_addr": (6, 16), "a_base": (22, 16),
               "a_stride_x": (38, 16), "a_stride_y": (54, 16), "m_x": (70, 12),
               "m_y": (82, 12), "acc_addr": (94, 16), "p_addr": (110, 12),
               "w_fmt": (122, 3), "w_shift": (125, 3)}
_POOL_FIELDS = {"sum": (4, 1), "act": (5, 1), "tap_dy": (6, 16), "a_base": (22, 16),
                "a_stride_x": (38, 16), "a_stride_y": (54, 16), "m_x": (70, 12),
                "m_y": (82, 12), "acc_addr": (94, 16), "p_addr": (110, 12),
                "k_x_m1": (122, 3), "k_y_m1": (125, 3)}
_SYNC_FIELDS = {"queue": (4, 1), "wait": (5, 1), "signal": (6, 1), "chan": (8, 2)}


def _pack(op: Op, layout: dict, values: dict) -> int:
    word = int(op)
    for name, (lsb, width) in layout.items():
        v = int(values.get(name, 0))
        if not 0 <= v < (1 << width):
            raise ValueError(f"{op.name}.{name}={v} does not fit in {width} bits")
        word |= v << lsb
    return word


def _unpack(word: int, layout: dict) -> dict:
    return {name: (word >> lsb) & ((1 << width) - 1) for name, (lsb, width) in layout.items()}


@dataclass
class Load:
    buf: Buf
    spad_addr: int
    dram_addr: int
    seg_count: int = 1
    seg_rows: int = 1
    dram_stride: int = 0
    idx: int = 0        # 0 none, 1 TOKEN >> 4, 2 TOKEN >> 2, 3 POS (times dram_stride)
    op = Op.LOAD


@dataclass
class Store:
    spad_addr: int
    dram_addr: int
    seg_count: int = 1
    seg_rows: int = 1
    dram_stride: int = 0
    op = Op.STORE


@dataclass
class Conv:
    """GEMM over an output tile of m_y x m_x pixels with 2-D activation addressing."""
    w_addr: int
    a_base: int
    acc_addr: int
    m_x: int
    m_y: int = 1
    a_stride_x: int = 1
    a_stride_y: int = 0
    acc: bool = False
    act: bool = False
    p_addr: int = 0
    w_fmt: int = 0      # weight format (pulsar.wfmt.Fmt); 0 = INT8
    w_shift: int = 0    # left shift of the integer formats
    op = Op.CONV


@dataclass
class Gemm:
    """M = m rows of A starting at a_base (consecutive ABUF rows) times one weight tile."""
    w_addr: int
    a_base: int
    acc_addr: int
    m: int
    acc: bool = False
    act: bool = False
    p_addr: int = 0
    w_fmt: int = 0
    w_shift: int = 0
    op = Op.GEMM


@dataclass
class Act:
    acc_addr: int
    m: int
    p_addr: int = 0
    op = Op.ACT


@dataclass
class Pool:
    """Max (or sum) over a k_y x k_x window for m_y x m_x output pixels (ADR-0017)."""
    a_base: int
    acc_addr: int
    m_x: int
    m_y: int = 1
    a_stride_x: int = 1
    a_stride_y: int = 0
    k_x: int = 1
    k_y: int = 1
    tap_dy: int = 0
    sum: bool = False
    act: bool = True
    p_addr: int = 0
    op = Op.POOL


class Sub(IntEnum):
    """Operations of the transformer unit (VEC)."""
    EMB = 0
    RQ = 1
    NORM = 2
    ROPE = 3
    ATTN = 4
    MLP = 5
    ARGMAX = 6
    CFG = 7


@dataclass
class Vec:
    """An operation of the transformer unit (stage 18, ADR-0030)."""
    sub: int
    n: int = 0
    src: int = 0
    dst: int = 0
    p: int = 0
    aux: int = 0
    aux2: int = 0
    op = Op.VEC


@dataclass
class Sync:
    queue: Queue
    wait: bool = False
    signal: bool = False
    chan: int = 0
    op = Op.SYNC


@dataclass
class End:
    op = Op.END


@dataclass
class Nop:
    op = Op.NOP


Instruction = Load | Store | Conv | Gemm | Act | Pool | Vec | Sync | End | Nop


def encode(i: Instruction) -> int:
    v = {f.name: getattr(i, f.name) for f in fields(i)}
    if i.op in (Op.LOAD, Op.STORE):
        return _pack(i.op, _DMA_FIELDS, v)
    if i.op == Op.VEC:
        return _pack(i.op, _VEC_FIELDS, v)
    if i.op == Op.CONV:
        return _pack(i.op, _CMP_FIELDS, v)
    if i.op == Op.GEMM:
        v.update(m_x=v.pop("m"), m_y=1, a_stride_x=1)
        return _pack(i.op, _CMP_FIELDS, v)
    if i.op == Op.ACT:
        m = v.pop("m")
        v.update(w_fmt=0, w_shift=0)
        if not 1 <= m < 4096:
            raise ValueError("ACT.m must be in [1, 4095]")
        v.update(m_x=m, m_y=1)
        return _pack(i.op, _CMP_FIELDS, v)
    if i.op == Op.POOL:
        kx, ky = v.pop("k_x"), v.pop("k_y")
        if not (1 <= kx <= 8 and 1 <= ky <= 8):
            raise ValueError("POOL kernel must be 1..8 x 1..8")
        v.update(k_x_m1=kx - 1, k_y_m1=ky - 1)
        return _pack(i.op, _POOL_FIELDS, v)
    if i.op == Op.SYNC:
        return _pack(i.op, _SYNC_FIELDS, v)
    return int(i.op)


def decode(word: int) -> Instruction:
    op = Op(word & 0xF)
    if op in (Op.LOAD, Op.STORE):
        f = _unpack(word, _DMA_FIELDS)
        if op == Op.LOAD:
            return Load(buf=Buf(f["buf"]), **{k: f[k] for k in f if k != "buf"})
        return Store(**{k: f[k] for k in f if k not in ("buf", "idx")})
    if op == Op.VEC:
        return Vec(**_unpack(word, _VEC_FIELDS))
    if op == Op.CONV:
        f = _unpack(word, _CMP_FIELDS)
        return Conv(**{**f, "acc": bool(f["acc"]), "act": bool(f["act"])})
    if op == Op.GEMM:
        f = _unpack(word, _CMP_FIELDS)
        return Gemm(w_addr=f["w_addr"], a_base=f["a_base"], acc_addr=f["acc_addr"], m=f["m_x"],
                    acc=bool(f["acc"]), act=bool(f["act"]), p_addr=f["p_addr"],
                    w_fmt=f["w_fmt"], w_shift=f["w_shift"])
    if op == Op.ACT:
        f = _unpack(word, _CMP_FIELDS)
        return Act(acc_addr=f["acc_addr"], m=f["m_x"] * max(f["m_y"], 1), p_addr=f["p_addr"])
    if op == Op.POOL:
        f = _unpack(word, _POOL_FIELDS)
        kx, ky = f.pop("k_x_m1") + 1, f.pop("k_y_m1") + 1
        return Pool(**{**f, "k_x": kx, "k_y": ky, "sum": bool(f["sum"]), "act": bool(f["act"])})
    if op == Op.SYNC:
        f = _unpack(word, _SYNC_FIELDS)
        return Sync(queue=Queue(f["queue"]), wait=bool(f["wait"]), signal=bool(f["signal"]),
                    chan=f["chan"])
    return End() if op == Op.END else Nop()


def as_conv(i: Conv | Gemm | Act) -> Conv:
    """Normalize any compute instruction to the CONV form the hardware executes."""
    if isinstance(i, Conv):
        return i
    if isinstance(i, Gemm):
        return Conv(w_addr=i.w_addr, a_base=i.a_base, acc_addr=i.acc_addr, m_x=i.m, m_y=1,
                    a_stride_x=1, a_stride_y=0, acc=i.acc, act=i.act, p_addr=i.p_addr,
                    w_fmt=i.w_fmt, w_shift=i.w_shift)
    raise TypeError(i)


class Program(list):
    """A list of instructions with binary serialization (16 bytes each, little-endian)."""

    def to_bytes(self) -> bytes:
        return b"".join(encode(i).to_bytes(16, "little") for i in self)

    @classmethod
    def from_bytes(cls, data: bytes) -> "Program":
        return cls(decode(int.from_bytes(data[k:k + 16], "little"))
                   for k in range(0, len(data), 16))
