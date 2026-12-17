# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""pulsar_tfm vs pulsar.golden.tfm.TfmUnit (bit-exact) and pulsar.perf.tfm.vec_cycles
(the cycles of every operation, independent of data).

cocotb test:
  tokens   several tokens of a random "decoder block" in the order the compiler emits:
           EMB, NORM, RQ -> ta, ROPE -> q, RQ -> ta, ROPE -> key, RQ -> value, ATTN,
           RQ -> residual, NORM, RQ -> ta / tb, MLP, RQ -> ABUF, ARGMAX in two parts.
           After every operation: all ABUF rows, NEXT and the cycle count. Positions 0,
           1, ... and the last of the context; one token with an all-zero residual.
"""
from __future__ import annotations

from types import SimpleNamespace

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

import simlib
from pulsar.golden import tfm as G
from pulsar.isa.encoding import Sub, Vec, encode
from pulsar.perf.tfm import vec_cycles

N = 16


def pack(vals, w):
    word = 0
    for i, v in enumerate(vals):
        word |= (int(v) & ((1 << w) - 1)) << (i * w)
    return word


def raw(m, sh, e=0):
    """Parameter words from any 16-bit m (the model's word() keeps m below 2**15)."""
    m, sh, e = (np.asarray(v, np.int64) for v in (m, sh, e))
    return ((m & 0xFFFF) | (e << 16) | (sh << 22)).astype(np.uint32)


class TB:
    def __init__(self, dut):
        self.dut = dut
        p = simlib.param
        self.d, self.heads, self.ctx, self.blocks, self.f = (p("TD", 64), p("TH", 2), p("TC", 16), p("TB", 2),
                                                             p("TF", 96))
        self.hd = self.d // self.heads
        self.rng = np.random.default_rng(simlib.seed_from_env())
        self.cfg = SimpleNamespace(n=N, amax_par=1)
        self.acc = np.zeros((p("ACC_ROWS", 128), N), np.int64)
        self.abuf = np.zeros((p("ABUF_ROWS", 64), N), np.int64)      # the model's
        self.hw_abuf = np.zeros_like(self.abuf)                      # what the DUT wrote
        self.lut = np.zeros(256, np.int64)
        self.g = G.TfmUnit(N, kv_positions=self.ctx, kv_blocks=self.blocks, kv_d=self.d, vec_len=1 << p("VEC_AW", 10))
        self.vrow = 0
        self.ops = 0

    async def start(self):
        d = self.dut
        Clock(d.clk_i, 10, unit="ns").start(start_high=False)
        for s in ("start_i", "insn_i", "token_i", "pos_i", "acc_rdata_i", "vp_we_i", "lut_we_i"):
            getattr(d, s).value = 0
        d.rst_i.value = 1
        await FallingEdge(d.clk_i)
        await FallingEdge(d.clk_i)
        d.rst_i.value = 0
        cocotb.start_soon(self.memories())

    async def memories(self):
        """ACC with one cycle of read latency; ABUF writes."""
        d, pend = self.dut, None
        while True:
            await FallingEdge(d.clk_i)
            if pend is not None:
                d.acc_rdata_i.value = pack(self.acc[pend], 32)
            pend = int(d.acc_raddr_o.value) if int(d.acc_re_o.value) else None
            if int(d.ab_we_o.value):
                w = int(d.ab_wdata_o.value)
                b = np.array([(w >> (8 * i)) & 0xFF for i in range(N)])
                self.hw_abuf[int(d.ab_waddr_o.value)] = np.where(b >= 128, b - 256, b)

    async def words(self, words, off=None):
        """Write parameter words through the LOAD V port; returns the index of the first."""
        d = self.dut
        off = int(self.rng.integers(0, 4)) if off is None else off
        words = np.concatenate([self.rng.integers(0, 1 << 32, off, dtype=np.uint64).astype(np.uint32),
                                np.asarray(words, np.uint32)])
        words = np.pad(words, (0, -len(words) % 4))
        if self.vrow + len(words) // 4 > 1024:
            self.vrow = 0
        p = self.vrow * 4 + off
        for r in range(len(words) // 4):
            d.vp_we_i.value = 1
            d.vp_row_i.value = self.vrow + r
            d.vp_data_i.value = pack(words[4 * r:4 * r + 4], 32)
            await FallingEdge(d.clk_i)
        d.vp_we_i.value = 0
        self.g.vp[self.vrow * 4:self.vrow * 4 + len(words)] = words
        self.vrow += len(words) // 4
        return p

    async def set_lut(self):
        d = self.dut
        self.lut = self.rng.integers(-128, 128, 256)
        for r in range(16):
            d.lut_we_i.value = 1
            d.lut_row_i.value = r
            d.lut_data_i.value = pack(self.lut[16 * r:16 * r + 16], 8)
            await FallingEdge(d.clk_i)
        d.lut_we_i.value = 0

    async def op(self, vec: Vec, what: str):
        d = self.dut
        d.insn_i.value = encode(vec)
        d.start_i.value = 1
        await FallingEdge(d.clk_i)
        d.start_i.value = 0
        cycles = 1
        while not int(d.done_o.value):
            await FallingEdge(d.clk_i)
            cycles += 1
            assert cycles < 200_000, what
        await FallingEdge(d.clk_i)          # the write of the last row has happened by now
        self.g.run(self, vec)
        want = vec_cycles(vec, self.d, self.heads, self.hd, self.ctx)
        assert cycles == want, f"{what}: {cycles} cycles, the formula says {want}"
        bad = np.argwhere(self.hw_abuf != self.abuf)
        assert not len(bad), (f"{what} (token {self.g.token}, pos {self.g.pos}): ABUF row {bad[0][0]} "
                              f"lane {bad[0][1]}: {self.hw_abuf[bad[0][0]].tolist()} != "
                              f"{self.abuf[bad[0][0]].tolist()}")
        if Sub(vec.sub) == Sub.ARGMAX:
            assert int(d.next_o.value) == self.g.next, what
        self.ops += 1

    def fill_acc(self, rows, mag):
        self.acc[:rows] = self.rng.integers(-mag, mag + 1, (rows, N))
        k = self.rng.integers(0, rows * N, 4)
        self.acc.reshape(-1)[k] = self.rng.choice([-(1 << 31), (1 << 31) - 1], 4)

    async def rq(self, n, aux, what, sh=(24, 30), mag=1 << 20, **kw):
        self.fill_acc(n // N, mag)
        p = await self.words(raw(self.rng.integers(0, 1 << 16, n), self.rng.integers(*sh, n)))
        await self.op(Vec(Sub.RQ, n=n, src=0, p=p, aux=aux, **kw), what)

    async def rope(self, aux, blk, what):
        h2 = self.hd // 2
        await self.rq(self.d, G.RQ_TA, "RQ ta")
        ang = self.rng.uniform(-np.pi, np.pi, h2)
        cs = (np.rint(np.cos(ang) * (1 << 14)).astype(np.int64) & 0xFFFF) \
            | ((np.rint(np.sin(ang) * (1 << 14)).astype(np.int64) & 0xFFFF) << 16)
        p = await self.words(cs)
        await self.op(Vec(Sub.ROPE, n=self.d, p=p, aux=aux, aux2=blk), what)

    async def fill_kv(self):
        """Keys and values of every block and position (the memory starts undefined; a
        program writes position p before any token at a later position reads it)."""
        for blk in range(self.blocks):
            for pos in range(self.ctx):
                self.dut.pos_i.value = pos
                self.g.pos = pos
                await self.rope(G.ROPE_K_DST, blk, "ROPE k (fill)")
                await self.rq(self.d, G.RQ_V, "RQ v (fill)", aux2=blk)

    async def token(self, tok, pos, zero=False):
        d, g, rng = self.dut, self.g, self.rng
        dd, f = self.d, self.f
        d.token_i.value, d.pos_i.value = tok, pos
        g.token, g.pos = tok, pos
        blk = int(rng.integers(0, self.blocks))
        a_h, a_a, a_m = int(rng.integers(0, 8)), 16 + int(rng.integers(0, 8)), 32 + int(rng.integers(0, 8))
        # EMB
        self.acc[:dd] = rng.integers(-128, 128, (dd, N))
        self.acc[:4] = rng.integers(-(1 << 15), 1 << 15, (4, N))
        mrow = np.zeros(4, np.uint32) if zero else rng.integers(1 << 28, 1 << 31, 4).astype(np.uint32)
        p = await self.words(np.concatenate([mrow, raw(rng.integers(0, 1 << 16, dd), rng.integers(36, 44, dd))]), 0)
        await self.op(Vec(Sub.EMB, n=dd, src=0, p=p), "EMB")

        async def norm(dst, what):
            p = await self.words(raw(rng.integers(-(1 << 15), 1 << 15, dd), rng.integers(43, 51, dd),
                                     rng.integers(0, 4, dd)))
            await self.op(Vec(Sub.NORM, dst=dst, p=p), what)

        await norm(a_h, "NORM 1")
        await self.rope(G.ROPE_Q_DST, blk, "ROPE q")
        await self.rope(G.ROPE_K_DST, blk, "ROPE k")
        await self.rq(dd, G.RQ_V, "RQ v", aux2=blk)
        p = await self.words(np.concatenate([raw([rng.integers(1 << 12, 1 << 16)], [rng.integers(16, 22)]),
                                             raw(rng.integers(0, 1 << 16, dd), rng.integers(16, 24, dd))]))
        await self.op(Vec(Sub.ATTN, n=dd, dst=a_a, p=p, aux2=blk), "ATTN")
        await self.rq(dd, G.RQ_XADD, "RQ x", sh=(18, 28))
        await norm(a_m, "NORM 2")
        await self.rq(f, G.RQ_TA, "RQ ta f")
        await self.rq(f, G.RQ_TB, "RQ tb f")
        await self.set_lut()
        p = await self.words(raw(rng.integers(0, 1 << 16, f), rng.integers(16, 26, f)))
        await self.op(Vec(Sub.MLP, n=f, dst=a_h, p=p), "MLP")
        await self.rq(f, G.RQ_ABUF, "RQ abuf", dst=a_m)
        for first, n0 in ((1, 48), (0, 32)):
            self.fill_acc(n0 // N, 1 << 24)
            if rng.integers(0, 2):                       # ties: the first largest wins
                self.acc[0, 3:9] = self.acc[0, 3]
            w = rng.integers(0, 1 << 32, n0, dtype=np.uint64).astype(np.uint32)
            w[3:9] = w[3]
            p = await self.words(w)
            await self.op(Vec(Sub.ARGMAX, n=n0, src=0, p=p, aux=first, aux2=int(rng.integers(0, 30000))),
                          "ARGMAX")


@cocotb.test()
async def tokens(dut):
    tb = TB(dut)
    await tb.start()
    await tb.op(Vec(Sub.CFG, n=tb.d, src=tb.heads, dst=tb.hd, p=tb.ctx, aux=tb.blocks), "CFG")
    rng = tb.rng
    await tb.fill_kv()
    for k, pos in enumerate([0, 1, 2, 3, tb.ctx - 1, 5, tb.ctx - 2]):
        await tb.token(int(rng.integers(0, 32000)), pos, zero=k == 3)
    cocotb.log.info("%d operations equal the model and the cycle formula", tb.ops)


# the last case (stage 23): vectors of 2,048 elements, the key / value memory in block RAM slices
@pytest.mark.parametrize("d,heads,ctx,f,kv_lat", [(64, 2, 16, 96, 3), (96, 6, 32, 128, 2), (128, 2, 16, 160, 4),
                                                  (128, 2, 16, 1104, 8)])
def test_tfm(d, heads, ctx, f, kv_lat):
    blocks = 2
    big = {"VEC_AW": 11, "KV_BRAM": 1, "KV_ROWS": 32768} if f > 1024 else {}
    simlib.run("pulsar_tfm", "test_tfm",
               {"ACC_ROWS": 128, "ABUF_ROWS": 128 if big else 64,
                "KV_ROWS": 1 << (blocks * ctx * 2 * d // N - 1).bit_length(), "KV_LAT": kv_lat, **big},
               block="tfm", extra_env={"PULSAR_P_TD": str(d), "PULSAR_P_TH": str(heads), "PULSAR_P_TC": str(ctx),
                                       "PULSAR_P_TB": str(blocks), "PULSAR_P_TF": str(f)})
