# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Hardware configuration shared by the golden models, the compiler and the tests.

Mirrors the top-level parameters of ``rtl/top/pulsar_top.sv``.
"""
from __future__ import annotations

from dataclasses import dataclass

IN_W = 8
ACC_W = 32
INSN_BITS = 128
RQ_MULT_W = 24  # unsigned requantization multiplier width (ADR-0008)


@dataclass(frozen=True)
class PulsarConfig:
    n: int = 16              # array is N x N
    axi_w: int = 128         # AXI4 data width (bits), power of two, >= N*8
    wbuf_rows: int = 1024    # weight scratchpad rows (N x INT8 each)
    abuf_rows: int = 4096    # activation scratchpad rows (N x INT8 each)
    acc_rows: int = 1024     # accumulator rows (N x INT32); output buffer has the same depth
    pbuf_rows: int = 192     # post-processing parameter rows (N x 32 bit); 3 rows per set
    dma_outstanding: int = 4  # DMA bursts in flight per direction (ADR-0012)
    rq_lanes: int = 0        # requantization lanes; 0 = N (one per channel), else shared
                             # time-multiplexed unit with rq_lanes lanes (ADR-0013)
    act_lut: bool = True     # activation table (FUNC_LUT) present in post-processing
    w_pack: bool = False     # packed weight formats + weight decoder (ADR-0024, RTL W_PACK)
    w_aff: bool = False      # affine formats AF4 / AF3: 4-bit multiplier per lane and tile
                             # group (decoder v2, ADR-0027, RTL W_AFF); needs w_pack
    w_zp: bool = False       # zero point per lane and tile group (RTL W_ZP); needs w_aff
    w_par: int = 1           # weight rows the decoder hands the array per cycle (ADR-0032, RTL
                             # W_PAR). 1: one row per beat, a WBUF row is N bytes. > 1: a WBUF
                             # row is one AXI beat of N * w_par / 2 bytes (w_par rows of 4-bit
                             # codes or w_par / 2 rows of INT8); 8- and 4-bit formats only
    tfm: bool = False        # transformer unit: VEC instructions, LOAD V, indexed LOAD
    kv_rows: int = 65536     # its key / value memory: rows of N bytes (blocks * context * 2 * d / N)
    kv_lat: int = 3          # read latency of that memory, cycles
    vec_len: int = 1024      # longest vector of the unit (its vector memories; RTL VEC_AW): a
                             # power of two, at least max(d, ffn) of the model (stage 23)
    amax_par: int = 1        # logits ARGMAX compares per cycle (ADR-0032, option D; RTL
                             # AMAX_PAR): 1, or N with a beat of N words of 32 bit. Then a
                             # V row keeps its whole beat for ARGMAX (N multipliers)
                             # (stage 18, ADR-0030, RTL TFM)

    def __post_init__(self) -> None:
        if self.axi_w & (self.axi_w - 1) or self.axi_w < self.n * IN_W:
            raise ValueError("axi_w must be a power of two >= N*8")
        if (self.n * 32) % self.axi_w:
            raise ValueError("N*32 must be a multiple of axi_w (parameter rows)")
        if 256 % (self.axi_w // 8):
            raise ValueError("axi_w/8 must divide 256 (activation LUT rows)")
        if self.amax_par != 1 and (not self.tfm or self.amax_par != self.n or self.axi_w != self.n * 32):
            raise ValueError("amax_par: 1, or N with tfm and axi_w = N * 32")
        if self.vec_len & (self.vec_len - 1) or not 1024 <= self.vec_len <= 4096:
            raise ValueError("vec_len: 1024, 2048 or 4096")
        if self.w_pack and self.n < 4:
            raise ValueError("w_pack needs N >= 4 (codebook row of 128 bits)")
        if self.w_aff and not self.w_pack:
            raise ValueError("w_aff needs w_pack (the affine formats live in the decoder)")
        if self.w_zp and not self.w_aff:
            raise ValueError("w_zp needs w_aff")
        if self.w_par != 1:
            if not self.w_pack or self.w_par < 2 or self.w_par % 2 or self.n % self.w_par:
                raise ValueError("w_par needs w_pack and must be an even divisor of N")
            if self.axi_w != self.n * 4 * self.w_par:
                raise ValueError("w_par: a WBUF row must be one AXI beat (axi_w = N * 4 * w_par)")
        if self.rq_lanes and (self.rq_lanes >= self.n or self.n % self.rq_lanes):
            raise ValueError("rq_lanes must be 0 or a proper divisor of N")

    @property
    def beat_bytes(self) -> int:
        return self.axi_w // 8

    @property
    def wrow_bytes(self) -> int:
        """Bytes of one WBUF row (one AXI beat of a LOAD W; the low N bytes when w_par = 1)."""
        return self.n if self.w_par == 1 else self.n * self.w_par // 2

    def tile_rows(self, fmt: int) -> int:
        """WBUF rows (= AXI beats in DRAM) of one packed N x N tile of format ``fmt``
        (pulsar.wfmt.Fmt). The bytes of a tile are the same for every w_par."""
        from .wfmt.formats import bits_of
        bits = bits_of(fmt)
        if self.w_par != 1 and bits not in (4, 8):
            raise ValueError("w_par > 1: 8- and 4-bit weight formats only")
        return -(-self.n * self.n * bits // (8 * self.wrow_bytes))

    def burst_beats(self, bits: int = 8) -> int:
        """Beats of the weight burst of a tile with ``bits``-wide codes."""
        return self.n if self.w_par == 1 else self.n * self.n * bits // (8 * self.wrow_bytes)

    @property
    def cb_load_cycles(self) -> int:
        """Cycles a codebook / affine tile spends on its side row before the burst (the
        wide decoder reads the row under the first beat)."""
        return 2 if self.w_par == 1 else 0

    @property
    def p_row_beats(self) -> int:
        """AXI beats per parameter row (N x 32 bit)."""
        return self.n * 32 // self.axi_w

    @property
    def lut_rows(self) -> int:
        return 256 // self.beat_bytes

    def rtl_params(self) -> dict[str, int]:
        return {"N": self.n, "AXI_DATA_W": self.axi_w, "WBUF_ROWS": self.wbuf_rows,
                "ABUF_ROWS": self.abuf_rows, "ACC_ROWS": self.acc_rows,
                "PBUF_ROWS": self.pbuf_rows, "DMA_MAX_OUT": self.dma_outstanding,
                "RQ_LANES": self.rq_lanes or self.n,
                **({} if self.act_lut else {"ACT_LUT": 0}),
                **({"W_PACK": 1} if self.w_pack else {}),
                **({"W_AFF": 1} if self.w_aff else {}), **({"W_ZP": 1} if self.w_zp else {}),
                **({"W_PAR": self.w_par} if self.w_par != 1 else {}),
                **({"TFM": 1, "KV_ROWS": self.kv_rows, "KV_LAT": self.kv_lat} if self.tfm else {}),
                **({"VEC_AW": self.vec_len.bit_length() - 1} if self.vec_len != 1024 else {}),
                **({"AMAX_PAR": self.amax_par} if self.amax_par != 1 else {})}

    @property
    def wdec_latency(self) -> int:
        """Cycles the weight decoder adds to the weight path (0 without it)."""
        return 2 if self.w_pack else 0
