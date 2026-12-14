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
    tfm: bool = False        # transformer unit: VEC instructions, LOAD V, indexed LOAD
    kv_rows: int = 65536     # its key / value memory: rows of N bytes (blocks * context * 2 * d / N)
    kv_lat: int = 3          # read latency of that memory, cycles
                             # (stage 18, ADR-0030, RTL TFM)

    def __post_init__(self) -> None:
        if self.axi_w & (self.axi_w - 1) or self.axi_w < self.n * IN_W:
            raise ValueError("axi_w must be a power of two >= N*8")
        if (self.n * 32) % self.axi_w:
            raise ValueError("N*32 must be a multiple of axi_w (parameter rows)")
        if 256 % (self.axi_w // 8):
            raise ValueError("axi_w/8 must divide 256 (activation LUT rows)")
        if self.w_pack and self.n < 4:
            raise ValueError("w_pack needs N >= 4 (codebook row of 128 bits)")
        if self.w_aff and not self.w_pack:
            raise ValueError("w_aff needs w_pack (the affine formats live in the decoder)")
        if self.w_zp and not self.w_aff:
            raise ValueError("w_zp needs w_aff")
        if self.rq_lanes and (self.rq_lanes >= self.n or self.n % self.rq_lanes):
            raise ValueError("rq_lanes must be 0 or a proper divisor of N")

    @property
    def beat_bytes(self) -> int:
        return self.axi_w // 8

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
                **({"TFM": 1, "KV_ROWS": self.kv_rows, "KV_LAT": self.kv_lat} if self.tfm else {})}

    @property
    def wdec_latency(self) -> int:
        """Cycles the weight decoder adds to the weight path (0 without it)."""
        return 2 if self.w_pack else 0
