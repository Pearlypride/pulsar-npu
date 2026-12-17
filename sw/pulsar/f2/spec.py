# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""F2 configurations of PULSAR and the register map of the CL (fpga/aws_f2, ADR-0021)."""
from __future__ import annotations

from dataclasses import dataclass, replace

from pulsar.config import PulsarConfig
from pulsar.perf.axi_mem import MemTiming
from pulsar.perf.f2 import (F2_DDR4, F2_MHZ, F2_SRAM, F2_SRAM16, PROBE, SRAM16_AW, SRAM_AW,  # noqa: F401
                            F2Path, PortProbe)

# ------------------------------------------------------------------ OCL (AppPF BAR0)
CSR_CTRL, CSR_STATUS, CSR_PROG, CSR_ID, CSR_CNT0 = 0x00, 0x04, 0x08, 0x0C, 0x10
CSR_TOKEN, CSR_POS, CSR_NEXT = 0x40, 0x44, 0x48      # transformer unit (stage 18, ADR-0030)
COUNTERS = ["cycles", "array_rows", "array_wait_data", "array_wait_drain", "array_starve",
            "dma_busy", "dma_wait_sync", "insns", "prologue", "array_wait_data_steady"]
CL = 0x1000
CL_MAGIC, CL_CONFIG, CL_STATUS, CL_CLK_MHZ = CL + 0x00, CL + 0x04, CL + 0x08, CL + 0x0C
CL_CYCLES_LO, CL_CYCLES_HI, CL_GLOBAL_LO, CL_GLOBAL_HI = CL + 0x10, CL + 0x14, CL + 0x18, CL + 0x1C
CL_SCRATCH, CL_PCIS_WR = CL + 0x20, CL + 0x24
# Stage 14 (CONFIG bit 27): memory select, start time of the last run, port probes
CL_MEM_SEL, CL_RUN_T_LO, CL_RUN_T_HI = CL + 0x28, CL + 0x30, CL + 0x34
CL_PROBE_DDR, CL_PROBE_SRAM = CL + 0x80, CL + 0xC0     # 16 registers each (PROBE)
ST_DDR_READY, ST_IRQ, ST_BUSY, ST_MEM_SEL, ST_SRAM_QFULL = 1, 2, 4, 8, 16
MEM_DDR4, MEM_SRAM = "ddr4", "sram"
MAGIC = 0x50463201
GLOBAL_NS = 4.0             # sh_cl_glcount0 tick

# PCIe IDs of the AFI (fpga/aws_f2/cl_id_defines.vh)
VENDOR_ID, DEVICE_ID = 0x1D0F, 0xF0AA


@dataclass(frozen=True)
class F2Spec:
    name: str
    cfg: PulsarConfig
    clock_mhz: float = F2_MHZ
    mem: MemTiming = F2_DDR4
    dram_bytes: int = 1 << 30     # address space the compiler may use (of the 64 GB DIMM)
    align: int = 4096
    note: str = ""
    # Vivado use_dsp on the PE multiply-add (rtl/pe/pulsar_pe.sv USE_DSP). Off for n16:
    # its timing closed with LUT multipliers (ADR-0021), so the mapping stays as built.
    use_dsp: bool = False
    # On-chip memory of the CL (stage 14, ADR-0028): 2**sram_aw beats of 64 bytes, 0 = the
    # CL has none; ``sram`` is its timing (exact). ``memory`` says which memory this spec
    # describes a run on: ``mem`` is then that memory's timing (see on_sram()).
    sram_aw: int = 0
    sram: MemTiming = F2_SRAM
    memory: str = MEM_DDR4
    # Compiler: start every STORE segment on a beat of this many bytes (0 = off, the layout
    # of stages 8 - 13). 64 = the sh_ddr data width (stage 14, pulsar-f2 --store-align).
    # store_groups = 4 (the DDR4 bank groups) also spreads the last beats of the segments.
    store_beat: int = 0
    store_groups: int = 0

    # Stage 23 (ADR-0033): banks of 1 MiB the memory really has, when that is not the whole
    # address space of 2**sram_aw beats (0: all of it), and how many of them, the last ones,
    # are built from block RAM instead of UltraRAM. Every bank has the same timing.
    sram_banks: int = 0
    sram_bram_banks: int = 0
    kv_bram: bool = False         # the key / value memory of the transformer unit in block RAM

    @property
    def sram_space(self) -> int:
        """Bytes of the address space of the on-chip memory (what the CL register CONFIG says)."""
        return (64 << self.sram_aw) if self.sram_aw else 0

    @property
    def sram_bytes(self) -> int:
        """Bytes of on-chip memory that are there."""
        return (self.sram_banks << 20) if self.sram_banks else self.sram_space

    def on_sram(self) -> "F2Spec":
        """This configuration with the on-chip memory selected (CL register MEM_SEL)."""
        if not self.sram_aw:
            raise ValueError(f"configuration {self.name} has no on-chip memory")
        return replace(self, mem=self.sram, memory=MEM_SRAM, dram_bytes=self.sram_bytes)

    def config_word(self) -> int:
        """The CL register CONFIG of this build."""
        c = self.cfg
        return (c.n | (c.axi_w << 8) | (int(c.tfm) << 23) | (int(c.w_pack) << 24) | (int(c.w_aff) << 25)
                | (int(c.w_zp) << 26) | (1 << 27) | ((self.sram_aw - 10 if self.sram_aw else 0) << 28))

    def path(self, timing: MemTiming | None = None, probe: PortProbe | None = None) -> F2Path:
        """The cycle model of PULSAR's memory path from an idle state."""
        return F2Path(timing or self.mem, self.cfg.beat_bytes, probe=probe)

    def cl_params(self) -> dict[str, int]:
        """Parameters of pulsar_cl_core for this configuration (simulation)."""
        return {**self.cfg.rtl_params(),
                **({"SRAM_AW": self.sram_aw, "SRAM_RD_LAT": self.sram.rd_latency,
                    "SRAM_B_LAT": self.sram.b_latency} if self.sram_aw else {}),
                **({"SRAM_NBANK": self.sram_banks, "SRAM_NBRAM": self.sram_bram_banks} if self.sram_banks else {}),
                **({"KV_BRAM": 1} if self.kv_bram else {})}

    def defines(self) -> str:
        """cl_pulsar_defines.vh for this configuration."""
        p = self.cfg.rtl_params()
        rows = [("N", p["N"]), ("AXI_DATA_W", p["AXI_DATA_W"]), ("WBUF_ROWS", p["WBUF_ROWS"]),
                ("ABUF_ROWS", p["ABUF_ROWS"]), ("ACC_ROWS", p["ACC_ROWS"]),
                ("PBUF_ROWS", p["PBUF_ROWS"]), ("DMA_MAX_OUT", p["DMA_MAX_OUT"]),
                ("RQ_LANES", p["RQ_LANES"]), ("DSP_CHAIN", 0),
                ("ACT_LUT", int(self.cfg.act_lut)), ("USE_DSP", int(self.use_dsp)),
                ("W_PACK", int(self.cfg.w_pack)), ("W_AFF", int(self.cfg.w_aff)),
                ("W_ZP", int(self.cfg.w_zp)), ("W_PAR", self.cfg.w_par), ("TFM", int(self.cfg.tfm)), ("KV_ROWS", self.cfg.kv_rows),
                ("KV_LAT", self.cfg.kv_lat), ("AMAX_PAR", self.cfg.amax_par), ("SRAM_AW", self.sram_aw),
                ("SRAM_RD_LAT", self.sram.rd_latency), ("SRAM_B_LAT", self.sram.b_latency),
                ("SRAM_NBANK", self.sram_banks), ("SRAM_NBRAM", self.sram_bram_banks),
                ("KV_BRAM", int(self.kv_bram)), ("VEC_AW", self.cfg.vec_len.bit_length() - 1)]
        body = "\n".join(f"`define PULSAR_{k} {v}" for k, v in rows)
        return ("// SPDX-License-Identifier: Apache-2.0\n// Copyright 2026 The PULSAR Authors\n"
                f"//\n// F2 configuration \"{self.name}\" (written by scripts/f2_build.sh from "
                "pulsar.f2.spec).\n`ifndef CL_PULSAR_DEFINES\n`define CL_PULSAR_DEFINES\n"
                f"{body}\n`endif\n")


# Main: the KV260 configuration of the RTL (N = 16, 128-bit port, the scratchpads of the
# stage-4 benchmarks) at the shell clock. Second: N = 32 (1,024 MACs), 256-bit port.
N16 = F2Spec("n16", PulsarConfig(), note="main: N = 16 at clk_main_a0 = 250 MHz")
N32 = F2Spec("n32", PulsarConfig(n=32, axi_w=256), note="second: N = 32 at 250 MHz "
             "(timing closure unknown until the Vivado build)", use_dsp=True)
# Stage 14: N = 16 with the weight decoder v2 (packed and affine formats, zero points) and
# 1 MiB of on-chip memory next to the DDR4 (MEM_SEL picks one; ADR-0028).
N16V2 = F2Spec("n16v2", PulsarConfig(w_pack=True, w_aff=True, w_zp=True), sram_aw=SRAM_AW,
               note="N = 16, weight decoder v2, 1 MiB on-chip memory + DDR4, 250 MHz")
# The same without the weight decoder: the fallback AFI if the decoder's logic does not close
# timing at 250 MHz next to the on-chip memory (INT8 networks only).
N16S = F2Spec("n16s", PulsarConfig(), sram_aw=SRAM_AW,
              note="N = 16, INT8 only, 1 MiB on-chip memory + DDR4, 250 MHz")
# Stage 15: n16v2 with 16 MiB of on-chip memory (16 banks of 1 MiB behind a register tree,
# read latency 16 instead of 10; ADR-0029): ResNet-18 with AF4 weights fits whole.
N16V3 = F2Spec("n16v3", PulsarConfig(w_pack=True, w_aff=True, w_zp=True), sram_aw=SRAM16_AW,
               sram=F2_SRAM16,
               note="N = 16, weight decoder v2, 16 MiB on-chip memory + DDR4, 250 MHz")
# Stage 18: n16v3 with the transformer unit (VEC instructions, 1 MiB key / value memory in
# 32 more UltraRAM blocks; ADR-0030): a small language model runs whole on the chip.
N16T = F2Spec("n16t", PulsarConfig(w_pack=True, w_aff=True, w_zp=True, tfm=True), sram_aw=SRAM16_AW,
              sram=F2_SRAM16,
              note="N = 16, weight decoder v2, transformer unit, 16 MiB on-chip memory + DDR4")
# Stage 22 (ADR-0032): n16t with the weight path as wide as the on-chip memory. A 512-bit
# port (no width converter), WBUF rows of 512 bit (the same bits as 1,024 rows of 128),
# eight weight rows per cycle into the array. 8- and 4-bit weight formats. ARGMAX compares
# 16 logits per cycle.
N16W = F2Spec("n16w", PulsarConfig(w_pack=True, w_aff=True, w_zp=True, tfm=True, axi_w=512, w_par=8,
                                   wbuf_rows=256, amax_par=16), sram_aw=SRAM16_AW, sram=F2_SRAM16,
              note="N = 16, 512-bit weight path (8 weight rows per cycle), transformer unit, "
                   "16 MiB on-chip memory + DDR4")
# Stage 23 (ADR-0033): n16w for a model of 42 M weights on one card. 28 MiB of on-chip memory
# in an address space of 32: 25 banks of UltraRAM and 3 of block RAM, all with the timing of
# the 16 MiB memory; the key / value memory of 8 layers (2 MiB) in block RAM, read latency 8
# (inside the fixed flush of a pass: no cycle count depends on it); vectors of 2,048 elements
# and 512 WBUF rows for an MLP of 1,376.
N16X = F2Spec("n16x", PulsarConfig(w_pack=True, w_aff=True, w_zp=True, tfm=True, axi_w=512, w_par=8,
                                   wbuf_rows=512, amax_par=16, kv_rows=131072, kv_lat=8, vec_len=2048),
              sram_aw=SRAM16_AW + 1, sram=F2_SRAM16, sram_banks=28, sram_bram_banks=3, kv_bram=True,
              note="N = 16, 512-bit weight path, transformer unit for 8 layers of d = 512, "
                   "28 MiB on-chip memory (25 UltraRAM + 3 block RAM banks) + DDR4")
CONFIGS = {s.name: s for s in (N16, N32, N16V2, N16S, N16V3, N16T, N16W, N16X)}


def with_timing(spec: F2Spec, timing: MemTiming) -> F2Spec:
    return replace(spec, mem=timing)
