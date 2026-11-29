# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""F2 configurations of PULSAR and the register map of the CL (fpga/aws_f2, ADR-0021)."""
from __future__ import annotations

from dataclasses import dataclass, replace

from pulsar.config import PulsarConfig
from pulsar.perf.axi_mem import MemTiming
from pulsar.perf.f2 import F2_DDR4, F2_MHZ, F2Path

# ------------------------------------------------------------------ OCL (AppPF BAR0)
CSR_CTRL, CSR_STATUS, CSR_PROG, CSR_ID, CSR_CNT0 = 0x00, 0x04, 0x08, 0x0C, 0x10
COUNTERS = ["cycles", "array_rows", "array_wait_data", "array_wait_drain", "array_starve",
            "dma_busy", "dma_wait_sync", "insns", "prologue", "array_wait_data_steady"]
CL = 0x1000
CL_MAGIC, CL_CONFIG, CL_STATUS, CL_CLK_MHZ = CL + 0x00, CL + 0x04, CL + 0x08, CL + 0x0C
CL_CYCLES_LO, CL_CYCLES_HI, CL_GLOBAL_LO, CL_GLOBAL_HI = CL + 0x10, CL + 0x14, CL + 0x18, CL + 0x1C
CL_SCRATCH, CL_PCIS_WR = CL + 0x20, CL + 0x24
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

    def path(self, timing: MemTiming | None = None) -> F2Path:
        """The cycle model of PULSAR's memory path from an idle state."""
        return F2Path(timing or self.mem, self.cfg.beat_bytes)

    def defines(self) -> str:
        """cl_pulsar_defines.vh for this configuration."""
        p = self.cfg.rtl_params()
        rows = [("N", p["N"]), ("AXI_DATA_W", p["AXI_DATA_W"]), ("WBUF_ROWS", p["WBUF_ROWS"]),
                ("ABUF_ROWS", p["ABUF_ROWS"]), ("ACC_ROWS", p["ACC_ROWS"]),
                ("PBUF_ROWS", p["PBUF_ROWS"]), ("DMA_MAX_OUT", p["DMA_MAX_OUT"]),
                ("RQ_LANES", p["RQ_LANES"]), ("DSP_CHAIN", 0),
                ("ACT_LUT", int(self.cfg.act_lut)), ("USE_DSP", int(self.use_dsp))]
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
CONFIGS = {s.name: s for s in (N16, N32)}


def with_timing(spec: F2Spec, timing: MemTiming) -> F2Spec:
    return replace(spec, mem=timing)
