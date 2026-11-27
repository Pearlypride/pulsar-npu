# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""Activity-based energy ESTIMATE (ADR-0014). Not a measurement.

Event counts are exact (golden machine statistics of the compiled program); the energy
per event is taken from published figures and is the dominant uncertainty:

  * Horowitz, "Computing's energy problem (and what we can do about it)", ISSCC 2014,
    45 nm: 8-bit integer multiply 0.2 pJ, 32-bit integer add 0.1 pJ, SRAM read of a
    64-bit word 10 pJ (8 KB array) / 20 pJ (32 KB) / 100 pJ (1 MB), DRAM 1.3-2.6 nJ
    per 64-bit access.
  * Kuon & Rose, "Measuring the gap between FPGAs and ASICs", IEEE TCAD 2007: FPGA
    dynamic power is ~7.1x (designs using hard DSP/RAM blocks) to ~14x (soft logic)
    that of a standard-cell ASIC at the same node.

The estimate applies the FPGA factor to on-chip energy only (DRAM is off chip), uses the
45 nm figures without scaling to 16 nm (so it is pessimistic for UltraScale+), and
excludes static power and the PS / board. It brackets the result between an optimistic
(7.1x, 10 pJ SRAM, 1.3 nJ DRAM) and a pessimistic (14x, 20 pJ SRAM, 2.6 nJ DRAM) case.
"""
from __future__ import annotations

from dataclasses import dataclass

MAC_PJ = 0.2 + 0.1                       # 8x8 multiply + 32-bit accumulate
CASES = {
    "optimistic": {"fpga": 7.1, "sram_pj_per_64b": 10.0, "dram_pj_per_64b": 1300.0},
    "pessimistic": {"fpga": 14.0, "sram_pj_per_64b": 20.0, "dram_pj_per_64b": 2600.0},
}


@dataclass
class EnergyEstimate:
    case: str
    on_chip_pj: float
    dram_pj: float

    @property
    def total_pj(self) -> float:
        return self.on_chip_pj + self.dram_pj


def estimate(stats: dict, n: int, case: str) -> EnergyEstimate:
    c = CASES[case]
    w64 = lambda rows, row_bytes: rows * row_bytes / 8  # noqa: E731  64-bit words
    sram_words = (w64(stats["w_reads"] + stats["a_reads"] + stats["o_writes"] + stats["o_reads"], n)
                  + w64(stats["acc_reads"] + stats["acc_writes"], 4 * n)
                  + w64(stats["spad_writes"], n))
    on_chip = c["fpga"] * (stats["macs"] * MAC_PJ + sram_words * c["sram_pj_per_64b"])
    dram = stats["dram_bytes"] / 8 * c["dram_pj_per_64b"]
    return EnergyEstimate(case, on_chip, dram)
