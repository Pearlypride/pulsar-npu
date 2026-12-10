#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""Stage 11: how large a model fits into the on-chip memory of an AWS F2 FPGA
-> results/llm_capacity.json. Arithmetic on published device numbers; every derived number
is an ESTIMATE (nothing was built).

Sources:
  * device: AMD DS890 (UltraScale architecture overview), Virtex UltraScale+ HBM VU47P:
    2,016 RAMB36 (36 Kb each), 960 URAM288 (288 Kb each), 1,303,680 CLB LUTs, 16 GB HBM;
    the F2 part is xcvu47p-fsvh2892-2-e (aws-fpga, branch f2, build_all.tcl);
  * shell: aws-fpga F2 user guide: "The Small Shell offers 88% usable FPGA resources"
    (no table per resource is published; the 88 % is applied flat to block RAM and URAM);
  * our logic: Vivado synthesis cell usage of the F2 build n16 (stage 8,
    build/f2/n16-8b/build.log): 56 RAMB36E2, 2 RAMB18E2, 2 URAM288 for the whole custom
    logic (the array's buffers and the DDR4 controller);
  * instances: f2.6xlarge 1 FPGA, f2.12xlarge 2, f2.48xlarge 8.

  python benchmarks/llm_capacity.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAMB36, RAMB36_BITS = 2016, 36 * 1024
URAM, URAM_BITS = 960, 288 * 1024
SHELL_USABLE = 0.88                       # Small Shell, flat (AWS user guide)
OURS = {"RAMB36": 57, "URAM288": 2}       # 56 RAMB36 + 2 RAMB18, 2 URAM288 (n16 build)
# A weight row of the N = 16 array is 128 bits; block RAM and URAM words are 72 bits
# (64 data + 8 parity bits usable as data), so two words hold 144 bits and 128 are used.
ROW_PACKING = 128 / 144
MODELS = {  # linear-layer weights incl. the tied table (norm gains are negligible)
    "SmolLM2-135M": 134_515_008, "SmolLM2-360M": 361_821_120, "Qwen2.5-0.5B": 494_032_768,
    "pythia-70m": 70_426_624}
LICENSE = {"SmolLM2-135M": "Apache-2.0", "SmolLM2-360M": "Apache-2.0", "Qwen2.5-0.5B": "Apache-2.0",
           "pythia-70m": "Apache-2.0"}


def main() -> None:
    raw = RAMB36 * RAMB36_BITS + URAM * URAM_BITS
    usable = int(RAMB36 * SHELL_USABLE) * RAMB36_BITS + int(URAM * SHELL_USABLE) * URAM_BITS
    free = ((int(RAMB36 * SHELL_USABLE) - OURS["RAMB36"]) * RAMB36_BITS
            + (int(URAM * SHELL_USABLE) - OURS["URAM288"]) * URAM_BITS)
    packed = int(free * ROW_PACKING)
    res = {"kind": "estimate from published device numbers; nothing built",
           "device": {"part": "xcvu47p-fsvh2892-2-e", "RAMB36": RAMB36, "URAM288": URAM,
                      "block_ram_bits": RAMB36 * RAMB36_BITS, "uram_bits": URAM * URAM_BITS,
                      "hbm_gb": 16, "note": "HBM is on-package DRAM, not SRAM"},
           "bits": {"on_chip_total": raw, "after_shell_88pct": usable, "after_our_logic": free,
                    "after_row_packing": packed},
           "shell_usable": SHELL_USABLE, "our_logic": OURS, "row_packing": ROW_PACKING, "fpgas": {}}
    for n in (1, 2, 8):
        res["fpgas"][n] = {f"max_weights_{b}bit": packed * n // b for b in (8, 4, 3, 2)}
    res["models"] = {}
    for name, w in MODELS.items():
        res["models"][name] = {"weights": w, "license": LICENSE[name],
                               "fpgas_needed": {b: -(-w * b // packed) for b in (8, 4, 3, 2)},
                               "bits_per_weight_for_one_fpga": packed / w}
    (ROOT / "benchmarks" / "results" / "llm_capacity.json").write_text(json.dumps(res, indent=1) + "\n")
    mb = lambda b: f"{b / 8e6:6.1f} MB"                                 # noqa: E731
    print(f"on-chip memory of one VU47P: {mb(raw)} ({raw / 2**20:.1f} Mibit); after the shell {mb(usable)}; "
          f"after our logic {mb(free)}; as 128-bit weight rows {mb(packed)}")
    for n, v in res["fpgas"].items():
        print(f"  {n} FPGA: " + ", ".join(f"{b} bit: {v[f'max_weights_{b}bit'] / 1e6:6.1f} M weights" for b in (4, 3, 2)))
    for name, v in res["models"].items():
        print(f"  {name:14s} {v['weights'] / 1e6:6.1f} M: FPGAs at 4 / 3 / 2 bit = "
              f"{v['fpgas_needed'][4]} / {v['fpgas_needed'][3]} / {v['fpgas_needed'][2]}; "
              f"one FPGA holds {v['bits_per_weight_for_one_fpga']:.2f} bit per weight")


if __name__ == "__main__":
    main()
