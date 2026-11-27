# syn/ — synthesis and resource reports

`run_yosys.py` synthesizes a top module from `rtl/pulsar.f` for several FPGA
families with Yosys and writes `build/syn/report.{md,json}`:

```bash
make synth                                   # pulsar_top, default targets
make synth SYNTH_TOP=pulsar_pe SYNTH_TARGETS="xilinx ecp5"
make synth SYNTH_PARAMS="N=8"
```

Targets: `generic`, `xilinx` (7-series), `ecp5`, `nexus` (CrossLink-NX /
CertusPro-NX), `ice40` (UltraPlus).

These are **technology-mapping estimates** (no placement, routing or timing).
Vendor-tool flows (Vivado, Radiant) are added under `fpga/` once a board is chosen.
