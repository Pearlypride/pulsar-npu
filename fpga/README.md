# fpga/ — FPGA integration

Everything vendor- or board-specific; nothing under `rtl/` depends on it.

- `common/` — UART loader, AXI block-RAM memory, Wishbone bridge (the QMTECH boards).
- `xilinx/`, `sim/` — clock generation and DDR3 glue for Xilinx 7-series and its simulation
  models.
- `qmtech_xc7a100t/` — QMTECH XC7A100T tops, XDC, filelists (phase A on hardware, phase B
  DDR3 in simulation; frozen, ADR-0018).
- `litedram/` — LiteDRAM DDR3 core generator (phase B).
- `aws_f2/` — PULSAR as AWS EC2 F2 Custom Logic (ADR-0021): `pulsar_cl_core` (OCL / PCIS /
  DDR4 data path: upsizer, PULSAR/PCIS mux, pipeline stages; simulated in `sim/aws_f2`),
  `cl_pulsar.sv` (HDK wrapper: shell ports, `sh_ddr`, tie-offs), `build/` (floorplan and
  synthesis script for the HDK flow; `scripts/f2_build.sh`, docs/f2-bringup.md).
