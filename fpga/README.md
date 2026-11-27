# fpga/ — vendor-specific integration

Empty until a target board is chosen. Planned contents:

- `xilinx/` — Vivado project / non-project TCL, XDC constraints, optional
  memory-primitive overrides of `rtl/common/pulsar_sram_*`.
- `lattice/` — Radiant / nextpnr flows, PDC/LPF constraints, overrides.

Rule: nothing under `rtl/` may depend on this directory.
