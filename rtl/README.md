# rtl/ — synthesizable SystemVerilog

| dir       | contents                                                         | stage |
|-----------|------------------------------------------------------------------|-------|
| `common/` | `pulsar_pkg` (global params/types), SRAM wrappers, FIFOs, skid buffers | 1–3 |
| `pe/`     | processing element (INT8×INT8 MAC, INT32 accumulate)             | 1     |
| `array/`  | N×N weight-stationary systolic array, input skew / output de-skew | 2    |
| `mem/`    | scratchpads (weights / activations / accumulators), double-buffered | 3  |
| `post/`   | post-processing: bias, ReLU / GELU LUT, INT32→INT8 requantization | 3    |
| `dma/`    | DMA engine, AXI4 master (data)                                   | 3     |
| `ctrl/`   | instruction fetch/decode, sequencer, AXI4-Lite CSRs              | 3     |
| `top/`    | `pulsar_top`                                                     | 3     |

`pulsar.f` lists synthesizable sources in compile order; it is the input for
synthesis (`make synth`) and for the cocotb runners.

## Coding conventions

Short version; rationale in [ADR-0002](../docs/decisions/0002-vendor-neutral-rtl.md).

- One module per file, file name = module name, prefix `pulsar_`.
- Ports: `_i` / `_o` suffixes; registers `<name>_q`, next-state `<name>_d`.
- Clock `clk_i`, reset `rst_i`: **synchronous, active-high**. Datapath pipeline
  registers have no reset; control/valid registers do.
- `always_ff` / `always_comb` only; no latches; no `initial` in synthesizable code.
- Every size is a parameter (`parameter int unsigned N = 16`), derived widths are
  `localparam`. No magic numbers.
- No vendor primitives in `rtl/`. Memories are inferred through
  `common/pulsar_sram_*` wrappers; vendor-specific overrides live in `fpga/`.
- SV subset that Verilator, Yosys, Vivado and Radiant all accept: packages,
  enums, packed structs/arrays; **no** interfaces, classes, unpacked structs
  on ports, or `program` blocks.
- Lint-clean under Verible (`make lint`) and Verilator `-Wall`.
