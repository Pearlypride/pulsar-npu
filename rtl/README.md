# rtl/ — synthesizable SystemVerilog

| dir       | contents                                                         | stage |
|-----------|------------------------------------------------------------------|-------|
| `common/` | `pulsar_isa_pkg` (ISA constants), `pulsar_sram_1r1w`, `pulsar_fifo`, `pulsar_delay` | 1–3 |
| `pe/`     | processing element (INT8×INT8 MAC, INT32 accumulate)             | 1     |
| `array/`  | N×N weight-stationary systolic array, input skew / output de-skew | 2    |
| `post/`   | post-processing: bias, requantization, ReLU / LUT activation | 3    |
| `wdec/`   | weight decoder for packed weight formats (`W_PACK = 1`): bit gearbox, sign-extend + shift / codebook lookup; fixed latency ([ADR-0024](../docs/decisions/0024-sub-8-bit-weight-formats.md)) | 9 |
| `dma/`    | DMA engine, DMA queue executor, AXI read arbiter                 | 3     |
| `ctrl/`   | fetch/dispatch, compute engine (array + ACC + post-proc), semaphores, AXI4-Lite CSRs | 3 |
| `top/`    | `pulsar_top` (scratchpads are instantiated here)                 | 3     |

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
- SV subset that Verilator, Yosys, Vivado and Radiant all accept: packages (referenced
  as `pkg::NAME`, no `import` — Yosys rejects it), enums, packed arrays; **no**
  interfaces, classes, unpacked arrays/structs on ports, 2-D packed arrays declared
  inside generate blocks, or `program` blocks.
- Lint-clean under Verible (`make lint`) and Verilator `-Wall`.
