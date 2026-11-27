# PULSAR architecture (MVP)

**English** · [Русский](architecture.ru.md)

Status: target description for the MVP. Sections are refined as each stage
lands; numbers marked *TBD* are fixed by the stage named next to them.

## 1. Top-level parameters

| parameter      | default | meaning                                   | fixed in |
|----------------|---------|-------------------------------------------|----------|
| `N`            | 16      | array is N×N PEs                          | —        |
| `IN_W`         | 8       | activation / weight width (signed INT8)   | —        |
| `ACC_W`        | 32      | accumulator width (signed INT32)          | —        |
| `WBUF_DEPTH`   | TBD     | weight scratchpad depth (rows of N×INT8)  | stage 3  |
| `ABUF_DEPTH`   | TBD     | activation scratchpad depth               | stage 3  |
| `ACC_DEPTH`    | TBD     | accumulator buffer depth (rows of N×INT32) | stage 3 |
| `AXI_DATA_W`   | TBD     | AXI4 data bus width (64 / 128)            | stage 3  |
| `AXI_ADDR_W`   | 32      | AXI address width                         | stage 3  |

Peak compute: `N² MAC/cycle` → 256 MAC/cycle = 512 OP/cycle at N = 16.
At a (hypothetical) 200 MHz that is 0.1 TOPS; real Fmax is measured after synthesis.

## 2. Dataflow: weight-stationary GEMM

Computes `C[M×P] = A[M×K] · W[K×P]` tile by tile, tile = N×N weights.

- **Preload**: PE(r, c) holds `W[k0 + r][p0 + c]`. Weights shift down the
  columns into per-PE shadow registers over N cycles (rows injected in reverse
  order) while the current tile computes. A `flip` token carried by the first
  activation of a tile swaps shadow → active as it passes each PE
  ([ADR-0003](decisions/0003-pe-weight-double-buffering.md)); full overlap needs
  `M ≥ 3N − 2` rows per tile.
- **Stream**: row r of the array receives `A[m][k0 + r]`, skewed by r cycles,
  moving left → right.
- **Reduce**: partial sums move top → bottom; column c emits
  `Σ_r A[m][k0+r]·W[k0+r][p0+c]` (skewed by c cycles) into the accumulator buffer.
- **Tiling**: `⌈K/N⌉ × ⌈P/N⌉` weight tiles; results for successive K tiles are
  accumulated in INT32 in the accumulator buffer.
- Steady state: N outputs per cycle; fill/drain ≈ 2N cycles per tile. Array
  utilization per tile ≈ `M / (M + 2N)` — large M (convolution: M = H_out·W_out)
  is efficient; batch-1 FC layers with small M are not. Stage 5 measures this.

Convolution is lowered to GEMM via im2col (`K = C_in·kh·kw`, `M = H_out·W_out`).

## 3. Numerics

- Product of two INT8 values lies in [−16256, 16384]; an INT32 accumulator can
  hold the sum of up to K = 131 071 such products without overflow, so no
  saturation is needed inside the array for any realistic layer.
- Weights: symmetric INT8 (zero point 0), per-output-channel scales.
- Activations: INT8 with zero point `z_a`. The term `−z_a·Σ_k W[k][p]` is a
  per-channel constant and is folded into the bias by the compiler, so the array
  only ever multiplies raw INT8 values.
- Post-processing per output channel: `y = clamp(rq(acc + bias) + z_y, −128, 127)`
  where `rq` is a fixed-point multiply + rounding shift. Rounding mode and the
  exact relation to ONNX `QLinear*` semantics → ADR in stage 3.
- Activation functions: ReLU (exact), GELU via a 256-entry INT8→INT8 LUT
  applied after requantization.

## 4. Memory system

Three on-chip scratchpads, each split into two banks (ping-pong) so DMA fills
one bank while the datapath consumes the other:

| buffer       | element | written by       | read by          |
|--------------|---------|------------------|------------------|
| weights      | N×INT8  | DMA              | array (preload)  |
| activations  | N×INT8  | DMA              | array (stream)   |
| accumulators | N×INT32 | array            | post-proc        |
| output       | N×INT8  | post-proc        | DMA              |

All memories are inferred through generic wrappers (see ADR-0002) so they map
onto BRAM / EBR / LRAM depending on the target.

## 5. Control

- Host writes CSRs over AXI4-Lite: program base address, length, start, status,
  performance counters.
- The controller fetches instructions (see [isa.md](isa.md)) from DRAM and
  dispatches them to two queues — **DMA** (LOAD / STORE) and **compute**
  (GEMM / CONV / ACT) — which run concurrently. `SYNC` orders them
  (decoupled access/execute, as in TVM VTA).
- Data moves over one AXI4 master.

## 6. Clocking and reset

Single clock domain in the MVP (AXI and core share `clk_i`); synchronous,
active-high reset (`rst_i`). See ADR-0002.

## 7. Open decisions (future ADRs)

| topic                                                 | stage |
|-------------------------------------------------------|-------|
| Output de-skew: in the array vs in the accumulator write path | 2 |
| im2col: explicit (DMA/compiler materializes) vs implicit (address generator) | 3 |
| Requantization rounding and bit-exactness vs ONNX Runtime | 3 |
| Instruction encoding (fixed 64 vs 128 bit)            | 3     |
| Scratchpad sizes, AXI width                           | 3     |

## Prior art

Gemmini (Berkeley), TVM VTA, NVDLA, Google TPU v1, Coral Edge TPU. PULSAR
borrows the weight-stationary array and decoupled queues; its focus is a small,
portable, fully tested FPGA design with an honest perf/W methodology.
