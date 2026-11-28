# PULSAR architecture (MVP)

**English** · [Русский](architecture.ru.md)

Status: target description for the MVP. Sections are refined as each stage
lands; numbers marked *TBD* are fixed by the stage named next to them.

**Focus (decided 2026-11-28):** CNN / vision inference; primary target board
Kria KV260 (N = 16). Small transformers at batch 1 are secondary: they run on the
same GEMM datapath, but no hardware is added for them before stage 5.

## 1. Top-level parameters

| parameter      | default | meaning                                   | fixed in |
|----------------|---------|-------------------------------------------|----------|
| `N`            | 16      | array is N×N PEs                          | —        |
| `IN_W`         | 8       | activation / weight width (signed INT8)   | —        |
| `ACC_W`        | 32      | accumulator width (signed INT32)          | —        |
| `WBUF_ROWS`    | 1024    | weight scratchpad rows (N×INT8; 16 KB at N=16) | stage 3 |
| `ABUF_ROWS`    | 4096    | activation scratchpad rows (N×INT8; 64 KB)  | stage 3 |
| `ACC_ROWS`     | 1024    | accumulator rows (N×INT32; 64 KB); OBUF has the same depth | stage 3 |
| `PBUF_ROWS`    | 192     | post-processing parameter rows (3 per set)  | stage 3 |
| `AXI_DATA_W`   | 128     | AXI4 data width: power of two ≥ N·8, one scratchpad row per beat | stage 3 |
| `AXI_ADDR_W`   | 32      | AXI address width                         | stage 3  |

Peak compute: `N² MAC/cycle` → 256 MAC/cycle = 512 OP/cycle at N = 16.
At a (hypothetical) 200 MHz that is 0.1 TOPS; real Fmax is measured after synthesis.

## 2. Dataflow: weight-stationary GEMM

Computes `C[M×P] = A[M×K] · W[K×P]` tile by tile, tile = N×N weights.

- **Preload** (column-skewed drop-off, [ADR-0004](decisions/0004-column-skewed-drop-off-preload.md)):
  PE(r, c) holds `W[k0 + r][p0 + c]`. A burst of N weight rows (row 0 first) enters
  the top, column c delayed by c cycles; each PE keeps the first value of the burst
  that reaches it and forwards the rest. This happens while the current tile computes.
  A `flip` token carried by the first activation of a tile swaps shadow → active as
  it passes each PE ([ADR-0003](decisions/0003-pe-weight-double-buffering.md)).
- **Stream**: row r of the array receives `A[m][k0 + r]`, skewed by r cycles inside
  the array, moving left → right.
- **Reduce**: partial sums move top → bottom; column c is de-skewed inside the array
  ([ADR-0005](decisions/0005-skew-inside-array.md)), so a full aligned result row
  `Σ_r A[m][k0+r]·W[k0+r][p0+c]` leaves the array `2N − 1` cycles after its input row.
- **Tiling**: `⌈K/N⌉ × ⌈P/N⌉` weight tiles; results for successive K tiles are
  accumulated in INT32 in the accumulator buffer.
- **Throughput**: back-to-back tiles of M rows run at a period of `max(M, N)` cycles,
  i.e. steady-state utilization `M / max(M, N)`; measured values for
  M ∈ {1, 4, 16, 64} are in ADR-0004. Batch-1 FC layers (M = 1) remain limited by the
  weight ingest rate of N weights per cycle.

Convolution is lowered to GEMM by implicit im2col: 2-D strided activation addressing
over a resident input tile ([ADR-0007](decisions/0007-implicit-im2col.md)).

## 3. Numerics

- Product of two INT8 values lies in [−16256, 16384]; an INT32 accumulator can
  hold the sum of up to K = 131 071 such products without overflow, so no
  saturation is needed inside the array for any realistic layer.
- Weights: symmetric INT8 (zero point 0), per-output-channel scales.
- Activations: INT8 with zero point `z_a`. The term `−z_a·Σ_k W[k][p]` is a
  per-channel constant and is folded into the bias by the compiler, so the array
  only ever multiplies raw INT8 values.
- Post-processing per output channel: `y = clamp(rq(acc + bias) + z_y, −128, 127)`
  where `rq` is a 24-bit fixed-point multiply + rounding shift (round half up),
  [ADR-0008](decisions/0008-requantization.md). Agreement with ONNX Runtime (float,
  half-even) is measured in stage 4.
- Activation functions: ReLU (exact), GELU via a 256-entry INT8→INT8 LUT
  applied after requantization.

## 4. Memory system

Every scratchpad is a simple dual-port RAM with **one fixed writer and one fixed
reader**, so there is never port arbitration; double buffering is a matter of address
ranges and SYNC tokens ([ADR-0009](decisions/0009-memory-system-and-dma.md)):

| buffer | row | written by | read by |
|---|---|---|---|
| WBUF | N×INT8 | DMA | weight burst (compute) |
| ABUF | N×INT8 | DMA | activation stream (compute) |
| PBUF | N×32 bit | DMA | post-processing parameters (compute) |
| LUT  | 256×INT8, one copy per lane | DMA | post-processing |
| ACC  | N×INT32 | write-back (read-modify-write) | write-back, ACT |
| OBUF | N×INT8 | post-processing | DMA (STORE) |

All memories are inferred through `pulsar_sram_1r1w` (ADR-0002) and map onto
BRAM / EBR / LUTRAM depending on the target.

## 5. Control

- Host writes CSRs over AXI4-Lite: program address, start, status (done / error,
  interrupt), 10 performance counters.
- The fetch unit prefetches 128-bit instructions ([isa.md](isa.md)) and dispatches them
  in order to two queues — **DMA** (LOAD / STORE) and **compute** (GEMM / CONV / ACT) —
  which run concurrently, ordered by counting semaphores with 4 channels per direction
  ([ADR-0006](decisions/0006-isa-and-execution-model.md)).
- One AXI4 master: instruction fetch and DMA share the read channel (fetch has
  priority, DMA bursts ≤ 32 beats); writes come only from the DMA.

## 6. Clocking and reset

Single clock domain in the MVP (AXI and core share `clk_i`); synchronous,
active-high reset (`rst_i`). See ADR-0002.

## 7. Determinism (core property)

PULSAR has **no data-dependent timing**: no caches, no speculation, no dynamic
scheduling inside the datapath; every instruction's duration follows from its fields.
Therefore the compiler predicts the exact number of cycles of every layer and of the
whole network **before** it runs, and the RTL must hit that number to the cycle
(ADR-0011). The only external source of variation is DRAM: the prediction holds for a
given memory timing model (latency, throughput); with a real DDR controller the same
model gives a bound once its worst-case timing is plugged in. For the QMTECH board's
DDR3 (LiteDRAM, phase B) the memory path itself is modelled register by register
(ADR-0019): prediction = RTL to the cycle for a known controller state at the start;
on the board the refresh-timer phase is unknown, so the prediction is a set of 782
values plus a guaranteed bound. Jitter against CPU / GPU: benchmarks/results/jitter.md.

## 8. Future direction: PULSAR v2 — small LLMs on KV260 (not implemented)

Goal: run small decoder LLMs (Qwen / Llama class, 0.5–3 B parameters, INT4 weights)
on the KV260. What changes compared with CNNs:

- **GEMV, not GEMM**: one token at a time (M = 1) is weight-bandwidth bound; weights
  stream from DDR exactly once per token while activations stay on chip — the opposite
  of the current weight-stationary tiling (ADR-0004 shows M = 1 at 6.3 % utilization).
- **INT4 weights** dequantized on the fly (group-wise scales), halving DDR traffic per
  parameter versus INT8.
- **KV cache in DDR**, growing with the context; attention reads it every token.
- Main metric becomes **% of DDR bandwidth used** (bytes moved per token vs peak), not
  array utilization.

Consequences already taken into account: the compiler keeps the dataflow choice per op
behind a backend interface and tensor formats (INT8 / INT4 + scales) explicit in its IR
(ADR-0010); stage 5's first priority is a DRAM model with latency and several
outstanding bursts.

## 9. Open decisions (future ADRs)

| topic                                                 | stage |
|-------------------------------------------------------|-------|
| Deeper prefetch of the next layer's weights (today: one unit of lookahead, ADR-0010), to shrink the prologue | 6+ |
| Instruction-stream starvation for GEMV: in-order DDR serves the fetch behind every DMA burst in flight (stage 5: 8 bursts in flight is slower than 4). Options: memory QoS / separate instruction path, compressed GEMV instructions | v2 |
| Formal proof of timing monotonicity (the WCET bound is validated, not proven; ADR-0012) | v2 |
| Separate LOAD and STORE engines if STORE blocks prefetch | 5 |
| 16-bit requantization multiplier (halves the 66 post-processing DSPs at N = 16) | 5 |
| GEMV / batch-1 mode for FC and transformer layers (M = 1 is weight-ingest bound, ADR-0004); needed for v2 | 5 |
| Two INT8 multiplies per DSP48E2 (shared-operand packing, AMD WP487) to halve DSP use | 5 |
| AWS F2 (VU47P) port: cloud FPGA run of the same RTL (deferred from stage 6) | 7+ |
| Start PULSAR on LiteDRAM's refresh-timer pulse: one exactly predictable latency per program on the board (ADR-0019) | 8 |
| POOL with k > 8 (global pooling of maps larger than 8 × 8) and a dedicated element-wise unit if Add's ±1 matters (ADR-0017) | 8 |
| DSP cascades for the array columns (PCOUT→PCIN) once nextpnr-xilinx can place 12-long chains (ADR-0015) | 6B |

## Prior art

Gemmini (Berkeley), TVM VTA, NVDLA, Google TPU v1, Coral Edge TPU. PULSAR
borrows the weight-stationary array and decoupled queues; its focus is a small,
portable, fully tested FPGA design with an honest perf/W methodology.
