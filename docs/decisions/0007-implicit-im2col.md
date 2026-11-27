# ADR-0007: Implicit im2col with 2-D activation addressing

- Status: Accepted
- Date: 2026-11-28
- Stage: 3

## Context

Convolution is lowered to GEMM: `K = C_in·kh·kw`, `M = H_out·W_out`. Someone has to
produce the im2col rows. CNNs are the main workload (KV260), so activation traffic
and on-chip storage per layer matter for perf/W.

## Options

### A. Explicit im2col (host/compiler materializes the matrix in DRAM)
+ Hardware is plain GEMM. − DRAM traffic and footprint multiplied by ~kh·kw; e.g. the
stage-3 benchmark layer (16×16×32 → 32, 3×3, N = 16): im2col matrix 256 × 288 B =
73.7 KB vs 13.8 KB actually loaded with B (5.3× less). Also needs an extra pass over
DRAM per layer.

### B. Implicit im2col by an address generator over a resident input tile (chosen)
Input activations live in ABUF as rows of N channels; one K tile = (ky, kx, channel
block cb), so the im2col row of output pixel (y, x) for that K tile is a single ABUF
row: `a_base + y·a_stride_y + x·a_stride_x` with
`a_base = tile_base + cb·TIH·Wp + ky·Wp + kx`, `a_stride_x = s`, `a_stride_y = s·Wp`.
The A-sequencer needs two counters and two adders, no multipliers.

### C. Line buffers / sliding-window hardware
+ Minimal ABUF. − Special-cased per kernel size/stride, much more control logic.

## Decision

**B.** Layout conventions that make it work without bounds checks:

- **Channel-block-outer, padded tensors in DRAM** (`[CB][H+2p][W+2p][N]`, one row of N
  channels per AXI beat). The padding border holds the activation **zero point**
  (`zp_a`), so padded taps contribute `(zp_a − zp_a)·w = 0`; the layer writes its output
  into the interior of the next layer's padded buffer (border initialised once).
- **Zero point folded into the bias**: `bias' = bias − zp_a·Σw` per output channel,
  so the array multiplies raw INT8 values.
- Row tiling: an input tile is `(TH−1)·s + kh` padded rows × full width × all channel
  blocks, loaded with one 2-D `LOAD` per channel block; halo overhead `((TH−1)·s+kh)/(TH·s)`.

## Consequences

- `CONV` and `GEMM` are one instruction format; `GEMM` = `CONV` with `a_stride_x = 1`, `m_y = 1`.
- Full-width tiles must fit ABUF: `nbuf·((TH−1)·s+kh)·Wp·CB_in ≤ ABUF_ROWS`. Width
  tiling and weight streaming for layers whose weights exceed WBUF are stage-4 compiler work.
- Verified: conv generators for 1×1, 3×3 (s1, s2), 5×5 s2 p2 match an independent NumPy
  explicit-im2col reference on the golden machine and on RTL for N ∈ {4, 8, 16}.

---

## Кратко (RU)

Свёртка сводится к GEMM; строки im2col можно (A) развернуть в DRAM — трафик активаций
растёт ~в kh·kw раз (на тестовом слое 73,7 КБ против 13,8 КБ, в 5,3 раза), (B) **генерировать
адресами** по входному тайлу в ABUF — выбрано, (C) строить строчные буферы — сложно.

Для B: строка ABUF = N каналов одного пикселя; K-тайл = (ky, kx, блок каналов), поэтому
строка im2col — одна строка ABUF по адресу `a_base + y·a_stride_y + x·a_stride_x`.
Тензоры в DRAM хранятся «блок каналов снаружи» с полями, поля заполнены нулевой точкой
активаций; нулевая точка вносится в bias. Ограничение: тайл полной ширины должен
помещаться в ABUF; тайлинг по ширине и потоковая подача весов — задача компилятора (этап 4).
