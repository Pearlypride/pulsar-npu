# PULSAR ISA v1

**English** · [Русский](isa.ru.md)

Status: implemented in RTL (`rtl/ctrl`, `rtl/dma`) and in the Python assembler
(`sw/pulsar/isa/encoding.py`); both are checked against each other by the top-level
tests, which run assembler-encoded programs on the RTL. Rationale: [ADR-0006](decisions/0006-isa-and-execution-model.md).

## Execution model

- A program is an array of **128-bit instructions** (16 bytes, little-endian) in DRAM.
  The host writes its byte address (16-byte aligned) to `PROG_ADDR` and sets `CTRL.START`.
- The fetch unit prefetches instructions (bursts of 4) and dispatches them **in order**
  into two queues that run concurrently:
  - **DMA queue**: `LOAD`, `STORE`, `SYNC` with `queue = 0`;
  - **compute queue**: `GEMM`, `CONV`, `ACT`, `POOL`, `SYNC` with `queue = 1`.
- Ordering between the queues is explicit: **counting semaphores**, 4 channels per
  direction (DMA→compute, compute→DMA). `SYNC.signal` posts a token, `SYNC.wait`
  blocks until a token is available and consumes it. Each channel must be used in the
  same order by producer and consumer (e.g. one channel for input tiles, one for output
  tiles); mixing purposes on one channel creates races.
- `END` stops fetching and completes when both queues are empty and both engines idle;
  then `STATUS.DONE` is set and the interrupt (if `CTRL.IRQ_EN`) is raised.
- Scratchpad addresses count rows: one row = N INT8 (WBUF, ABUF, OBUF),
  N × INT32 (ACC), N × 32-bit (PBUF), AXI-width bytes (LUT).

## Encoding

Bit 0 is the LSB of the 128-bit word. Unused bits must be zero.

| bits | LOAD / STORE | GEMM / CONV / ACT | SYNC |
|---|---|---|---|
| [3:0] | opcode | opcode | opcode |
| [6:4] | `buf` (LOAD): W=0, A=1, P=2, L=3 | [4] `acc`, [5] `act` | [4] `queue`, [5] `wait`, [6] `signal` |
| [9:8] | | | `chan` |
| [21:6] | | `w_addr` | |
| [23:8] | `spad_addr` | | |
| [37:22] | | `a_base` | |
| [53:38] | | `a_stride_x` | |
| [55:24] | `dram_addr` (bytes, beat-aligned) | | |
| [69:54] | | `a_stride_y` | |
| [71:56] | `seg_count` (≥ 1) | | |
| [81:70] | | `m_x` (≥ 1) | |
| [87:72] | `seg_rows` (≥ 1) | | |
| [93:82] | | `m_y` (≥ 1) | |
| [109:94] | | `acc_addr` | |
| [119:88] | `dram_stride` (bytes) | | |
| [121:110] | | `p_addr` | |
| [124:122] | | `w_fmt` (GEMM / CONV) | |
| [127:125] | | `w_shift` (GEMM / CONV) | |

Opcodes: `NOP`=0, `LOAD`=1, `STORE`=2, `GEMM`=3, `CONV`=4, `ACT`=5, `SYNC`=6, `END`=7,
`POOL`=8 (stage 7).

`POOL` uses the GEMM / CONV fields `a_base`, `a_stride_x`, `a_stride_y`, `m_x`, `m_y`,
`acc_addr`, `p_addr` at the same positions, plus: [4] `sum` (0: max, 1: sum), [5] `act`,
[21:6] `tap_dy`, [124:122] `k_x − 1`, [127:125] `k_y − 1` (kernel 1..8 × 1..8).

## Instructions

**LOAD** `buf, spad_addr, dram_addr, seg_count, seg_rows, dram_stride` —
for s in 0..seg_count−1: copy `seg_rows` scratchpad rows from DRAM address
`dram_addr + s·dram_stride` into rows `spad_addr + s·seg_rows …`. One scratchpad row
occupies one AXI beat in DRAM (low bytes used) except PBUF rows (N × 4 bytes =
N·32/AXI_DATA_W beats).

**STORE** `spad_addr, dram_addr, seg_count, seg_rows, dram_stride` — the same pattern
from OBUF to DRAM; only the low N bytes of each beat are written (`wstrb`), the
padding bytes are left untouched.

**CONV** `w_addr, a_base, a_stride_x, a_stride_y, m_x, m_y, acc_addr, acc, act, p_addr` —
one N×N weight tile (WBUF rows `w_addr … w_addr+N−1`, row k = input channel k) times
M = m_x·m_y activation rows. Output pixel (y, x), m = y·m_x + x, reads ABUF row
`a_base + y·a_stride_y + x·a_stride_x` (implicit im2col, [ADR-0007](decisions/0007-implicit-im2col.md)):

    r = A[m] · W                         (INT32, wraps)
    if acc: r = ACC[acc_addr + m] + r
    if act: OBUF[acc_addr + m] = postproc(r, PBUF[p_addr .. p_addr+2])
    else:   ACC[acc_addr + m] = r

**Packed weights** ([ADR-0024](decisions/0024-sub-8-bit-weight-formats.md),
[weight-formats.md](weight-formats.md)) — only on hardware built with `W_PACK = 1`;
otherwise `w_fmt` and `w_shift` must be 0; `w_fmt = 7` only with `W_AFF`.
- `w_fmt`: 0 INT8, 1 INT4, 2 INT3, 3 INT2, 4 / 5 / 6 codebook with 4 / 3 / 2-bit indices.
- The tile occupies `ceil(N·b / 8)` WBUF rows from `w_addr` (b = bits per weight), as a
  little-endian bit stream: weight (row k, lane c) at bits `(k·N + c)·b`.
- Integer formats: weight = `sign_extend(code) << w_shift` (modulo 2⁸).
- Codebook formats: weight = `table[code]`; the table is 16 INT8 entries in PBUF row
  `p_addr + 3` (entry e at bits `[8e +: 8]`), so the parameter set has 4 rows.
- `w_fmt = 7`, affine (decoder v2, builds with `W_AFF`, [ADR-0027](decisions/0027-weight-decoder-v2.md)):
  weight = `(code − z[c]) · m[c]` (modulo 2⁸), `code` unsigned, 4 bits (`w_shift[2] = 0`) or
  3 bits (`w_shift[2] = 1`). Lane c's byte `m << 4 | z` is byte `w_shift[1:0]` of the lane's
  32-bit word in PBUF row `p_addr + 3`, loaded like a codebook table. Without `W_ZP`,
  z = 2^(b−1).

**GEMM** — `CONV` with `a_stride_x = 1`, `m_y = 1` (the decoder forces them): M = `m_x`
consecutive ABUF rows.

**POOL** `a_base, a_stride_x, a_stride_y, m_x, m_y, k_x, k_y, tap_dy, sum, act, acc_addr, p_addr` —
lane-wise reduction over a k_y × k_x window, one ABUF row per cycle
([ADR-0017](decisions/0017-pooling-and-residual-add.md)). For output pixel (y, x),
m = y·m_x + x, base = `a_base + y·a_stride_y + x·a_stride_x`:

    r = max / sum over i < k_y, j < k_x of A[base + i·tap_dy + j]     (INT8 lanes; sum in INT32)
    if act: OBUF[acc_addr + m] = postproc(r, PBUF[p_addr .. p_addr+2])
    else:   ACC[acc_addr + m] = r

Like ACT it starts on a drained pipeline. Max pooling uses identity / rescaling
parameters (bias = −zp_in); average pooling = sum with bias = −k²·zp_in and
mult/shift = s_in / (k²·s_out). Residual **Add** needs no instruction: the compiler
issues two GEMMs over the two input tiles with diagonal weight tiles (ADR-0017).

**ACT** `acc_addr, m_x, m_y, p_addr` — `OBUF[acc_addr+i] = postproc(ACC[acc_addr+i])`
for i < m_x·m_y. Usually not needed: the last `CONV` of a K loop sets `act` instead.

**SYNC** `queue, wait, signal, chan` — executed by the selected queue; `wait` first
(blocks until the other queue has posted a token on `chan`), then `signal` (posts a
token for the other queue). A compute-queue `signal` is issued only after every
earlier compute instruction has written its results (pipeline drained); a DMA-queue
`signal` after every earlier transfer has completed (write responses included).

**VEC** `sub, n, src, dst, p, aux, aux2` (stage 18, builds with `TFM = 1`; ADR-0030) —
one operation of the transformer unit (`rtl/tfm/pulsar_tfm.sv`, bit-exact model
`pulsar.golden.tfm`). Fields: [7:4] `sub`, [23:8] `n`, [39:24] `src`, [55:40] `dst`,
[71:56] `p`, [87:72] `aux`, [103:88] `aux2`. It goes to the compute queue, waits until the
array pipeline has drained, runs and is popped when the unit reports done.

| `sub` | operation | cycles (N = 16) |
|---|---|---|
| 0 EMB | embedding row from ACC into the INT16 residual | 6 + pass(d) + 1 |
| 1 RQ | requantize `n` values (multiplier, exponent, shift from the parameter memory), optional residual add | 6 + pass(n) + 1 |
| 2 NORM | RMSNorm of the residual: sum of squares, integer square root, division, scale | 6 + 3·pass(d) + 32 + 50 + 1 |
| 3 ROPE | rotary positions (sine and cosine words of the position, Q14); writes the query or the key row of the KV memory | 6 + 2·pass(d) + 1 |
| 4 ATTN | per head: scores against the keys of every position of the context, exponent table, 1 / sum, mix of the values | 6 + heads·(2·pass(ctx·hd/16) + 2·pass(ctx) + 50 + pass(hd)) + 1 |
| 5 MLP | gated product of two rows through the SiLU table | 6 + pass(n) + 1 |
| 6 ARGMAX | running maximum over `n` logits, result in register NEXT | 6 + pass(n) + 1 |
| 7 CFG | shape registers d, heads, head width, context | 1 |

pass(len) = 1 + len + 24. Every length comes from the instruction and the shape registers,
never from data: attention always walks the whole context and masks the positions after
POS, so a token takes the same number of cycles at every position
(`pulsar.perf.tfm.vec_cycles`; the RTL equals it in simulation). Buffer `V` (code 4) of
LOAD is the unit's parameter memory (four 32-bit words per 128-bit row: multiplier [15:0],
exponent [19:16], shift [28:22]).

**Indexed LOAD.** Bits [121:120] `idx` of LOAD: 0 none, 1 `TOKEN >> 4`, 2 `TOKEN >> 2`,
3 `POS`; the DRAM address becomes `dram_addr + index · dram_stride`. It always costs two
more cycles in the DMA queue, whatever the index. Registers (CSR): 0x40 TOKEN, 0x44 POS
(written by the host before START), 0x48 NEXT (read after DONE). The compiler places
every indexed block on a boundary of its burst, so the bus sees the same beats for every
token and position.

**END** — see the execution model. **NOP** — ignored.

## Post-processing parameters (PBUF)

A parameter set is 3 consecutive PBUF rows, lane c = output channel c of the tile:

| row | lane bits |
|---|---|
| `p_addr + 0` | `bias` (INT32) |
| `p_addr + 1` | `mult` [23:0] (unsigned) |
| `p_addr + 2` | `shift` [5:0], `zp_out` [15:8] (INT8), `func` [17:16]: 0 none, 1 ReLU, 2 LUT |

`postproc(acc) = clamp(((acc + bias)·mult + 2^(shift−1)) >> shift + zp_out, −128, 127)`,
then ReLU (`max(y, zp_out)`) or `LUT[y & 0xFF]` ([ADR-0008](decisions/0008-requantization.md)).
The LUT (256 INT8 entries) is loaded with `LOAD buf=L`.

## Performance counters

See `rtl/ctrl/pulsar_csr.sv`: `CYCLES`, `ARRAY_ROWS`, `ARRAY_WAIT_DATA`,
`ARRAY_WAIT_DRAIN`, `ARRAY_STARVE`, `DMA_BUSY`, `DMA_WAIT_SYNC`, `INSNS`, `PROLOGUE`,
`ARRAY_WAIT_DATA_STEADY`.
