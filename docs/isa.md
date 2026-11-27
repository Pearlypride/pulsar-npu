# PULSAR ISA — draft v0

**English** · [Русский](isa.ru.md)

> **Draft.** Instruction set and semantics are proposed here so that stages 1–2
> are designed with them in mind. Field widths and binary encoding are fixed in
> stage 3 (ADR), together with the controller that executes them.

## Execution model

- A program is a linear array of fixed-width instructions in DRAM; the host
  writes its base address and length to CSRs and sets `START`.
- The controller dispatches each instruction to one of two in-order queues:
  - **DMA queue**: `LOAD`, `STORE`
  - **compute queue**: `GEMM`, `CONV`, `ACT`
- Queues run concurrently. Ordering between them is explicit, via `SYNC`
  tokens; there is no implicit hazard detection.
- Scratchpad addresses are in units of one row (N elements).

## Instructions

| opcode  | operands (draft)                                                                        | semantics |
|---------|-----------------------------------------------------------------------------------------|-----------|
| `LOAD`  | `buf` (W / A / BIAS / LUT), `spad_addr`, `dram_addr`, `rows`, `row_bytes`, `dram_stride` | DRAM → scratchpad, 2-D strided copy |
| `STORE` | `spad_addr` (output buffer), `dram_addr`, `rows`, `row_bytes`, `dram_stride`            | output buffer → DRAM |
| `GEMM`  | `a_addr`, `w_addr`, `acc_addr`, `m`, `acc` (overwrite / accumulate)                     | `ACC[acc_addr .. +m] (+)= A[a_addr .. +m] · Wtile[w_addr]`, one N×N weight tile |
| `CONV`  | as `GEMM` + `H`, `W`, `C_in`, `kh`, `kw`, `stride`, `pad`                                | GEMM with im2col addressing of the activation buffer (explicit vs implicit im2col: ADR in stage 3) |
| `ACT`   | `acc_addr`, `out_addr`, `m`, `bias_addr`, `func` (NONE / RELU / GELU), `rq_addr`         | `OUT = func(requant(ACC + bias))`; per-channel requant params read from `rq_addr` |
| `SYNC`  | `wait_mask`, `signal_mask`                                                              | wait until the tokens in `wait_mask` are posted by the other queue, then post `signal_mask` tokens; `SYNC` with `HOST` flag raises the completion interrupt |

## Typical sequence (one output tile of a layer)

```
LOAD  W   ...            ; weights tile -> weight bank 0
LOAD  A   ...            ; activations  -> act bank 0
SYNC  signal=LD0         ; DMA -> compute: bank 0 ready
SYNC  wait=LD0           ; (compute queue)
GEMM  acc=overwrite ...  ; first K tile
GEMM  acc=accumulate ... ; remaining K tiles
ACT   func=RELU ...
SYNC  signal=CMP0        ; compute -> DMA: output ready
SYNC  wait=CMP0          ; (DMA queue)
STORE ...
```

## Open questions (resolved in stage 3)

1. Encoding: fixed 64-bit (multiple instructions for long operand lists) vs
   fixed 128-bit (one instruction per operation).
2. Number of `SYNC` tokens and whether they are counters or flags.
3. Explicit vs implicit im2col for `CONV`.
4. Whether `ACT` can be fused into the last `GEMM` of a K loop.
