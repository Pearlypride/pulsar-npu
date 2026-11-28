# ADR-0017: Pooling and residual Add in hardware; DAG networks

- Status: Accepted
- Date: 2026-11-28
- Stage: 7

## Context

Until stage 6 the compiler ran only chains of convolutions; for ResNet-18, MaxPool,
the eight residual Adds and global average pooling ran on the host, so the network
could not run on PULSAR as one program and its latency could not be predicted as a
whole. Stage 7 asks for the whole ResNet-18 on PULSAR, prediction = RTL to the cycle,
or an ADR where hardware support is not reasonable.

What these operators need (INT8 QDQ as ONNX Runtime quantizes ResNet-18):

| operator | count | arithmetic | in ResNet-18 (N = 16) |
|---|---|---|---|
| MaxPool 3×3 s2 p1 | 1 | lane-wise max over 9 INT8 values, input and output scales equal | 112×112×64 → 56×56×64 |
| Add (+ ReLU folded into zp = −128) | 8 | `q = round(sa/so·(a − za) + sb/so·(b − zb)) + zo` | 56² ×64 … 7² ×512 |
| GlobalAveragePool | 1 | mean of 49 values, requantized | 7×7×512 → 1×1×512 |

## Options

### MaxPool / average pooling

A. **New POOL instruction with a small reduction unit** beside the array: reads the
   k_y × k_x window of every output pixel from ABUF (one row per cycle, the CONV
   address generator plus a tap walker), reduces lane by lane (max of INT8, or INT32
   sum), and sends the result row into the existing write-back: raw into ACC, or
   through post-processing into OBUF. Cost: N 16-bit max/add lanes, a few counters.
B. Max through the array via `max(a, b) = b + relu(a − b)` — every 2-input max needs
   two GEMM passes, a DRAM round trip and 9-bit intermediates; ≈ 16 passes per 3×3
   window. Rejected: more DRAM traffic and cycles than the whole MaxPool on A.
C. Host. Rejected (the stage goal).

### Residual Add

A. **No new hardware: two GEMM passes over the two input tiles with diagonal weight
   tiles.** `acc = ma·(a − za) + mb·(b − zb)` is exactly a GEMM: diagonal INT8 tile
   `ma·I` over tile a, then `mb·I` accumulated over tile b, the zero points folded into
   the bias; post-processing multiplies by `S/so` and adds `zo` (ReLU: zp = −128 or
   `func = relu`). `ma, mb ≤ 127` are the best rational approximation of `sa/sb`
   (relative error 3·10⁻⁶ … 8·10⁻⁴ on ResNet-18's eight adds); S = mean of `sa/ma`,
   `sb/mb`.
B. A dedicated element-wise unit (2N multipliers, reading two ABUF rows per output).
   More exact (16-bit ratios), but area and a second ABUF read port for ≈ 2 % of the
   cycles.
C. Fuse the Add into conv2's accumulator. Rejected: the QDQ graph quantizes conv2's
   output before the Add; the accumulator scale ratio `sb/(sx·sw_c)` does not fit INT8
   weights.

## Decision

- **POOL** (opcode 8, docs/isa.md) for max and sum pooling (window ≤ 8 × 8; ResNet-18's
  7 × 7 global average pool fits). Average = sum + post-processing (bias = −k²·zp_in,
  scale = s_in / (k²·s_out)). POOL starts on a drained pipeline like ACT; its result
  row enters WB0 two cycles after its last tap is read. Modelled in the golden machine
  and in the cycle model; RTL = model in every counter and queue trace
  (sim/top `pool_ops`).
- **Add = two GEMMs with diagonal weights (option A)**: zero area. Its 1/N array
  utilisation costs little because Adds are small: 1.6 % of ResNet-18's cycles.
- **Compiler: the network is a DAG** in topological order (`ir.PoolLayer`,
  `ir.AddLayer`, ONNX frontend for MaxPool / GlobalAveragePool / Add). A tensor's DRAM
  pad is the largest pad of its consumers; a consumer with a smaller pad reads with an
  offset. Pooling and Add load only the channel block they compute (one A item per tile
  and block). Max-pool padding: the tensor's border holds its zero point when every
  value is ≥ it (ReLU before, or zp = −128, as in ResNet-18), else −128; a tensor that
  needs both is rejected. A layer's input tiles are loaded after the last STORE of every
  layer producing one of its inputs.

## Consequences

- ResNet-18 runs on PULSAR end to end as one program (31 layers: 21 conv/FC, 8 Add,
  MaxPool, GAP). KV260 configuration (N = 16, deterministic memory): **10,027,683
  cycles predicted = measured on the RTL** (every counter and queue trace); every
  layer's output equals the independent NumPy reference, the final DRAM image equals
  the golden machine.
- Exactness against ONNX Runtime (each layer fed ORT's INT8 input): MaxPool, GAP and FC
  bit-exact; Add 6–153 elements per layer differ by ±1 (≤ 0.08 %), from the 7-bit
  rational ratio and the 24-bit multiplier vs ORT's float arithmetic. Top-1 equal on
  the synthetic inputs (accuracy is not evaluated: no ImageNet data, ADR-0010).
- Cycle cost on ResNet-18 (N = 16): MaxPool 115,927 (1.2 %), eight Adds 155,736
  (1.6 %), GAP 3,172; the 21 convolutions / FC 9,752,847.
- Revisit: a POOL with `k > 8` (global pooling of larger maps) needs either wider kernel
  fields or ACC accumulation over several POOLs; option B for Add if ±1 matters.

---

## Кратко (RU)

MaxPool и средний пулинг — новая инструкция **POOL**: небольшой блок рядом с массивом
читает окно k_y × k_x из ABUF по строке за такт, берёт максимум (INT8) или сумму (INT32)
по каждому каналу и отдаёт строку в существующую запись: в ACC или через
постпроцессинг в OBUF. Средний пулинг = сумма + реквантизация. **Сложение остаточной
связи не требует нового железа**: это два GEMM с диагональными тайлами весов
`ma·I` и `mb·I` (ma, mb ≤ 127 — лучшее рациональное приближение отношения масштабов),
нулевые точки уходят в bias, реквантизация — как у свёрток. Компилятор работает с графом
(DAG). Итог: ResNet-18 целиком — одна программа PULSAR; на конфигурации KV260 предсказание
10 027 683 такта = RTL до такта. Против ONNX Runtime MaxPool, GAP и FC бит в бит, у Add
±1 в ≤ 0,08 % элементов (приближение отношения масштабов). Стоимость: MaxPool 1,2 %,
Add 1,6 % тактов ResNet-18.
