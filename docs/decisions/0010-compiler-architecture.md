# ADR-0010: Compiler architecture (ONNX → PULSAR) and v2 extension points

- Status: Accepted
- Date: 2026-11-28
- Stage: 4

## Context

Stage 4 needs a compiler from quantized ONNX models to one PULSAR program, first for
an MNIST CNN, then for ResNet-18 layers. The long-term goal (PULSAR v2,
architecture §8) is small INT4 LLMs on KV260: GEMV dataflow (weights streamed from DDR,
activations resident), INT4 weights with on-the-fly dequantization and a KV cache in
DDR. Stage 4 must not implement those, but must not block them.

## Decisions

1. **Frontend = ONNX QDQ** (what ONNX Runtime's static quantizer emits), mapped to a
   small IR (`sw/pulsar/compiler/ir.py`): `TensorSpec` (HWC, per-tensor scale / zero
   point, explicit `DType`) and `ConvLayer` (weights `[kh, kw, C_in, C_out]`, per-channel
   scales, INT32 bias). A fully-connected layer is a convolution whose kernel covers the
   whole input, so Flatten + Gemm needs no data movement. Unsupported ops raise
   `UnsupportedOp` with the node name — no silent fallbacks.
2. **Backend interface** (`WsConvBackend`): lowers a layer sequence to *units*
   (layer, spatial tile, output-channel block, weight chunk) fed by three global
   two-slot ring buffers — W (WBUF+PBUF), A (ABUF), O (ACC/OBUF) — each with one
   semaphore channel used FIFO-style over the whole program. This gives double
   buffering inside a layer, weight streaming for layers larger than WBUF, and
   prefetch of the next layer's weights during the current layer; input tiles of layer
   L+1 wait for the last STORE of layer L (true dependency).
3. **Two references, no shared code paths**: `compiler/reference.py` (explicit
   im2col NumPy reference, uses only the IR) and `golden/machine.py` (executes the
   program). A compiled program is correct when both agree and the RTL equals the
   golden machine byte for byte.
4. **Static timing is part of the compiler output** (`compiler/predict.py`, ADR-0011).

## Extension points for v2 (not implemented)

| v2 need | where it plugs in |
|---|---|
| GEMV (M = 1, weights streamed once per token) | a second backend selected per layer; the unit/ring scheduler already separates "what is resident" from "what streams" |
| INT4 weights + group scales | `DType.INT4` on `ConvLayer.weight_dtype`; DMA unpack or a dequant stage before the array; the frontend reads `DequantizeLinear` with `block_size` |
| KV cache in DDR | tensors that persist across program invocations: DRAM planning moves from a per-program bump allocator to named, long-lived regions |
| Attention, LayerNorm, Softmax | new IR ops; LUT / vector unit or host, decided by measured cost |
| DDR bandwidth as the main metric | the cycle model already counts DMA beats; stage 5 adds latency + outstanding bursts |

## Consequences

- Host fallbacks (MaxPool, residual Add, average pooling) are needed for full
  ResNet-18; stage 4 runs its convolutions layer by layer.
- Width tiling is not implemented: a layer must fit one full-width input row band in
  half of ABUF (true for every ResNet-18 layer at the KV260 sizes).
- Weights are re-streamed per spatial tile when a layer's weights exceed half of WBUF.

---

## Кратко (RU)

Фронтенд — ONNX в формате QDQ (то, что выдаёт статический квантайзер ONNX Runtime) →
маленький IR: тензоры с явным форматом и свёрточные слои; полносвязный слой — свёртка
с ядром на всю картинку. Бэкенд режет сеть на «единицы работы» и кормит их через три
кольцевых буфера на два слота (веса, входные тайлы, выходные тайлы) с одним каналом
семафоров на кольцо на всю программу: двойная буферизация, потоковая подача весов и
предзагрузка весов следующего слоя. Два независимых эталона: NumPy (явный im2col) и
golden-машина. Для v2 (GEMV, INT4, KV-кэш в DDR) заложены точки расширения — второй
бэкенд по слою, `DType.INT4`, долгоживущие регионы DRAM; не реализовано.
