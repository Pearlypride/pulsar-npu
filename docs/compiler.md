# PULSAR compiler

**English** · [Русский](compiler.ru.md)

`sw/pulsar/compiler` turns a quantized ONNX model into one PULSAR program plus a DRAM
image, and predicts its latency to the cycle. Design: [ADR-0010](decisions/0010-compiler-architecture.md),
timing: [ADR-0011](decisions/0011-deterministic-latency.md).

```
ONNX (QDQ INT8) --onnx_frontend--> IR (ir.py) --backend (WsConvBackend)--> Program + DRAM image
                                    |                                   \--predict--> cycles per layer
                                    \--reference.py (NumPy, explicit im2col) <== checked against ==> golden machine / RTL
```

## Usage

```python
from pulsar.compiler.onnx_frontend import load_qdq
from pulsar.compiler.backend import compile_network
from pulsar.compiler.predict import predict
from pulsar.config import PulsarConfig

net = load_qdq("benchmarks/models/mnist_cnn_int8.onnx")
cm = compile_network(net, PulsarConfig())          # KV260: N = 16, AXI 128
image = cm.image_with_input(net.input.quantize(x)) # x: float [H, W, C]
print(predict(cm).table(cm))                       # exact cycles per layer
# run: write `image` to DRAM, PROG_ADDR = cm.prog_addr, START; read cm.read_tensor(dram)
```

## Supported today

Conv (any kernel/stride, symmetric padding, group 1), Gemm / MatMul (as full-kernel
conv), Flatten, fused or explicit ReLU; MaxPool and GlobalAveragePool (the POOL
instruction, windows up to 8 × 8), residual Add (two GEMM passes with diagonal weight
tiles `ma·I`, `mb·I`, no new hardware); per-channel INT8 weights, per-tensor INT8
activations. Width tiling when a band of input rows does not fit half of ABUF
(ADR-0013).

**Networks are DAGs** (`ir.Network`: layers in topological order, each with its input
tensors). A tensor's DRAM padding is the largest padding any consumer needs; a consumer
with less padding reads with an offset. Max-pool padding uses the tensor's border value
(its zero point when every value is ≥ it, e.g. after ReLU; else −128). A layer's input
tiles are loaded after the last STORE of every layer producing one of its inputs.
ResNet-18 runs end to end as one program (ADR-0017).

## How it schedules

Units = (layer, spatial tile, output-channel block, weight chunk), fed by three
two-slot rings (weights + parameters, input tiles, output tiles) with one SYNC channel
each. One unit of lookahead gives double buffering and prefetches the next layer's
weights while the current layer computes.

## Results

- [MNIST-CNN](../benchmarks/results/mnist.md): 98.20 % accuracy (= ONNX Runtime INT8),
  26 557 cycles per image, predicted = measured on RTL.
- [ResNet-18](../benchmarks/results/resnet18.md), whole network on PULSAR (31 layers:
  21 conv / FC, 8 Add, MaxPool, GAP): 10,027,683 cycles at N = 16, predicted = measured
  on RTL; MaxPool, GAP and FC bit-exact with ONNX Runtime, Add ±1 in ≤ 0.08 % of
  elements, convolutions ≤ 2 elements per layer (rounding of exact halves).
- Phase-B board (QMTECH, DDR3 via LiteDRAM): `predict(cm, LiteDramState(...))` or
  `litedram_phases(cm)` — the cycle-exact LiteDRAM model (ADR-0019).

## Weight formats below 8 bits (stages 9 and 10)

INT4 / INT3 / INT2 weights, codebooks, the automatic per-layer choice under a memory
or accuracy budget, and GPTQ (weight codes chosen on calibration data, ADR-0025):
[weight-formats.md](weight-formats.md).

## Prepared for PULSAR v2 (LLMs)

GEMV backend per layer, long-lived DRAM regions for a KV
cache — see ADR-0010; what a transformer needs beyond that — ADR-0026 (analysis).
