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
conv), Flatten, fused or explicit ReLU; per-channel INT8 weights, per-tensor INT8
activations. Layer sequences only (one input, one output per layer).

Host fallbacks needed for full ResNet-18: MaxPool, residual Add, average pooling.
Not implemented: width tiling (a full-width band of input rows must fit half of ABUF).

## How it schedules

Units = (layer, spatial tile, output-channel block, weight chunk), fed by three
two-slot rings (weights + parameters, input tiles, output tiles) with one SYNC channel
each. One unit of lookahead gives double buffering and prefetches the next layer's
weights while the current layer computes.

## Results

- [MNIST-CNN](../benchmarks/results/mnist.md): 98.20 % accuracy (= ONNX Runtime INT8),
  26 557 cycles per image, predicted = measured on RTL.
- [ResNet-18 convolutions](../benchmarks/results/resnet18.md): 21 layers, ≤ 2 elements per
  layer differ from ONNX Runtime (rounding of exact halves), 70.9 % of peak on average.

## Prepared for PULSAR v2 (LLMs)

GEMV backend per layer, INT4 weights (`DType.INT4`), long-lived DRAM regions for a KV
cache — see ADR-0010.
