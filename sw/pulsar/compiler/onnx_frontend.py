# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""ONNX (QDQ, INT8) frontend: quantized ONNX model -> PULSAR Network IR.

Supported (what ONNX Runtime's static quantizer emits for CNNs):
  QuantizeLinear / DequantizeLinear pairs around activations (per-tensor),
  DequantizeLinear on INT8 weights (per-channel, symmetric) and INT32 biases,
  Conv (group = 1, dilation 1, symmetric pads), Gemm / MatMul (as a convolution whose
  kernel covers the whole input), Flatten / Reshape to 2-D in front of Gemm,
  Relu (fused or explicit), MaxPool (square kernel <= 8, symmetric pads),
  GlobalAveragePool (feature map <= 8 x 8), Add of two quantized tensors (residual
  connections; ADR-0017). The graph may be a DAG.
Anything else raises ``UnsupportedOp`` naming the node (see docs/compiler.md).
"""
from __future__ import annotations

import numpy as np

from .ir import AddLayer, ConvLayer, Network, PoolLayer, TensorSpec


class UnsupportedOp(NotImplementedError):
    pass


def _attrs(node) -> dict:
    import onnx
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def extract_conv_layers(path_or_model) -> list[ConvLayer]:
    """Every Conv / Gemm of a QDQ model as a standalone layer (its own input and output
    specs), skipping ops PULSAR does not run yet (pooling, Add, ...). Used to run the
    convolutions of networks like ResNet-18 layer by layer."""
    return load_qdq(path_or_model, standalone=True)


def load_qdq(path_or_model, name: str | None = None, standalone: bool = False):
    import onnx
    from onnx import numpy_helper, shape_inference

    model = onnx.load(path_or_model) if isinstance(path_or_model, (str, bytes)) or hasattr(
        path_or_model, "__fspath__") else path_or_model
    model = shape_inference.infer_shapes(model)
    g = model.graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    producer = {o: n for n in g.node for o in n.output}
    consumers: dict[str, list] = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    shapes = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        shapes[vi.name] = dims

    def scalar(name):
        return init[name].reshape(-1)[0].item()

    specs: dict[str, TensorSpec] = {}

    def spec_of_q(qnode) -> TensorSpec:
        """TensorSpec of the quantized tensor produced by a QuantizeLinear node."""
        key = qnode.output[0]
        if key in specs:
            return specs[key]
        float_in = qnode.input[0]
        dims = shapes.get(float_in)
        if dims is None:
            raise UnsupportedOp(f"no shape for {float_in}")
        if len(dims) == 4:
            _, c, h, w = dims
        elif len(dims) == 2:
            c, h, w = dims[1], 1, 1
        else:
            raise UnsupportedOp(f"tensor {float_in} has rank {len(dims)}")
        specs[key] = TensorSpec(key, h, w, c, float(scalar(qnode.input[1])),
                                int(scalar(qnode.input[2])))
        return specs[key]

    def source_activation(name: str):
        """Follow DQ <- Q (<- Flatten <- DQ <- Q ...) back to the producing tensor.
        Returns (TensorSpec, (C, H, W) of the 4-D tensor before any flatten)."""
        dq = producer[name]
        if dq.op_type != "DequantizeLinear":
            raise UnsupportedOp(f"activation {name} is not produced by DequantizeLinear")
        q = producer.get(dq.input[0])
        if q is None or q.op_type != "QuantizeLinear":
            raise UnsupportedOp(f"{dq.name}: input is not a QuantizeLinear output")
        before = producer.get(q.input[0])
        if before is not None and before.op_type in ("Flatten", "Reshape"):
            spec, chw = source_activation(before.input[0])
            qs = spec_of_q(q)
            if (qs.scale, qs.zero_point) != (spec.scale, spec.zero_point):
                raise UnsupportedOp(f"{before.name}: requantizing flatten")
            return spec, chw
        spec = spec_of_q(q)
        return spec, (spec.c, spec.h, spec.w)

    def weight(name: str):
        dq = producer[name]
        if dq.op_type != "DequantizeLinear" or dq.input[0] not in init:
            raise UnsupportedOp(f"weight {name} is not a constant DequantizeLinear")
        w = init[dq.input[0]].astype(np.int64)
        scale = init[dq.input[1]].astype(np.float64).reshape(-1)
        zp = init[dq.input[2]].reshape(-1) if len(dq.input) > 2 else np.zeros(1)
        if np.any(zp != 0):
            raise UnsupportedOp(f"weight {name} is not symmetric")
        return w, scale

    def output_q(node):
        """The QuantizeLinear consuming the node output (through an optional Relu)."""
        out, func = node.output[0], "none"
        cons = consumers.get(out, [])
        if len(cons) == 1 and cons[0].op_type == "Relu":
            func, out = "relu", cons[0].output[0]
            cons = consumers.get(out, [])
        if len(cons) != 1 or cons[0].op_type != "QuantizeLinear":
            raise UnsupportedOp(f"{node.op_type} {node.name}: output not followed by QuantizeLinear")
        return cons[0], func

    layers = []
    for node in g.node:
        if node.op_type in ("QuantizeLinear", "DequantizeLinear", "Flatten", "Reshape", "Relu"):
            continue
        if node.op_type in ("MaxPool", "GlobalAveragePool", "Add") and not standalone:
            layers.append(_other_layer(node, source_activation, output_q, spec_of_q))
            continue
        if node.op_type not in ("Conv", "Gemm", "MatMul"):
            if standalone:
                continue
            raise UnsupportedOp(f"{node.op_type} ({node.name})")
        a = _attrs(node)
        x, chw = source_activation(node.input[0])
        w, w_scale = weight(node.input[1])
        if node.op_type == "Conv":
            if a.get("group", 1) != 1 or any(d != 1 for d in a.get("dilations", [1, 1])):
                raise UnsupportedOp(f"{node.name}: grouped / dilated conv")
            pads = a.get("pads", [0, 0, 0, 0])
            strides = a.get("strides", [1, 1])
            if len(set(pads)) != 1 or strides[0] != strides[1]:
                raise UnsupportedOp(f"{node.name}: asymmetric pads / strides")
            w_hwio = np.transpose(w, (2, 3, 1, 0))
            stride, pad = strides[0], pads[0]
        else:
            if node.op_type == "Gemm":
                if a.get("alpha", 1.0) != 1.0 or a.get("beta", 1.0) != 1.0 or a.get("transA", 0):
                    raise UnsupportedOp(f"{node.name}: Gemm alpha/beta/transA")
                w_oi = w if a.get("transB", 0) else w.T
            else:
                w_oi = w.T
            c, h, wd = chw
            w_hwio = np.transpose(w_oi.reshape(-1, c, h, wd), (2, 3, 1, 0))
            stride, pad = 1, 0
            x = TensorSpec(x.name, h, wd, c, x.scale, x.zero_point)
        bias = np.zeros(w_hwio.shape[3], np.int64)
        if len(node.input) > 2 and node.input[2]:
            bdq = producer[node.input[2]]
            bias = init[bdq.input[0]].astype(np.int64).reshape(-1)
            bscale = init[bdq.input[1]].astype(np.float64).reshape(-1)
            exp = np.float64(np.float32(x.scale)) * w_scale
            if not np.allclose(bscale, exp, rtol=1e-5):
                raise UnsupportedOp(f"{node.name}: bias scale != x_scale * w_scale")
        qn, func = output_q(node)
        y = spec_of_q(qn)
        if len(w_scale) == 1:
            w_scale = np.full(w_hwio.shape[3], w_scale[0])
        prev = layers[-1].y if layers and not standalone else None
        if prev is not None and prev.name == x.name:
            x = TensorSpec(prev.name, x.h, x.w, x.c, prev.scale, prev.zero_point) \
                if (x.h, x.w, x.c) != (prev.h, prev.w, prev.c) else prev
        layers.append(ConvLayer(node.name or node.output[0], x, y, w_hwio, w_scale, bias,
                                stride, pad, func, meta={"onnx_out": qn.output[0]}))
    if standalone:
        return layers
    _chain_flatten(layers)
    return Network(name or (g.name or "onnx"), layers)


def _other_layer(node, source_activation, output_q, spec_of_q):
    """MaxPool / GlobalAveragePool / Add -> PoolLayer / AddLayer."""
    a = _attrs(node)
    name = node.name or node.output[0]
    qn, func = output_q(node)
    y = spec_of_q(qn)
    meta = {"onnx_out": qn.output[0]}
    if node.op_type == "Add":
        x, _ = source_activation(node.input[0])
        x2, _ = source_activation(node.input[1])
        return AddLayer(name, x, x2, y, func, meta=meta)
    x, _ = source_activation(node.input[0])
    if func != "none":
        raise UnsupportedOp(f"{name}: activation after pooling")
    if node.op_type == "GlobalAveragePool":
        if x.h != x.w or x.h > 8:
            raise UnsupportedOp(f"{name}: global average pool over {x.h}x{x.w} (POOL window <= 8)")
        return PoolLayer(name, x, y, "avg", x.h, 1, 0, meta=meta)
    k, st = a.get("kernel_shape"), a.get("strides", [1, 1])
    pads = a.get("pads", [0, 0, 0, 0])
    if (len(set(k)) != 1 or st[0] != st[1] or len(set(pads)) != 1 or a.get("ceil_mode", 0)
            or any(d != 1 for d in a.get("dilations", [1, 1]))):
        raise UnsupportedOp(f"{name}: non-square / ceil-mode / dilated max pool")
    return PoolLayer(name, x, y, "max", k[0], st[0], pads[0], meta=meta)


def _chain_flatten(layers: list[ConvLayer]) -> None:
    """A flatten between layers keeps the producer's [H, W, C] tensor: the consumer
    (full-kernel conv) reads it directly, so both must refer to the same spec."""
    for a, b in zip(layers, layers[1:]):
        if isinstance(b, ConvLayer) and a.y.name == b.x.name and b.x is not a.y:
            assert (a.y.h, a.y.w, a.y.c) == (b.x.h, b.x.w, b.x.c), (a.name, b.name)
            b.x = a.y


def ort_intermediates(path: str, x: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    """Run ONNX Runtime on the QDQ model and return the INT8 tensors ``names``
    (QuantizeLinear outputs), converted to [H, W, C] / [1, 1, C]."""
    import onnx
    import onnxruntime as ort

    m = onnx.load(path)
    known = {o.name for o in m.graph.output}
    for nme in names:
        if nme not in known:
            m.graph.output.append(onnx.helper.make_tensor_value_info(nme, onnx.TensorProto.INT8, None))
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    outs = sess.run(names, {in_name: x})
    res = {}
    for nme, t in zip(names, outs):
        t = t.astype(np.int64)
        res[nme] = np.transpose(t[0], (1, 2, 0)) if t.ndim == 4 else t.reshape(1, 1, -1)
    return res
