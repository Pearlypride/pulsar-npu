# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""ONNX QDQ frontend on a model quantized by ONNX Runtime itself (no downloads):
Conv(3x3, s2) + Relu -> Conv(1x1) -> Flatten -> Gemm -> Relu -> Gemm."""
import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from pulsar.compiler.backend import compile_network  # noqa: E402
from pulsar.compiler.onnx_frontend import UnsupportedOp, load_qdq, ort_intermediates  # noqa: E402
from pulsar.compiler.reference import network_reference  # noqa: E402
from pulsar.config import PulsarConfig  # noqa: E402
from pulsar.golden.machine import Machine  # noqa: E402


def build_float_model(path, rng):
    def w(name, *shape, s=0.3):
        return numpy_helper.from_array((rng.normal(0, s, shape)).astype(np.float32), name)
    inits = [w("w1", 8, 3, 3, 3), w("b1", 8, s=0.1), w("w2", 6, 8, 1, 1), w("b2", 6, s=0.1),
             w("w3", 12, 6 * 5 * 5, s=0.1), w("b3", 12, s=0.1), w("w4", 4, 12), w("b4", 4, s=0.1)]
    nodes = [
        helper.make_node("Conv", ["x", "w1", "b1"], ["c1"], strides=[2, 2], pads=[1, 1, 1, 1],
                         kernel_shape=[3, 3]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["c2"], kernel_shape=[1, 1]),
        helper.make_node("Flatten", ["c2"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "w3", "b3"], ["g1"], transB=1),
        helper.make_node("Relu", ["g1"], ["r3"]),
        helper.make_node("Gemm", ["r3", "w4", "b4"], ["y"], transB=1),
    ]
    graph = helper.make_graph(nodes, "tiny", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 10, 10])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)


@pytest.fixture(scope="module")
def qdq_model(tmp_path_factory):
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    d = tmp_path_factory.mktemp("onnx")
    rng = np.random.default_rng(0)
    build_float_model(str(d / "f.onnx"), rng)
    quant_pre_process(str(d / "f.onnx"), str(d / "p.onnx"))
    data = rng.uniform(0, 1, (64, 1, 3, 10, 10)).astype(np.float32)

    class Calib(CalibrationDataReader):
        def __init__(self):
            self.it = iter(data)

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"x": x}

    quantize_static(str(d / "p.onnx"), str(d / "q.onnx"), Calib(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    extra_options={"WeightSymmetric": True, "ActivationSymmetric": False})
    return str(d / "q.onnx"), rng


@pytest.mark.parametrize("cfg", [PulsarConfig(n=4, axi_w=32, wbuf_rows=512, abuf_rows=512,
                                              acc_rows=128, pbuf_rows=48),
                                 PulsarConfig()], ids=["N4", "N16"])
def test_qdq_model_matches_ort(qdq_model, cfg):
    path, rng = qdq_model
    net = load_qdq(path, "tiny")
    assert [L.kh for L in net.layers] == [3, 1, 5, 1] and net.layers[0].stride == 2
    cm = compile_network(net, cfg, dram_size=1 << 20)
    names = [L.meta["onnx_out"] for L in net.layers]
    q_in = load_input_q_name(path)
    mismatched = total = 0
    for _ in range(8):
        x = rng.uniform(0, 1, (1, 3, 10, 10)).astype(np.float32)
        o = ort_intermediates(path, x, [q_in] + names)
        xq = net.input.quantize(np.transpose(x[0], (1, 2, 0)))
        assert np.array_equal(xq, o[q_in]), "input quantization differs from ONNX Runtime"
        mach = Machine(cfg, cm.image_with_input(xq)).run(cm.program)
        ours = cm.read_tensor(mach.dram)
        np.testing.assert_array_equal(ours, network_reference(net, xq))  # bit-exact contract
        theirs = o[names[-1]].reshape(ours.shape)
        assert np.abs(ours - theirs).max() <= 1          # rounding of exact halves only
        mismatched += int((ours != theirs).sum())
        total += ours.size
    assert mismatched <= total // 10


def load_input_q_name(path):
    m = onnx.load(path)
    return next(n.output[0] for n in m.graph.node if n.op_type == "QuantizeLinear" and n.input[0] == "x")


@pytest.mark.parametrize("op", ["AveragePool", "MaxPool"])
def test_unsupported_op_is_reported(tmp_path, op):
    """AveragePool is not supported; a MaxPool outside QDQ is not either."""
    node = helper.make_node(op, ["x"], ["y"], kernel_shape=[2, 2])
    g = helper.make_graph([node], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 2, 2])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    with pytest.raises(UnsupportedOp, match=op):
        load_qdq(m)
