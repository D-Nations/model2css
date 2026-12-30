"""Each ONNX model must give the same results in ONNX Runtime and in Chrome."""
import pathlib

import numpy as np
import onnx
import onnxruntime
import pytest
from onnx import TensorProto, helper, numpy_helper

from model2css import Unsupported, compile_model
from model2css import browser as chrome

MNIST = pathlib.Path(__file__).parent.parent / "examples/mnist/mnist-12.onnx"
rng = np.random.default_rng(1)


def w(*shape):
    return rng.normal(size=shape).astype(np.float32)


def build(path, shape, nodes, constants):
    """nodes: [(operator, inputs, attributes)]. The output of node 2 has the name "2"."""
    made = [helper.make_node(op, i, [str(k)], **a) for k, (op, i, a) in enumerate(nodes)]
    graph = helper.make_graph(
        made, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", *shape])],
        [helper.make_tensor_value_info(str(len(nodes) - 1), TensorProto.FLOAT, None)],
        [numpy_helper.from_array(np.asarray(v), k) for k, v in constants.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.save(model, path)
    return path


CNN = ((2, 9, 8), [
    ("Conv", ["x", "w1", "b1"], dict(pads=[1, 0, 2, 1], strides=[2, 1])),
    ("BatchNormalization", ["0", "s", "sb", "mean", "var"], {}),
    ("Relu", ["1"], {}),
    ("Conv", ["2", "w2"], dict(group=2, auto_pad="SAME_UPPER")),
    ("Add", ["3", "2"], {}),
    ("LeakyRelu", ["4"], dict(alpha=.1)),
    ("MaxPool", ["5"], dict(kernel_shape=[2, 2], strides=[2, 2])),
    ("AveragePool", ["6"], dict(kernel_shape=[2, 2], pads=[1, 1, 0, 0])),
    ("GlobalAveragePool", ["7"], {}),
    ("Flatten", ["8"], {}),
    ("Gemm", ["9", "w3", "b3"], dict(transB=1, alpha=2.0)),
    ("Softmax", ["10"], dict(axis=-1)),
], dict(w1=w(4, 2, 3, 3), b1=w(4), s=w(4), sb=w(4), mean=w(4), var=np.abs(w(4)), w2=w(4, 2, 3, 3),
        w3=w(3, 4), b3=w(3)))

DENSE = ((6,), [
    ("Sub", ["x", "m"], {}),
    ("Div", ["0", "d"], {}),
    ("MatMul", ["1", "w1"], {}),
    ("Add", ["b1", "2"], {}),
    ("Tanh", ["3"], {}),
    ("MatMul", ["4", "w2"], {}),
    ("Sigmoid", ["5"], {}),
    ("Mul", ["6", "5"], {}),
    ("Sub", ["one", "7"], {}),
    ("Clip", ["8", "low", "high"], {}),
    ("Concat", ["9", "4"], dict(axis=1)),
    ("MatMul", ["10", "w3"], {}),
], dict(m=w(6), d=np.abs(w(6)) + 1, w1=w(6, 5), b1=w(5), w2=w(5, 4), one=np.float32(1),
        low=np.float32(-.5), high=np.float32(1.5), w3=w(9, 2)))


def reference(path, x):
    s = onnxruntime.InferenceSession(path)
    return np.concatenate([s.run(None, {s.get_inputs()[0].name: r[None].astype(np.float32)})[0] for r in x])


def test_convolution(browser, tmp_path):
    path = build(tmp_path / "m.onnx", *CNN)
    x = w(20, *CNN[0])
    p = reference(path, x)
    out = chrome.run(browser, compile_model(path), x.reshape(20, -1))
    np.testing.assert_allclose(np.stack([out[f"p{i}"] for i in range(3)], 1), p, atol=5e-5)
    np.testing.assert_array_equal(out["class"], p.argmax(1))


def test_dense(browser, tmp_path):
    path = build(tmp_path / "m.onnx", *DENSE)
    x = w(20, 6)
    out = chrome.run(browser, compile_model(path, regression=True), x)
    np.testing.assert_allclose(np.stack([out["y0"], out["y1"]], 1), reference(path, x), atol=5e-5)


def test_mnist(browser):
    """The model from the ONNX Model Zoo. The images are random blocks, so no download is necessary."""
    c = compile_model(MNIST, digits=3)
    x = np.kron(rng.random((4, 7, 7)) > .6, np.ones((4, 4))).astype(np.float32)
    s = reference(MNIST, x[:, None])
    out = chrome.run(browser, c, x.reshape(4, -1))
    np.testing.assert_array_equal(out["class"], s.argmax(1))
    p = np.exp(s - s.max(1, keepdims=True))
    got = np.stack([out[f"p{i}"] for i in range(10)], 1)
    np.testing.assert_allclose(got, p / p.sum(1, keepdims=True), atol=.05)


def test_unsupported(tmp_path):
    path = build(tmp_path / "m.onnx", (4,), [("Erf", ["x"], {})], {})
    with pytest.raises(Unsupported, match="Erf"):
        compile_model(path)
    path = build(tmp_path / "m.onnx", (4,), [("Add", ["x", "x"], {})], {})
    with pytest.raises(Unsupported, match="class names"):
        compile_model(path, classes=["a", "b"])
