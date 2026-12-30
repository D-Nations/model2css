"""Change an ONNX model (a small neural network) to a Graph."""
import itertools
import math

import numpy as np

from .graph import Graph, Number, Unsupported, round_layer, tensor


def attributes(node):
    from onnx import helper
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def window(a, shape, kernel):
    """(strides, pads at the start, output size) of a Conv or a pool."""
    k = len(kernel)
    stride = a.get("strides", [1] * k)
    mode = a.get("auto_pad", b"NOTSET").decode()
    if any(d != 1 for d in a.get("dilations", [1])) or a.get("ceil_mode", 0):
        raise Unsupported("Dilation and ceil_mode are not supported.")
    if mode in ("SAME_UPPER", "SAME_LOWER"):
        out = [math.ceil(n / s) for n, s in zip(shape, stride)]
        total = [max(0, (o - 1) * s + q - n) for o, n, q, s in zip(out, shape, kernel, stride)]
        return stride, [t // 2 if mode == "SAME_UPPER" else t - t // 2 for t in total], out
    pads = a.get("pads", [0] * 2 * k) if mode == "NOTSET" else [0] * 2 * k
    return stride, pads[:k], [(n + pads[i] + pads[k + i] - kernel[i]) // stride[i] + 1 for i, n in enumerate(shape)]


class Importer:
    def __init__(self, digits):
        self.g, self.digits = Graph(), digits

    def windows(self, a, shape, kernel):
        """For each output position: [(position in the kernel, position in the image)]."""
        stride, pads, out = window(a, shape, kernel)
        cells = list(itertools.product(*map(range, kernel)))
        for pos in itertools.product(*map(range, out)):
            block = []
            for c in cells:
                at = tuple(p * s - q + i for p, s, q, i in zip(pos, stride, pads, c))
                if all(0 <= i < n for i, n in zip(at, shape)):
                    block.append((c, at))
            yield pos, block, len(cells)

    def conv(self, a, x, w, b=None):
        n, c = x.shape[:2]
        groups, kernel = a.get("group", 1), w.shape[2:]
        w = round_layer(w, self.digits)
        size = window(a, x.shape[2:], kernel)[2]
        y = np.empty((n, len(w), *size), object)
        inside = c // groups
        for pos, block, _ in self.windows(a, x.shape[2:], kernel):
            for i, k in itertools.product(range(n), range(len(w))):
                first = k // (len(w) // groups) * inside
                nodes = [x[(i, first + j, *at)] for j in range(inside) for _, at in block]
                weights = [w[(k, j, *q)] for j in range(inside) for q, _ in block]
                y[(i, k, *pos)] = self.g.linear(nodes, weights, 0 if b is None else b[k])
        return y

    def pool(self, a, x, average):
        kernel = a["kernel_shape"]
        y = np.empty((*x.shape[:2], *window(a, x.shape[2:], kernel)[2]), object)
        for pos, block, full in self.windows(a, x.shape[2:], kernel):
            count = full if a.get("count_include_pad", 0) else len(block)
            for i, c in np.ndindex(x.shape[:2]):
                nodes = [x[(i, c, *at)] for _, at in block]
                y[(i, c, *pos)] = self.g.linear(nodes, [1 / count] * len(nodes)) if average else self.g.max(nodes)
        return y

    def matmul(self, x, w, b=0.0):
        rows = x.reshape(-1, x.shape[-1])
        y = np.concatenate([self.g.matmul(r, w, 0.0, self.digits) for r in rows])
        return self.add(y.reshape(*x.shape[:-1], w.shape[1]), b)

    def each(self, f, x):
        return tensor([f(n) for n in x.flat], x.shape)

    def add(self, x, b, sign=1):
        """x + sign * b. x is nodes, and b is constants or nodes."""
        x, b = np.broadcast_arrays(x, b)
        if b.dtype == object:
            return tensor([self.g.linear([n, m], [1, sign]) for n, m in zip(x.flat, b.flat)], x.shape)
        return tensor([self.g.linear([n], [1], sign * v) for n, v in zip(x.flat, b.flat)], x.shape)

    def scale(self, x, w, bias=0.0):
        x, w = np.broadcast_arrays(x, w)
        return tensor([self.g.linear([n], [v], bias) for n, v in zip(x.flat, w.flat)], x.shape)

    def operator(self, op, a, x):
        g = self.g
        live = [v.dtype == object for v in x]
        first = live[0]
        if op == "Conv" and first and not any(live[1:]):
            return self.conv(a, *x)
        if op == "MatMul" and live == [True, False] and x[1].ndim == 2:
            return self.matmul(*x)
        if op == "Gemm" and first and not any(live[1:]):
            v = x[0].T if a.get("transA") else x[0]
            w = a.get("alpha", 1.0) * (x[1].T if a.get("transB") else x[1])
            return self.matmul(v, w, a.get("beta", 1.0) * x[2] if len(x) > 2 else 0.0)
        if op == "Add":
            return self.add(*x) if first else self.add(x[1], x[0])
        if op == "Sub":
            return self.add(x[0], x[1], -1) if first else self.add(self.scale(x[1], -1.0), x[0])
        if op == "Mul" and all(live):
            p, q = np.broadcast_arrays(*x)
            return tensor([g.mul(n, m) for n, m in zip(p.flat, q.flat)], p.shape)
        if op == "Mul":
            return self.scale(*(x if first else x[::-1]))
        if op == "Div" and live == [True, False]:
            return self.scale(x[0], 1 / x[1])
        if op == "Relu":
            return self.each(g.relu, x[0])
        if op == "LeakyRelu" and 0 <= a.get("alpha", 0.01) <= 1:
            return self.each(lambda n: g.max([n, g.linear([n], [a.get("alpha", 0.01)])]), x[0])
        if op == "Clip" and not any(live[1:]):
            limits = [v for v in x[1:]] + [np.array([])] * 2
            low, high = (float(v.flat[0]) if v.size else None for v in limits[:2])
            y = x[0] if low is None else self.each(lambda n: g.max([g.const(low), n]), x[0])
            return y if high is None else self.each(lambda n: g.min([g.const(high), n]), y)
        if op == "Sigmoid":
            return self.each(g.sigmoid, x[0])
        if op == "Tanh":
            return self.each(g.tanh, x[0])
        if op == "Exp":
            return self.each(g.exp, x[0])
        if op == "MaxPool":
            return self.pool(a, x[0], False)
        if op == "AveragePool":
            return self.pool(a, x[0], True)
        if op == "GlobalAveragePool":
            return self.pool({"kernel_shape": x[0].shape[2:]}, x[0], True)
        if op == "BatchNormalization" and not any(live[1:]):
            s, b, mean, var = (v.reshape(-1, *[1] * (x[0].ndim - 2)) for v in x[1:5])
            w = s / np.sqrt(var + a.get("epsilon", 1e-5))
            return self.add(self.scale(x[0], w), b - w * mean)
        if op == "Softmax":
            y = np.moveaxis(x[0].copy(), a.get("axis", -1), -1)
            for i in np.ndindex(y.shape[:-1]):
                y[i] = g.softmax(list(y[i]))
            return np.moveaxis(y, -1, a.get("axis", -1))
        raise Unsupported(f"The ONNX operator {op} is not supported with these inputs.")


def shape_operator(op, a, x):
    """Operators that only move values. They work for nodes and for constants."""
    v = x[0] if x else None
    if op == "Constant":
        from onnx import numpy_helper
        if "value" not in a:
            raise Unsupported("This type of ONNX Constant is not supported.")
        return numpy_helper.to_array(a["value"])
    if op in ("Identity", "Dropout"):
        return v
    if op == "Cast" and v.dtype == object:
        if a["to"] not in (1, 11):  # FLOAT, DOUBLE
            raise Unsupported("A Cast to a type that is not float is not supported.")
        return v
    if op == "Reshape":
        return v.reshape([v.shape[i] if n == 0 else int(n) for i, n in enumerate(x[1])])
    if op == "Flatten":
        axis = a.get("axis", 1)
        return v.reshape(math.prod(v.shape[:axis]), -1)
    if op == "Transpose":
        return v.transpose(a.get("perm"))
    if op == "Concat":
        if len({p.dtype == object for p in x}) > 1:
            raise Unsupported("Concat of constants and calculated values is not supported.")
        return np.concatenate(x, a["axis"])
    if op == "Squeeze":
        axes = x[1] if len(x) > 1 else a.get("axes")
        return v.squeeze(None if axes is None else tuple(int(i) for i in axes))
    if op == "Unsqueeze":
        return np.expand_dims(v, tuple(int(i) for i in (x[1] if len(x) > 1 else a["axes"])))
    return None


def from_onnx(path, digits=None, classes=None, regression=False):
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(path).graph
    imp = Importer(digits)
    g = imp.g
    values = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    sources = [i for i in graph.input if i.name not in values]
    if len(sources) != 1 or len(graph.output) != 1:
        raise Unsupported("The ONNX model must have one input and one output.")
    # A dimension with no fixed size is the batch size. CSS calculates one row.
    dims = [d.dim_value or 1 for d in sources[0].type.tensor_type.shape.dim]
    if len(dims) > 1 and dims[0] != 1:
        raise Unsupported("The first dimension of the ONNX input must be 1 or a batch size with no fixed value.")
    n = math.prod(dims)
    values[sources[0].name] = g.add_inputs(n).reshape(dims)
    g.inputs = [Number(f"x{i}") for i in range(n)]

    last = None
    for node in graph.node:
        x = [values[i] for i in node.input if i]
        a = attributes(node)
        y = shape_operator(node.op_type, a, x)
        if y is None:
            if not any(v.dtype == object for v in x):
                raise Unsupported(f"The ONNX operator {node.op_type} with only constants is not supported.")
            y = imp.operator(node.op_type, a, x)
        values[node.output[0]] = y
        if node.output[0] == graph.output[0].name:
            last = node
    out = list(values[graph.output[0].name].flat)
    if classes is not None and len(classes) != len(out):
        raise Unsupported(f"The model has {len(out)} outputs, but there are {len(classes)} class names.")
    if regression or len(out) == 1:
        g.predict(out)
    elif last.op_type == "Softmax":
        g.classify(list(values[last.input[0]].flat), out, classes)
    else:
        g.classify(out, g.softmax(out), classes)
    return g
