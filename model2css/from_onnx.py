"""Change an ONNX model (a small neural network, or a model from scikit-learn) to a Graph."""
import itertools
import math

import numpy as np

from .graph import TIE, Graph, Number, Unsupported, round_layer, tensor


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
    def __init__(self, digits, opset=17):
        self.g, self.digits, self.opset = Graph(), digits, opset
        self.classes, self.tolerance = None, 0.0  # from a classifier operator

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
        return tensor([self.g.linear([n], [1], sign * v, fold=True) for n, v in zip(x.flat, b.flat)], x.shape)

    def scale(self, x, w, bias=0.0):
        x, w = np.broadcast_arrays(x, w)
        return tensor([self.g.linear([n], [v], bias, fold=True) for n, v in zip(x.flat, w.flat)], x.shape)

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
            limits = [*x[1:], *[np.array([])] * 2] if len(x) > 1 else [np.array(a.get(k, [])) for k in ("min", "max")]
            low, high = (float(v.flat[0]) if v.size else None for v in limits[:2])
            y = x[0] if low is None else self.each(lambda n: g.max([g.const(low), n]), x[0])
            return y if high is None else self.each(lambda n: g.min([g.const(high), n]), y)
        if op == "Sigmoid":
            return self.each(g.sigmoid, x[0])
        if op == "Tanh":
            return self.each(g.tanh, x[0])
        if op in ("Exp", "Log"):
            return self.each(getattr(g, op.lower()), x[0])
        if op in ("Elu", "Selu"):
            alpha = a.get("alpha", 1.0 if op == "Elu" else 1.67326319217681884765625)
            gamma = a.get("gamma", 1.05070102214813232421875) if op == "Selu" else 1.0
            return self.each(lambda n: g.linear([g.relu(n), g.exp(g.min([g.const(0), n]))],
                                                [gamma, gamma * alpha], -gamma * alpha), x[0])
        if op == "ArgMax" and not a.get("select_last_index", 0):
            axis = a.get("axis", 0)
            y = np.apply_along_axis(lambda r: tensor([g.argmax(list(r))], (1,)), axis, x[0])
            return y if a.get("keepdims", 1) else y.squeeze(axis)
        if op == "MaxPool":
            return self.pool(a, x[0], False)
        if op == "AveragePool":
            return self.pool(a, x[0], True)
        if op == "GlobalAveragePool":
            return self.pool({"kernel_shape": x[0].shape[2:]}, x[0], True)
        if op == "BatchNormalization" and not any(live[1:]):
            if x[0].shape[1] != len(x[1]):
                raise Unsupported(f"BatchNormalization has {len(x[1])} channels, but its input has {x[0].shape[1]}.")
            s, b, mean, var = (v.reshape(-1, *[1] * (x[0].ndim - 2)) for v in x[1:5])
            w = s / np.sqrt(var + a.get("epsilon", 1e-5))
            return self.add(self.scale(x[0], w), b - w * mean)
        if op == "Softmax":
            if self.opset < 13:  # The old version calculates one softmax for all axes from this one.
                axis = a.get("axis", 1) % x[0].ndim
                y = x[0].reshape(math.prod(x[0].shape[:axis]), -1)
                return np.array([g.softmax(list(r)) for r in y], object).reshape(x[0].shape)
            y = np.moveaxis(x[0].copy(), a.get("axis", -1), -1)
            for i in np.ndindex(y.shape[:-1]):
                y[i] = g.softmax(list(y[i]))
            return np.moveaxis(y, -1, a.get("axis", -1))
        if op in ("LinearClassifier", "LinearRegressor"):
            return self.linear_model(op, a, x[0])
        if op in ("TreeEnsembleClassifier", "TreeEnsembleRegressor"):
            return self.trees(op, a, x[0])
        if op == "Scaler":
            return self.scale(self.add(x[0], np.array(a["offset"]), -1), np.array(a["scale"]))
        if op == "Normalizer" and a.get("norm", b"MAX") == b"L1":
            rows = x[0].reshape(-1, x[0].shape[-1])
            totals = [g.linear([g.max([n, g.linear([n], [-1])]) for n in r], [1] * len(r)) for r in rows]
            return np.array([[g.div(n, t) for n in r] for r, t in zip(rows, totals)], object).reshape(x[0].shape)
        raise Unsupported(f"The ONNX operator {op} is not supported with these inputs.")

    # The operators in ai.onnx.ml, which come from scikit-learn and similar libraries

    def finish(self, op, a, s):
        """Change the scores of a classifier to (label, probabilities), or the scores of a regressor to its output."""
        g, change = self.g, a.get("post_transform", b"NONE")
        if change not in (b"NONE", b"LOGISTIC", b"SOFTMAX") or a.get("aggregate_function", b"SUM") not in (b"SUM", b"AVERAGE"):
            raise Unsupported(f"{op} with these options is not supported.")
        names = next((a[k] for k in ("classlabels_ints", "classlabels_int64s", "classlabels_strings") if a.get(k)), None)
        if names is not None and len(s) == 1 and len(names) == 2 and change == b"LOGISTIC":
            p = g.sigmoid(s[0])
            s, p = [g.const(0), s[0]], [g.linear([p], [-1], 1), p]
        elif names is not None and len(s) != len(names):
            raise Unsupported(f"{op} with one score for two classes is not supported.")
        else:
            p = g.softmax(s) if change == b"SOFTMAX" else [g.sigmoid(n) for n in s] if change == b"LOGISTIC" else s
        p = tensor(p, (1, len(p)))
        if names is None:
            return p
        self.classes = [v.decode() if isinstance(v, bytes) else str(v) for v in names]
        return tensor([g.argmax(s, self.tolerance)], (1,)), p

    def linear_model(self, op, a, x):
        if len(a["coefficients"]) != x.shape[-1] * len(a.get("intercepts", [0])):
            raise Unsupported(f"The number of coefficients in {op} is not correct for {x.shape[-1]} inputs.")
        w = np.array(a["coefficients"]).reshape(-1, x.shape[-1])
        return self.finish(op, a, list(self.g.matmul(x.ravel(), w.T, a.get("intercepts", 0.0), self.digits)))

    def trees(self, op, a, x):
        from onnx import numpy_helper
        a = {k.removesuffix("_as_tensor"): numpy_helper.to_array(v) if k.endswith("_as_tensor") else v for k, v in a.items()}
        kind = "class" if op.endswith("Classifier") else "target"
        keys = list(zip(a["nodes_treeids"], a["nodes_nodeids"]))
        at = {k: i for i, k in enumerate(keys)}
        double = getattr(a["nodes_values"], "dtype", None) == np.float64  # Then x is not changed to float32.
        left, right, limits = [], [], []
        for (t, _), mode, yes, no, v in zip(keys, a["nodes_modes"], a["nodes_truenodeids"],
                                            a["nodes_falsenodeids"], a["nodes_values"]):
            if mode == b"LEAF":
                yes, no = -1, -1
            else:
                yes, no = at[t, yes], at[t, no]
            if mode in (b"BRANCH_GT", b"BRANCH_GTE"):
                yes, no = no, yes
            elif mode not in (b"LEAF", b"BRANCH_LEQ", b"BRANCH_LT"):
                raise Unsupported(f"The tree decision {mode.decode()} is not supported.")
            if mode in (b"BRANCH_LT", b"BRANCH_GTE"):  # x < t is x <= the float32 before t
                v = np.nextafter(v if double else np.float32(v), -np.inf if double else np.float32(-np.inf))
            left.append(yes), right.append(no), limits.append(float(v))
        weights = {}
        for t, n, k, w in zip(*(a[f"{kind}_{c}"] for c in ("treeids", "nodeids", "ids", "weights"))):
            weights.setdefault(at[t, n], []).append((k, w))
        roots = sorted(set(range(len(keys))) - set(left) - set(right))
        if kind == "class":
            self.tolerance = TIE
            count = max(k for v in weights.values() for k, _ in v) + 1
            if len({k for v in weights.values() for k, _ in v}) == 1:
                weights, count = {i: [(0, w) for _, w in v] for i, v in weights.items()}, 1
        else:
            count = a.get("n_targets", 1)
        share = 1 / len(roots) if a.get("aggregate_function") == b"AVERAGE" else 1.0
        terms = [([], []) for _ in range(count)]
        for root in roots:
            for node, leaf in self.g.tree(x.ravel(), left, right, a["nodes_featureids"], limits, root, not double):
                for k, w in weights.get(leaf, []):
                    terms[k][0].append(node)
                    terms[k][1].append(float(w) * share)
        base = a.get("base_values", [0.0] * count)
        return self.finish(op, a, [self.g.linear(n, w, b) for (n, w), b in zip(terms, base)])


CONSTANTS = {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": np.divide, "Exp": np.exp,
             "Log": np.log, "Sqrt": np.sqrt, "Neg": np.negative}


def shape_operator(g, op, a, x):
    """Operators that only move values. They work for nodes and for constants."""
    v = x[0] if x else None
    if op == "Constant":
        from onnx import numpy_helper
        if "value" not in a:
            raise Unsupported("This type of ONNX Constant is not supported.")
        return numpy_helper.to_array(a["value"])
    if op in ("Identity", "Dropout", "ZipMap"):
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
        if any(p.dtype == object for p in x):
            x = [p if p.dtype == object else tensor([g.const(c) for c in p.flat], p.shape) for p in x]
        return np.concatenate(x, a["axis"])
    if op == "Slice":
        start, end, axes, steps = [*x[1:], *[None] * 4][:4] if len(x) > 1 else (
            a["starts"], a["ends"], a.get("axes"), None)
        cut = [slice(None)] * v.ndim
        for i, (s, e) in enumerate(zip(start, end)):
            cut[i if axes is None else int(axes[i])] = slice(int(s), int(e), None if steps is None else int(steps[i]))
        if any(c.step is not None and c.step < 0 for c in cut):
            raise Unsupported("Slice with a negative step is not supported.")
        return v[tuple(cut)]
    if op == "Squeeze":
        axes = x[1] if len(x) > 1 else a.get("axes")
        return v.squeeze(None if axes is None else tuple(int(i) for i in axes))
    if op == "Unsqueeze":
        return np.expand_dims(v, tuple(int(i) for i in (x[1] if len(x) > 1 else a["axes"])))
    return None


def needed(graph, output):
    """The operators that this output needs. Others can be, for example, random numbers."""
    names, nodes = {output}, []
    for node in reversed(graph.node):
        if names & set(node.output):
            names |= set(node.input)
            nodes.insert(0, node)
    return nodes, names


def from_onnx(path, digits=None, classes=None, regression=False, output=None, fixed=None):
    import onnx
    from onnx import numpy_helper

    model = onnx.load(path)
    graph = model.graph
    imp = Importer(digits, next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 1))
    g, fixed = imp.g, dict(fixed or {})
    names = [o.name for o in graph.output]
    label = next((n.output[0] for n in graph.node if n.op_type in ("LinearClassifier", "TreeEnsembleClassifier")), None)
    if output is None and len(names) == 2 and label is not None:
        output = names[1]  # The outputs are the label and the probabilities.
    elif output is None and len(names) == 1:
        output = names[0]
    if output not in names and not any(output in n.output for n in graph.node):
        raise Unsupported("Select one output of the ONNX model: " + ", ".join(names))
    nodes, used = needed(graph, output)

    values = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for source in graph.input:
        if source.name in values or source.name not in used:
            continue
        # The first dimension is the number of rows. CSS calculates one row.
        dims = [d.dim_value or 1 for d in source.type.tensor_type.shape.dim]
        dims = [1, *dims[1:]] if len(dims) > 1 else dims
        n = math.prod(dims)
        if source.name in fixed:
            values[source.name] = np.broadcast_to(np.asarray(fixed.pop(source.name), float), dims)
            continue
        first = g.n_inputs
        values[source.name] = tensor([g.input(first + i) for i in range(n)], dims)
        g.inputs += [Number(f"{source.name}[{i}]") for i in range(n)]
    if fixed:
        raise Unsupported(f"The ONNX model does not use these inputs: {', '.join(fixed)}")
    if len({s.name.split("[")[0] for s in g.inputs}) == 1:
        for i, s in enumerate(g.inputs):
            s.name = f"x{i}"

    last = None
    for node in nodes:
        x = [values[i] for i in node.input if i]
        a = attributes(node)
        op = node.op_type
        if op in ("Add", "Sub", "Mul", "Div") and "axis" in a:
            raise Unsupported(f"The old ONNX operator {op} with an axis is not supported.")
        y = shape_operator(g, op, a, x)
        if y is None and not any(v.dtype == object for v in x):
            if op not in CONSTANTS:
                raise Unsupported(f"The ONNX operator {op} with only constants is not supported.")
            y = CONSTANTS[op](*x)
        elif y is None:
            y = imp.operator(op, a, x)
        for name, v in zip(node.output, y if isinstance(y, tuple) else (y,)):
            values[name] = v
        if op not in ("Identity", "Cast", "Concat", "Reshape", "Flatten", "Squeeze"):
            last = node  # the last operator that calculates
    out = values[output]
    if out.dtype != object:
        raise Unsupported(f"The output {output} is a constant.")
    out, classes = list(out.flat), classes or imp.classes
    if imp.classes and output == names[0] and label is not None and len(names) == 2:
        raise Unsupported("Select the output with the probabilities. The result also has the label.")
    if regression or len(out) == 1 or last.op_type == "ArgMax":
        g.predict(out)
        return g
    if classes is not None and len(classes) != len(out):
        raise Unsupported(f"The model has {len(out)} outputs, but there are {len(classes)} class names.")
    if imp.classes or last.op_type == "Softmax":
        g.classify(out, out, classes, imp.tolerance)
    else:
        g.classify(out, g.softmax(out), classes)
    return g
