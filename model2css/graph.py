"""The intermediate form between the importers and the CSS writer.

A Graph is a list of scalar nodes. A node uses only nodes that come before it. Equal
nodes are made one time. Each operation has a direct equivalent in CSS:

    input   (i,)                 var(--x3)
    linear  (names, w, bias)     .5 + 2*var(--a) - .1*var(--b)
    max     (a, b, ...)          max(a, b, ...)
    le      (a, t)               min(1, 1 + sign(t - a))     1 if a <= t, else 0
    mul     (a, b)               a*b
    div     (a, b)               a/b
    exp     (a,)                 exp(a)
    argmax  (tolerance, a, ...)  the index of the first highest value

Importers use NumPy object arrays of node numbers (class Node) as tensors.
"""
from dataclasses import dataclass, field

import numpy as np


class Unsupported(Exception):
    """The model has a part that the compiler cannot change to CSS."""


class Node(int):
    """The number of a node. A separate type, so that it is not confused with a constant."""


@dataclass
class Number:
    """A numeric input. The limits and the step are for the slider on the page."""
    name: str
    min: float = 0.0
    max: float = 1.0
    step: float = 0.01
    value: float | None = None


@dataclass
class Category:
    """An input that is one of a list of choices. Its value in CSS is the index of the choice."""
    name: str
    choices: list = field(default_factory=list)
    value: int = 0


def tensor(nodes, shape):
    a = np.empty(len(nodes), object)
    a[:] = nodes
    return a.reshape(shape)


def round_layer(w, digits):
    """Keep `digits` significant digits of the largest weight in a layer. None keeps all."""
    w = np.asarray(w, float)
    top = np.abs(w).max(initial=0)
    if digits is None or top == 0:
        return w
    return np.round(w, digits - 1 - int(np.floor(np.log10(top))))


class Graph:
    def __init__(self):
        self.nodes = []   # (operation, arguments)
        self.known = {}
        self.outputs = {}  # name -> node
        self.classes = None  # the names of the classes, for a classifier
        self.inputs = []   # Number and Category objects, if the importer knows them
        self.n_inputs = 0

    def node(self, op, *args):
        key = (op, args)
        if key not in self.known:
            self.known[key] = Node(len(self.nodes))
            self.nodes.append(key)
        return self.known[key]

    # Operations

    def input(self, i):
        self.n_inputs = max(self.n_inputs, i + 1)
        return self.node("input", i)

    def add_inputs(self, n):
        return tensor([self.input(i) for i in range(n)], (n,))

    def linear(self, nodes, weights, bias=0.0):
        terms = {}
        bias = float(bias)
        pairs = [(n, float(w)) for n, w in zip(nodes, weights) if w != 0]
        for n, w in pairs:
            op, args = self.nodes[n]
            # Fold a linear node into this one, if the number of terms does not increase.
            if op == "linear" and (len(args[0]) <= 1 or len(pairs) == 1):
                bias += w * args[2]
                for m, v in zip(args[0], args[1]):
                    terms[m] = terms.get(m, 0.0) + w * v
            else:
                terms[n] = terms.get(n, 0.0) + w
        terms = {n: w for n, w in terms.items() if w != 0}
        if bias == 0 and list(terms.values()) == [1.0]:
            return next(iter(terms))
        return self.node("linear", tuple(terms), tuple(terms.values()), bias)

    def const(self, value):
        return self.linear([], [], value)

    def max(self, nodes):
        nodes = tuple(dict.fromkeys(nodes))
        return nodes[0] if len(nodes) == 1 else self.node("max", *nodes)

    def min(self, nodes):
        return self.linear([self.max([self.linear([n], [-1]) for n in nodes])], [-1])

    def relu(self, a):
        return self.max([self.const(0), a])

    def le(self, a, threshold):
        op, args = self.nodes[a]
        if op == "linear" and len(args[0]) == 1 and args[1][0] > 0:
            # w*x + b <= t is the same as x <= (t - b)/w, and x has no rounding error.
            return self.le(args[0][0], (threshold - args[2]) / args[1][0])
        return self.node("le", a, float(threshold))

    def mul(self, a, b):
        return self.node("mul", min(a, b), max(a, b))

    def div(self, a, b):
        return self.node("div", a, b)

    def exp(self, a):
        return self.node("exp", a)

    def argmax(self, nodes, tolerance=0.0):
        return self.node("argmax", float(tolerance), *nodes)

    # Parts that more than one importer uses

    def matmul(self, x, w, bias=0.0, digits=None):
        """x: n nodes. w: (n, m) weights. Gives m nodes."""
        w = round_layer(w, digits)
        bias = np.broadcast_to(bias, w.shape[1])
        return tensor([self.linear(x, w[:, j], bias[j]) for j in range(w.shape[1])], (w.shape[1],))

    def sigmoid(self, a):
        return self.div(self.const(1), self.linear([self.exp(self.linear([a], [-1]))], [1], 1))

    def tanh(self, a):
        return self.linear([self.sigmoid(self.linear([a], [2]))], [2], -1)

    def softmax(self, nodes):
        top = self.max(nodes)  # exp() of a large number is infinity. The highest one is now exp(0).
        e = [self.exp(self.linear([n, top], [1, -1])) for n in nodes]
        total = self.linear(e, [1] * len(e))
        return [self.div(n, total) for n in e]

    def classify(self, scores, probabilities=None, classes=None, tolerance=0.0):
        """Outputs: --class (an index), and --p0, --p1 ... if there are probabilities."""
        self.outputs["class"] = self.argmax(scores, tolerance)
        for i, p in enumerate(scores if probabilities is None else probabilities):
            self.outputs[f"p{i}"] = p
        self.classes = [str(c) for c in (range(len(scores)) if classes is None else classes)]

    def predict(self, nodes):
        """Outputs of a model that is not a classifier: --y, or --y0, --y1 ..."""
        nodes = list(nodes)
        for i, n in enumerate(nodes):
            self.outputs["y" if len(nodes) == 1 else f"y{i}"] = n

    # For tests: the same calculations in NumPy

    def live(self):
        """The nodes that the outputs need, in order."""
        found, stack = set(), list(self.outputs.values())
        while stack:
            n = stack.pop()
            if n not in found:
                found.add(n)
                stack += operands(*self.nodes[n])
        return sorted(found)

    def run(self, x):
        """x: (rows, inputs). Gives a dictionary of output name -> array."""
        x = np.asarray(x, float)
        v = {}
        for n in self.live():
            op, a = self.nodes[n]
            if op == "input":
                y = x[:, a[0]]
            elif op == "linear":
                y = np.full(len(x), a[2])
                for m, w in zip(a[0], a[1]):
                    y = y + w * v[m]
            elif op == "max":
                y = np.max([v[m] for m in a], axis=0)
            elif op == "le":
                y = (v[a[0]] <= a[1]).astype(float)
            elif op == "mul":
                y = v[a[0]] * v[a[1]]
            elif op == "div":
                y = v[a[0]] / v[a[1]]
            elif op == "exp":
                with np.errstate(over="ignore"):
                    y = np.exp(v[a[0]])
            elif op == "argmax":
                s = np.array([v[m] for m in a[1:]])
                y = np.argmax(s >= s.max(axis=0) - a[0], axis=0).astype(float)
            v[n] = y
        return {name: v[n] for name, n in self.outputs.items()}


def operands(op, args):
    return {"input": (), "linear": args[0], "le": args[:1], "argmax": args[1:]}.get(op, args)
