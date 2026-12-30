"""Write a Graph as CSS.

A node that is used more than one time becomes a registered property (@property). The
browser then calculates it one time. Without the registration, CSS copies the text of
the expression into each place that uses it, and the size can grow exponentially.
But Chrome and WebKit round the value of a registered property to 6 significant digits when a
different expression uses it, and Firefox uses float32. So results can have a relative error of about 1e-6 for each
layer, and an input can have a maximum of 6 digits.
A node that is used one time goes directly into the expression that uses it.
"""
from collections import Counter

from .graph import operands

MAX_DEPTH = 12  # Browsers limit the depth of an expression, so a deep one becomes a property.
DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def number(v):
    s = f"{v:.9g}"
    if "e" not in s:
        s = s.replace("0.", ".", 1) if s.startswith(("0.", "-0.")) else s
    return "0" if s == "-0" else s


def base36(n):
    s = ""
    while True:
        n, r = divmod(n, 36)
        s = DIGITS[r] + s
        if n == 0:
            return s


class Writer:
    def __init__(self, graph, prefix=""):
        self.g, self.prefix = graph, prefix
        self.props, self.decls = [], []
        self.code, self.depth, self.atom = {}, {}, {}
        self.multiplications = 0

    def property(self, name, value=None, inherits=False, syntax="<number>", initial=0):
        name = f"--{self.prefix}{name}"
        self.props.append(f'@property {name}{{syntax:"{syntax}";'
                          f'inherits:{str(inherits).lower()};initial-value:{initial}}}')
        if value is not None:
            self.decls.append(f"{name}:{value}")
        return f"var({name})"

    def group(self, n):
        """The text of a node, with parentheses if it is a sum or a product."""
        return self.code[n] if self.atom[n] else f"({self.code[n]})"

    def total(self, nodes, weights, bias):
        """A sum, and True if it is one term."""
        out = number(bias) if bias or not nodes else ""
        for n, w in zip(nodes, weights):
            t = number(abs(w))
            text = self.group(n) if t == "1" else f"{t}*{self.group(n)}"
            self.multiplications += t != "1"
            if out:
                out += (" - " if w < 0 else " + ") + text
            else:
                out = text if w > 0 else f"-1*{text}" if t == "1" else f"-{text}"
        return out

    def expression(self, n):
        """(text, is it one item that needs no parentheses)"""
        op, a = self.g.nodes[n]
        if op == "linear":
            return self.total(*a), not a[0] and a[2] >= 0
        if op == "max":
            return f"max({','.join(self.code[m] for m in a)})", True
        if op == "le":
            return f"min(1,1 + sign({number(a[1])} - {self.group(a[0])}))", True
        if op in ("mul", "div"):
            self.multiplications += 1
            return f"{self.group(a[0])}{'*' if op == 'mul' else '/'}{self.group(a[1])}", False
        if op in ("exp", "log"):
            return f"{op}({self.code[a[0]]})", True
        raise AssertionError(op)

    def argmax(self, n, name, inherits):
        """Count the values before the first highest one. `none` stays 1 until it is found."""
        tolerance, *s = self.g.nodes[n][1]
        top = self.property(f"t{base36(n)}", f"max({','.join(self.code[m] for m in s)})")
        margin = f" - {number(tolerance)}" if tolerance else ""
        none, count = None, []
        for i, m in enumerate(s[:-1]):
            sign = f"sign({top} - {self.group(m)}{margin})"
            sign = f"max(0,{sign})" if tolerance else sign
            none = self.property(f"t{base36(n)}-{i}", f"calc({none}*{sign})" if none else sign)
            count.append(none)
        return self.property(name, f"calc({' + '.join(count) or '0'})", inherits, "<integer>")

    def write(self, selector):
        g = self.g
        live = g.live()
        uses = Counter(m for n in live for m in operands(*g.nodes[n]))
        names = {}
        for name, n in g.outputs.items():
            names.setdefault(n, []).append(name)
        for n in live:
            if g.nodes[n][0] == "argmax":  # argmax writes each score two times
                uses.update(operands(*g.nodes[n]))
        # Register all inputs, also those that the model does not read.
        for i in range(g.n_inputs):
            self.property(f"x{i}", inherits=True)
        for n in live:
            op, args = g.nodes[n]
            outputs = names.get(n, [])
            if op == "input":
                self.code[n], self.depth[n], self.atom[n] = f"var(--{self.prefix}x{args[0]})", 0, True
            elif op == "argmax":
                self.code[n] = self.argmax(n, outputs[0] if outputs else f"n{base36(n)}", bool(outputs))
                self.depth[n], self.atom[n] = 0, True
                outputs = outputs[1:]
            else:
                text, atom = self.expression(n)
                depth = 1 + max((self.depth[m] for m in operands(op, args)), default=0)
                constant = op == "linear" and not args[0]
                if outputs or (uses[n] > 1 and not constant) or depth > MAX_DEPTH:
                    name = outputs[0] if outputs else f"n{base36(n)}"
                    text = self.property(name, f"calc({text})", bool(outputs))
                    depth, atom, outputs = 0, True, outputs[1:]
                self.code[n], self.depth[n], self.atom[n] = text, depth, atom
            for name in outputs:
                self.property(name, self.code[n], True)
        return "\n".join(self.props) + f"\n{selector}{{\n" + ";\n".join(self.decls) + "\n}\n"
