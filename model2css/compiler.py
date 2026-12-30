"""The public functions of the compiler."""
import pathlib
from dataclasses import dataclass

from .css import Writer
from .graph import Graph, Number, Unsupported


@dataclass
class Compiled:
    graph: Graph
    selector: str = ".model"
    prefix: str = ""

    def css(self):
        w = Writer(self.graph, self.prefix)
        body = w.write(self.selector)
        g, p = self.graph, f"--{self.prefix}"
        self.multiplications = w.multiplications
        inputs = "\n".join(f"     {p}x{i}: {comment(s.name)}" + (
            f" ({', '.join(f'{k} = {comment(c)}' for k, c in enumerate(s.choices))})" if hasattr(s, "choices") else "")
            for i, s in enumerate(g.inputs)) if len(g.inputs) <= 50 else f"     {p}x0 to {p}x{g.n_inputs - 1}"
        outputs = ", ".join(p + name for name in g.outputs) if len(g.outputs) <= 20 else ", ".join(
            [p + n for n in list(g.outputs)[:3]] + ["...", p + list(g.outputs)[-1]])
        classes = "" if not g.classes else "\n   Classes: " + ", ".join(
            f"{i} = {comment(c)}" for i, c in enumerate(g.classes))
        return (f"/* Made by model2css. Do not edit.\n   Inputs, on {self.selector} or its parent:\n{inputs}\n"
                f"   Outputs, on {self.selector} and its children: {outputs}{classes} */\n{body}")

    def page(self, title="Model in CSS"):
        from .page import page
        return page(self, title)

    def save(self, path, page=None, title="Model in CSS"):
        pathlib.Path(path).write_text(self.css(), encoding="utf-8")
        if page:
            pathlib.Path(page).write_text(self.page(title), encoding="utf-8")


def comment(text):
    return str(text).replace("*/", "* /")


def compile_model(model, *, features=None, data=None, classes=None, digits=None,
                  regression=False, output=None, fixed=None, selector=".model", prefix=""):
    """Compile a trained scikit-learn model, or the path of an ONNX file.

    features: a list of names, or of Number and Category objects, for the names and the sliders.
    data: example rows. The compiler gets the slider limits from them.
    classes: the names of the classes, if the model does not have them.
    digits: round the weights of each neural network or linear layer to this number of digits.
    regression: the outputs of the ONNX model are not class scores.
    output: the name of the ONNX output, if the model has more than one. A value inside the model is also possible.
    fixed: values for ONNX inputs that do not change: {"action_masks": 1}.
    prefix: text before each property name. Use it for two models on one page.
    """
    if isinstance(model, (str, pathlib.Path)):
        from .from_onnx import from_onnx
        g = from_onnx(model, digits, classes, regression, output, fixed)
    else:
        from .from_sklearn import from_sklearn
        g = from_sklearn(model, digits)
        if classes is not None:
            if g.classes is None or len(classes) != len(g.classes):
                raise Unsupported("The number of class names is not correct for this model.")
            g.classes = [str(c) for c in classes]
    if features is not None:
        features = [Number(s) if isinstance(s, str) else s for s in features]
        if len(features) != g.n_inputs:
            raise Unsupported(f"The model has {g.n_inputs} inputs, but there are {len(features)} features.")
        for new, old in zip(features, g.inputs):
            if hasattr(old, "choices") and getattr(new, "choices", None) != old.choices:
                raise Unsupported(f"The feature {new.name} must have the choices {old.choices}.")
        g.inputs = list(features)
    if data is not None:
        from .page import limits
        limits(g.inputs, data)
    return Compiled(g, selector, prefix)


def load(path):
    """An ONNX path stays a path. Other files are pickles: open only files that you trust."""
    if str(path).endswith(".onnx"):
        return path
    import joblib
    return joblib.load(path)
