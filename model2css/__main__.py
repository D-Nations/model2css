"""model2css model.onnx -o model.css
model2css model.joblib --data rows.csv -o model.css --page index.html"""
import argparse
import csv
import sys

from .compiler import compile_model, load
from .graph import Unsupported


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        head, *rows = csv.reader(f)
    return Table(head, rows)


class Table(dict):
    """The columns of a CSV file. Columns with text stay text."""

    def __init__(self, head, rows):
        super().__init__((h, [r[i] for r in rows]) for i, h in enumerate(head))
        self.columns = head


def main(args=None):
    p = argparse.ArgumentParser(prog="model2css", description="Compile a small trained model to CSS.",
                                epilog="A .joblib or .pkl file can run code when it opens. Use only files that you trust.")
    p.add_argument("model", help="an .onnx file, or a scikit-learn model in a .joblib or .pkl file")
    p.add_argument("-o", "--out", default="model.css", help="the CSS file (default: model.css)")
    p.add_argument("--page", help="also write an HTML page with a form for the inputs")
    p.add_argument("--data", help="a CSV file with example inputs, for the limits of the sliders")
    p.add_argument("--title", default="Model in CSS", help="the title of the page")
    p.add_argument("--classes", type=lambda s: s.split(","), help="the names of the classes: a,b,c")
    p.add_argument("--digits", type=int, help="round the weights of each layer to this number of digits")
    p.add_argument("--regression", action="store_true", help="the ONNX outputs are not class scores")
    p.add_argument("--output", help="the name of the ONNX output, if there is more than one")
    p.add_argument("--fix", action="append", default=[], metavar="NAME=VALUE",
                   help="give an ONNX input a value that does not change")
    p.add_argument("--selector", default=".model")
    p.add_argument("--prefix", default="", help="text before each property name")
    a = p.parse_args(args)
    try:
        c = compile_model(load(a.model), data=read_csv(a.data) if a.data else None, classes=a.classes,
                          digits=a.digits, regression=a.regression, output=a.output,
                          fixed={k: float(v) for k, v in (f.split("=") for f in a.fix)}, selector=a.selector, prefix=a.prefix)
        css = c.css()
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(css)
        if a.page:
            with open(a.page, "w", encoding="utf-8") as f:
                f.write(c.page(a.title))
    except Unsupported as e:
        sys.exit(f"model2css: {e}")
    print(f"{a.out}: {len(css) / 1000:.1f} kB, {c.multiplications} multiplications")


if __name__ == "__main__":
    main()
