# model2css

A compiler that changes small trained machine learning models to HTML and CSS. The page
has no JavaScript. The browser calculates the model while it calculates the styles.

![A page finds the type of an iris flower from four sliders](examples/iris/screenshot.png)

This is version 0.1. It is tested only in Chrome 159.

## Use

```sh
pip install -e ".[sklearn,onnx]"
model2css model.joblib --data rows.csv -o model.css --page index.html
model2css model.onnx --digits 3 -o model.css
```

A `.joblib` or `.pkl` file can run code when it opens. Use only files that you trust.

In Python:

```python
from model2css import compile_model

compiled = compile_model(model, data=X)   # a trained scikit-learn model, or an ONNX path
compiled.save("model.css", page="index.html", title="My model")
```

The CSS file reads `--x0`, `--x1` … and gives `--class` and `--p0`, `--p1` … for a
classifier, or `--y` for a regression. You can use it without the page:

```html
<link rel="stylesheet" href="model.css">
<div class="model" style="--x0: 5.1; --x1: 3.5"><b class="answer"></b></div>
<style>.answer::before { counter-reset: c var(--class); content: counter(c) }</style>
```

## Supported models

| Source | Models |
|---|---|
| scikit-learn, trees | DecisionTree, ExtraTree, RandomForest, ExtraTrees, GradientBoosting (classifiers and regressors) |
| scikit-learn, linear | LogisticRegression, LinearRegression, Ridge, RidgeClassifier, Lasso, ElasticNet, LinearSVC, and similar |
| scikit-learn, networks | MLPClassifier, MLPRegressor |
| scikit-learn, preparation | Pipeline, ColumnTransformer, StandardScaler, MinMaxScaler, OneHotEncoder, SimpleImputer (numbers) |
| ONNX | Conv, MatMul, Gemm, Add, Sub, Mul, Div, Relu, LeakyRelu, Clip, Sigmoid, Tanh, Exp, Softmax, MaxPool, AveragePool, GlobalAveragePool, BatchNormalization, and operators that change the shape |

The compiler stops with a message if a model has a part that it does not support. For ONNX,
it reads neural networks. It does not read the tree operators (`ai.onnx.ml`).

## How it works

1. **An importer** reads the model and makes a graph of simple operations (`model2css/graph.py`).
2. **The writer** changes each operation to CSS (`model2css/css.py`).
3. **The page maker** makes a form for the inputs (`model2css/page.py`).

| Operation | CSS |
|---|---|
| Weights | `.5 + 2*var(--a) - .1*var(--b)` |
| ReLU, max-pooling | `max(0, x)`, `max(a, b, c)` |
| A decision in a tree: x ≤ 2.45 | `min(1, 1 + sign(2.45 - x))` gives 1 or 0 |
| Sigmoid, softmax | `exp()` and a division |
| The highest score | `sign(highest - score)` for each score |

**Registered properties.** A value that is used more than one time is an `@property` with the
type `<number>`. The browser calculates it one time. Without this, CSS copies the text of each
expression into the next one, and the size can grow exponentially.

**Sliders.** CSS cannot read the value of a slider, but it can read the position of the
thumb. The thumb is a view timeline, and an animation on that timeline sets the input.
`round()` then gives the exact step. Category inputs are radio buttons with `:has(:checked)`.

## Tests

```sh
pip install -e ".[test]" && playwright install chromium
pytest
```

Each test compiles a model, runs the CSS in Chrome, and compares the results with
scikit-learn or ONNX Runtime. The page tests move the sliders and read the result.
These tests use JavaScript to put values in and to read results. The pages do not.

`examples/mnist/compare.py` compiles a [published MNIST network](examples/mnist/SOURCE.md). On
the first 200 test images, Chrome and ONNX Runtime gave the same digit each time (99.0%
correct). The CSS is 10.8 MB, and one calculation takes approximately 0.35 seconds.

## Limits

- **Digits:** Chrome rounds a registered property to 6 significant digits. So an input can have
  a maximum of 6 digits, and probabilities can be different by approximately 0.00001.
- **Equal probabilities:** if two classes have the same probability, the CSS selects the first.
  scikit-learn can select a different one, because its last digits are different.
- **Size:** Chrome needs approximately 0.6 microseconds for each multiplication.
- **Browsers:** Firefox and Safari are not tested. The sliders need scroll-driven animations.
- **Forms:** the page maker accepts a maximum of 50 inputs. Write your own HTML for images.

## License

[MIT](LICENSE). The MNIST network in `examples/mnist` is from the ONNX Model Zoo, and its license is
[Apache 2.0](examples/mnist/LICENSE).
