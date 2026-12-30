# model2css

A compiler that changes small trained machine learning models to HTML and CSS. The page
has no JavaScript. The browser calculates the model while it calculates the styles.

![A page finds the type of an iris flower from four sliders](examples/iris/screenshot.png)

It is tested in Chrome 159, Firefox 162 and WebKitGTK 2.52. WebKitGTK uses the engine of Safari,
but Safari itself is not tested.

## Use

```sh
pip install -e ".[sklearn,onnx]"
model2css model.joblib --data rows.csv -o model.css --page index.html
model2css model.onnx --digits 3 -o model.css
model2css agent.onnx --output deterministic_discrete_actions --fix action_masks=1 -o agent.css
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
| ONNX | Conv, MatMul, Gemm, Add, Sub, Mul, Div, Relu, LeakyRelu, Clip, Sigmoid, Tanh, Exp, Softmax, MaxPool, AveragePool, GlobalAveragePool, BatchNormalization, Elu, Selu, Log, ArgMax, and operators that change the shape |
| ONNX from scikit-learn | TreeEnsembleClassifier, TreeEnsembleRegressor, LinearClassifier, LinearRegressor, Scaler, Normalizer (L1), ZipMap |

The compiler stops with a message if a model has a part that it does not support.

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

## Published models

`examples/published/compare.py` downloads 15 small models that other people published, and
compares the CSS with ONNX Runtime. All 15 agree in the three browsers. This table is from Chrome:

| Model | Inputs | Multiplications | CSS | Same decision | Largest difference | Time |
|---|---|---|---|---|---|---|
| Unity Basic: move left or right | 20 | 500 | 18 kB | 20 of 20 | - | 0 ms |
| Unity 3DBall: balance a ball | 8 | 18,186 | 492 kB | - | 1.2e-06 | 16 ms |
| Unity 3DBallHard | 45 | 22,959 | 617 kB | - | 2.5e-06 | 24 ms |
| Unity PushBlock: push a block to a goal | 210 | 122,112 | 3,216 kB | 40 of 40 | - | 100 ms |
| Unity WallJump: 4 decisions | 444 | 183,040 | 4,802 kB | 40 of 40 | - | 119 ms |
| Unity Walker: move 39 joints | 243 | 205,082 | 5,436 kB | - | 4.7e-06 | 164 ms |
| hls4ml jet classifier (Keras) | 16 | 4,261 | 119 kB | 100 of 100 | 6.0e-06 | 4 ms |
| hls4ml jet classifier (PyTorch) | 16 | 4,261 | 121 kB | 100 of 100 | 8.0e-07 | 3 ms |
| hls4ml jet classifier, batch normalization | 16 | 4,261 | 122 kB | 100 of 100 | 7.7e-07 | 4 ms |
| hls4ml dense network, 6 layers | 16 | 42,105 | 1,226 kB | 100 of 100 | 6.5e-07 | 36 ms |
| hls4ml two-layer network | 10 | 353 | 9 kB | - | 5.0e-07 | 0 ms |
| hls4ml 1D convolution | 40 | 800 | 32 kB | 100 of 100 | 2.2e-06 | 1 ms |
| hls4ml 2D convolution | 64 | 2,258 | 77 kB | 100 of 100 | 2.8e-06 | 2 ms |
| hls4ml 2D convolution, SELU and pooling | 625 | 16,774 | 660 kB | 100 of 100 | 3.4e-06 | 24 ms |
| ONNX Runtime tree ensemble | 4 | 11 | 1 kB | - | 5.0e-06 | 0 ms |

The inputs are random numbers (for Unity Basic, all 20 possible states). So this is a test of the
compiler, and not of the accuracy of the models. A "-" means that the column is not applicable.

The models come from [Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents) (Apache 2.0),
[hls4ml example-models](https://github.com/fastmachinelearning/example-models) (no license file) and
[ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT). The model files are not in this repository.

## Two games

![The agent tilts its head to balance the ball while the player pushes it](examples/ball/screenshot.png)

`examples/ball/index.html` is a game against the "3DBall" agent of Unity ML-Agents. The agent
balances a ball. You have 60 seconds to push off as many balls as you can, and each ball is heavier
than the last one. CSS calculates the network (18,185 multiplications, 10 times a second), the
movement of the ball, the time and the score. There is no JavaScript.

CSS has no loop, so the page makes one: the position of an element contains a number, a view timeline
changes this position back to a number, and the next position is calculated from it.
`examples/ball/build.py` explains this.

`examples/basic/index.html` is the "Basic" game of Unity ML-Agents. The trained agent moves a cube
to one of two goals. The selected radio button is the state of the game, and the network selects
which "Next step" label you can click.

![The agent moves a cube to the far goal](examples/basic/screenshot.png)

## Tests

```sh
pip install -e ".[test]" && playwright install chromium
pytest
BROWSER=firefox pytest
```

Each test compiles a model, runs the CSS in a browser, and compares the results with
scikit-learn or ONNX Runtime. The page tests move the sliders and read the result.
These tests use JavaScript to put values in and to read results. The pages do not.
For WebKit, see `model2css/browser.py`.

`examples/mnist/compare.py` compiles a [published MNIST network](examples/mnist/SOURCE.md). On
the first 200 test images, Chrome and ONNX Runtime gave the same digit each time (99.0%
correct). The CSS is 10.8 MB, and one calculation takes approximately 0.35 seconds.

## Limits

- **Digits:** Chrome and WebKit round a registered property to 6 significant digits, and Firefox
  calculates with 32-bit numbers. So an input can have a maximum of 6 digits, and probabilities
  can be different by approximately 0.00001.
- **Equal probabilities:** if two classes have the same probability, the CSS selects the first.
  scikit-learn can select a different one, because its last digits are different.
- **Size:** Chrome needs approximately 0.6 microseconds for each multiplication.
- **Browsers:** the sliders need scroll-driven animations. Safari and phones are not tested.
- **Forms:** the page maker accepts a maximum of 50 inputs. Write your own HTML for images.

## License

[MIT](LICENSE). The MNIST network in `examples/mnist` is from the ONNX Model Zoo, and its license is
[Apache 2.0](examples/mnist/LICENSE). The networks in `examples/ball/index.html` and
`examples/basic/index.html` are from Unity ML-Agents, and their license is also
[Apache 2.0](examples/ball/MODEL-LICENSE.md).
