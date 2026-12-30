"""Each scikit-learn model must give the same results in Python and in Chrome."""
import warnings

import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from model2css import Category, Unsupported, compile_model
from model2css import browser as chrome
from model2css.graph import threshold

warnings.filterwarnings("ignore", module="sklearn")

CLASSIFIERS = [
    make_pipeline(StandardScaler(), LogisticRegression()),
    DecisionTreeClassifier(random_state=0),
    RandomForestClassifier(20, random_state=0),
    ExtraTreesClassifier(10, max_depth=5, random_state=0),
    GradientBoostingClassifier(n_estimators=10, random_state=0),
    make_pipeline(StandardScaler(), MLPClassifier((12, 8), max_iter=300, random_state=0)),
    make_pipeline(MinMaxScaler(clip=True), MLPClassifier(8, activation="tanh", random_state=0)),
    make_pipeline(StandardScaler(), MLPClassifier(8, activation="logistic", random_state=0)),
    make_pipeline(StandardScaler(), LinearSVC()),
    RidgeClassifier(),
]
REGRESSORS = [
    LinearRegression(),
    make_pipeline(StandardScaler(), Ridge()),
    DecisionTreeRegressor(max_depth=8, random_state=0),
    RandomForestRegressor(10, max_depth=5, random_state=0),
    GradientBoostingRegressor(n_estimators=20, random_state=0),
    make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=16, max_iter=300, random_state=0)),
]


def name(m):
    return "-".join(type(s).__name__ for _, s in m.steps) if hasattr(m, "steps") else type(m).__name__


def check(browser, model, x, rows):
    """Compare all outputs of the model for the rows."""
    c = compile_model(model)
    out = chrome.run(browser, c, rows)
    if c.graph.classes is None:
        np.testing.assert_allclose(out["y"], model.predict(x), rtol=1e-5, atol=1e-4)
        return
    index = np.array([list(model.classes_).index(v) for v in model.predict(x)])
    if "p0" in out:
        p = model.predict_proba(x)
        got = np.stack([out[f"p{i}"] for i in range(p.shape[1])], 1)
        np.testing.assert_allclose(got, p, atol=2e-5)
        # If two classes have the same probability, the last digits select one of them.
        top = np.sort(p, 1)
        clear = top[:, -1] - top[:, -2] > 1e-5
        assert clear.mean() > .9
        np.testing.assert_array_equal(out["class"][clear], index[clear])
    else:
        np.testing.assert_array_equal(out["class"], index)


@pytest.mark.parametrize("model", CLASSIFIERS, ids=name)
@pytest.mark.parametrize("data", [load_iris, load_wine, load_breast_cancer], ids=lambda f: f.__name__[5:])
def test_classifier(browser, model, data):
    x, y = data(return_X_y=True)
    model.fit(x[::2], y[::2])
    check(browser, model, x[1::4], x[1::4])


@pytest.mark.parametrize("model", REGRESSORS, ids=name)
def test_regressor(browser, model):
    x, y = load_diabetes(return_X_y=True, scaled=False)
    model.fit(x[::2], y[::2])
    check(browser, model, x[1::8], x[1::8])


def test_categories(browser):
    rng = np.random.default_rng(0)
    colors = ["blue", "green", "red"]
    k, size = rng.integers(0, 3, 200), rng.normal(size=200)
    x = np.empty((200, 2), object)
    x[:, 0], x[:, 1] = np.array(colors)[k], size
    y = (k == 2) | (size > .5)
    prepare = ColumnTransformer([("c", OneHotEncoder(), [0]), ("n", StandardScaler(), [1])])
    model = make_pipeline(prepare, LogisticRegression()).fit(x, y)
    c = compile_model(model)
    assert c.graph.inputs[0] == Category("x0", colors)
    check(browser, model, x, np.stack([k, size], 1))


def test_threshold_is_float32(browser):
    """scikit-learn changes .1 to float32, which is more than .1."""
    model = DecisionTreeRegressor().fit([[0.0], [1.0]], [0.0, 1.0])
    for t in (.1, .3, .7, float(np.float32(.1)), float(np.float32(.7))):
        model.tree_.threshold[0] = t
        x = np.array([[.1], [.3], [.7]])
        check(browser, model, x, x)


def test_tree_after_scaler(browser):
    x, y = load_wine(return_X_y=True)
    check(browser, make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=0)).fit(x, y), x, x)


def test_unsupported():
    model = KNeighborsClassifier().fit([[0], [1]] * 5, [0, 1] * 5)
    with pytest.raises(Unsupported, match="KNeighborsClassifier"):
        compile_model(model)


def test_two_models_on_one_page(browser):
    x, y = load_iris(return_X_y=True)
    model = DecisionTreeClassifier().fit(x, y)
    a, b = (compile_model(model, prefix=p, selector=s) for p, s in (("a-", ".a"), ("b-", ".b")))
    shared = {line.split("{")[0] for line in a.css().splitlines() if line.startswith("@property")}
    assert not shared & {line.split("{")[0] for line in b.css().splitlines()}
    np.testing.assert_array_equal(chrome.run(browser, a, x[::9])["class"], model.predict(x[::9]))


@pytest.mark.parametrize("single", [True, False])
def test_threshold(single):
    """For inputs with 6 digits, the new limit gives the same decision with float32 and with float64."""
    rng = np.random.default_rng(2)
    kind = np.float32 if single else np.float64
    x = [float(f"{v:.5e}") for v in rng.normal(size=300) * 10.0 ** rng.integers(-4, 6, 300)]
    x += [1.8, .1, .7, 10, -10, -9.99999, 9.99999, 1, -1, 100000, 999999, 0]
    for v in x:
        for t in (float(np.float32(v)), float(np.nextafter(np.float32(v), np.float32(9e9))), v,
                  float(np.nextafter(np.float32(v), np.float32(-9e9)))):
            step = 10.0 ** (np.floor(np.log10(abs(v))) - 5) if v else 1e-9
            for near in (v, float(f"{v + step:.5e}"), float(f"{v - step:.5e}")):
                limit = threshold(t, single)
                assert (near <= limit) == (float(kind(near)) <= t), (near, t)
                assert (np.float32(near) <= np.float32(limit)) == (float(kind(near)) <= t), (near, t)
