"""Use the form of a page as a person does, and read the result that the page shows."""
import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from model2css import Number, compile_model

READ = """() => {
  const css = getComputedStyle(document.querySelector('.model'));
  const names = ['--class', '--p0', '--p1', '--p2', '--y', '--x0', '--x1', '--x2', '--x3'];
  return Object.fromEntries(names.map(n => [n, +css.getPropertyValue(n)]));
}"""


def open_page(browser, html):
    page = browser.new_page()
    page.set_content(html)
    return page


def slide(page, i, value):
    page.locator(f"#x{i}").fill(str(value))


def read(page):
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    return page.evaluate(READ)


def test_no_script():
    x, y = load_iris(return_X_y=True)
    html = compile_model(DecisionTreeClassifier().fit(x, y), data=x).page("<script>").lower()
    assert "<script" not in html and "onclick" not in html


def test_sliders(browser):
    d = load_iris()
    model = DecisionTreeClassifier(random_state=0).fit(d.data, d.target)
    page = open_page(browser, compile_model(model, data=d.data, classes=d.target_names).page())
    for row in d.data[::7]:
        for i, v in enumerate(row):
            slide(page, i, v)
        out = read(page)
        assert [out[f"--x{i}"] for i in range(4)] == pytest.approx(row, abs=1e-5)
        assert out["--class"] == model.predict([row])[0]


def test_each_step_of_a_slider_is_exact(browser):
    model = LinearRegression().fit([[0.0], [1.0]], [0.0, 1.0])
    page = open_page(browser, compile_model(model, features=[Number("a", -3.05, 11.95, .05)]).page())
    for k in range(0, 301, 7):
        value = round(-3.05 + k * .05, 2)
        slide(page, 0, value)
        assert read(page)["--y"] == pytest.approx(value, abs=1e-4)


def test_radio_buttons(browser):
    x = np.array([["blue"], ["green"], ["red"]] * 3, object)
    y = np.array([1.5, -2.25, 7.0] * 3)
    model = make_pipeline(ColumnTransformer([("c", OneHotEncoder(), [0])]), LinearRegression()).fit(x, y)
    page = open_page(browser, compile_model(model).page())
    for k in (0, 1, 2, 0):
        page.locator(f"#x0-{k}").check()
        assert read(page)["--y"] == pytest.approx(y[k], abs=1e-4)
