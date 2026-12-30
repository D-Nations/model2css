"""Use the form of a page as a person does, and read the result that the page shows."""
import time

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


class Page:
    """The same three functions for Playwright (Chrome) and Selenium (Firefox, WebKit)."""

    def __init__(self, browser, html, path):
        path.write_text(html, encoding="utf-8")
        if hasattr(browser, "driver"):
            browser.driver.get(path.as_uri())
            self.evaluate = lambda js: browser.driver.execute_script(f"return ({js})()")
        else:
            page = browser.browser.new_page()
            page.goto(path.as_uri())
            self.evaluate = page.evaluate

    def slide(self, i, value):
        self.evaluate(f"() => {{ document.getElementById('x{i}').value = {value} }}")

    def read(self):
        """The values that do not change for 0.1 seconds. The animation needs one or two frames."""
        old = None
        while True:
            time.sleep(.1)
            new = self.evaluate(READ)
            if new == old:
                return new
            old = new


def test_no_script():
    x, y = load_iris(return_X_y=True)
    html = compile_model(DecisionTreeClassifier().fit(x, y), data=x).page("<script>").lower()
    assert "<script" not in html and "onclick" not in html


def test_sliders(browser, tmp_path):
    d = load_iris()
    model = DecisionTreeClassifier(random_state=0).fit(d.data, d.target)
    page = Page(browser, compile_model(model, data=d.data, classes=d.target_names).page(), tmp_path / "p.html")
    for row in d.data[::10]:
        for i, v in enumerate(row):
            page.slide(i, v)
        out = page.read()
        assert [out[f"--x{i}"] for i in range(4)] == pytest.approx(row, abs=1e-5)
        assert out["--class"] == model.predict([row])[0]


def test_each_step_of_a_slider_is_exact(browser, tmp_path):
    model = LinearRegression().fit([[0.0], [1.0]], [0.0, 1.0])
    page = Page(browser, compile_model(model, features=[Number("a", -3.05, 11.95, .05)]).page(), tmp_path / "p.html")
    for k in range(0, 301, 14):
        value = round(-3.05 + k * .05, 2)
        page.slide(0, value)
        assert page.read()["--y"] == pytest.approx(value, abs=1e-4)


def test_radio_buttons(browser, tmp_path):
    x = np.array([["blue"], ["green"], ["red"]] * 3, object)
    y = np.array([1.5, -2.25, 7.0] * 3)
    model = make_pipeline(ColumnTransformer([("c", OneHotEncoder(), [0])]), LinearRegression()).fit(x, y)
    page = Page(browser, compile_model(model).page(), tmp_path / "p.html")
    for k in (0, 1, 2, 0):
        page.evaluate(f"() => document.getElementById('x0-{k}').click()")
        assert page.read()["--y"] == pytest.approx(y[k], abs=1e-4)
