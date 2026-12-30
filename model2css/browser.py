"""Run compiled CSS in a browser and read the outputs. This is for tests, not for pages.

It uses JavaScript only to put the inputs in and to read the results.
Chrome runs with Playwright. Firefox and WebKit (the engine of Safari) run with Selenium.
These variables give the path of a browser that is not in the standard location:
CHROME, FIREFOX, GECKODRIVER, WEBKIT and WEBKITDRIVER.
"""
import os
import pathlib
import tempfile
from contextlib import contextmanager

import numpy as np

JS = """([rows, inputs, outputs, selector]) => {
  const box = document.createElement('div'), el = document.createElement('div');
  el.className = selector.slice(1); box.append(el); document.body.append(box);
  const css = getComputedStyle(el), read = () => outputs.map(o => css.getPropertyValue(o));
  const start = performance.now();
  const out = rows.map(row => {
    row.forEach((v, i) => box.style.setProperty(inputs + i, v));
    return read();
  });
  return [out, (performance.now() - start) / rows.length];
}"""


class Chrome:
    """A Playwright browser."""

    def __init__(self, browser):
        self.browser, self.version = browser, f"Chrome {browser.version}"

    def evaluate(self, css, arguments):
        page = self.browser.new_page()
        try:
            page.set_content(f"<!DOCTYPE html><style>{css}</style>")
            return page.evaluate(JS, arguments)
        finally:
            page.close()


class Selenium:
    """Firefox or WebKit."""

    def __init__(self, driver, name):
        c = driver.capabilities
        self.driver, self.version = driver, f"{name} {c['browserVersion']}"
        driver.set_script_timeout(600)
        self.file = pathlib.Path(tempfile.mkdtemp()) / "page.html"

    def evaluate(self, css, arguments):
        self.file.write_text(f"<!DOCTYPE html><meta charset=utf-8><style>{css}</style><body>", encoding="utf-8")
        self.driver.get(self.file.as_uri())
        return self.driver.execute_script(f"return ({JS})(arguments[0])", arguments)


@contextmanager
def open_browser(name="chrome"):
    if name == "chrome":
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=os.environ.get("CHROME"))
            try:
                yield Chrome(b)
            finally:
                b.close()
        return
    from selenium import webdriver
    if name == "firefox":
        o = webdriver.FirefoxOptions()
        o.add_argument("-headless")
        if os.environ.get("FIREFOX"):
            o.binary_location = os.environ["FIREFOX"]
        driver = webdriver.Firefox(o, webdriver.FirefoxService(os.environ.get("GECKODRIVER")))
    elif name == "webkit":  # WebKitGTK, for Linux. It needs a display, such as xvfb-run.
        o = webdriver.WebKitGTKOptions()
        o.binary_location = os.environ["WEBKIT"]
        o.add_argument("--automation")
        driver = webdriver.WebKitGTK(o, service=webdriver.WebKitGTKService(os.environ.get("WEBKITDRIVER", "WebKitWebDriver")))
    else:
        raise ValueError(name)
    try:
        yield Selenium(driver, {"firefox": "Firefox", "webkit": "WebKitGTK"}[name])
    finally:
        driver.quit()


def run(browser, compiled, rows, batch=50):
    """The same result as compiled.graph.run(rows), but the browser calculates it.
    browser.milliseconds is then the time for one row."""
    names, out, times = list(compiled.graph.outputs), [], []
    p, css = f"--{compiled.prefix}", compiled.css()
    rows = np.asarray(rows, float).tolist()
    for i in range(0, len(rows), batch):  # a new page each time, because the memory use grows
        part, ms = browser.evaluate(css, [rows[i:i + batch], p + "x", [p + n for n in names], compiled.selector])
        out += part
        times.append(ms)
    browser.milliseconds = float(np.mean(times))
    return {n: np.array([float(r[k]) for r in out]) for k, n in enumerate(names)}
