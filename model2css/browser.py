"""Run compiled CSS in Chrome and read the outputs. This is for tests, not for pages.

It uses JavaScript only to put the inputs in and to read the results.
Set CHROME to the path of a browser if Playwright did not install one.
"""
import os
from contextlib import contextmanager

import numpy as np

JS = """([rows, inputs, outputs, selector]) => {
  const box = document.createElement('div'), el = document.createElement('div');
  el.className = selector.slice(1); box.append(el); document.body.append(box);
  const css = getComputedStyle(el);
  return rows.map(row => {
    row.forEach((v, i) => box.style.setProperty(inputs + i, v));
    return outputs.map(o => css.getPropertyValue(o));
  });
}"""


@contextmanager
def chrome():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROME"))
        try:
            yield b
        finally:
            b.close()


def run(browser, compiled, rows, batch=50):
    """The same result as compiled.graph.run(rows), but Chrome calculates it."""
    names, out = list(compiled.graph.outputs), []
    p, css = f"--{compiled.prefix}", compiled.css()
    rows = np.asarray(rows, float).tolist()
    for i in range(0, len(rows), batch):  # a new page each time, because the memory use grows
        page = browser.new_page()
        page.set_content(f"<!DOCTYPE html><style>{css}</style>")
        out += page.evaluate(JS, [rows[i:i + batch], p + "x", [p + n for n in names], compiled.selector])
        page.close()
    return {n: np.array([float(r[k]) for r in out]) for k, n in enumerate(names)}
