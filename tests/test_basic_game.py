"""Play the game page with clicks, from each start position."""
import pathlib

import pytest

PAGE = pathlib.Path(__file__).parent.parent / "examples/basic/index.html"
# This gives the label that a person can click: it is visible and it has a size.
STATE = """() => {
  const next = [...document.querySelectorAll('.next label')].filter(l => l.getBoundingClientRect().width > 1);
  const css = getComputedStyle(document.querySelector('.model'));
  const box = document.querySelector('.next').getBoundingClientRect();
  const top = document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);
  return [+document.querySelector('input:checked').id.slice(1), next.map(l => +l.htmlFor.slice(1)),
          +css.getPropertyValue('--class'), next.length === 1 && top === next[0],
          [...document.querySelectorAll('.message span')].filter(s => getComputedStyle(s).display !== 'none').map(s => s.className)];
}"""


@pytest.fixture
def evaluate(browser):
    if hasattr(browser, "driver"):
        browser.driver.get(PAGE.as_uri())
        yield lambda js: browser.driver.execute_script(f"return ({js})()")
    else:
        page = browser.browser.new_page()
        page.goto(PAGE.as_uri())
        yield page.evaluate
        page.close()


def test_no_script():
    assert "<script" not in PAGE.read_text(encoding="utf-8").lower()


def test_play(evaluate):
    """The original model selects "right" (2) in all positions: see `basic` in examples/published/compare.py."""
    assert evaluate(STATE)[0] == 10
    for start in range(20):
        evaluate(f"() => document.querySelector('.cell[for=s{start}]').click()")
        goal = 7 if start <= 7 else 17
        for position in range(start, goal):
            assert evaluate(STATE) == [position, [position + 1], 2, True, ["play"]]
            evaluate("() => { const b = document.querySelector('.next').getBoundingClientRect();"
                     "document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2).click() }")
        end = max(start, goal)
        assert evaluate(STATE) == [end, [], 2, False, ["small" if end == 7 else "large" if end == 17 else "past"]]
    evaluate("() => document.querySelector('.again').click()")
    assert evaluate(STATE)[0] == 10
