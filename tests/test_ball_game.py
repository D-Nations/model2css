"""Play the ball game with the mouse. The game runs in real time."""
import pathlib
import time

import pytest

PAGE = pathlib.Path(__file__).parent.parent / "examples/ball/index.html"
STATE = """() => {
  const css = getComputedStyle(document.querySelector('.state'));
  return Object.fromEntries(['time', 'x', 'z', 'vx', 'over', 'air', 'best', 'score', 'fall', 'plate-x', 'plate-z'].map(n => [n, Math.round(1e4 * css.getPropertyValue('--' + n)) / 1e4]));
}"""


class Player:
    def __init__(self, browser):
        self.driver = getattr(browser, "driver", None)
        if self.driver:
            self.driver.set_window_size(1000, 950)
            self.driver.get(PAGE.as_uri())
        else:
            self.page = browser.browser.new_page(viewport={"width": 1000, "height": 950})
            self.page.goto(PAGE.as_uri())
        self.down = None

    def state(self):
        return self.driver.execute_script(f"return ({STATE})()") if self.driver else self.page.evaluate(STATE)

    def press(self, name):
        """Hold the mouse on this button. None releases it."""
        if name == self.down:
            return
        if self.driver:
            from selenium.webdriver import ActionChains
            chain = ActionChains(self.driver, duration=0)
            if self.down:
                chain.release()
            if name:
                chain.move_to_element(self.driver.find_element("id", name)).click_and_hold()
            chain.perform()
        else:
            if self.down:
                self.page.mouse.up()
            if name:
                self.page.hover(f"#{name}")
                self.page.mouse.down()
        self.down = name

    def click(self, name):
        self.press(None)
        if self.driver:
            self.driver.find_element("css selector", f"label[for={name}]").click()
        else:
            self.page.click(f"label[for={name}]")
        time.sleep(.3)


@pytest.fixture
def player(browser):
    p = Player(browser)
    yield p
    p.press(None)
    if not p.driver:
        p.page.close()


def test_no_script():
    assert "<script" not in PAGE.read_text(encoding="utf-8").lower()


def test_agent_balances_the_ball(player):
    time.sleep(6)
    s = player.state()
    assert s["over"] == 0 and abs(s["x"]) < .2 and abs(s["z"]) < .5 and s["air"] == 1
    assert s["time"] == 0  # the time starts with the first push


def test_a_long_push_is_not_sufficient(player):
    time.sleep(3)
    player.press("right")
    time.sleep(.4)
    assert player.state()["vx"] > .2 and player.state()["air"] < .8
    time.sleep(5)
    s = player.state()
    assert s["score"] == 0 and s["over"] == 0 and s["air"] < .1
    assert s["time"] == pytest.approx(5.4, rel=.15)  # the clock is correct


def test_a_full_game(player):
    """Push in the direction of the movement, and wait when there is no air."""
    rest, falls, edges, start = False, [], [], time.time()
    while (s := player.state())["time"] < 60 and time.time() - start < 75:
        rest = s["air"] < .5 if rest else s["air"] < .03
        player.press(None if rest or s["fall"] else "right" if s["vx"] > 0 else "left")
        if s["score"] > len(falls):
            falls.append(round(s["time"], 1))
        if s["over"] == 0:
            edges.append(max(abs(s["plate-x"]), abs(s["plate-z"])))
    player.press("left")
    time.sleep(1.5)
    end = player.state()
    print(falls, max(edges))
    assert 2.2 < max(edges) < 2.6  # the ball falls at the drawn edge (2.5), or one step after it
    assert end["time"] == 60 and end["score"] == end["best"] == len(falls) >= 3
    assert end["air"] > s["air"] or end["air"] == 1  # you cannot push after the end
    player.click("again")
    new = player.state()
    assert (new["time"], new["score"], new["best"]) == (0, 0, end["best"])
    assert new["over"] == 0 and max(abs(new["x"]), abs(new["z"])) < 1.2
