"""The tests use Chrome. Set BROWSER=firefox or BROWSER=webkit for a different one."""
import os

import pytest

from model2css import browser as browsers


@pytest.fixture(scope="session")
def browser():
    with browsers.open_browser(os.environ.get("BROWSER", "chrome")) as b:
        yield b
