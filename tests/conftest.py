import pytest

from model2css import browser as chrome


@pytest.fixture(scope="session")
def browser():
    with chrome.chrome() as b:
        yield b
