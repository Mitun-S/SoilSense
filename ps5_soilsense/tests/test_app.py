"""Every page opens on synthetic results, and the calculator reacts to its inputs."""
from pathlib import Path

import pytest

from soilsense.config import RunPaths

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).parents[1] / "app"


@pytest.fixture(autouse=True)
def _mode(monkeypatch):
    monkeypatch.setenv("SOILSENSE_APP_MODE", "synthetic")
    monkeypatch.syspath_prepend(str(APP))


def _page(name: str) -> AppTest:
    return AppTest.from_file(str(APP / "views" / name), default_timeout=60).run()


def test_app_opens_on_the_calculator():
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=60).run()
    assert not at.exception and "solar" in at.title[0].value


def test_calculator_reacts_and_survives_edge_cases():
    at = _page("home.py")
    assert not at.exception
    for units, roof in ((20, 500), (2500, 5000), (400, 100), (250, 50)):
        at.number_input[0].set_value(units)
        at.number_input[1].set_value(roof)
        at.run()
        assert not at.exception, (units, roof)
    assert "too small" in at.warning[0].value


def test_model_card_opens():
    assert not _page("card.py").exception


@pytest.mark.skipif(not (RunPaths("synthetic").reports / "metrics.json").exists(), reason="needs one synthetic pipeline run")
@pytest.mark.parametrize("name", ["desk.py", "results.py"])
def test_result_pages_open(name):
    assert not _page(name).exception


def test_web_host_files_match_the_originals():
    root, pkg = APP.parents[1], APP.parent
    pins = [[x for x in f.read_text().splitlines() if x and not x.startswith("#")] for f in (pkg / "requirements-app.txt", APP / "requirements.txt")]
    assert pins[0] == pins[1]
    assert (root / ".streamlit" / "config.toml").read_text() == (pkg / ".streamlit" / "config.toml").read_text()


def test_public_calculator_uses_no_simulated_bills_unless_asked():
    at = _page("home.py")
    switch = next(t for t in at.toggle if t.label.startswith("Adjust"))
    assert switch.value is False and (switch.disabled or "simulated" in switch.label)
    assert at.metric[0].value == "₹12,459"            # the same figure as the deck and the video
