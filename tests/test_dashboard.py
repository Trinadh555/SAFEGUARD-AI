"""Headless smoke tests of the Streamlit pages using Streamlit's AppTest."""
import pytest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")

PAGES = ["Dashboard", "New Assessment", "Risk Analysis", "Human Review", "Audit Logs", "Test Scenarios"]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "ui.db"))
    monkeypatch.setenv("MOCK_MODE", "true")


def _app():
    return AppTest.from_file(APP, default_timeout=60)


def test_all_pages_render_with_mock_banner(env):
    at = _app().run()
    for p in PAGES:
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, (p, at.exception)
        assert any("MOCK MODE" in m.value for m in at.markdown), p


def test_run_assessment_and_scenarios_via_ui(env):
    at = _app().run()
    at.sidebar.radio[0].set_value("New Assessment").run()
    at.selectbox[0].set_value("S09 – Explicit immediate safety concern").run()
    run_btn = [b for b in at.button if b.label == "Run Assessment"][0]
    run_btn.click().run()
    assert not at.exception
    assert any("URGENT SAFETY WORKFLOW" in e.value for e in at.error)
    at.sidebar.radio[0].set_value("Test Scenarios").run()
    [b for b in at.button if b.label.startswith("Run all")][0].click().run()
    assert not at.exception
    assert any("10 / 10" in str(m.value) for m in at.metric)
