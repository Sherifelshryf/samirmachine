"""
Streamlit UI tests using streamlit.testing.v1.AppTest.

They run the real app in-process: every page must render without exceptions,
widgets must react to input, invalid input must be handled, and a missing
dataset must show instructions instead of data.
"""

import shutil

import joblib
import pytest
from streamlit.testing.v1 import AppTest

import ui.state
from src.config import DATASET_PATH, MODEL_PATH
from tests.conftest import ROOT

APP = str(ROOT / "app.py")
PAGES = [
    "pages/0_Data_Overview.py",
    "pages/1_Executive_Dashboard.py",
    "pages/2_RFM_Analysis.py",
    "pages/3_ML_Clustering_Studio.py",
    "pages/4_Customer_Segments.py",
    "pages/5_Customer_Explorer.py",
    "pages/6_Reports_Insights.py",
]

needs_data = pytest.mark.skipif(not DATASET_PATH.is_file(), reason="real dataset not available")


def _titles(at):
    return [md.value for md in at.markdown if 'class="page-title"' in md.value]


EXPECTED_TITLES = ["Data Overview", "Executive Dashboard", "RFM Analysis", "ML Clustering Studio",
                   "Customer Segments", "Customer Explorer", "Reports"]


def open_page(page: str) -> AppTest:
    """Run one page file directly (works on every supported Streamlit version)."""
    at = AppTest.from_file(str(ROOT / page), default_timeout=600)
    at.run()
    return at


@needs_data
@pytest.mark.parametrize("page, title", list(zip(PAGES, EXPECTED_TITLES)))
def test_every_page_renders(page, title):
    at = open_page(page)
    assert not at.exception, f"{page}: {[e.value for e in at.exception]}"
    assert any(title in t for t in _titles(at)), f"{page} did not render its own content"


@needs_data
def test_navigation_through_app():
    """Home page through app.py, then every page via the st.navigation menu."""
    app = AppTest.from_file(APP, default_timeout=600)
    app.run()
    assert not app.exception
    assert any("Customer Intelligence" in t for t in _titles(app))
    app.switch_page(PAGES[0]).run()
    if any("Customer Intelligence" in t for t in _titles(app)):
        pytest.skip("This Streamlit version's AppTest cannot switch pages defined with st.navigation; "
                    "pages are covered by test_every_page_renders.")
    for page, name in zip(PAGES, EXPECTED_TITLES):
        app.switch_page(page).run()
        assert not app.exception, f"{page}: {[e.value for e in app.exception]}"
        assert any(name in t for t in _titles(app)), f"{page} did not render its own content"


@needs_data
def test_explorer_search_and_invalid_inputs():
    app = open_page("pages/5_Customer_Explorer.py")
    app.text_input[0].input("12347").run()
    assert not app.exception
    assert list(app.dataframe[0].value["CustomerID"]) == [12347]

    app.text_input[0].input("abc").run()
    assert any("digits only" in w.value for w in app.warning)

    app.text_input[0].input("").run()
    app.number_input[0].set_value(5000.0).run()
    app.number_input[1].set_value(100.0).run()
    assert any("swapped" in w.value for w in app.warning)
    assert not app.exception
    assert len(app.get("download_button")) == 1


@needs_data
def test_explorer_filters_by_segment():
    app = open_page("pages/5_Customer_Explorer.py")
    segment = app.multiselect[0].options[0]
    app.multiselect[0].select(segment).run()
    assert set(app.dataframe[0].value["Segment"]) == {segment}


@needs_data
def test_studio_preview_does_not_change_active_model():
    app = open_page("pages/3_ML_Clustering_Studio.py")
    active_k = ui.state.active_result().model.k
    other = 3 if active_k != 3 else 4
    app.select_slider(key="studio_k").set_value(other).run()
    assert not app.exception
    assert any("Previewing" in i.value for i in app.info)
    assert ui.state.active_result().model.k == active_k


@needs_data
def test_studio_activate_model_saves_and_switches(tmp_path):
    ui.state.active_result()  # make sure an active model file exists
    backup = tmp_path / "backup.joblib"
    shutil.copy(MODEL_PATH, backup)
    try:
        app = open_page("pages/3_ML_Clustering_Studio.py")
        active_k = ui.state.active_result().model.k
        new_k = 3 if active_k != 3 else 4
        app.select_slider(key="studio_k").set_value(new_k).run()
        app.button[0].click().run()
        assert not app.exception
        assert joblib.load(MODEL_PATH).k == new_k
        segments = open_page("pages/4_Customer_Segments.py")
        assert any(f"k = {new_k}" in md.value for md in segments.markdown)
    finally:
        shutil.copy(backup, MODEL_PATH)
        ui.state._active_result.clear()


@needs_data
def test_reports_downloads():
    app = open_page("pages/6_Reports_Insights.py")
    assert not app.exception
    assert len(app.get("download_button")) == 6


def test_missing_dataset_shows_instructions(monkeypatch, tmp_path):
    monkeypatch.setattr(ui.state, "DATASET_PATH", tmp_path / "Online Retail.xlsx")
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    assert any("missing" in e.value for e in at.error)
    assert any("archive.ics.uci.edu" in c.value for c in at.code)
    page = open_page("pages/1_Executive_Dashboard.py")
    assert not page.exception
    assert any("missing" in e.value for e in page.error)
    assert not page.dataframe  # no data shown
