"""Smoke tests of the Gradio handlers on a small synthetic data folder
(and on the real data/ folder when it is present)."""

import importlib
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from synthetic import make_data_dir

REPO = Path(__file__).resolve().parents[1]
REAL_DATA = REPO / "data"
DEFAULTS = [50, 70, 2, 0, 5, 50, 0.10, 1.0]


def load_app(data_dir):
    os.environ["QUIET_PARKS_DATA"] = str(data_dir)
    if "app" in sys.modules:
        return importlib.reload(sys.modules["app"])
    return importlib.import_module("app")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    return load_app(make_data_dir(tmp_path_factory.mktemp("data")))


def test_weeks_tab(app):
    summary, table, fig = app.find_weeks("YELL", app.DEFAULT_YEAR, *DEFAULTS)
    assert "Yellowstone" in summary
    assert isinstance(table, pd.DataFrame) and fig is not None
    # impossible limits -> "closest" message, not an error
    summary, table, _ = app.find_weeks("YELL", app.DEFAULT_YEAR, 70, 71, 0, 0, 7, 100, 0.01, 0.1)
    assert "No week" in summary or "no week" in summary


def test_parks_tab(app):
    summary, matches, closest, fig = app.find_parks("All regions", [], date(app.DEFAULT_YEAR, 6, 5).isoformat(), *DEFAULTS)
    assert summary.startswith("### Trip:")
    assert isinstance(matches, pd.DataFrame) and isinstance(closest, pd.DataFrame) and fig is not None
    if len(matches) > 1:
        crowd = matches["Crowds"].str.rstrip("%").astype(float)
        assert list(crowd) == sorted(crowd)
    summary, *_ = app.find_parks("Midwest", ["National Park"], None, *DEFAULTS)
    assert "start date" in summary


def test_region_filter_updates_parks(app):
    update = app.update_parks("Midwest", [], None)
    values = [v for _, v in update.constructor_args["choices"]] if hasattr(update, "constructor_args") else None
    assert update is not None
    if values is not None:
        midwest = set(app.REC.filter_parks("Midwest")["unit_code"])
        assert set(values) == midwest


def test_number_formatting(app):
    assert app.fmt_visitors(11485) == "11,000"
    assert app.fmt_visitors(312) == "310"
    assert app.fmt_visitors(45.2) == "45"
    assert app.fmt_visitors(float("nan")) == "n/a"


@pytest.mark.skipif(not (REAL_DATA / "meta.json").exists(), reason="real data/ folder not present")
def test_real_data_loads():
    real = load_app(REAL_DATA)
    assert len(real.REC.parks) > 0
    unit = real.REC.parks["unit_code"].iloc[0]
    summary, table, fig = real.find_weeks(unit, real.DEFAULT_YEAR, *DEFAULTS)
    assert summary and fig is not None
