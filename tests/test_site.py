"""The static website: build its data files, and check that the browser
engine (site/engine.js, run in Node) gives exactly the same recommendations
as recommender.py, which notebook 02 backtested."""

import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pytest

import recommender as r
from synthetic import make_data_dir

REPO = Path(__file__).resolve().parents[1]
SITE = REPO / "site"
REAL_DATA = REPO / "data"
NODE = shutil.which("node")

COMFORTS = [
    {},                                                                     # app defaults
    {"high_min_f": 65, "high_max_f": 85, "max_rainy_days": 1},
    {"high_min_f": 30, "high_max_f": 50, "max_snowy_days": 3, "min_comfy_days": 4, "reliability": 0.3},
    {"high_min_f": 70, "high_max_f": 71, "max_rainy_days": 0, "min_comfy_days": 7, "reliability": 1.0},   # nearly impossible
    {"high_min_f": 55, "high_max_f": 75, "rain_day_in": 0.25, "snow_day_in": 0.5, "reliability": 0.7},
    {"trip_days": 1},                                                       # one-day trip
    {"trip_days": 3, "min_comfy_days": 5, "max_rainy_days": 1},             # day limits capped at 3
    {"trip_days": 4, "high_min_f": 60, "high_max_f": 80, "reliability": 0.6},
    {"trip_days": 6, "max_snowy_days": 1},
]


def comfort_dict(extra):
    return {**{k: getattr(r.Comfort(), k) for k in r.Comfort.__dataclass_fields__}, **extra}


def make_queries(rec):
    units = rec.parks["unit_code"].tolist()
    queries = []
    for k, extra in enumerate(COMFORTS):
        c = comfort_dict(extra)
        for unit in units[k % 2::2][:6]:
            for year in (rec.years[0], rec.years[-1] + 5):
                queries.append({"kind": "weeks", "unit": unit, "year": int(year), "comfort": c})
        for (y, m, d) in [(2027, 6, 5), (2027, 12, 29), (2028, 2, 29), (2026, 1, 1), (2030, 9, 20)]:
            for region, types in [(None, None), (rec.regions()[k % len(rec.regions())], None),
                                  (None, [rec.unit_types()[0]])]:
                queries.append({"kind": "parks", "year": y, "month": m, "day": d, "region": region, "types": types,
                                "comfort": c})
    return queries


def python_answers(rec, queries):
    out = []
    for q in queries:
        comfort = r.Comfort(**q["comfort"])
        if q["kind"] == "weeks":
            status, rows, table = rec.weeks_for_park(q["unit"], q["year"], comfort, n=5)
            out.append({"status": status, "rows": rows.to_dict("records"), "p_meet_all": table["p_meet"].tolist()})
        else:
            matches, closest = rec.parks_for_dates(date(q["year"], q["month"], q["day"]), comfort, q["region"], q["types"])
            out.append({"matches": matches["unit_code"].tolist() if len(matches) else [],
                        "closest": closest["unit_code"].tolist() if len(closest) else [],
                        "missed": closest["missed"].tolist() if len(closest) else [],
                        "crowd": matches["crowd_pct"].tolist() if len(matches) else []})
    return out


def same(a, b, tol=0.0):
    if a is None or (isinstance(a, float) and np.isnan(a)):
        return b is None or (isinstance(b, float) and np.isnan(b))
    return b is not None and abs(a - b) <= tol


def check_parity(data_dir, tmp_path):
    out_dir = tmp_path / "site_data"
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_site", REPO / "scripts" / "build_site.py")
    build_site = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_site)
    build_site.build(data_dir, out_dir)
    rec = r.Recommender(data_dir)
    queries = make_queries(rec)
    (tmp_path / "queries.json").write_text(json.dumps(queries))
    js = json.loads(subprocess.run([NODE, str(REPO / "tests" / "parity_runner.mjs"), str(out_dir), str(tmp_path / "queries.json")],
                                   check=True, capture_output=True, text=True).stdout)
    py = python_answers(rec, queries)
    assert len(js) == len(py) == len(queries)
    for q, a, b in zip(queries, py, js):
        if q["kind"] == "weeks":
            assert a["status"] == b["status"], q
            assert [x["doy"] for x in a["rows"]] == [x["doy"] for x in b["rows"]], q
            for x, y in zip(a["rows"], b["rows"]):
                assert x["n_years"] == y["n_years"] and x["missed"] == y["missed"], q
                for k in ("p_meet", "crowd_pct", "mean_high", "mean_rainy_days", "mean_snowy_days"):
                    assert same(x[k], y[k], 1e-6), (q, k, x[k], y[k])
                assert same(x["visitors_per_day"], y["visitors_per_day"], 1e-3 * max(1.0, abs(x["visitors_per_day"])))
            assert all(same(x, y, 1e-12) for x, y in zip(a["p_meet_all"], b["p_meet_all"])), q
        else:
            assert a["matches"] == b["matches"], q
            assert a["closest"] == b["closest"], q
            assert a["missed"] == b["missed"], q
            assert all(same(x, y, 1e-6) for x, y in zip(a["crowd"], b["crowd"])), q
    return len(queries)


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_browser_engine_matches_python(tmp_path):
    n = check_parity(make_data_dir(tmp_path / "data", n_parks=12, seed=3), tmp_path)
    assert n > 100


@pytest.mark.skipif(NODE is None or not (REAL_DATA / "meta.json").exists(), reason="needs Node.js and the real data/ folder")
def test_browser_engine_matches_python_on_real_data(tmp_path):
    check_parity(REAL_DATA, tmp_path)


def test_build_site_writes_manifest(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_site", REPO / "scripts" / "build_site.py")
    build_site = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_site)
    manifest = build_site.build(make_data_dir(tmp_path / "data"), tmp_path / "out")
    assert {"tmax", "prcp", "snow", "crowd", "open"} == set(manifest["files"])
    for name in manifest["files"]:
        assert (tmp_path / "out" / f"{name}.bin.gz").exists()
    p = manifest["parks"][0]
    assert {"unit_code", "park_name", "region", "crowd_index", "station_index"} <= set(p)
    json.loads((tmp_path / "out" / "manifest.json").read_text())       # strict JSON (no NaN)


def test_page_references_its_files():
    html = (SITE / "index.html").read_text()
    for f in ("style.css", "app.js"):
        assert f in html and (SITE / f).exists()
    assert "engine.js" in (SITE / "app.js").read_text()
