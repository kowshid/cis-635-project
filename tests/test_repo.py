"""Repository checks: notebook 07 holds the same recommender.py the website's
engine was checked against, and the Quiet Parks text files use plain ASCII
characters only.

Only the files that belong to the app are checked, so other course files in the
same repository (for example notebooks 01-05) do not affect this test."""

import json
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK = APP_DIR / "notebooks" / "07_crowd_forecast_recommender.ipynb"
APP_FILES = ["recommender.py", "README.md", "SPACE_README.md", "requirements.txt", "requirements-dev.txt", "pytest.ini",
             "scripts/build_site.py", "scripts/deploy_space.py", "scripts/sync_notebook.py", "site/index.html", "site/style.css", "site/app.js",
             "site/engine.js", "site/package.json", "tests/parity_runner.mjs", ".github/workflows/deploy.yml",
             "notebooks/06_daily_weather.ipynb", "notebooks/07_crowd_forecast_recommender.ipynb"]


def test_notebook_07_has_the_same_recommender_code():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    writers = [s for s in sources if s.startswith("%%writefile recommender.py")]
    assert len(writers) == 1, "notebook 07 needs exactly one '%%writefile recommender.py' cell"
    body = writers[0].split("\n", 1)[1]
    assert body.rstrip("\n") == (APP_DIR / "recommender.py").read_text().rstrip("\n"), \
        "recommender.py and notebook 07 differ: run 'python scripts/sync_notebook.py'"


def test_text_files_are_ascii():
    paths = [APP_DIR / f for f in APP_FILES] + sorted((APP_DIR / "tests").glob("*.py"))
    bad = [str(p.relative_to(APP_DIR)) for p in paths
           if p.exists() and any(ord(ch) > 127 for ch in p.read_text(encoding="utf-8"))]
    assert not bad, f"non-ASCII characters in: {bad}"
