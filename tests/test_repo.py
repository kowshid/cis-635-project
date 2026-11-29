"""Repository checks: notebook 07 holds the same recommender.py the app runs,
and text files use plain ASCII characters only."""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "07_crowd_forecast_recommender.ipynb"
TEXT_SUFFIXES = {".py", ".md", ".txt", ".yml", ".yaml", ".ini", ".ipynb", ".gitignore", ".gitattributes"}


def test_notebook_07_has_the_same_recommender_code():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    writers = [s for s in sources if s.startswith("%%writefile recommender.py")]
    assert len(writers) == 1, "notebook 07 needs exactly one '%%writefile recommender.py' cell"
    body = writers[0].split("\n", 1)[1]
    assert body.rstrip("\n") == (REPO / "recommender.py").read_text().rstrip("\n"), \
        "recommender.py and notebook 07 differ: copy recommender.py into the %%writefile cell"


def test_text_files_are_ascii():
    bad = []
    for path in REPO.rglob("*"):
        if ".git" in path.parts or "data" in path.parts or not path.is_file():
            continue
        if path.suffix in TEXT_SUFFIXES or path.name in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8")
            if any(ord(ch) > 127 for ch in text):
                bad.append(str(path.relative_to(REPO)))
    assert not bad, f"non-ASCII characters in: {bad}"
