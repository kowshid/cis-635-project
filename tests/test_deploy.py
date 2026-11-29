"""The deploy script uploads the website and its data to a static Space in one
commit, and deletes files that are no longer part of the site."""

import importlib.util
import shutil
from pathlib import Path

import pytest

from synthetic import make_data_dir

REPO = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeApi:
    calls = {}

    def __init__(self, token):
        FakeApi.calls["token"] = token

    def create_repo(self, repo_id, **kw):
        FakeApi.calls["create_repo"] = (repo_id, kw)

    def list_repo_files(self, repo_id, repo_type=None):
        return [".gitattributes", "README.md", "app.py", "requirements.txt", "index.html"]

    def create_commit(self, repo_id, operations, commit_message, repo_type=None):
        FakeApi.calls["ops"] = operations

        class Info:
            commit_url = "https://example.invalid/commit"
        return Info()


def test_deploy_builds_one_commit(tmp_path, monkeypatch):
    shutil.copytree(REPO / "site", tmp_path / "site", ignore=shutil.ignore_patterns("data"))
    shutil.copy(REPO / "SPACE_README.md", tmp_path / "SPACE_README.md")
    load_script("build_site").build(make_data_dir(tmp_path / "data"), tmp_path / "site" / "data")
    script = load_script("deploy_space")
    monkeypatch.setattr(script, "REPO", tmp_path)
    monkeypatch.setattr(script, "HfApi", FakeApi)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_SPACE", "someone/quiet-parks")
    script.main()
    ops = FakeApi.calls["ops"]
    added = {op.path_in_repo for op in ops if type(op).__name__ == "CommitOperationAdd"}
    deleted = {op.path_in_repo for op in ops if type(op).__name__ == "CommitOperationDelete"}
    assert {"index.html", "app.js", "engine.js", "style.css", "README.md", "data/manifest.json", "data/tmax.bin.gz"} <= added
    assert deleted == {"app.py", "requirements.txt"}          # leftovers of an old Gradio deploy
    assert FakeApi.calls["create_repo"][1]["space_sdk"] == "static"


def test_deploy_stops_without_built_data(tmp_path, monkeypatch):
    shutil.copytree(REPO / "site", tmp_path / "site", ignore=shutil.ignore_patterns("data"))
    script = load_script("deploy_space")
    monkeypatch.setattr(script, "REPO", tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_SPACE", "someone/quiet-parks")
    with pytest.raises(SystemExit, match="build_site"):
        script.main()


def test_space_readme_is_static():
    head = (REPO / "SPACE_README.md").read_text().split("---")[1]
    assert "sdk: static" in head
