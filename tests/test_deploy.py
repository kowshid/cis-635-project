"""The deploy script builds one commit with the app, the data and the Space README,
and deletes files that are no longer part of the app."""

import importlib.util
import shutil
from pathlib import Path

import pytest

from synthetic import make_data_dir

REPO = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("deploy_space", REPO / "scripts" / "deploy_space.py")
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
        return [".gitattributes", "README.md", "app.py", "old_file.py"]

    def create_commit(self, repo_id, operations, commit_message, repo_type=None):
        FakeApi.calls["ops"] = operations

        class Info:
            commit_url = "https://example.invalid/commit"
        return Info()


def test_deploy_builds_one_commit(tmp_path, monkeypatch):
    for f in ["app.py", "recommender.py", "requirements.txt", "SPACE_README.md"]:
        shutil.copy(REPO / f, tmp_path / f)
    make_data_dir(tmp_path / "data")
    for extra in ["backtest_summary.csv", "crowd_model_scores.csv"]:
        (tmp_path / "data" / extra).write_text("a,b\n1,2\n")
    script = load_script()
    monkeypatch.setattr(script, "REPO", tmp_path)
    monkeypatch.setattr(script, "HfApi", FakeApi)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_SPACE", "someone/quiet-parks")
    script.main()
    ops = FakeApi.calls["ops"]
    added = {op.path_in_repo for op in ops if type(op).__name__ == "CommitOperationAdd"}
    deleted = {op.path_in_repo for op in ops if type(op).__name__ == "CommitOperationDelete"}
    assert {"app.py", "recommender.py", "requirements.txt", "README.md", "data/weather.npz", "data/crowd.npz"} <= added
    assert deleted == {"old_file.py"}
    assert FakeApi.calls["create_repo"][1]["space_sdk"] == "gradio"


def test_deploy_stops_without_data(tmp_path, monkeypatch):
    script = load_script()
    monkeypatch.setattr(script, "REPO", tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_SPACE", "someone/quiet-parks")
    with pytest.raises(SystemExit, match="Missing files"):
        script.main()
