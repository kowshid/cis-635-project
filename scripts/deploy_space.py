"""Upload the app and its data to a Hugging Face Space in one commit.

Run by GitHub Actions (.github/workflows/deploy.yml) after the tests pass.
Needs two settings in the GitHub repository:
  HF_TOKEN  (secret)    a Hugging Face access token with write permission
  HF_SPACE  (variable)  the Space id, for example "your-hf-username/quiet-parks"
The Space is created on the first run if it does not exist yet.
"""

import os
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

REPO = Path(__file__).resolve().parents[1]
APP_FILES = ["app.py", "recommender.py", "requirements.txt"]
DATA_FILES = ["data/meta.json", "data/parks.csv", "data/crowd.npz", "data/weather.npz",
              "data/backtest_summary.csv", "data/crowd_model_scores.csv"]
REQUIRED = APP_FILES + DATA_FILES[:4]


def main() -> None:
    token, space = os.environ.get("HF_TOKEN"), os.environ.get("HF_SPACE")
    if not token or not space:
        sys.exit("Set the HF_TOKEN secret and the HF_SPACE variable (username/space-name) in the GitHub repository settings.")
    missing = [f for f in REQUIRED if not (REPO / f).exists()]
    if missing:
        sys.exit(f"Missing files: {missing}. Run notebooks 06 and 07 in Colab, unzip app_data.zip into data/, commit and push.")

    api = HfApi(token=token)
    api.create_repo(space, repo_type="space", space_sdk="gradio", exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(REPO / f))
           for f in APP_FILES + DATA_FILES if (REPO / f).exists()]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(REPO / "SPACE_README.md")))
    keep = {op.path_in_repo for op in ops} | {".gitattributes"}
    ops += [CommitOperationDelete(path_in_repo=f) for f in api.list_repo_files(space, repo_type="space") if f not in keep]

    sha = os.environ.get("GITHUB_SHA", "local")[:7]
    info = api.create_commit(space, operations=ops, commit_message=f"Deploy {sha} from GitHub", repo_type="space")
    print("Committed:", info.commit_url)
    print(f"App: https://huggingface.co/spaces/{space} (it rebuilds in a minute or two)")


if __name__ == "__main__":
    main()
