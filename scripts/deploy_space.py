"""Upload the website to a free static Hugging Face Space in one commit.

Run by GitHub Actions (.github/workflows/deploy.yml) after the tests pass and
after scripts/build_site.py has written site/data/. Needs two settings in the
GitHub repository:
  HF_TOKEN  (secret)    a Hugging Face access token with write permission
  HF_SPACE  (variable)  the Space id, for example "your-hf-username/quiet-parks"
The Space is created on the first run if it does not exist yet. Static Spaces
are free: the whole app runs in the visitor's browser.
"""

import os
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

REPO = Path(__file__).resolve().parents[1]
SITE_FILES = ["index.html", "style.css", "app.js", "engine.js"]
DATA_FILES = ["manifest.json", "tmax.bin.gz", "prcp.bin.gz", "snow.bin.gz", "crowd.bin.gz", "open.bin.gz"]


def main() -> None:
    token, space = os.environ.get("HF_TOKEN"), os.environ.get("HF_SPACE")
    if not token or not space:
        sys.exit("Set the HF_TOKEN secret and the HF_SPACE variable (username/space-name) in the GitHub repository settings.")
    site = REPO / "site"
    missing = [f"site/{f}" for f in SITE_FILES if not (site / f).exists()]
    missing += [f"site/data/{f}" for f in DATA_FILES if not (site / "data" / f).exists()]
    if missing:
        sys.exit(f"Missing files: {missing}. Run 'python scripts/build_site.py' first "
                 "(it needs data/ from notebook 07: unzip app_data.zip into data/).")

    api = HfApi(token=token)
    api.create_repo(space, repo_type="space", space_sdk="static", exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(site / f)) for f in SITE_FILES]
    ops += [CommitOperationAdd(path_in_repo=f"data/{f}", path_or_fileobj=str(site / "data" / f)) for f in DATA_FILES]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(REPO / "SPACE_README.md")))
    keep = {op.path_in_repo for op in ops} | {".gitattributes"}
    ops += [CommitOperationDelete(path_in_repo=f) for f in api.list_repo_files(space, repo_type="space") if f not in keep]

    sha = os.environ.get("GITHUB_SHA", "local")[:7]
    info = api.create_commit(space, operations=ops, commit_message=f"Deploy {sha} from GitHub", repo_type="space")
    print("Committed:", info.commit_url)
    print(f"App: https://huggingface.co/spaces/{space}")


if __name__ == "__main__":
    main()
