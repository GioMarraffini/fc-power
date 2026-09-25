"""Fetch the released encoders and, when available, the pretraining corpus.

    python scripts/fetch_release.py                 # checkpoints (committed in release/checkpoints; Hugging Face if configured)
    python scripts/fetch_release.py --corpus        # also the 26 GB pretraining corpus, once it is published

The two encoders are committed in this repository, so nothing needs to be downloaded to
run the tables or the checkpoint check. The pretraining corpus is published on Hugging
Face after the review period; its repository id and the encoders' mirror are read from
the environment or from a `.env` file at the repository root (FCPOWER_HF_MODELS, a
comma-separated list of model repositories, and FCPOWER_HF_CORPUS; see .env.example).
"""
import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECKPOINTS = REPO / "release" / "checkpoints"
CORPUS_DIR = REPO / "release" / "corpus"


def _dotenv():
    f = REPO / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def _download(repo_id, repo_type, local_dir, patterns=None):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id, repo_type=repo_type, local_dir=local_dir, allow_patterns=patterns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="store_true", help="also download the pretraining corpus")
    args = ap.parse_args()
    _dotenv()
    models, corpus = os.environ.get("FCPOWER_HF_MODELS"), os.environ.get("FCPOWER_HF_CORPUS")

    local = sorted(CHECKPOINTS.glob("*.pth"))
    for repo_id in filter(None, (models or "").split(",")):
        try:
            _download(repo_id.strip(), "model", CHECKPOINTS, ["*.pth"])
            print("checkpoints <-", repo_id.strip())
        except Exception as e:  # noqa: BLE001
            print(f"Hugging Face mirror {repo_id.strip()} unavailable ({e.__class__.__name__}); using the committed checkpoints")
    if not models or not sorted(CHECKPOINTS.glob("*.pth")):
        print("checkpoints: " + ", ".join(p.name for p in local) if local else "no checkpoints found")

    if args.corpus:
        if not corpus:
            sys.exit("The pretraining corpus is released after the review period; set FCPOWER_HF_CORPUS "
                     "(see .env.example) once it is published.")
        _download(corpus, "dataset", CORPUS_DIR)
        print("corpus <-", corpus)


if __name__ == "__main__":
    main()
