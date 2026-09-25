"""Download the released checkpoints and the pretraining corpus from Hugging Face into release/.

    python scripts/fetch_release.py                 # checkpoints only (107 MB)
    python scripts/fetch_release.py --corpus        # also the corpus (26 GB)

Repository ids can be overridden with FCPOWER_HF_MODELS and FCPOWER_HF_CORPUS.
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = Path(__file__).resolve().parents[1]
MODELS = os.environ.get("FCPOWER_HF_MODELS", "ANON_ORG/fcpower-encoders")
CORPUS = os.environ.get("FCPOWER_HF_CORPUS", "ANON_ORG/fcpower-corpus")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="store_true", help="also download the 26 GB pretraining corpus")
    args = ap.parse_args()
    out = snapshot_download(MODELS, repo_type="model", local_dir=REPO / "release" / "checkpoints",
                            allow_patterns=["*.pth", "*.md"])
    print("checkpoints ->", out)
    if args.corpus:
        out = snapshot_download(CORPUS, repo_type="dataset", local_dir=REPO / "release" / "corpus")
        print("corpus ->", out)


if __name__ == "__main__":
    main()
