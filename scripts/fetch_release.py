"""Download the released checkpoints and the pretraining corpus from Hugging Face into release/.

    python scripts/fetch_release.py                 # checkpoints only (107 MB)
    python scripts/fetch_release.py --corpus        # also the corpus (26 GB)

The Hugging Face repository ids are read from the environment or from a `.env`
file at the repository root (FCPOWER_HF_MODELS, FCPOWER_HF_CORPUS; see .env.example).
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = Path(__file__).resolve().parents[1]


def _dotenv():
    f = REPO / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


_dotenv()
MODELS = os.environ["FCPOWER_HF_MODELS"]
CORPUS = os.environ["FCPOWER_HF_CORPUS"]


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
