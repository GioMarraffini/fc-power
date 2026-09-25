"""The evaluation cohorts (HCP-YA, AOMIC): loading, eigendecomposition, and the
guard that keeps every parcellation on the same subject set."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .spectrum import connectome

SPLITS = ("train", "test")


@dataclass
class Cohort:
    """One cohort at one parcellation, loaded and eigendecomposed."""

    name: str
    n_parcels: int
    eigenvalues: torch.Tensor          # (n_subjects, n_parcels)
    eigenvectors: torch.Tensor         # (n_subjects, n_parcels, n_parcels)
    target: np.ndarray                 # (n_subjects,)
    groups: np.ndarray                 # family id, or subject id when unrelated
    subjects: list[str] = field(default_factory=list)
    n_volumes: int = 0

    def __len__(self):
        return len(self.target)

    def family_groups(self):
        """Groups for fold construction, or None when subjects are unrelated.

        AOMIC has no family structure, so every group would have one member and
        the grouped split would just be a k-fold with a different shuffle. We
        return None there so it takes the ordinary k-fold branch, which is what
        the reference implementation does.
        """
        return None if len(np.unique(self.groups)) == len(self.groups) else self.groups


def subject_digest(subjects) -> str:
    """Checksum of a subject set, so a cohort can be verified without
    redistributing subject identifiers."""
    joined = "\n".join(sorted(subjects)).encode()
    return hashlib.sha256(joined).hexdigest()


def _timeseries_path(root: Path, cohort: str, n_parcels: int, split: str,
                     subject: str) -> Path:
    return (root / cohort / "parcellated" / f"schaefer{n_parcels}" / split /
            f"{subject}_schaefer{n_parcels}.npy")


def valid_subjects(root, cohort, n_parcels, min_volumes=0) -> set[str]:
    """Subjects with a usable timeseries at this parcellation. Header-only:
    reads shapes, not data, so it is cheap to run across parcellations."""
    root = Path(root)
    ok = set()
    for split in SPLITS:
        scores = root / cohort / split / "cognition_scores.csv"
        if not scores.exists():
            continue
        for sid in pd.read_csv(scores)["participant_id"].astype(str):
            sid = sid.split(".")[0]
            f = _timeseries_path(root, cohort, n_parcels, split, sid)
            if not f.exists():
                continue
            with open(f, "rb") as fh:
                version = np.lib.format.read_magic(fh)
                reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                          else np.lib.format.read_array_header_2_0)
                shape = reader(fh)[0]
            if max(shape) >= min_volumes:
                ok.add(sid)
    return ok


def common_subjects(root, cohort, parcellations, min_volumes=0) -> set[str]:
    """Subjects usable at *every* parcellation.

    Without this the resolutions silently disagree: two HCP subjects have all
    four runs at Schaefer-100/200/300 but only one run in the Schaefer-400
    preparation, which would put different rows of a table on different cohorts.
    """
    return set.intersection(*(valid_subjects(root, cohort, p, min_volumes)
                              for p in parcellations))


def load_cohort(root, cohort, n_parcels, target="cognition_factor",
                min_volumes=0, keep=None, shrink=True) -> Cohort:
    root = Path(root)
    families = {}
    fam_csv = root / cohort / "family_ids.csv"
    if fam_csv.exists():
        df = pd.read_csv(fam_csv)
        families = {str(r["participant_id"]).split(".")[0]: str(r["Family_ID"])
                    for _, r in df.iterrows()}

    W, V, y, groups, subjects, volumes = [], [], [], [], [], []
    for split in SPLITS:
        scores = root / cohort / split / "cognition_scores.csv"
        if not scores.exists():
            continue
        for _, row in pd.read_csv(scores).iterrows():
            sid = str(row["participant_id"]).split(".")[0]
            if keep is not None and sid not in keep:
                continue
            f = _timeseries_path(root, cohort, n_parcels, split, sid)
            if not f.exists():
                continue
            ts = np.load(f).astype(np.float32)
            if ts.shape[0] != n_parcels:
                ts = ts.T
            if ts.shape[0] != n_parcels or not np.isfinite(ts).all():
                continue
            if ts.shape[1] < min_volumes:
                continue
            w, v = connectome(ts, shrink=shrink)
            W.append(w)
            V.append(v)
            y.append(float(row[target]))
            groups.append(families.get(sid, sid))
            subjects.append(sid)
            volumes.append(ts.shape[1])

    if keep is not None and len(subjects) != len(keep):
        raise RuntimeError(
            f"{cohort} Schaefer-{n_parcels}: loaded {len(subjects)} subjects "
            f"but {len(keep)} were requested. Refusing to continue, because a "
            f"partial load would put this cell on a different cohort from the "
            f"others.")
    if not subjects:
        raise RuntimeError(f"no subjects loaded for {cohort} at Schaefer-{n_parcels}; "
                           f"check the data root and layout")

    return Cohort(name=cohort, n_parcels=n_parcels,
                  eigenvalues=torch.stack(W), eigenvectors=torch.stack(V),
                  target=np.asarray(y, dtype=np.float64),
                  groups=np.asarray(groups), subjects=subjects,
                  n_volumes=int(np.median(volumes)))


def data_root(explicit=None) -> Path:
    root = explicit or os.environ.get("FCPOWER_DATA")
    if not root:
        raise SystemExit(
            "set FCPOWER_DATA (or pass --data) to the directory described in "
            "the README under 'Data layout'")
    root = Path(root).expanduser()
    if not root.is_dir():
        raise SystemExit(f"data root does not exist: {root}")
    return root
