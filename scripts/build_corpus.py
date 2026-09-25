"""Build the pretraining corpus and its teacher from parcellated recordings.

    python scripts/build_corpus.py --src <dir> --out parts --shard 0 --n-shards 16
    python scripts/merge_corpus.py parts release/corpus

`--src` holds one file per recording, `<id>_atlas-Schaefer400Tian-S3_timeseries.pt`,
a dict with "timeseries" of shape (450, T) (Schaefer-400 followed by Tian-S3)
and optionally "schaefer_slice". Each shard writes:

  windows_<s>.npy              (n_windows, n_rois, W) float32, non-overlapping
  window_to_recording_<s>.npy  (n_windows,) int32, row index into teachers
  teachers_<s>.npy             (n_recordings, n_rois(n_rois-1)/2) float32,
                               fcpower.objective.teacher_vector of the complete
                               recording
  recordings_<s>.json          the recording id of every teachers row, in order

The teacher is the full vectorised upper triangle; the student never sees a
whole recording. The released corpus was built with --n-rois 450 --window 80
--alpha 0.35 over 16 shards.
"""
import argparse, glob, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fcpower.objective import teacher_vector  # noqa: E402

DEFAULT_ROIS = 450


def stride_starts(n_t, stride):
    """Non-overlapping windows, plus one final overlapping window when the
    remainder is at least half a window."""
    if n_t < stride:
        return []
    starts = list(range(0, n_t - stride + 1, stride))
    remainder = n_t - (starts[-1] + stride)
    if remainder >= stride // 2:
        starts.append(n_t - stride)
    return starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory of *_timeseries.pt files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=80)
    ap.add_argument("--alpha", type=float, default=0.35)
    ap.add_argument("--min-volumes", type=int, default=80)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-rois", type=int, default=DEFAULT_ROIS)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import torch

    keys = sorted(glob.glob(f"{a.src}/**/*_atlas-Schaefer400Tian-S3_timeseries.pt",
                            recursive=True))
    if a.limit:
        keys = keys[: a.limit]
    keys = keys[a.shard :: a.n_shards]
    print(f"[build] shard {a.shard}/{a.n_shards}: {len(keys)} recordings", flush=True)

    wins, wrec, recs, vecs = [], [], [], []
    bad = 0
    for i, k in enumerate(keys):
        rid = os.path.relpath(k, a.src).replace("_atlas-Schaefer400Tian-S3_timeseries.pt", "")
        try:
            d = torch.load(k, weights_only=False)
            ts = np.asarray(d["timeseries"], np.float32)
            if ts.shape[0] != 450:
                ts = ts.T
            if a.n_rois == 400:
                lo, hi = d.get("schaefer_slice", (0, 400))
                ts = ts[lo:hi]
            if ts.shape[0] != a.n_rois or ts.shape[1] < a.min_volumes:
                bad += 1
                continue
            # teacher: the complete recording, before any windowing
            vecs.append(teacher_vector(ts, a.alpha))
            r = len(recs)
            recs.append(rid)
            # student: non-overlapping windows, each tagged with its recording
            for st in stride_starts(ts.shape[1], a.window):
                wins.append(ts[:, st : st + a.window])
                wrec.append(r)
        except Exception as e:
            bad += 1
            print(f"  [bad {rid}] {type(e).__name__}: {str(e)[:70]}", flush=True)
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(keys)} recs={len(recs)} windows={len(wins)} bad={bad}",
                  flush=True)

    np.save(f"{a.out}/windows_{a.shard}.npy", np.stack(wins).astype(np.float32))
    np.save(f"{a.out}/window_to_recording_{a.shard}.npy", np.asarray(wrec, np.int32))
    np.save(f"{a.out}/teachers_{a.shard}.npy", np.stack(vecs).astype(np.float32))
    json.dump(recs, open(f"{a.out}/recordings_{a.shard}.json", "w"))
    print(f"[build] shard {a.shard}: {len(recs)} recordings, {len(wins)} windows, "
          f"{bad} unusable", flush=True)


if __name__ == "__main__":
    main()
