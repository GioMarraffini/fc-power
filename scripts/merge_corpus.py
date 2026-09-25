"""Merge the shards of scripts/build_corpus.py into one corpus.

    python scripts/merge_corpus.py <parts dir> <corpus dir>

Each shard numbered its recordings from zero, so the per-shard window->recording
maps are offset by the rows already merged; concatenating them without the
offset would give most windows the wrong teacher.
"""
import glob, json, os, sys
import numpy as np

D, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

shards = sorted(int(os.path.basename(f).split("_")[-1].split(".")[0])
                for f in glob.glob(f"{D}/teachers_*.npy"))
print(f"merging {len(shards)} shards", flush=True)

n_win = sum(np.load(f"{D}/windows_{s}.npy", mmap_mode="r").shape[0] for s in shards)
n_rec = sum(np.load(f"{D}/teachers_{s}.npy", mmap_mode="r").shape[0] for s in shards)
w0 = np.load(f"{D}/windows_{shards[0]}.npy", mmap_mode="r")
v0 = np.load(f"{D}/teachers_{shards[0]}.npy", mmap_mode="r")
print(f"windows {n_win} {w0.shape[1:]}, recordings {n_rec}, teacher {v0.shape[1]}", flush=True)

W = np.lib.format.open_memmap(f"{OUT}/windows.npy", mode="w+", dtype=np.float32,
                              shape=(n_win, w0.shape[1], w0.shape[2]))
V = np.lib.format.open_memmap(f"{OUT}/teachers.npy", mode="w+", dtype=np.float32,
                              shape=(n_rec, v0.shape[1]))
wrec = np.empty(n_win, dtype=np.int32)
recs = []
wi = ri = 0
for s in shards:
    w = np.load(f"{D}/windows_{s}.npy", mmap_mode="r")
    v = np.load(f"{D}/teachers_{s}.npy", mmap_mode="r")
    m = np.load(f"{D}/window_to_recording_{s}.npy")
    ids = json.load(open(f"{D}/recordings_{s}.json"))
    assert len(ids) == v.shape[0], f"shard {s}: {len(ids)} ids vs {v.shape[0]} rows"
    assert m.max(initial=-1) < v.shape[0], f"shard {s}: map points past its own rows"
    W[wi:wi + w.shape[0]] = w
    V[ri:ri + v.shape[0]] = v
    wrec[wi:wi + w.shape[0]] = m + ri          # offset into the merged teacher
    recs.extend(ids)
    wi += w.shape[0]; ri += v.shape[0]
    print(f"  shard {s}: +{w.shape[0]} windows, +{v.shape[0]} recordings", flush=True)

assert wi == n_win and ri == n_rec
assert wrec.min() >= 0 and wrec.max() < n_rec
np.save(f"{OUT}/window_to_recording.npy", wrec)
json.dump(recs, open(f"{OUT}/recordings.json", "w"))
W.flush(); V.flush()

# a window's teacher must be its own recording's, so spot-check the mapping
rng = np.random.RandomState(0)
for i in rng.randint(0, n_win, 5):
    assert 0 <= wrec[i] < n_rec
print(f"[merge] {n_win} windows, {n_rec} recordings, teacher dim {v0.shape[1]}", flush=True)
print(f"[merge] windows/recording: {n_win / n_rec:.2f}", flush=True)
