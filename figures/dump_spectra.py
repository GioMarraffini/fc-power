"""Per-subject FC eigenvalues, the mean FC matrix and one subject's FC on HCP-YA Schaefer-400."""
import os, glob, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = f"{os.environ.get('FCPOWER_DATA', 'data')}/hcp_cognition"
TS = f"{ROOT}/parcellated/schaefer400"
OUT = HERE / "spectra_dump.npz"
P = 400
files = sorted(glob.glob(f"{TS}/train/*_schaefer400.npy") + glob.glob(f"{TS}/test/*_schaefer400.npy"))
lams, meanC, n, one, one_id = [], np.zeros((P, P)), 0, None, None
for p in files:
    ts = np.load(p).astype(np.float64)
    if ts.shape[0] != P: ts = ts.T
    z = (ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-8)
    C = np.nan_to_num(np.corrcoef(z))
    w = np.linalg.eigvalsh(C)[::-1]
    lams.append(np.clip(w, 1e-8, None)); meanC += C; n += 1
    if one is None and ts.shape[1] >= 4800:
        one, one_id = C, "one subject"
    if n % 200 == 0: print(n, flush=True)
np.savez_compressed(OUT, eigenvalues=np.stack(lams), mean_fc=meanC / n, one_fc=one, one_id=one_id, n=n)
print("saved", OUT, n)
