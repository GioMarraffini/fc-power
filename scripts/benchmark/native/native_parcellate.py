#!/usr/bin/env python3
"""Parcel time series of HCP-YA rfMRI_REST1_LR (ICA-FIX, hp2000_clean) with the
mean BOLD level kept.

Reviewer fpJF, Q2. The released BrainLM and Brain-JEPA loaders take parcel
means in scanner units and apply their own scaling across subjects. The inputs
used in the paper were detrended (and band-passed for Brain-JEPA) and z-scored
per recording, which removes what that scaling works on. This script extracts
label means only: no detrending, no filtering, no standardisation. It is the
operation of BrainLM's `convert_fMRIvols_to_A424` (mean of the voxels of each
label on the atlas grid).

One .npz per subject, four (n_parcels, T) float32 arrays:
  sch17  Schaefer-400, 17-network order  (Brain-JEPA reads fMRI.Schaefer17n400p)
  sch7   Schaefer-400, 7-network order   (the order of the paper's inputs)
  tian   Tian subcortex scale III, 50 parcels
  a424   A424+2mm, the atlas shipped in BrainLM's toolkit
The 1 GB volume is read once per subject and all four atlases are applied to it.

--volumes N keeps only the first N volumes (written to DIR/rawN). The gzip
stream is read up to the end of volume N and no further (nibabel array proxy), so a 490-volume read
(the run length BrainLM and Brain-JEPA were trained on, seq_length = 490) costs
41% of the file. Subjects already extracted in full are cut from that file.

    python native_parcellate.py --out DIR --workers 24
    python native_parcellate.py --out DIR --workers 3 --max-subjects 3 --check
    python native_parcellate.py --out DIR --workers 16 --volumes 490 [--check]
"""
from __future__ import annotations
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ATLASES as ATL, HCP, HCP_RAW as HCP_DIR  # noqa: E402
RUN = "rfMRI_REST1_LR"
ATLASES = {
    "sch17": f"{ATL}/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_2mm.nii.gz",
    "sch7": f"{ATL}/Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz",
    "tian": f"{ATL}/Tian_Subcortex_S3_3T.nii.gz",
    "a424": f"{ATL}/A424+2mm.nii.gz",
}
N_PARCELS = {"sch17": 400, "sch7": 400, "tian": 50, "a424": 424}
_OPS = _REF = _OUT = None
_NVOL = None
_SUB = "raw"


def subjects():
    import pandas as pd
    out = []
    for sp in ("train", "test"):
        df = pd.read_csv(f"{HCP}/{sp}/cognition_scores.csv")
        out += [(str(int(s)), sp) for s in df["participant_id"]]
    return out


def nifti(sid):
    return f"{HCP_DIR}/{sid}/MNINonLinear/Results/{RUN}/{RUN}_hp2000_clean.nii.gz"


def build_ops(ref_shape, ref_affine):
    """Per atlas: voxel coordinates of the labelled voxels, a parcel-by-voxel
    indicator matrix and the voxel count of each parcel."""
    import nibabel as nib, scipy.sparse as sp
    ops, notes = {}, {}
    for name, path in ATLASES.items():
        img = nib.load(path); resampled = False
        if tuple(img.shape[:3]) != tuple(ref_shape) or not np.allclose(img.affine, ref_affine, atol=1e-3):
            from nilearn.image import resample_img
            img = resample_img(img, target_affine=ref_affine, target_shape=ref_shape, interpolation="nearest")
            resampled = True
        lab = np.asanyarray(img.dataobj)
        if lab.ndim == 4:
            lab = lab[..., 0]
        lab = np.rint(lab).astype(np.int64); n = N_PARCELS[name]
        ijk = np.nonzero((lab >= 1) & (lab <= n)); labs = lab[ijk] - 1
        counts = np.bincount(labs, minlength=n)
        if (counts == 0).any():
            raise SystemExit(f"{name}: empty parcels {np.where(counts == 0)[0][:10]}")
        B = sp.csr_matrix((np.ones(len(labs)), (labs, np.arange(len(labs)))), shape=(n, len(labs)))
        ops[name] = (ijk, B, counts.astype(np.float64))
        notes[name] = dict(path=path, voxels=int(len(labs)), resampled_to_bold_grid=resampled,
                           labels_above_n=int((lab > n).sum()), min_voxels_per_parcel=int(counts.min()))
    return ops, notes


def _init(ops, ref, out, nvol=None):
    global _OPS, _REF, _OUT, _NVOL, _SUB
    _OPS, _REF, _OUT, _NVOL = ops, ref, out, nvol
    _SUB = f"raw{nvol}" if nvol else "raw"


def read_first_volumes(path, n):
    """The first n volumes of a .nii.gz through nibabel's array proxy. NIfTI
    stores time as the slowest axis, so the proxy reads the gzip stream up to
    the end of volume n and stops: n / T of the file. (Checked against the full
    extraction: identical. A hand-written read using the header's vox_offset is
    wrong for these files, which store 0 there while the data start at 352.)"""
    import nibabel as nib
    img = nib.load(path)
    n = min(n, img.shape[3])
    return np.asanyarray(img.dataobj[..., :n]).astype(np.float32, copy=False), img


def parcel_means(data, ops):
    res = {}
    for name, (ijk, B, counts) in ops.items():
        sub = data[ijk[0], ijk[1], ijk[2]]          # (voxels, T)
        if np.isnan(sub).any():                     # nanmean, then NaN -> 0, as in the toolkit
            ok = ~np.isnan(sub); num = B @ np.where(ok, sub, 0.0); den = B @ ok.astype(np.float64)
            ts = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        else:
            ts = (B @ sub) / counts[:, None]
        res[name] = np.asarray(ts, dtype=np.float32)
    return res


def work(sid):
    import nibabel as nib
    out = f"{_OUT}/{_SUB}/{sid}.npz"
    if os.path.exists(out):
        return sid, "skip", 0, 0.0
    t0 = time.time()
    try:
        full = f"{_OUT}/raw/{sid}.npz"
        if _NVOL and os.path.exists(full):              # already extracted in full: cut, no volume read
            d = np.load(full); res = {k: np.ascontiguousarray(d[k][:, :_NVOL]) for k in d.files}
            tmp = out[:-4] + ".tmp.npz"; np.savez(tmp, **res); os.replace(tmp, out)
            return sid, "cut from the full extraction", int(res["a424"].shape[1]), 0.0
        p = nifti(sid)
        if not os.path.exists(p):
            return sid, "missing volume", 0, 0.0
        if _NVOL:
            data, img = read_first_volumes(p, _NVOL)
        else:
            img = nib.load(p); data = None
        if tuple(img.shape[:3]) != tuple(_REF[0]) or not np.allclose(img.affine, _REF[1], atol=1e-3):
            return sid, f"grid differs {img.shape}", 0, 0.0
        if data is None:
            data = img.get_fdata(dtype=np.float32)      # (x, y, z, T), read once
        res = parcel_means(data, _OPS)
        tmp = out[:-4] + ".tmp.npz"
        np.savez(tmp, **res); os.replace(tmp, out)
        return sid, "ok", int(data.shape[-1]), time.time() - t0
    except Exception as e:  # one bad volume must not stop the others
        return sid, f"error {type(e).__name__}: {e}", 0, time.time() - t0


def check(sid, split, out):
    """The same extraction, put through the paper's normalisation, must give back
    the paper's stored inputs. This shows the only change is the normalisation."""
    from scipy.signal import detrend
    from nilearn.signal import clean
    d = np.load(f"{out}/raw/{sid}.npz")
    z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)
    T = d["a424"].shape[1]
    print(f"[check {sid}] T={T}  parcel mean level: a424 {d['a424'].mean(1).min():.0f}..{d['a424'].mean(1).max():.0f}, "
          f"sch17 {d['sch17'].mean(1).min():.0f}..{d['sch17'].mean(1).max():.0f}, tian {d['tian'].mean(1).min():.0f}..{d['tian'].mean(1).max():.0f}; "
          f"temporal sd / mean (median parcel) {np.median(d['sch17'].std(1) / d['sch17'].mean(1)):.4f}", flush=True)
    old = np.load(f"{HCP}/processed/{split}/{sid}_a424.npy")
    x = z(detrend(d["a424"].astype(np.float64), axis=1)); s = (T - 200) // 2; x = x[:, s:s + 200]
    r = np.array([np.corrcoef(x[i], old[i])[0, 1] for i in range(424)])
    print(f"[check {sid}] BrainLM paper input rebuilt from the new extraction: per-parcel r min {r.min():.6f} median {np.median(r):.6f}, "
          f"max |diff| {np.abs(x - old).max():.4f}", flush=True)
    old = np.load(f"{HCP}/processed_brainjepa/{split}/{sid}_schaefer450.npy")
    raw = np.concatenate([d["sch7"], d["tian"]], 0).astype(np.float64)
    x = z(clean(raw.T, detrend=True, standardize=False, low_pass=0.1, high_pass=0.01, t_r=0.72).T)
    s = (T - 160) // 2; x = x[:, s:s + 160]
    r = np.array([np.corrcoef(x[i], old[i])[0, 1] for i in range(450)])
    print(f"[check {sid}] Brain-JEPA paper input rebuilt from the new extraction: per-parcel r min {r.min():.6f} median {np.median(r):.6f}, "
          f"max |diff| {np.abs(x - old).max():.4f}", flush=True)
    # the two Schaefer orders must hold the same 400 series, permuted
    c = np.corrcoef(d["sch7"][:, :300], d["sch17"][:, :300])[:400, 400:]
    perm = c.argmax(1)
    print(f"[check {sid}] sch7 -> sch17 is a permutation: {sorted(perm.tolist()) == list(range(400))}, "
          f"min matched r {c.max(1).min():.6f}, parcels kept in place {(perm == np.arange(400)).sum()}/400", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-subjects", type=int, default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--volumes", type=int, default=None)
    a = ap.parse_args()
    import nibabel as nib
    sub = f"raw{a.volumes}" if a.volumes else "raw"
    os.makedirs(f"{a.out}/{sub}", exist_ok=True)
    subs = subjects()
    if a.max_subjects:
        subs = subs[:a.max_subjects]
    first = next(s for s, _ in subs if os.path.exists(nifti(s)))
    ref = nib.load(nifti(first)); ref_shape, ref_aff = tuple(ref.shape[:3]), ref.affine
    print(f"reference grid {ref_shape} x {ref.shape[3]} volumes, dtype {ref.get_data_dtype()}, zooms {ref.header.get_zooms()}", flush=True)
    ops, notes = build_ops(ref_shape, ref_aff)
    for k, v in notes.items():
        print(f"atlas {k}: {v}", flush=True)
    json.dump(notes, open(f"{a.out}/atlas_notes.json", "w"), indent=1)
    if a.volumes and a.check:       # a partial read must give the first columns of the full extraction, exactly
        have = [s for s, _ in subs if os.path.exists(f"{a.out}/raw/{s}.npz")][:3]
        for s_ in have:
            t1 = time.time(); data, _ = read_first_volumes(nifti(s_), a.volumes); t2 = time.time()
            new = parcel_means(data, ops); old = np.load(f"{a.out}/raw/{s_}.npz")
            dm = max(float(np.abs(new[k] - old[k][:, :a.volumes]).max()) for k in new)
            print(f"[partial-read check {s_}] first {a.volumes} volumes read in {t2 - t1:.0f} s; max |difference| to the full extraction "
                  f"over the four atlases: {dm:.6f}", flush=True)
            del data
    todo = [s for s, _ in subs if not os.path.exists(f"{a.out}/{sub}/{s}.npz")]
    print(f"{len(subs)} subjects, {len(subs) - len(todo)} already done, {len(todo)} to do, {a.workers} workers", flush=True)
    t0 = time.time(); stat = {}; secs = []
    if todo:
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(ops, (ref_shape, ref_aff), a.out, a.volumes)) as ex:
            futs = [ex.submit(work, s) for s in todo]
            for i, f in enumerate(as_completed(futs), 1):
                sid, st, T, dt = f.result(); stat[sid] = (st, T)
                if st == "ok":
                    secs.append(dt)
                elif not st.startswith("cut"):
                    print(f"  {sid}: {st}", flush=True)
                if i % 20 == 0 or i == len(futs) or i <= 3:
                    el = time.time() - t0
                    print(f"[{i}/{len(futs)}] elapsed {el / 60:.1f} min, {np.mean(secs) if secs else 0:.0f} s per subject per worker, "
                          f"eta {el / i * (len(futs) - i) / 60:.1f} min", flush=True)
    ok = sum(1 for v in stat.values() if v[0] == "ok")
    want = a.volumes or 1200
    short = {s: T for s, (st, T) in stat.items() if (st == "ok" or st.startswith("cut")) and T != want}
    bad = {s: st for s, (st, T) in stat.items() if st not in ("ok", "skip") and not st.startswith("cut")}
    n_files = sum(1 for s, _ in subs if os.path.exists(f"{a.out}/{sub}/{s}.npz"))
    print(f"cut from full extractions: {sum(1 for v in stat.values() if v[0].startswith('cut'))}", flush=True)
    print(f"done: {ok} written now, {n_files}/{len(subs)} present, {len(bad)} failed, {len(short)} with T != {want}: {short}", flush=True)
    for s, st in bad.items():
        print(f"FAILED {s}: {st}", flush=True)
    if a.check and not a.volumes:
        for s, sp in subs[:3]:
            if os.path.exists(f"{a.out}/raw/{s}.npz"):
                check(s, sp, a.out)


if __name__ == "__main__":
    main()
