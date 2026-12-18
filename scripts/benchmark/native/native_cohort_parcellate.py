#!/usr/bin/env python3
"""Parcel time series with the BOLD mean level kept, for the cohorts other than HCP-YA.

Reviewer fpJF, Q2. Same scans as the paper's tables (the ids are read from the
parcellations the paper used). Each preprocessed volume is streamed from its public
bucket to node-local disk, reduced to label means on four atlases, and deleted:
  sch17  Schaefer-400, 17-network order (Brain-JEPA, BrainHarmonix)
  sch7   Schaefer-400, 7-network order (the order of the paper's inputs)
  tian   Tian subcortex scale III (Brain-JEPA)
  a424   A424+2mm from BrainLM's toolkit (BrainLM)
No detrending, filtering or standardisation. The fMRIPrep confound regressors
(24 motion parameters, white matter, CSF) are stored next to the series, so the
encoding step can regress them out and restore each parcel's mean.

  cohort  source                                                     ids from
  corr    fcp-indi  CORR/Outputs/fmriprep, task-rest desc-preproc    bench/corr/*.pt
  adhd    fcp-indi  ADHD200/Outputs/fmriprep, task-rest desc-preproc bench/adhd/*.pt
  abide   fcp-indi  ABIDE_Initiative cpac nofilt_noglobal func_preproc  bench/abide/*.pt
          C-PAC's nuisance regression removes each voxel's mean; it is added back from the
          func_mean derivative of the same pipeline, in the same space
  aomic   openneuro ds003097 fmriprep, task-moviewatching desc-preproc  AOMIC cognition csv

    python native_cohort_parcellate.py --cohort corr --chunk 0 --n-chunks 2 --workers 4 [--max-scans 2 --check]
"""
from __future__ import annotations
import argparse, glob, io, json, os, shutil, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ATLASES as ATL, BENCH, DATA, OUT as _NATIVE  # noqa: E402
OUT = f"{_NATIVE}/cohorts"
ATLASES = {
    "sch17": (f"{ATL}/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_2mm.nii.gz", 400),
    "sch7": (f"{ATL}/Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz", 400),
    "tian": (f"{ATL}/Tian_Subcortex_S3_3T_2009cAsym.nii.gz", 50),
    "a424": (f"{ATL}/A424+2mm.nii.gz", 424),
}
FCP = "fcp-indi"
SRC = {
    "corr": (FCP, "data/Projects/CORR/Outputs/fmriprep/fmriprep"),
    "adhd": (FCP, "data/Projects/ADHD200/Outputs/fmriprep/fmriprep"),
    "abide": (FCP, "data/Projects/ABIDE_Initiative/Outputs/cpac/nofilt_noglobal/func_preproc"),
    "aomic": ("openneuro.org", "ds003097/derivatives/fmriprep"),
}
MOTION_24P = [f"{ax}{s}" for ax in ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z")
              for s in ("", "_derivative1", "_power2", "_derivative1_power2")]
TISSUE = ["white_matter", "csf"]
_S3 = _OPS = None


def scan_ids(cohort):
    if cohort in ("corr", "adhd", "abide"):
        return sorted(os.path.basename(f).split("_atlas-")[0] for f in glob.glob(f"{BENCH}/{cohort}/*_timeseries.pt"))
    import pandas as pd
    ids = []
    for sp in ("train", "test"):
        ids += [str(s) for s in pd.read_csv(f"{DATA}/aomic_cognition/{sp}/cognition_scores.csv")["participant_id"]]
    return sorted(set(s if s.startswith("sub-") else f"sub-{s}" for s in ids))


def s3():
    global _S3
    if _S3 is None:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
        _S3 = boto3.client("s3", config=Config(signature_version=UNSIGNED, retries={"max_attempts": 8}))
    return _S3


def keys_for(cohort, sid):
    """(bucket, bold key, confounds key or None)."""
    bucket, pre = SRC[cohort]
    if cohort == "abide":
        return bucket, f"{pre}/{sid}_func_preproc.nii.gz", None
                                                    # func_mean: see work()
    if cohort == "aomic":
        return (bucket, f"{pre}/{sid}/func/{sid}_task-moviewatching_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz",
                f"{pre}/{sid}/func/{sid}_task-moviewatching_desc-confounds_regressors.tsv")
    sub = sid.split("_")[0]; tok = None
    while True:                                     # fMRIPrep layouts differ between releases: list and match
        kw = dict(Bucket=bucket, Prefix=f"{pre}/{sub}/", MaxKeys=1000)
        if tok:
            kw["ContinuationToken"] = tok
        r = s3().list_objects_v2(**kw)
        for o in r.get("Contents", []):
            k = o["Key"]; b = os.path.basename(k)
            if b.startswith(sid + "_") and k.endswith("space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz"):
                return bucket, k, k.replace(b, f"{sid}_desc-confounds_timeseries.tsv")
        if not r.get("IsTruncated"):
            break
        tok = r["NextContinuationToken"]
    raise FileNotFoundError(f"no desc-preproc bold for {sid}")


def confounds(bucket, key):
    if key is None:
        return np.zeros((0, 0), np.float32), []
    import pandas as pd
    for k in (key, key.replace("_desc-confounds_timeseries.tsv", "_desc-confounds_regressors.tsv")):
        try:
            df = pd.read_csv(io.BytesIO(s3().get_object(Bucket=bucket, Key=k)["Body"].read()), sep="\t", na_values="n/a")
            cols = [c for c in MOTION_24P + TISSUE if c in df.columns]
            return df[cols].fillna(0.0).values.astype(np.float32), cols
        except Exception:
            continue
    return np.zeros((0, 0), np.float32), []


def ops_for(img):
    """Label-mean operators on this volume's grid (atlases resampled by nearest neighbour when the grid differs)."""
    import nibabel as nib, scipy.sparse as sp
    from nilearn.image import resample_to_img
    key = (tuple(img.shape[:3]), tuple(np.round(img.affine, 3).ravel()))
    if _OPS is not None and key in _OPS:
        return _OPS[key]
    ref = nib.Nifti1Image(np.zeros(img.shape[:3], np.int8), img.affine)
    ops = {}
    for name, (path, n) in ATLASES.items():
        lab_img = nib.load(path)
        if tuple(lab_img.shape[:3]) != tuple(img.shape[:3]) or not np.allclose(lab_img.affine, img.affine, atol=1e-3):
            lab_img = resample_to_img(lab_img, ref, interpolation="nearest", force_resample=True, copy_header=True)
        lab = np.rint(np.asanyarray(lab_img.dataobj)).astype(np.int64)
        ijk = np.nonzero((lab >= 1) & (lab <= n)); labs = lab[ijk] - 1
        counts = np.bincount(labs, minlength=n).astype(np.float64)
        B = sp.csr_matrix((np.ones(len(labs)), (labs, np.arange(len(labs)))), shape=(n, len(labs)))
        ops[name] = (ijk, B, counts)
    _OPS[key] = ops
    return ops


def _init():
    global _OPS
    _OPS = {}


def work(task):
    cohort, sid, tmpdir, outdir = task
    out = f"{outdir}/{sid}.npz"
    if os.path.exists(out):
        return sid, "skip", 0, 0.0, None
    t0 = time.time(); nii = f"{tmpdir}/{sid}.nii.gz"
    try:
        import nibabel as nib
        bucket, bk, ck = keys_for(cohort, sid)
        s3().download_file(bucket, bk, nii)
        img = nib.load(nii)
        data = img.get_fdata(dtype=np.float32)
        if cohort == "abide":                       # restore the voxel mean removed by C-PAC
            mk = bk.replace("/func_preproc/", "/func_mean/").replace("_func_preproc.nii.gz", "_func_mean.nii.gz")
            mn = f"{tmpdir}/{sid}_mean.nii.gz"
            s3().download_file(bucket, mk, mn)
            mimg = nib.load(mn); mean = mimg.get_fdata(dtype=np.float32)
            os.remove(mn)
            if mean.shape != data.shape[:3] or not np.allclose(mimg.affine, img.affine, atol=1e-3):
                raise ValueError(f"func_mean grid {mean.shape} differs from func_preproc {data.shape[:3]}")
            data += mean[..., None]
        tr = float(img.header.get_zooms()[3]) if len(img.header.get_zooms()) > 3 else float("nan")
        res = {}
        for name, (ijk, B, counts) in ops_for(img).items():
            sub = data[ijk[0], ijk[1], ijk[2]]
            ok = np.isfinite(sub)
            num = B @ np.where(ok, sub, 0.0); den = B @ ok.astype(np.float64)
            res[name] = np.divide(num, den, out=np.zeros_like(num), where=den > 0).astype(np.float32)
            res[f"{name}_empty"] = np.where(counts == 0)[0].astype(np.int16)
        conf, cols = confounds(bucket, ck)
        if len(conf) and len(conf) != data.shape[-1]:
            conf, cols = np.zeros((0, 0), np.float32), []
        tmp = out[:-4] + ".tmp.npz"
        np.savez(tmp, **res, confounds=conf, confound_names=np.array(cols), tr=np.float32(tr), source=np.array(bk))
        os.replace(tmp, out)
        return sid, "ok", int(data.shape[-1]), time.time() - t0, tr
    except Exception as e:
        return sid, f"error {type(e).__name__}: {str(e)[:160]}", 0, time.time() - t0, None
    finally:
        if os.path.exists(nii):
            os.remove(nii)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=list(SRC))
    ap.add_argument("--chunk", type=int, default=0); ap.add_argument("--n-chunks", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-scans", type=int, default=None)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    import boto3, nibabel, pandas, scipy.sparse, nilearn.image  # noqa: F401  imported once, inherited by the forked workers
    ids = scan_ids(a.cohort)
    mine = ids[a.chunk::a.n_chunks]
    if a.max_scans:
        mine = mine[:a.max_scans]
    outdir = f"{OUT}/{a.cohort}/raw"; os.makedirs(outdir, exist_ok=True)
    base = "/local" if os.path.isdir("/local") and os.access("/local", os.W_OK) else tempfile.gettempdir()
    tmpdir = tempfile.mkdtemp(prefix=f"fcpower_native_{a.cohort}_{a.chunk}_", dir=base)
    print(f"[{a.cohort}] {len(ids)} scans in the paper's set; chunk {a.chunk}/{a.n_chunks}: {len(mine)}; "
          f"temporary volumes in {tmpdir}; output {outdir}", flush=True)
    t0 = time.time(); n_ok = 0; bad = {}; trs = []
    try:
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
            futs = [ex.submit(work, (a.cohort, s, tmpdir, outdir)) for s in mine]
            for i, f in enumerate(as_completed(futs), 1):
                sid, st, T, dt, tr = f.result()
                if st == "ok":
                    n_ok += 1; trs.append(tr)
                elif st != "skip":
                    bad[sid] = st; print(f"  {sid}: {st}", flush=True)
                if i % 25 == 0 or i == len(futs) or i <= 2:
                    el = time.time() - t0
                    print(f"[{i}/{len(futs)}] {el / 60:.1f} min, last {sid} T={T} {dt:.0f}s, eta {el / i * (len(futs) - i) / 60:.1f} min", flush=True)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print(f"[{a.cohort} chunk {a.chunk}] done: {n_ok} written, {len(bad)} failed, TRs {sorted(set(np.round(trs, 3)))[:8]}", flush=True)
    if a.check:
        for s in mine[:2]:
            p = f"{outdir}/{s}.npz"
            if not os.path.exists(p):
                continue
            d = np.load(p)
            for k in ("sch7", "a424"):
                x = d[k].astype(np.float64); m = x.mean(1); sd = x.std(1)
                print(f"[check {s} {k}] shape {x.shape}, TR {float(d['tr']):.3f}; per-parcel mean {np.percentile(m, 5):.1f}..{np.percentile(m, 95):.1f} "
                      f"(5-95%), temporal sd median {np.median(sd):.2f}, empty parcels {len(d[k + '_empty'])}; confounds {d['confounds'].shape}", flush=True)


if __name__ == "__main__":
    main()
