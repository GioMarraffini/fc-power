#!/usr/bin/env python3
"""Frozen BrainLM and Brain-JEPA embeddings of HCP-YA under the input conventions
of their released code, next to the convention used in the paper.

Reviewer fpJF, Q2. Every step below is taken from the official repositories
($FCPOWER_OFFICIAL, see paths.py):

Brain-JEPA (src/datasets/ukbiobank_scale.py, configs/ukb_vitb_ep300.yaml,
scripts/classification/run_downstream_LP_hca_sex.sh):
  rows      50 Tian-S3 parcels first, then Schaefer-400 in 17-network order
  scaling   (x - median) / IQR per parcel, median and IQR taken ACROSS SUBJECTS
            of each subject's temporal mean (pretraining: use_standatdization false)
  time      160 frames spread evenly over a 480-volume clip (stride 3, downsample true)
  gz        the downstream scripts add --use_normalization: one mean and one std
            over the whole 450 x 490 sample
BrainLM (toolkit/BrainLM_Toolkit.py, brainlm_tutorial.ipynb):
  scaling   subtract each recording's temporal mean per parcel, then robust
            scaling with the median and IQR pooled over all recordings
  rows      parcels sorted by the Y coordinate of A424_Coordinates.dat
  range     divided by max_val_to_scale = 5.6430855, padded with -1
  time      200 consecutive volumes

Each convention is crossed with the paper's (per-recording z-score, our row
order, consecutive volumes), so the table shows which difference matters.
Two label-free checks say which convention the released weights expect:
  BrainLM     masked-reconstruction R2 at the training mask ratio (0.75)
  Brain-JEPA  the authors' own fine-tuned HCP-Aging sex classifier
              (checkpoint.pth), applied to HCP-YA without any training here

    python native_encode.py --model brainjepa|brainjepa_ft|brainjepa_random|brainlm_111M|brainlm_650M \
        --raw DIR/raw --out DIR
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import BFM, OFFICIAL as OFF, HCP, DEMO  # noqa: E402
import numpy as np, torch
import torch.nn.functional as F

JEPA_DIR = f"{BFM}/models/pretrained_models/brainjepa"
T = 1200
SEQ = 490                      # seq_length of the official loaders
B0 = (T - SEQ) // 2            # central 490-volume block
MAXV = 5.6430855               # max_val_to_scale, brainlm_tutorial.ipynb


def set_volumes(n):
    """Number of volumes per recording in the extraction (1200 = the whole run,
    490 = the run length of the models' pretraining data)."""
    global T, B0
    T = int(n); B0 = (T - SEQ) // 2


class Config:                  # checkpoint.pth pickles its args as __main__.Config
    pass


def load_raw(raw_dir, keys, max_subjects=None):
    files = sorted(f for f in glob.glob(f"{raw_dir}/*.npz") if not f.endswith(".tmp.npz"))
    if max_subjects:
        files = files[:max_subjects]
    sids, arrs, short = [], {k: [] for k in keys}, []
    for f in files:
        d = np.load(f); s = os.path.basename(f)[:-4]
        if d[keys[0]].shape[1] < T:
            short.append((s, int(d[keys[0]].shape[1]))); continue
        sids.append(s)
        for k in keys:
            arrs[k].append(d[k][:, :T])
    if short:
        print(f"skipped {len(short)} recordings shorter than {T} volumes: {short}", flush=True)
    return np.array(sids), {k: np.stack(v) for k, v in arrs.items()}


def stored(sids, sub, suffix):
    out = []
    for s in sids:
        p = [f"{HCP}/{sub}/{sp}/{s}_{suffix}.npy" for sp in ("train", "test")]
        p = [q for q in p if os.path.exists(q)]
        out.append(np.load(p[0]).astype(np.float32) if p else None)
    return out


def sex_labels(sids):
    import pandas as pd
    demo = pd.read_csv(DEMO); demo["Subject"] = demo["Subject"].astype(str)
    g = dict(zip(demo["Subject"], demo["Gender"]))
    return np.array([{"M": 0, "F": 1}.get(g.get(s), -1) for s in sids])


def describe(X):
    return dict(mean=float(X.mean()), std=float(X.std()), min=float(X.min()), max=float(X.max()),
                abs_p99=float(np.percentile(np.abs(X[::7]), 99)),
                within_row_std=float(X.std(-1).mean()), between_row_std_of_means=float(X.mean(-1).std(-1).mean()))


# ----------------------------------------------------------------------------- Brain-JEPA
def official_index(start, clip, n, length):
    """ukbiobank_scale.py::_temporal_sampling: n frames evenly spaced over a clip."""
    idx = torch.linspace(float(start), float(start + clip - 1), n)
    return torch.clamp(idx, 0, length - 1).long().numpy()


def robust_params(R):
    """ukbiobank_scale.py::_compute_normalization_params: median and IQR, across
    subjects, of each subject's temporal mean, per parcel."""
    m = R.mean(axis=2, dtype=np.float64)
    return np.median(m, axis=0), np.percentile(m, 75, axis=0) - np.percentile(m, 25, axis=0)


def zbp(R):
    """The paper's input: linear detrend and Butterworth 0.01-0.1 Hz on the run,
    then a z-score per parcel (preprocess_brainjepa.py)."""
    from nilearn.signal import clean
    out = np.empty(R.shape, np.float32)
    for i in range(len(R)):
        y = clean(R[i].T.astype(np.float64), detrend=True, standardize=False, low_pass=0.1, high_pass=0.01, t_r=0.72).T
        out[i] = (y - y.mean(1, keepdims=True)) / (y.std(1, keepdims=True) + 1e-8)
    return out


def gz(x, b0):
    """hca_sex_datasets.py with use_normalization: one mean and one std over the sample."""
    blk = torch.from_numpy(np.ascontiguousarray(x[:, :, b0:b0 + SEQ])).double()
    m = blk.mean(dim=(1, 2), keepdim=True); s = blk.flatten(1).std(dim=1).view(-1, 1, 1)
    return ((torch.from_numpy(x).double() - m) / s).float().numpy()


def jepa_arms(raw, sids):
    """Yield (arm, list of (N, 450, 160) clips). Arm = scale-order-time."""
    consec = np.arange((T - 160) // 2, (T - 160) // 2 + 160)
    st = stored(sids, "processed_brainjepa", "schaefer450")
    if all(x is not None for x in st):
        yield "paper_stored", [np.stack([x if x.shape[0] == 450 else x.T for x in st])]
    else:
        print(f"paper_stored skipped: {sum(x is None for x in st)} stored inputs missing", flush=True)
    for order in ("paper", "native"):
        R = (np.concatenate([raw["sch7"], raw["tian"]], 1) if order == "paper"
             else np.concatenate([raw["tian"], raw["sch17"]], 1))
        med, iqr = robust_params(R)
        print(f"[{order} rows] across-subject median of the parcel mean {med.min():.0f}..{med.max():.0f}, "
              f"IQR {iqr.min():.1f}..{iqr.max():.1f}; temporal sd / IQR (median parcel) "
              f"{np.median(R.std(2).mean(0) / iqr):.3f}", flush=True)
        full = {"zbp": zbp(R),
                "robust": ((R - med[None, :, None]) / iqr[None, :, None]).astype(np.float32),
                "raw": R}
        for scale in ("zbp", "robust", "robust_gz", "gz"):
            for tname in ("consec", "stride3"):
                blocks = [B0]
                x = full[{"zbp": "zbp", "robust": "robust", "robust_gz": "robust", "gz": "raw"}[scale]]
                clips = []
                for b0 in blocks:
                    xx = gz(x, b0) if scale.endswith("gz") else x
                    idx = consec if tname == "consec" else b0 + official_index(5.0, 480, 160, SEQ)
                    clips.append(np.ascontiguousarray(xx[:, :, idx]))
                yield f"{scale}-{order}-{tname}", clips
        if order == "native" and T - SEQ >= SEQ:    # three clips per run, embeddings averaged (whole-run extraction only)
            for scale in ("robust", "robust_gz"):
                clips = []
                for b0 in (0, B0, T - SEQ):
                    xx = gz(full["robust"], b0) if scale.endswith("gz") else full["robust"]
                    clips.append(np.ascontiguousarray(xx[:, :, b0 + official_index(5.0, 480, 160, SEQ)]))
                yield f"{scale}-{order}-stride3x3", clips
        del full, R


def build_jepa():
    from models.brainjepa.vision_transformer import vit_base
    from models.brainjepa.inference import load_gradient_embeddings
    return vit_base(img_size=(450, 160), patch_size=16, in_chans=1,
                    gradient_pos_embed=load_gradient_embeddings(None), attn_mode="sdpa", add_w="mapping")


def load_jepa(kind, dev):
    head = None
    if kind == "brainjepa":
        ck = torch.load(f"{JEPA_DIR}/jepa-ep300.pth.tar", map_location="cpu", weights_only=False)
        sd = {k.replace("module.", ""): v for k, v in ck["target_encoder"].items()}
    elif kind == "brainjepa_ft":
        ck = torch.load(f"{JEPA_DIR}/checkpoint.pth", map_location="cpu", weights_only=False)
        a = vars(ck["args"])
        print("authors' fine-tuned checkpoint, args:", {k: a[k] for k in sorted(a)}, flush=True)
        sd = {k[len("encoder."):]: v for k, v in ck["model"].items() if k.startswith("encoder.")}
        fc = torch.nn.LayerNorm(768, eps=1e-6)
        fc.load_state_dict({"weight": ck["model"]["fc_norm.weight"], "bias": ck["model"]["fc_norm.bias"]})
        lin = torch.nn.Linear(768, ck["model"]["head.weight"].shape[0])
        lin.load_state_dict({"weight": ck["model"]["head.weight"], "bias": ck["model"]["head.bias"]})
        head = torch.nn.Sequential(fc, lin).to(dev).eval()
    else:
        sd = None
    torch.manual_seed(0)
    model = build_jepa()
    if sd is not None:
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if set(missing) - {"gradient_pos_embed"} or unexpected:
            raise SystemExit(f"{kind}: checkpoint does not fit the encoder: missing {missing[:5]} unexpected {unexpected[:5]}")
        print(f"[{kind}] {len(model.state_dict()) - len(missing)} encoder tensors loaded, missing {missing}", flush=True)
    else:
        print(f"[{kind}] untrained encoder (default initialisation, seed 0)", flush=True)
    return model.to(dev).eval(), head


@torch.no_grad()
def official_equivalence(ours, dev):
    """Our models/brainjepa/vision_transformer.py is a reformatted copy of the
    released src/models/vision_transformer.py. Run the released file itself
    (attention mode 'normal') with the same weights on the same input: the
    tokens must agree. flash_attn is only imported by the released file, never
    called in 'normal' mode, so a stub stands in for it if it is not installed."""
    try:
        import types
        if "flash_attn" not in sys.modules:
            stub = types.ModuleType("flash_attn"); stub.flash_attn_qkvpacked_func = None; sys.modules["flash_attn"] = stub
        sys.path.insert(0, f"{OFF}/Brain-JEPA")
        from src.models.vision_transformer import vit_base as official_vit_base
        from models.brainjepa.inference import load_gradient_embeddings
        off = official_vit_base(img_size=(450, 160), patch_size=16, in_chans=1,
                                gradient_pos_embed=load_gradient_embeddings(None).to(dev), attn_mode="normal", add_w="mapping")
        ck = torch.load(f"{JEPA_DIR}/jepa-ep300.pth.tar", map_location="cpu", weights_only=False)
        off.load_state_dict({k.replace("module.", ""): v for k, v in ck["target_encoder"].items()}, strict=True)
        off = off.to(dev).eval()
        u = torch.randn(2, 1, 450, 160, generator=torch.Generator().manual_seed(0)).to(dev)
        a = off(u); a = a[0] if isinstance(a, tuple) else a
        b = ours(u); b = b[0] if isinstance(b, tuple) else b
        d = (a.float() - b.float()).abs().max().item(); sc = a.float().abs().mean().item()
        print(f"[official-code check] released vision_transformer.py vs our copy, same weights, same input: "
              f"max |difference| {d:.2e} for tokens of mean |value| {sc:.3f}; pooled embeddings differ by "
              f"{(a.float().mean(1) - b.float().mean(1)).abs().max().item():.2e}  -> {'EQUIVALENT' if d < 1e-3 * max(sc, 1e-6) * 10 else 'DIFFERENT'}", flush=True)
    except Exception as e:
        print(f"[official-code check] COULD NOT RUN: {type(e).__name__}: {e}", flush=True)


_BS = {"jepa": 16, "brainlm": 32}      # halved on out-of-memory (11 GB cards)


@torch.no_grad()
def jepa_forward(model, head, X, dev):
    emb, logit, i = [], [], 0
    while i < len(X):
        bs = _BS["jepa"]
        try:
            u = torch.as_tensor(X[i:i + bs][:, None], dtype=torch.float32, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                h = model(u)
            h = h[0] if isinstance(h, tuple) else h
            h = h.float().mean(1)                      # target encoder, average over all tokens
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            _BS["jepa"] = bs // 2; torch.cuda.empty_cache()
            print(f"out of memory at batch {bs}, continuing with {bs // 2}", flush=True); continue
        emb.append(h.cpu().numpy())
        if head is not None:
            logit.append(head(h).float().cpu().numpy())
        i += bs
    return np.concatenate(emb), (np.concatenate(logit) if logit else None)


def run_jepa(kind, raw_dir, out, max_subjects):
    from sklearn.metrics import roc_auc_score
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sids, raw = load_raw(raw_dir, ["sch17", "sch7", "tian"], max_subjects)
    print(f"[{kind}] {len(sids)} subjects", flush=True)
    sex = sex_labels(sids); ok = sex >= 0
    model, head = load_jepa(kind, dev)
    if kind == "brainjepa":
        official_equivalence(model, dev)
    feats, diag = {}, {}
    if kind == "brainjepa":             # no model: each parcel's mean BOLD level, official row order
        feats["control_mean_level"] = np.concatenate([raw["tian"], raw["sch17"]], 1).mean(2, dtype=np.float64).astype(np.float32)
    for arm, clips in jepa_arms(raw, sids):
        t0 = time.time(); E, L = [], []
        for X in clips:
            e, l = jepa_forward(model, head, X, dev); E.append(e); L.append(l)
        feats[arm] = np.mean(E, 0).astype(np.float32)
        diag[arm] = {"input": describe(clips[0]), "embedding_std_across_subjects": float(feats[arm].std(0).mean())}
        msg = ""
        if head is not None:
            lg = np.mean(L, 0); score = lg[:, 1] - lg[:, 0] if lg.shape[1] == 2 else lg[:, 0]
            if ok.sum() > 10 and len(set(sex[ok])) == 2:
                auc = float(roc_auc_score(sex[ok], score[ok]))
                diag[arm]["authors_sex_classifier_auc"] = auc
                diag[arm]["authors_sex_classifier_auc_either_sign"] = max(auc, 1 - auc)
                diag[arm]["authors_sex_classifier_frac_class1"] = float((score > 0).mean())
                msg = f"  authors' sex classifier AUC {auc:.3f} (either sign {max(auc, 1 - auc):.3f}), predicts class 1 for {(score > 0).mean():.2f}"
        d = diag[arm]["input"]
        print(f"[{kind} | {arm:28s}] input mean {d['mean']:+.2f} sd {d['std']:.2f} range {d['min']:.1f}..{d['max']:.1f} "
              f"within-row sd {d['within_row_std']:.2f} row-mean sd {d['between_row_std_of_means']:.2f}{msg}  ({time.time() - t0:.0f}s)", flush=True)
    save(kind, sids, feats, diag, out)


# ----------------------------------------------------------------------------- BrainLM
def ysort():
    """brainlm_tutorial.ipynb: parcels sorted by coords_ds["Y"]."""
    c = np.loadtxt(f"{OFF}/BrainLM/toolkit/atlases/A424_Coordinates.dat")     # Index X Y Z
    Y = c[:, 2].tolist()
    return np.array(sorted(range(len(Y)), key=lambda k: Y[k]))


def brainlm_arms(A, sids):
    """Yield (arm, (N, 424, 200)). Arm = norm-order-range."""
    from scipy.signal import detrend
    win = slice((T - 200) // 2, (T - 200) // 2 + 200)
    order = {"atlas": np.arange(424), "ysort": ysort()}
    st = stored(sids, "processed", "a424")
    if all(x is not None for x in st):
        yield "paper_stored", np.stack([x if x.shape[0] == 424 else x.T for x in st])
    else:
        print(f"paper_stored skipped: {sum(x is None for x in st)} stored inputs missing", flush=True)
    A = A.astype(np.float64)
    D = A - A.mean(2, keepdims=True)                         # toolkit: subtract the recording mean per parcel

    def pooled(X):                                           # toolkit: first 200 volumes of every recording
        P = X[:, :, :200].transpose(0, 2, 1).reshape(-1, 424)
        med = np.median(P, axis=0); nz = P.copy(); nz[nz == 0] = np.nan
        q = np.nanpercentile(nz, [25, 75], axis=0)
        return med, q[1] - q[0]

    med, iqr = pooled(D); med_r, iqr_r = pooled(A)
    print(f"[brainlm] pooled stats of the demeaned signal: median {med.min():.3f}..{med.max():.3f}, IQR {iqr.min():.1f}..{iqr.max():.1f}; "
          f"of the raw signal: median {med_r.min():.0f}..{med_r.max():.0f}, IQR {iqr_r.min():.0f}..{iqr_r.max():.0f}", flush=True)
    Z = detrend(A, axis=2); Z = (Z - Z.mean(2, keepdims=True)) / (Z.std(2, keepdims=True) + 1e-8)
    Zw, Dw, Aw = Z[:, :, win].copy(), D[:, :, win].copy(), A[:, :, win].copy()
    gmin, gmax = float(A.min()), float(A.max())
    del Z, D, A
    # the column named in brainlm_tutorial.ipynb (All_Patient_All_Voxel: one global min and max), tutorial steps applied
    yield "tutorial_column-ysort-div", np.ascontiguousarray((((Aw - gmin) / (gmax - gmin))[:, order["ysort"], :] / MAXV).astype(np.float32))
    norms = {
        "zscore": Zw,                                                       # the paper's input
        "robust": (Dw - med[None, :, None]) / iqr[None, :, None],           # toolkit demeaning + the paper's formula
        "robust_raw": (Aw - med_r[None, :, None]) / iqr_r[None, :, None],   # the formula without demeaning
    }
    for nname, X in norms.items():
        for oname, o in order.items():
            for rname, div in (("nodiv", 1.0), ("div", MAXV)):
                yield f"{nname}-{oname}-{rname}", np.ascontiguousarray((X[:, o, :] / div).astype(np.float32))


def load_brainlm(size, dev, mask_ratio, fix=True):
    """The wrapper's from_pretrained call, then the tensors of the checkpoint
    file written into the model and verified one by one.

    With transformers 5.3.0, from_pretrained on BrainLM's custom ViTMAE class
    returns a re-initialised network (330 of 334 tensors differ from
    pytorch_model.bin, biases are zero) and prints no warning. fix=False keeps
    the model exactly as the wrapper returns it, to measure what that gives."""
    from models.brainlm.inference import load_model
    model, _ = load_model(size=size, device=dev, mask_ratio=mask_ratio)
    snap = sorted(glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--vandijklab--brainlm/snapshots/*/vitmae_{size}")))[-1]
    ck = torch.load(f"{snap}/pytorch_model.bin", map_location="cpu", weights_only=True)
    n_diff = lambda: sum(1 for k, v in model.state_dict().items() if k not in ck or not torch.equal(v.detach().cpu(), ck[k].to(v.dtype)))
    before = n_diff(); after = before
    if fix:
        model.load_state_dict(ck, strict=True); after = n_diff()
        if after:
            raise SystemExit(f"BrainLM {size}: {after} tensors still differ from the checkpoint file")
    print(f"[BrainLM {size}, mask ratio {mask_ratio}] tensors differing from pytorch_model.bin after from_pretrained: {before}/{len(ck)}; "
          f"in the model used below: {after}/{len(ck)}", flush=True)
    return model.eval()


def compare_with_paper_features(size, sids, X):
    """Stored features behind the paper's row against the CLS tokens just computed from the same stored inputs."""
    f = f"{HCP}/brainlm_{size}_features.npz"
    if not os.path.exists(f):
        return
    d = np.load(f, allow_pickle=True)
    ps = np.concatenate([d["train_subjects"], d["test_subjects"]]).astype(str)
    px = np.concatenate([np.asarray(d["train_cls_embeddings"]), np.asarray(d["test_cls_embeddings"])]).astype(np.float64)
    row = {s: i for i, s in enumerate(ps)}; keep = [i for i, s in enumerate(sids) if s in row]
    a = X[keep].astype(np.float64); b = px[[row[sids[i]] for i in keep]]
    r = [np.corrcoef(a[i], b[i])[0, 1] for i in range(len(keep))]
    ac = a - a.mean(0); bc = b - b.mean(0)          # subject-specific part
    rc = [np.corrcoef(ac[i], bc[i])[0, 1] for i in range(len(keep))]
    print(f"[paper features vs this model, same stored inputs, {len(keep)} subjects] max |difference| {np.abs(a - b).max():.4f}; "
          f"per-subject correlation of the CLS vectors {np.mean(r):+.4f}; of their subject-specific part {np.mean(rc):+.4f}", flush=True)


def pad(x, model):
    h, w = model.config.image_size; hp, wp = (h - 424) // 2, (w - 200) // 2
    return F.pad(x, (wp, w - 200 - wp, hp, h - 424 - hp), "constant", -1)


@torch.no_grad()
def brainlm_cls(model, X, dev):
    out, i = [], 0
    while i < len(X):
        bs = _BS["brainlm"]
        try:
            x = torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=dev).unsqueeze(1).repeat(1, 3, 1, 1)
            enc = model.vit(pixel_values=pad(x, model))
            out.append(enc.last_hidden_state[:, 0, :].float().cpu().numpy())
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            _BS["brainlm"] = bs // 2; torch.cuda.empty_cache()
            print(f"out of memory at batch {bs}, continuing with {bs // 2}", flush=True); continue
        i += bs
    return np.concatenate(out)


@torch.no_grad()
def brainlm_recon(model, X, dev, bs=16, seed=0):
    """R2 of the model's reconstruction on the masked part, mask ratio 0.75."""
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    sse = n = s1 = s2 = 0.0
    for i in range(0, len(X), bs):
        x = torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=dev).unsqueeze(1).repeat(1, 3, 1, 1)
        o = model(pixel_values=x, return_dict=True)
        pred, m, tgt = o.logits.double(), o.mask.double(), x.mean(1).double()
        sse += float((m * (pred - tgt) ** 2).sum()); n += float(m.sum())
        s1 += float((m * tgt).sum()); s2 += float((m * tgt ** 2).sum())
    mse = sse / n; var = s2 / n - (s1 / n) ** 2
    return 1.0 - mse / var, mse, var


MAIN_ARMS = ("paper_stored", "tutorial_column-ysort-div", "zscore-atlas-nodiv", "zscore-ysort-div", "robust-ysort-div",
             "robust_raw-ysort-div", "robust_raw-ysort-nodiv", "robust_raw-atlas-div")
OPT = {"arms": "all", "recon": True}


def run_brainlm(kind, raw_dir, out, max_subjects):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    size = kind.split("_")[1]; fix = not kind.endswith("_asloaded")
    sids, raw = load_raw(raw_dir, ["a424"], max_subjects)
    print(f"[{kind}] {len(sids)} subjects; weights: {'checkpoint file, verified' if fix else 'as the wrapper returns them'}", flush=True)
    enc = load_brainlm(size, dev, 0.0, fix)
    mae = load_brainlm(size, dev, 0.75, fix)
    c = mae.config
    print(f"[{kind}] image_size {c.image_size} patch_size {c.patch_size} norm_pix_loss {getattr(c, 'norm_pix_loss', None)} "
          f"train_mode {getattr(c, 'train_mode', None)} timepoint_patching_size {getattr(c, 'timepoint_patching_size', None)}", flush=True)
    feats, diag = {}, {}
    if fix:                              # no model: each parcel's mean BOLD level
        feats["control_mean_level"] = raw["a424"].mean(2, dtype=np.float64).astype(np.float32)
    keep_untrained = ("paper_stored", "zscore-ysort-div", "robust-ysort-div", "robust_raw-ysort-div", "tutorial_column-ysort-div")
    for arm, X in brainlm_arms(raw["a424"], sids):
        t0 = time.time()
        if not fix:                      # untrained control: the main arms only, no reconstruction pass
            if arm in keep_untrained:
                feats[arm] = brainlm_cls(enc, X, dev).astype(np.float32)
                if arm == "paper_stored":
                    compare_with_paper_features(size, list(sids), feats[arm])
                diag[arm] = {"input": describe(X), "embedding_std_across_subjects": float(feats[arm].std(0).mean())}
                print(f"[{kind} | {arm:28s}] CLS only  ({time.time() - t0:.0f}s)", flush=True)
            continue
        if OPT["arms"] == "main" and arm not in MAIN_ARMS:
            continue
        feats[arm] = brainlm_cls(enc, X, dev).astype(np.float32)
        if arm == "paper_stored":
            compare_with_paper_features(size, list(sids), feats[arm])
        if arm in ("robust-ysort-div", "robust_raw-ysort-div"):     # the tutorial takes the CLS token with 75% of the patches masked
            torch.manual_seed(0); torch.cuda.manual_seed_all(0)
            feats[arm + "-mask75"] = brainlm_cls(mae, X, dev).astype(np.float32)
        r2, mse, var = brainlm_recon(mae, X[:200], dev) if OPT["recon"] else (float("nan"),) * 3   # reconstruction on 200 subjects
        diag[arm] = {"input": describe(X), "masked_recon_r2": r2, "masked_mse": mse, "masked_target_var": var,
                     "embedding_std_across_subjects": float(feats[arm].std(0).mean())}
        d = diag[arm]["input"]
        print(f"[{kind} | {arm:28s}] input sd {d['std']:.3f} range {d['min']:.2f}..{d['max']:.2f} |x| p99 {d['abs_p99']:.2f}  "
              f"masked reconstruction R2 {r2:+.3f}  ({time.time() - t0:.0f}s)", flush=True)
    save(kind, sids, feats, diag, out)


def save(kind, sids, feats, diag, out):
    os.makedirs(f"{out}/feats", exist_ok=True); os.makedirs(f"{out}/results", exist_ok=True)
    np.savez(f"{out}/feats/{kind}.npz", subjects=sids, **{f"X__{k}": v for k, v in feats.items()})
    json.dump({"model": kind, "n": int(len(sids)), "arms": diag}, open(f"{out}/results/encode_{kind}.json", "w"), indent=1)
    print(f"[done] {out}/feats/{kind}.npz  {len(feats)} arms", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["brainjepa", "brainjepa_ft", "brainjepa_random", "brainlm_111M", "brainlm_650M",
                             "brainlm_111M_asloaded", "brainlm_650M_asloaded"])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-subjects", type=int, default=None)
    ap.add_argument("--volumes", type=int, default=1200)
    ap.add_argument("--arms", choices=["all", "main"], default="all")
    ap.add_argument("--no-recon", action="store_true")
    a = ap.parse_args()
    set_volumes(a.volumes); OPT["arms"] = a.arms; OPT["recon"] = not a.no_recon
    (run_jepa if a.model.startswith("brainjepa") else run_brainlm)(a.model, a.raw, a.out, a.max_subjects)


if __name__ == "__main__":
    main()
