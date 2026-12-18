#!/usr/bin/env python3
"""Frozen BrainHarmonix (harmonix-f) embeddings of HCP-YA under the input convention of its
released pretraining code, next to the convention used in the paper.

Reviewer fpJF, Q2. From the official repository (hzlab/Brain-Harmony):
  configs/harmonizer/stage0_embed/conf_embed_pretrain.py   use_subcortical False, norm
      "all_robust_scaling", preprocess "", seq_length 490, num_patches 18, patch 48 at TR 0.735
  datasets/datasets.py   rows Schaefer-400 in 17-network order; robust scaling with the
      median and IQR, across subjects, of each subject's temporal mean (the BOLD level is
      kept); zero padding to 18 patches with an attention mask; patch length
      round(48 * 0.735 / TR), 49 volumes at TR 0.72
  modules/harmonizer/stage0_embed/embedding_downstream.py   encoder_ema weights
Embedding: attention-masked mean of the encoder tokens (our wrapper, as for the paper's row).

Arms
  demeaned       each recording's temporal mean removed, no scaling (the paper's input)
  zscore         per-recording z-score
  robust         the official convention
  robust_untrained   the same input through an untrained encoder

    python native_harmonix.py --raw DIR/raw490 --out DIR
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import BFM  # noqa: E402
import numpy as np, torch

N_PATCHES, T = 18, 490


def load_sch17(raw_dir):
    cache = f"{raw_dir}_sch17_cache.npz"
    if os.path.exists(cache):
        d = np.load(cache); return d["subjects"], d["X"]
    files = sorted(f for f in glob.glob(f"{raw_dir}/*.npz") if not f.endswith(".tmp.npz"))
    sids, X = [], []
    for f in files:
        x = np.load(f)["sch17"]
        if x.shape[1] >= T:
            sids.append(os.path.basename(f)[:-4]); X.append(x[:, :T])
    sids, X = np.array(sids), np.stack(X).astype(np.float32)
    np.savez(cache, subjects=sids, X=X)
    return sids, X


def compare(model, ckpt):
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    ema = {k[len("encoder_ema."):]: v for k, v in raw.items() if k.startswith("encoder_ema.")}
    sd = model.state_dict(); same = diff = absent = 0; d_names, a_names = [], []
    for k, v in sd.items():
        if k in ema and ema[k].shape == v.shape:
            if torch.equal(v.detach().cpu().to(ema[k].dtype), ema[k]):
                same += 1
            else:
                diff += 1; d_names.append(k)
        else:
            absent += 1; a_names.append(k)
    skipped = [k for k in ema if k in sd and ema[k].shape != sd[k].shape]
    print(f"[weights] model tensors {len(sd)}: identical to encoder_ema in the file {same}, different {diff} {d_names[:5]}, "
          f"not in the file {absent} {a_names[:8]}; file tensors skipped for shape {skipped[:5]}", flush=True)


_BS = [2]      # 7200 tokens with full attention: halved on out-of-memory


@torch.no_grad()
def embed(model, cfg, X, dev):
    ps = int(cfg["patch_size"]); tp = int(cfg["target_pad_length"]); n_used = int(np.ceil(X.shape[2] / ps))
    mask1 = torch.zeros(N_PATCHES, dtype=torch.int); mask1[:n_used] = 1
    out, i = [], 0
    while i < len(X):
        bs = _BS[0]
        xb = np.zeros((len(X[i:i + bs]), 1, 400, tp), np.float32); xb[:, 0, :, :X.shape[2]] = X[i:i + bs]
        x = torch.from_numpy(xb).to(dev); m = mask1.repeat(400).unsqueeze(0).repeat(len(xb), 1).to(dev)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                h = model(x, ps, attention_mask=m)
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            _BS[0] = bs // 2; torch.cuda.empty_cache(); print(f"out of memory at batch {bs}, continuing with {bs // 2}", flush=True)
            continue
        h = h.float(); w = m.to(h.dtype).unsqueeze(-1)
        out.append(((h * w).sum(1) / w.sum(1).clamp(min=1)).cpu().numpy()); i += bs
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import models.brainharmony.inference as BH
    dev = "cuda"
    t0 = time.time(); sids, R = load_sch17(a.raw)
    print(f"{len(sids)} subjects, sch17 series {R.shape} ({time.time() - t0:.0f}s)", flush=True)
    R = R.astype(np.float64)
    m = R.mean(2); med = np.median(m, 0); iqr = np.percentile(m, 75, 0) - np.percentile(m, 25, 0)
    arms = {
        "demeaned": R - R.mean(2, keepdims=True),
        "zscore": (R - R.mean(2, keepdims=True)) / (R.std(2, keepdims=True) + 1e-8),
        "robust": (R - med[None, :, None]) / iqr[None, :, None],
    }
    feats, diag = {}, {}
    model, cfg = BH.load_model(tr=0.72, device=dev, num_patches=N_PATCHES)
    ckpt = glob.glob(f"{BFM}/models/pretrained_models/brainharmony/harmonix-f/*.pth")[0]
    compare(model, ckpt)
    print(f"patch_size {cfg['patch_size']}, target_pad_length {cfg['target_pad_length']}, real patches {int(np.ceil(T / cfg['patch_size']))}", flush=True)
    for name, X in arms.items():
        t1 = time.time(); X = X.astype(np.float32)
        feats[name] = embed(model, cfg, X, dev)
        diag[name] = {"input_sd": float(X.std()), "within_row_sd": float(X.std(2).mean()), "row_mean_sd": float(X.mean(2).std(1).mean()),
                      "embedding_sd_across_subjects": float(feats[name].std(0).mean())}
        print(f"[harmonix | {name:9s}] input sd {X.std():.3f}, within-row sd {X.std(2).mean():.3f}, sd of row means {X.mean(2).std(1).mean():.3f}; "
              f"embedding sd across subjects {feats[name].std(0).mean():.4f} ({time.time() - t1:.0f}s)", flush=True)
    torch.manual_seed(0)                             # untrained control: every learned tensor re-initialised
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                torch.nn.init.trunc_normal_(p, std=0.02)
            elif "norm" in name and name.endswith("weight"):
                p.fill_(1.0)
            else:
                p.zero_()
    feats["robust_untrained"] = embed(model, cfg, arms["robust"].astype(np.float32), dev)
    print(f"[harmonix | robust_untrained] embedding sd across subjects {feats['robust_untrained'].std(0).mean():.4f}", flush=True)
    feats["control_mean_level"] = R.mean(2).astype(np.float32)
    os.makedirs(f"{a.out}/feats", exist_ok=True); os.makedirs(f"{a.out}/results", exist_ok=True)
    np.savez(f"{a.out}/feats/brainharmonix.npz", subjects=sids, **{f"X__{k}": v for k, v in feats.items()})
    json.dump({"model": "brainharmonix", "n": int(len(sids)), "arms": diag}, open(f"{a.out}/results/encode_brainharmonix.json", "w"), indent=1)
    print(f"[done] {a.out}/feats/brainharmonix.npz", flush=True)


if __name__ == "__main__":
    main()
