#!/usr/bin/env python3
"""Label-free checks of the input convention, with their spread.

BrainLM: masked-reconstruction R2 (mask ratio 0.75) computed per recording, mean and
standard deviation across recordings. Brain-JEPA: share of the subject-specific part of
the target tokens recovered by the predictor (1 - loss / loss against another
recording's targets), per batch of 4, mean and standard deviation across batches.
Same code as native_encode.py / native_jepa_loss.py, run on 200 HCP-YA subjects.

    python native_labelfree_std.py --model brainlm_111M|brainlm_650M|brainjepa --raw DIR/raw490 --out FILE.json
"""
from __future__ import annotations
import argparse, copy, json, os, sys, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import torch.nn.functional as F
import native_encode as E

ARMS_LM = ("paper_stored", "zscore-atlas-nodiv", "robust_raw-ysort-div", "robust-ysort-div")
ARMS_JEPA = ("paper_stored", "zbp-paper-consec", "robust-native-stride3", "robust_gz-native-stride3")


@torch.no_grad()
def recon_per_recording(model, X, dev, bs=16, seed=0):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); out = []
    for i in range(0, len(X), bs):
        x = torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=dev).unsqueeze(1).repeat(1, 3, 1, 1)
        o = model(pixel_values=x, return_dict=True)
        p, m, t = o.logits.double(), (o.mask > 0.5), x.mean(1).double()
        for j in range(len(x)):
            pj, tj = p[j][m[j]], t[j][m[j]]
            out.append(float(1 - ((pj - tj) ** 2).mean() / tj.var(unbiased=False)))
    return np.array(out)


def run_brainlm(size, raw_dir, n):
    dev = "cuda"
    sids, raw = E.load_raw(raw_dir, ["a424"], n)
    mae = E.load_brainlm(size, dev, 0.75, True)
    res = {}
    for arm, X in E.brainlm_arms(raw["a424"], sids):
        if arm not in ARMS_LM:
            continue
        r = recon_per_recording(mae, X, dev)
        res[arm] = dict(mean=float(r.mean()), std=float(r.std()), median=float(np.median(r)), n=int(len(r)))
        print(f"BrainLM-{size} | {arm:24s} masked-reconstruction R2 per recording {r.mean():+.3f} ± {r.std():.3f} (median {np.median(r):+.3f}, n={len(r)})", flush=True)
    return res


def run_jepa(raw_dir, n, bs=4):
    if "flash_attn" not in sys.modules:
        st = types.ModuleType("flash_attn"); st.flash_attn_qkvpacked_func = None; sys.modules["flash_attn"] = st
    sys.path.insert(0, f"{E.OFF}/Brain-JEPA")
    from src.helper import init_model
    from src.masks.spatialtemporal_multiblock import MaskCollator_fmri
    from src.masks.utils import apply_masks
    from src.utils.tensors import repeat_interleave_batch
    from models.brainjepa.inference import load_gradient_embeddings
    dev = "cuda"
    enc, pred = init_model(device=dev, patch_size=16, model_name="vit_base", crop_size=(450, 160), pred_depth=6, pred_emb_dim=384,
                           gradient_pos_embed=load_gradient_embeddings(None).to(dev), attn_mode="normal", add_w="mapping")
    tgt = copy.deepcopy(enc)
    ck = torch.load(f"{E.JEPA_DIR}/jepa-ep300.pth.tar", map_location="cpu", weights_only=False)
    s = lambda d: {k.replace("module.", ""): v for k, v in d.items()}
    enc.load_state_dict(s(ck["encoder"]), strict=True); pred.load_state_dict(s(ck["predictor"]), strict=True)
    tgt.load_state_dict(s(ck["target_encoder"]), strict=True)
    for m in (enc, pred, tgt):
        m.eval()
    sids, raw = E.load_raw(raw_dir, ["sch17", "sch7", "tian"], n)
    res = {}
    for arm, clips in E.jepa_arms(raw, sids):
        if arm not in ARMS_JEPA:
            continue
        X = clips[0]
        col = MaskCollator_fmri(input_size=(450, 160), patch_size=16, enc_mask_scale=(0.84, 1), pred_mask_R_scale=(0.45, 0.6),
                                pred_mask_T_scale=(0.0, 0.4), pred_mask_T_roi_scale=(0.2, 0.6), pred_mask_R_roi_scale=(0.15, 0.3),
                                allow_overlap=False, min_keep=4)
        torch.manual_seed(0); np.random.seed(0); ex = []
        for i in range(0, len(X) - bs + 1, bs):
            u, me, mp = col([{"fmri": torch.as_tensor(X[j][None], dtype=torch.float32)} for j in range(i, i + bs)])
            imgs = u["fmri"].to(dev); me = [m.to(dev) for m in me]; mp = [m.to(dev) for m in mp]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                h = tgt(imgs); h = F.layer_norm(h, (h.size(-1),)); B = len(h)
                ht = repeat_interleave_batch(apply_masks(h, mp), B, repeat=len(me))
                hm = repeat_interleave_batch(apply_masks(h.roll(1, 0), mp), B, repeat=len(me))
                z = pred(enc(imgs, me), me, mp)
                ex.append(1 - float(F.smooth_l1_loss(z.float(), ht.float())) / float(F.smooth_l1_loss(z.float(), hm.float())))
        ex = np.array(ex)
        res[arm] = dict(mean=float(ex.mean()), std=float(ex.std()), n_batches=int(len(ex)))
        print(f"Brain-JEPA | {arm:26s} explained per batch {ex.mean():+.3f} ± {ex.std():.3f} (n={len(ex)} batches of {bs})", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["brainlm_111M", "brainlm_650M", "brainjepa"])
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    E.set_volumes(490)
    res = run_jepa(a.raw, a.n) if a.model == "brainjepa" else run_brainlm(a.model.split("_")[1], a.raw, a.n)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
