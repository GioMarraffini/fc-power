#!/usr/bin/env python3
"""Pretrain the F-BERT window encoder against the FC^alpha teacher.

    python scripts/pretrain.py --config configs/pretrain_1M.json
    python scripts/pretrain.py --corpus release/corpus --out runs/x --teacher cka ...

Reads the corpus of scripts/build_corpus.py and scripts/merge_corpus.py
(fcpower.corpus), draws batches with at most one window per recording, and
writes a checkpoint every `ckpt_every` steps. Checkpoints are scored afterwards
with scripts/probe_checkpoint.py; the training loss is not a stopping signal.

`--config` reads a JSON of argument names to values, as written to
<out>/config.json by every run; flags on the command line override it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fcpower.corpus import distinct_recording_batches, load_corpus  # noqa: E402
from fcpower.encoder import WindowEncoder  # noqa: E402
from fcpower.objective import (kernel_alignment_loss, phase_surrogate,  # noqa: E402
                               relational_kl_loss)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="JSON with defaults for the flags below")
    ap.add_argument("--corpus")
    ap.add_argument("--out")
    ap.add_argument("--teacher", default="distance", choices=["distance", "cosine", "cka"],
                    help="cka matches the two Gram matrices directly, with no "
                         "softmax and no temperatures")
    ap.add_argument("--augment", action="store_true",
                    help="apply the teacher-invariant Fourier phase surrogate")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--student-temperature", type=float, default=0.07)
    ap.add_argument("--teacher-temperature", type=float, default=0.2)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None,
                    help="checkpoint to continue from; exact only if it carries "
                         "optimizer state, otherwise a warm restart")
    pre, _ = ap.parse_known_args()
    if pre.config:
        cfg = json.loads(Path(pre.config).read_text())
        ap.set_defaults(**{k: v for k, v in cfg.items() if k != "config"})
    a = ap.parse_args()
    if not a.corpus or not a.out:
        ap.error("--corpus and --out are required (or a --config that sets them)")
    return a


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    config = {k: v for k, v in vars(a).items() if k != "config"}
    json.dump(config, open(f"{a.out}/config.json", "w"), indent=1)

    if not torch.cuda.is_available():
        sys.exit("no CUDA device visible")
    dev = "cuda"
    p = torch.cuda.get_device_properties(0)
    sm = f"sm_{p.major}{p.minor}"
    if sm not in torch.cuda.get_arch_list():
        sys.exit(f"{p.name} is {sm}, absent from {torch.cuda.get_arch_list()}")
    print(f"[gpu] {p.name} {sm} {p.total_memory/2**30:.0f}GB", flush=True)

    corpus = load_corpus(a.corpus)
    print(f"[data] {corpus.n_windows} windows {corpus.windows.shape[1:]}, "
          f"{corpus.teachers.shape[0]} teachers dim {corpus.teachers.shape[1]}", flush=True)

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model = WindowEncoder(n_regions=corpus.n_regions, width=a.embed_dim,
                          depth=a.layers, heads=a.heads).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_par/1e6:.2f}M parameters, teacher={a.teacher}, "
          f"augment={a.augment}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(a.warmup, 1))
        * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    scaler = torch.amp.GradScaler("cuda")

    start = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        start = int(ck.get("step", 0))
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            print(f"[resume] exact continuation from step {start}", flush=True)
        else:
            for _ in range(start):
                sched.step()
            print(f"[resume] warm restart from step {start}: the checkpoint has "
                  "no optimizer state, so Adam moments are reinitialised", flush=True)

    t0 = time.time(); run = []
    batches = distinct_recording_batches(corpus.window_to_recording, a.batch_size,
                                         a.steps - start, a.seed + start)
    for step0, idx in enumerate(batches):
        step = start + step0
        x, z = corpus.batch(idx)
        x = x.to(dev, non_blocking=True); z = z.to(dev, non_blocking=True)
        if a.augment:
            x = phase_surrogate(x)
        with torch.autocast("cuda", dtype=torch.float16):
            e = model(x)
        if a.teacher == "cka":
            loss = kernel_alignment_loss(e.float(), z)
        else:
            loss = relational_kl_loss(e.float(), z,
                                      student_temperature=a.student_temperature,
                                      teacher_temperature=a.teacher_temperature,
                                      teacher_kind=a.teacher)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        run.append(loss.item())
        if (step + 1) % 100 == 0:
            print(f"step {step+1}/{a.steps} loss {np.mean(run[-100:]):.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {(step+1)/(time.time()-t0):.2f} it/s",
                  flush=True)
        if (step + 1) % a.ckpt_every == 0 or step + 1 == a.steps:
            # the released files carry only state_dict, config, step and loss
            torch.save({"step": step + 1, "state_dict": model.state_dict(),
                        "config": config, "loss": float(np.mean(run[-100:])),
                        "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                        "scaler": scaler.state_dict()},
                       f"{a.out}/checkpoint_step{step+1}.pth")
            print(f"[ckpt] step {step+1}", flush=True)
    print(f"[done] {a.steps} steps in {(time.time()-t0)/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
