#!/usr/bin/env python3
"""Load the released checkpoints and print what they are.

    python scripts/check_checkpoints.py [release/checkpoints]

Loads every .pth in the directory with fcpower.encoder.load_checkpoint, prints
the architecture, the parameter count and the training step, and runs one
forward pass on a random 450 x 200 window so a broken file fails here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fcpower.encoder import architecture, load_checkpoint, n_parameters  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "release" / "checkpoints"
    files = sorted(d.glob("*.pth"))
    if not files:
        sys.exit(f"no .pth under {d}")
    torch.manual_seed(0)
    x = torch.randn(2, 450, 200)
    for f in files:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        arch = architecture(ck["state_dict"], ck.get("config"))
        m = load_checkpoint(f)
        e = m(x)
        cfg = ck.get("config", {})
        print(f"{f.name}: step {ck.get('step')}, {n_parameters(m) / 1e6:.3f}M parameters, "
              f"{arch['width']}d {arch['depth']}L {arch['heads']}H ff{arch['ff_width']}, "
              f"teacher={cfg.get('teacher')} batch={cfg.get('batch_size')} lr={cfg.get('lr')}, "
              f"embedding {tuple(e.shape)}, size {f.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
