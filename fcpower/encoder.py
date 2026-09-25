"""F-BERT, the window encoder that is pretrained against the FC^alpha teacher.

Each volume of a (regions, T) window becomes one token, a linear projection of
the regional vector at that timepoint. A learned summary token is prepended
and read out after the Transformer blocks. Positions are fixed sinusoids, so
the same weights encode an 80-volume window or a whole 4800-volume recording.

Released checkpoints (release/README.md) are dicts with the keys
``state_dict``, ``config``, ``step`` and ``loss``; `load_checkpoint` rebuilds
the model from them.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def sinusoidal_positions(max_len: int, dim: int) -> Tensor:
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32)
                     * (-math.log(10000.0) / dim))
    table = torch.zeros(max_len, dim)
    table[:, 0::2] = torch.sin(pos * freq)
    table[:, 1::2] = torch.cos(pos * freq)
    return table.unsqueeze(0)


class WindowEncoder(nn.Module):
    """One token per volume, summary-token readout.

    F-BERT-1M: n_regions=450, width=128, depth=4, heads=4, ff_width=512.
    F-BERT-8M: n_regions=450, width=384, depth=8, heads=8, ff_width=512.
    """

    def __init__(self, n_regions: int = 450, width: int = 128, depth: int = 4,
                 heads: int = 4, ff_width: int = 512, max_len: int = 2048) -> None:
        super().__init__()
        self.n_regions = n_regions
        self.width = width
        self.token_proj = nn.Linear(n_regions, width)
        self.summary_token = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.normal_(self.summary_token, std=0.02)
        self.register_buffer("positions", sinusoidal_positions(max_len + 1, width),
                             persistent=False)
        block = nn.TransformerEncoderLayer(
            width, heads, ff_width, dropout=0.0,
            batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(block, depth, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(width)

    def forward(self, x: Tensor) -> Tensor:
        """(B, regions, T) -> (B, width): the summary token after the last block."""
        tokens = self.token_proj(x.transpose(1, 2))
        tokens = torch.cat([self.summary_token.expand(tokens.size(0), -1, -1), tokens], dim=1)
        if tokens.size(1) > self.positions.size(1):
            raise ValueError(f"{tokens.size(1) - 1} volumes exceed max_len "
                             f"{self.positions.size(1) - 1}; rebuild with a larger max_len")
        tokens = tokens + self.positions[:, : tokens.size(1)].to(tokens.dtype)
        return self.final_norm(self.blocks(tokens))[:, 0]


def architecture(state_dict, config=None) -> dict:
    """Constructor arguments implied by a state dict (heads from the config)."""
    config = config or {}
    proj = state_dict["token_proj.weight"]
    depth = 1 + max(int(k.split(".")[2]) for k in state_dict if k.startswith("blocks.layers."))
    return dict(n_regions=int(proj.shape[1]), width=int(proj.shape[0]), depth=depth,
                heads=int(config.get("heads", 4 if proj.shape[0] <= 128 else 8)),
                ff_width=int(state_dict["blocks.layers.0.linear1.weight"].shape[0]))


def load_checkpoint(path, device="cpu", max_len: int = 4800) -> WindowEncoder:
    """Rebuild a WindowEncoder from a released checkpoint, in eval mode.

    `max_len` is the longest sequence one forward pass accepts; the default
    covers a whole HCP-YA recording. It only sizes the position table.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    model = WindowEncoder(max_len=max_len, **architecture(sd, ck.get("config")))
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model.to(device)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
