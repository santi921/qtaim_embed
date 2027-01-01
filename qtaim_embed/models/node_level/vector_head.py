"""Per-atom vector readout (atomic dipoles) for node-level models."""

import math

import torch
import torch.nn as nn


class AtomVectorHead(nn.Module):
    """mu[i, t] = sum_c g[t, c](s_i) * v[i, c] / sqrt(C).

    v (N, C, 3) are the equivariant encoder's vector channels and s (N, S) is an
    invariant per-atom state, so every output rotates with the positions and
    flips under inversion by construction. The gate g is a small MLP on s, which
    is how charge, spin and bonding information from the conv stack reach the
    vectors. Outputs are (N, n_targets, 3) in whatever units the loss scales to.
    """

    def __init__(self, state_size: int, n_channels: int, n_targets: int, hidden: int = 128):
        super().__init__()
        self.n_channels = n_channels
        self.n_targets = n_targets
        self.gate = nn.Sequential(
            nn.Linear(state_size, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_targets * n_channels),
        )

    def forward(self, state: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
        # full precision: under bf16 autocast the contraction would lose the small components
        with torch.autocast(device_type=state.device.type, enabled=False):
            dtype = self.gate[0].weight.dtype
            g = self.gate(state.to(dtype)).view(-1, self.n_targets, self.n_channels)
            return torch.einsum("ntc,ncx->ntx", g, vectors.to(dtype)) / math.sqrt(self.n_channels)
