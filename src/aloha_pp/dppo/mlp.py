"""Residual MLP used as the critic trunk.

Source: https://github.com/irom-princeton/dppo
Commit: cc7234ad7ff39a8f32de3af903606723a16f0648
Path: model/common/mlp.py
License: MIT (see THIRD_PARTY_LICENSES).

The activation modules are new ``nn.Mish`` / ``nn.Identity`` instances.
DPPO keeps one shared ``ModuleDict`` entry. Mish and Identity have no
parameters, so the function is the same.
"""

from __future__ import annotations

import torch
from torch import nn


class TwoLayerPreActivationResNetLinear(nn.Module):
    """Pre-activation residual block. Two linear layers, then add the input."""

    def __init__(self, hidden_dim: int, *, use_layernorm: bool = False) -> None:
        super().__init__()
        self.l1 = nn.Linear(hidden_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.Mish()
        if use_layernorm:
            self.norm1 = nn.LayerNorm(hidden_dim, eps=1e-06)
            self.norm2 = nn.LayerNorm(hidden_dim, eps=1e-06)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        if hasattr(self, "norm1"):
            x = self.norm1(x)
        x = self.l1(self.act(x))
        if hasattr(self, "norm2"):
            x = self.norm2(x)
        x = self.l2(self.act(x))
        return x + residual


class ResidualMLP(nn.Module):
    """``dim_list`` is ``[in, hidden, ..., hidden, out]`` with an even hidden count.

    For ``[302, 256, 256, 256, 1]`` this is one input linear, one residual
    block (the two middle 256s), and one output linear. That is the critic
    width in the Can image config.
    """

    def __init__(self, dim_list: list[int], *, use_layernorm: bool = False) -> None:
        super().__init__()
        hidden_dim = int(dim_list[1])
        num_hidden_layers = len(dim_list) - 3
        if num_hidden_layers < 0 or num_hidden_layers % 2 != 0:
            raise ValueError(f"residual MLP wants an even hidden depth, got {dim_list}")
        layers: list[nn.Module] = [nn.Linear(int(dim_list[0]), hidden_dim)]
        for _ in range(1, num_hidden_layers, 2):
            layers.append(TwoLayerPreActivationResNetLinear(hidden_dim, use_layernorm=use_layernorm))
        layers.append(nn.Linear(hidden_dim, int(dim_list[-1])))
        layers.append(nn.Identity())
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x
