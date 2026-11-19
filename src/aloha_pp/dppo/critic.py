"""Value function on the privileged state and the frozen BC feature.

Source of the MLP: https://github.com/irom-princeton/dppo
Commit: cc7234ad7ff39a8f32de3af903606723a16f0648
Paths: model/common/critic.py (CriticObs), model/common/mlp.py (ResidualMLP)
License: MIT (see THIRD_PARTY_LICENSES).

DPPO's Can image critic is a ViT plus this MLP. This critic has no image
encoder. The feature vector is detached, so its graph cannot reach the
frozen BC network or ``actor_ft``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from aloha_pp.dppo.mlp import ResidualMLP
from aloha_pp.rl.spec import PRIVILEGED_FIELDS, pack_privileged, privileged_dim


def _field_row(value, index: int, batch: int, width: int) -> np.ndarray:
    """One environment's current privileged field, shape ``(width,)``."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value, dtype=np.float32)
    if array.shape == (width,):
        if batch != 1:
            raise ValueError(f"privileged row {array.shape} does not match batch {batch}")
        return array.copy()
    if array.ndim >= 1 and array.shape[0] == batch:
        row = np.asarray(array[index], dtype=np.float32)
    elif batch == 1:
        row = array
    else:
        raise ValueError(f"privileged field shape {array.shape} does not match batch {batch}")
    if row.shape == (width,):
        return np.asarray(row, dtype=np.float32).reshape(width)
    if row.ndim >= 1 and row.shape[-1] == width:
        # History is stored oldest-first. The value uses the latest frame.
        return np.asarray(row.reshape(-1, width)[-1], dtype=np.float32).copy()
    raise ValueError(f"privileged field shape {array.shape} cannot be packed to width {width}")


def _pack_privileged_batch(obs: dict, privileged: dict, batch: int) -> np.ndarray:
    rows = []
    for index in range(batch):
        one: dict = {}
        for name, width in PRIVILEGED_FIELDS:
            if name in privileged:
                source = privileged[name]
            elif name in obs:
                source = obs[name]
            else:
                continue
            one[name] = _field_row(source, index, batch, width)
        rows.append(pack_privileged(one, {}))
    return np.stack(rows, axis=0)


def _as_privileged(obs: dict, privileged, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    width = privileged_dim()
    if isinstance(privileged, dict):
        packed = _pack_privileged_batch(obs, privileged, batch)
        tensor = torch.as_tensor(packed, dtype=dtype, device=device)
    elif isinstance(privileged, torch.Tensor):
        tensor = privileged.detach().to(dtype=dtype, device=device)
    else:
        tensor = torch.as_tensor(np.asarray(privileged), dtype=dtype, device=device)
    if tuple(tensor.shape) == (width,) and batch == 1:
        tensor = tensor.reshape(1, width)
    if tuple(tensor.shape) != (batch, width):
        raise ValueError(f"privileged shape {tuple(tensor.shape)} != {(batch, width)}")
    return tensor


@torch.no_grad()
def critic_inputs(actor, obs: dict, privileged) -> tuple[torch.Tensor, torch.Tensor]:
    """Privileged vector and frozen BC features for ``PrivilegedCritic``.

    ``actor`` is a ``DPPOActor``. The feature is ``actor.bc.encode_actor_obs``
    and has no graph, so neither ``actor_ft`` nor the base network receives
    critic gradients through it. ``privileged`` is a packed ``(30,)`` or
    ``(B, 30)`` vector, or a dict of raw fields. A dict is packed with
    ``pack_privileged``; a time axis uses the latest frame.

    Returns ``(privileged, feature)`` with shapes ``(B, 30)`` and ``(B, F)``.
    """
    bc = getattr(actor, "bc", None)
    if bc is None or not hasattr(bc, "encode_actor_obs"):
        raise TypeError("critic_inputs expects a DPPOActor; features come from actor.bc")
    feature = bc.encode_actor_obs(obs).detach()
    batch = int(feature.shape[0])
    packed = _as_privileged(obs, privileged, batch, feature.device, feature.dtype)
    return packed, feature


class PrivilegedCritic(nn.Module):
    def __init__(self, priv_dim: int, feat_dim: int, hidden: tuple[int, ...] = (256, 256, 256)) -> None:
        super().__init__()
        self.priv_dim = int(priv_dim)
        self.feat_dim = int(feat_dim)
        dims = [self.priv_dim + self.feat_dim, *[int(h) for h in hidden], 1]
        self.mlp = ResidualMLP(dims, use_layernorm=False)

    def forward(self, privileged: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        if privileged.shape[-1] != self.priv_dim:
            raise ValueError(f"privileged width {privileged.shape[-1]} != {self.priv_dim}")
        if feature.shape[-1] != self.feat_dim:
            raise ValueError(f"feature width {feature.shape[-1]} != {self.feat_dim}")
        if privileged.shape[0] != feature.shape[0]:
            raise ValueError("privileged and feature batch sizes differ")
        # detach: the feature is an input, not a path for critic gradients.
        fused = torch.cat([privileged, feature.detach()], dim=-1)
        return self.mlp(fused).squeeze(-1)
