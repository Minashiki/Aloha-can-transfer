"""The finalize timer must not keep a rollout buffer alive."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import torch
from torch import nn

from aloha_pp.dppo.buffer import RolloutBuffer
from aloha_pp.dppo.trainer import _timed_finalize


class _Actor:
    device = torch.device("cpu")

    def _cond(self, obs: dict) -> dict:
        return obs

    def log_prob(self, cond, x_prev, x_next, step_index):
        return torch.zeros_like(x_prev), x_prev, x_prev


class _Critic(nn.Module):
    def forward(self, privileged: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        return privileged[:, 0]


def _buffer() -> RolloutBuffer:
    buf = RolloutBuffer(
        1,
        1,
        image_hw=(8, 8),
        n_obs_steps=2,
        horizon=4,
        action_dim=2,
        chain_steps=2,
        priv_dim=4,
        feat_dim=2,
    )
    obs = {
        "agentview": np.zeros((1, 2, 8, 8, 3), dtype=np.uint8),
        "wrist_cam_left": np.zeros((1, 2, 8, 8, 3), dtype=np.uint8),
        "tcp_pose": np.zeros((1, 2, 7), dtype=np.float32),
        "gripper_opening": np.zeros((1, 2, 1), dtype=np.float32),
    }
    chain = np.zeros((1, 2, 4, 2), dtype=np.float32)
    priv = np.zeros((1, 4), dtype=np.float32)
    feat = np.zeros((1, 2), dtype=np.float32)
    buf.add(
        obs,
        chain,
        priv,
        feat,
        np.zeros(1),
        np.zeros(1, dtype=bool),
        np.zeros(1, dtype=bool),
        priv,
        feat,
    )
    buf.set_after_last(priv, feat)
    return buf


def test_timed_finalize_drops_bound_methods_and_releases_buffer() -> None:
    buf = _buffer()
    times = _timed_finalize(
        buf,
        _Actor(),
        _Critic(),
        torch.device("cpu"),
        augment=False,
        reward_scale_running=False,
        logprob_batch_size=1,
    )
    assert set(times) == {"augment_s", "value_s", "logprob_s", "finalize_s"}
    assert all(float(value) >= 0.0 for value in times.values())
    for name in ("_augment", "_compute_values", "_compute_logprobs"):
        assert name not in buf.__dict__
    assert buf._augment.__func__ is RolloutBuffer._augment
    assert buf._compute_values.__func__ is RolloutBuffer._compute_values
    assert buf._compute_logprobs.__func__ is RolloutBuffer._compute_logprobs
    ref = weakref.ref(buf)
    enabled = gc.isenabled()
    gc.disable()
    try:
        del buf
        assert ref() is None
    finally:
        if enabled:
            gc.enable()
