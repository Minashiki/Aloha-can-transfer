"""One iteration of chunk transitions, from collection to PPO minibatches.

Storage is NumPy on CPU. Images stay ``uint8``. Chains, proprioception,
privileged state, frozen features, and log-probabilities are float32.
Rewards, values, advantages, and returns are float64 while GAE runs.
``minibatches`` copies one batch onto ``actor.device`` as float32.

The finalize order follows ``train_ppo_diffusion_img_agent.py``: one image
shift, values, old log-probabilities, reward scaling, then GAE. The λ chain
stops at a timeout and bootstraps the stored end-of-episode value. An
episode still running after the last step bootstraps ``set_after_last``.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import torch

from aloha_pp.dppo.augment import augment_rgb_uint8
from aloha_pp.dppo.gae import RunningRewardScaler, gae_advantages


def storage_breakdown(
    n_steps: int = 1875,
    n_envs: int = 8,
    *,
    image_hw: tuple[int, int] = (96, 96),
    n_obs_steps: int = 2,
    horizon: int = 16,
    action_dim: int = 8,
    chain_steps: int = 9,
    priv_dim: int = 30,
    feat_dim: int = 272,
    state_dim: int = 8,
    batch_size: int = 500,
    augmented_copy: bool = True,
) -> dict[str, int]:
    """Byte counts for one iteration. Images are ``uint8``; the rest match the buffer."""
    n = int(n_steps) * int(n_envs)
    height, width = image_hw
    per_camera = n * int(n_obs_steps) * int(height) * int(width) * 3
    images = per_camera * 2
    augmented = images if augmented_copy else 0
    chains = n * int(chain_steps) * int(horizon) * int(action_dim) * 4
    logprobs = n * (int(chain_steps) - 1) * int(horizon) * int(action_dim) * 4
    tcp = n * int(n_obs_steps) * 7 * 4
    grip = n * int(n_obs_steps) * 1 * 4
    priv = n * int(priv_dim) * 4
    feature = n * int(feat_dim) * 4
    # Step values, bootstrap values, advantages, returns: float64. Rewards too.
    scalar64 = n * 8
    scalars = scalar64 * 5
    shifts = n * 2 * 2 * 8  # two cameras, (x, y), int64
    cpu = images + augmented + chains + logprobs + tcp + grip + priv * 2 + feature * 2 + scalars + shifts
    # One minibatch of conditions on the train device. The full float image
    # tensor is not materialized.
    rgb = int(batch_size) * int(n_obs_steps) * 6 * int(height) * int(width) * 4
    state = int(batch_size) * int(n_obs_steps) * int(state_dim) * 4
    chain_pair = int(batch_size) * int(horizon) * int(action_dim) * 4 * 2
    old = int(batch_size) * int(horizon) * int(action_dim) * 4
    rows = int(batch_size) * (4 + 4 + 4 + int(priv_dim) * 4 + int(feat_dim) * 4 + 8 + 8)
    gpu_batch = rgb + state + chain_pair + old + rows
    return {
        "images_uint8": images,
        "augmented_uint8": augmented,
        "chains_f32": chains,
        "logprobs_f32": logprobs,
        "cpu_total": cpu,
        "gpu_minibatch": gpu_batch,
        "transitions": n,
    }


class RolloutBuffer:
    """``(n_steps, n_envs)`` chunk transitions for one PPO iteration."""

    def __init__(
        self,
        n_steps: int,
        n_envs: int,
        *,
        image_hw: tuple[int, int] = (96, 96),
        n_obs_steps: int = 2,
        horizon: int = 16,
        action_dim: int = 8,
        chain_steps: int = 9,
        priv_dim: int = 30,
        feat_dim: int = 272,
    ) -> None:
        self.n_steps = int(n_steps)
        self.n_envs = int(n_envs)
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self.n_obs_steps = int(n_obs_steps)
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.chain_steps = int(chain_steps)
        self.priv_dim = int(priv_dim)
        self.feat_dim = int(feat_dim)
        if self.n_steps < 1 or self.n_envs < 1:
            raise ValueError("n_steps and n_envs must be positive")
        if self.chain_steps < 2:
            raise ValueError("chain_steps includes the initial noise, so it is at least 2")
        height, width = self.image_hw
        t = self.n_obs_steps
        n = self.n_envs
        s = self.n_steps
        self.agentview = np.zeros((s, n, t, height, width, 3), dtype=np.uint8)
        self.wrist_cam_left = np.zeros((s, n, t, height, width, 3), dtype=np.uint8)
        self.tcp_pose = np.zeros((s, n, t, 7), dtype=np.float32)
        self.gripper_opening = np.zeros((s, n, t, 1), dtype=np.float32)
        self.chains = np.zeros((s, n, self.chain_steps, self.horizon, self.action_dim), dtype=np.float32)
        self.priv = np.zeros((s, n, self.priv_dim), dtype=np.float32)
        self.feature = np.zeros((s, n, self.feat_dim), dtype=np.float32)
        self.end_priv = np.zeros((s, n, self.priv_dim), dtype=np.float32)
        self.end_feature = np.zeros((s, n, self.feat_dim), dtype=np.float32)
        self.reward = np.zeros((s, n), dtype=np.float64)
        self.terminated = np.zeros((s, n), dtype=bool)
        self.truncated = np.zeros((s, n), dtype=bool)
        self.final_priv: np.ndarray | None = None
        self.final_feature: np.ndarray | None = None
        self.aug_agentview = self.agentview
        self.aug_wrist_cam_left = self.wrist_cam_left
        self.agent_shift: np.ndarray | None = None
        self.wrist_shift: np.ndarray | None = None
        self.values: np.ndarray | None = None
        self.bootstrap_values: np.ndarray | None = None
        self.last_values: np.ndarray | None = None
        self.logprobs: np.ndarray | None = None
        self.advantages: np.ndarray | None = None
        self.returns: np.ndarray | None = None
        self.scaled_reward: np.ndarray | None = None
        self.scaler: RunningRewardScaler | None = None
        self._actor = None
        self._device: torch.device | None = None
        self._cursor = 0
        self._finalized = False

    @property
    def denoising_steps(self) -> int:
        return self.chain_steps - 1

    @property
    def firsts(self) -> np.ndarray:
        """``(n_steps + 1, n_envs)``. Step 0 is 1. Step ``t + 1`` is whether step ``t`` ended."""
        first = np.zeros((self.n_steps + 1, self.n_envs), dtype=np.float64)
        first[0] = 1.0
        done = self.terminated | self.truncated
        filled = self._cursor if not self._finalized else self.n_steps
        if filled:
            first[1 : filled + 1] = done[:filled].astype(np.float64)
        return first

    def add(
        self,
        obs: dict,
        chain,
        priv,
        feature,
        reward,
        terminated,
        truncated,
        end_priv,
        end_feature,
    ) -> None:
        """Append one RL step for every environment.

        ``end_priv`` and ``end_feature`` are the privileged state and the
        frozen feature at the observation ``step`` returned, before any
        reset. Truncation bootstraps those arrays. A step that did not end
        still stores them; GAE does not read them.
        """
        if self._cursor >= self.n_steps:
            raise RuntimeError("rollout buffer is full")
        t = self._cursor
        self.agentview[t] = self._image(obs["agentview"], "agentview")
        self.wrist_cam_left[t] = self._image(obs["wrist_cam_left"], "wrist_cam_left")
        self.tcp_pose[t] = self._float(obs["tcp_pose"], (self.n_envs, self.n_obs_steps, 7), "tcp_pose")
        grip = self._grip(obs["gripper_opening"])
        self.gripper_opening[t] = grip
        self.chains[t] = self._float(
            chain,
            (self.n_envs, self.chain_steps, self.horizon, self.action_dim),
            "chain",
        )
        self.priv[t] = self._float(priv, (self.n_envs, self.priv_dim), "priv")
        self.feature[t] = self._float(feature, (self.n_envs, self.feat_dim), "feature")
        self.end_priv[t] = self._float(end_priv, (self.n_envs, self.priv_dim), "end_priv")
        self.end_feature[t] = self._float(end_feature, (self.n_envs, self.feat_dim), "end_feature")
        self.reward[t] = np.asarray(reward, dtype=np.float64).reshape(self.n_envs)
        self.terminated[t] = np.asarray(terminated, dtype=bool).reshape(self.n_envs)
        self.truncated[t] = np.asarray(truncated, dtype=bool).reshape(self.n_envs)
        self._cursor += 1
        self._finalized = False

    def set_after_last(self, priv, feature) -> None:
        """Privileged state and features after the last stored step, before any reset."""
        self.final_priv = self._float(priv, (self.n_envs, self.priv_dim), "final_priv").copy()
        self.final_feature = self._float(feature, (self.n_envs, self.feat_dim), "final_feature").copy()
        self._finalized = False

    def finalize(
        self,
        actor,
        critic,
        *,
        augment: bool = True,
        shift_pad: int = 4,
        generator: torch.Generator | None = None,
        reward_scale_running: bool = True,
        reward_scale_const: float = 1.0,
        scaler: RunningRewardScaler | None = None,
        gamma: float = 0.999,
        gae_lambda: float = 0.95,
        logprob_batch_size: int = 500,
        value_batch_size: int | None = None,
    ) -> None:
        """Augment once, then values, old log-probs, reward scaling, and GAE."""
        if self._cursor != self.n_steps:
            raise RuntimeError(f"buffer has {self._cursor} steps, expected {self.n_steps}")
        if self.final_priv is None or self.final_feature is None:
            raise RuntimeError("call set_after_last before finalize")
        self._actor = actor
        self._device = actor.device
        batch = int(logprob_batch_size)
        if batch < 1:
            raise ValueError("logprob_batch_size must be positive")
        value_batch = batch if value_batch_size is None else int(value_batch_size)
        self._augment(bool(augment), int(shift_pad), generator)
        self._compute_values(critic, value_batch)
        self._compute_logprobs(actor, batch)
        scaled = self._scale_rewards(reward_scale_running, float(reward_scale_const), scaler)
        self.advantages, self.returns = gae_advantages(
            scaled,
            self.values,
            self.terminated,
            self.truncated,
            self.bootstrap_values,
            gamma=float(gamma),
            lam=float(gae_lambda),
            last_value=self.last_values,
        )
        self.scaled_reward = scaled
        self._finalized = True

    def minibatches(
        self,
        batch_size: int,
        generator: torch.Generator | None = None,
    ) -> Iterator[dict]:
        """One epoch. Each row is one transition and one denoising step.

        The permutation drops a short tail. ``num_batch = max(1, N*K // batch_size)``.
        When ``N*K`` is smaller than ``batch_size``, the single batch holds every row.
        """
        if not self._finalized or self._actor is None or self._device is None:
            raise RuntimeError("call finalize before minibatches")
        batch_size = int(batch_size)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        n = self.n_steps * self.n_envs
        k = self.denoising_steps
        total = n * k
        num_batch = max(1, total // batch_size)
        if generator is None:
            perm = torch.randperm(total)
        else:
            perm = torch.randperm(total, generator=generator)
        flat_chain = self.chains.reshape(n, self.chain_steps, self.horizon, self.action_dim)
        flat_logp = self.logprobs.reshape(n, k, self.horizon, self.action_dim)
        flat_adv = self.advantages.reshape(n)
        flat_ret = self.returns.reshape(n)
        flat_val = self.values.reshape(n)
        flat_priv = self.priv.reshape(n, self.priv_dim)
        flat_feat = self.feature.reshape(n, self.feat_dim)
        device = self._device
        for batch in range(num_batch):
            start = batch * batch_size
            chosen = perm[start : start + batch_size]
            trans, den = torch.unravel_index(chosen, (n, k))
            ti = trans.numpy()
            di = den.numpy()
            yield {
                "cond": self._actor._cond(self._obs_at(ti)),
                "chains_prev": self._f32(flat_chain[ti, di], device),
                "chains_next": self._f32(flat_chain[ti, di + 1], device),
                "denoising_index": den.to(device=device, dtype=torch.long),
                "transition_index": trans.to(device=device, dtype=torch.long),
                "old_logp": self._f32(flat_logp[ti, di], device),
                "advantages": self._f32(flat_adv[ti], device),
                "returns": self._f32(flat_ret[ti], device),
                "old_values": self._f32(flat_val[ti], device),
                "privileged": self._f32(flat_priv[ti], device),
                "feature": self._f32(flat_feat[ti], device),
            }

    def _augment(self, enabled: bool, pad: int, generator: torch.Generator | None) -> None:
        if not enabled:
            self.aug_agentview = self.agentview
            self.aug_wrist_cam_left = self.wrist_cam_left
            self.agent_shift = None
            self.wrist_shift = None
            return
        n = self.n_steps * self.n_envs
        agent = self.agentview.reshape(n, *self.agentview.shape[2:])
        wrist = self.wrist_cam_left.reshape(n, *self.wrist_cam_left.shape[2:])
        aug_agent, aug_wrist, agent_shift, wrist_shift = augment_rgb_uint8(
            agent, wrist, pad=pad, generator=generator
        )
        self.aug_agentview = np.ascontiguousarray(aug_agent.reshape(self.agentview.shape))
        self.aug_wrist_cam_left = np.ascontiguousarray(aug_wrist.reshape(self.wrist_cam_left.shape))
        self.agent_shift = agent_shift.reshape(self.n_steps, self.n_envs, 2)
        self.wrist_shift = wrist_shift.reshape(self.n_steps, self.n_envs, 2)

    def _compute_values(self, critic, batch: int) -> None:
        n = self.n_steps * self.n_envs
        values = self._critic_rows(self.priv.reshape(n, self.priv_dim), self.feature.reshape(n, self.feat_dim), critic, batch)
        self.values = values.reshape(self.n_steps, self.n_envs)
        mask = (self.truncated & ~self.terminated).reshape(n)
        bootstrap = np.zeros(n, dtype=np.float64)
        if bool(mask.any()):
            end_priv = self.end_priv.reshape(n, self.priv_dim)[mask]
            end_feat = self.end_feature.reshape(n, self.feat_dim)[mask]
            bootstrap[mask] = self._critic_rows(end_priv, end_feat, critic, batch)
        self.bootstrap_values = bootstrap.reshape(self.n_steps, self.n_envs)
        self.last_values = self._critic_rows(self.final_priv, self.final_feature, critic, batch)

    def _compute_logprobs(self, actor, batch: int) -> None:
        n = self.n_steps * self.n_envs
        k = self.denoising_steps
        device = self._device
        logps = np.zeros((n, k, self.horizon, self.action_dim), dtype=np.float32)
        flat_chain = self.chains.reshape(n, self.chain_steps, self.horizon, self.action_dim)
        with torch.no_grad():
            for step in range(k):
                for start in range(0, n, batch):
                    sl = slice(start, min(n, start + batch))
                    cond = actor._cond(self._obs_at(np.arange(sl.start, sl.stop)))
                    step_index = torch.full((sl.stop - sl.start,), step, device=device, dtype=torch.long)
                    prev = torch.as_tensor(flat_chain[sl, step], dtype=torch.float32, device=device)
                    nxt = torch.as_tensor(flat_chain[sl, step + 1], dtype=torch.float32, device=device)
                    logp, _std, _mean = actor.log_prob(cond, prev, nxt, step_index)
                    logps[sl, step] = logp.detach().float().cpu().numpy()
        self.logprobs = logps.reshape(self.n_steps, self.n_envs, k, self.horizon, self.action_dim)

    def _scale_rewards(
        self,
        enabled: bool,
        const: float,
        scaler: RunningRewardScaler | None,
    ) -> np.ndarray:
        reward = np.array(self.reward, dtype=np.float64, copy=True)
        if enabled:
            if scaler is None:
                scaler = RunningRewardScaler(self.n_envs)
            self.scaler = scaler
            scaled = np.asarray(scaler(reward.T, self.firsts[:-1].T), dtype=np.float64).T
        else:
            self.scaler = scaler
            scaled = reward
        return scaled * const

    def _critic_rows(self, priv: np.ndarray, feature: np.ndarray, critic, batch: int) -> np.ndarray:
        out = np.zeros(priv.shape[0], dtype=np.float64)
        device = self._device
        with torch.no_grad():
            for start in range(0, priv.shape[0], batch):
                sl = slice(start, min(priv.shape[0], start + batch))
                privileged = torch.as_tensor(priv[sl], dtype=torch.float32, device=device)
                feat = torch.as_tensor(feature[sl], dtype=torch.float32, device=device)
                out[sl] = critic(privileged, feat).detach().float().reshape(-1).cpu().numpy()
        return out

    def _obs_at(self, flat_index: np.ndarray) -> dict:
        n = self.n_steps * self.n_envs
        tail_view = self.aug_agentview.shape[2:]
        tail_tcp = self.tcp_pose.shape[2:]
        return {
            "agentview": self.aug_agentview.reshape(n, *tail_view)[flat_index],
            "wrist_cam_left": self.aug_wrist_cam_left.reshape(n, *tail_view)[flat_index],
            "tcp_pose": self.tcp_pose.reshape(n, *tail_tcp)[flat_index],
            "gripper_opening": self.gripper_opening.reshape(n, *self.gripper_opening.shape[2:])[flat_index],
        }

    def _image(self, value, name: str) -> np.ndarray:
        array = self._as_numpy(value)
        if array.dtype != np.uint8:
            raise TypeError(f"{name} must be uint8, got {array.dtype}")
        expected = (self.n_envs, self.n_obs_steps, self.image_hw[0], self.image_hw[1], 3)
        if array.shape != expected:
            raise ValueError(f"{name} shape {array.shape} != {expected}")
        return array

    def _grip(self, value) -> np.ndarray:
        array = np.asarray(self._as_numpy(value), dtype=np.float32)
        expected = (self.n_envs, self.n_obs_steps, 1)
        if array.shape == (self.n_envs, self.n_obs_steps):
            array = array.reshape(expected)
        if array.shape != expected:
            raise ValueError(f"gripper_opening shape {array.shape} != {expected}")
        return array

    def _float(self, value, shape: tuple[int, ...], name: str) -> np.ndarray:
        array = np.asarray(self._as_numpy(value), dtype=np.float32)
        if array.shape != shape:
            raise ValueError(f"{name} shape {array.shape} != {shape}")
        return array

    @staticmethod
    def _as_numpy(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return value

    @staticmethod
    def _f32(value, device: torch.device) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(value), dtype=torch.float32, device=device)
