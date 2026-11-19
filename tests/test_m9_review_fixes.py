"""Checks requested by the M9a–c recheck: scaler restore, DDIM, per-row ratio.

The DDIM check writes the cosine schedule and the DDIM update itself.
It does not call ``ddim_indices``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from aloha_pp.dppo.actor import DPPOActor
from aloha_pp.dppo.buffer import RolloutBuffer
from aloha_pp.dppo.chain import distribution_at
from aloha_pp.dppo.critic import PrivilegedCritic
from aloha_pp.dppo.gae import RunningRewardScaler
from aloha_pp.dppo.ppo import _reduced_logp, ppo_surrogate
from aloha_pp.policy.checkpoint import policy_from_config
from aloha_pp.policy.diffusion import DiffusionModel
from aloha_pp.policy.normalizer import LimitNormalizer

_COSINE_S = 0.008
_DENOISING_STEPS = 100
_DDIM_STEPS = 8
_CLIP = 1.0
_ETA = 1.0
_EPSILON = 1.25


class _ConstantEpsilon(nn.Module):
    """Predicts the same ε for every x, t, and condition."""

    def __init__(self, epsilon: float) -> None:
        super().__init__()
        self.epsilon = float(epsilon)

    def forward(self, x: torch.Tensor, time: torch.Tensor, cond: dict | None = None, **kwargs) -> torch.Tensor:
        del time, cond, kwargs
        return torch.full_like(x, self.epsilon)


def _hand_cosine_alpha_bar(denoising_steps: int) -> torch.Tensor:
    """ᾱ from the cosine schedule (s = 0.008, β clipped to 0.999), then a float32 cumprod."""
    steps = int(denoising_steps) + 1
    x = np.linspace(0, steps, steps)
    alpha_bar = np.cos(((x / steps) + _COSINE_S) / (1.0 + _COSINE_S) * np.pi * 0.5) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]
    betas = 1.0 - (alpha_bar[1:] / alpha_bar[:-1])
    betas = np.clip(betas, a_min=0.0, a_max=0.999)
    betas_t = torch.tensor(betas, dtype=torch.float32)
    return torch.cumprod(1.0 - betas_t, dim=0)


def _hand_ddim_tables(alpha_bar: torch.Tensor, ddim_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """α and α_prev for 8 leading steps, flipped so index 0 is the noisiest.

    ``step_ratio = denoising_steps // ddim_steps``. α_prev is ᾱ with a leading 1,
    so the last denoising step has α_prev = 1. ``ddim_indices`` is not called.
    """
    denoising_steps = int(alpha_bar.shape[0])
    step_ratio = denoising_steps // int(ddim_steps)
    t = torch.arange(0, int(ddim_steps)) * step_ratio
    alphas = alpha_bar[t]
    alpha_prev = torch.cat([alpha_bar.new_tensor([1.0]), alpha_bar[t[:-1]]])
    return torch.flip(alphas, [0]), torch.flip(alpha_prev, [0])


def _take(table: torch.Tensor, index: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    gathered = table.gather(0, index.long())
    return gathered.reshape(index.shape[0], *([1] * (like.ndim - 1)))


def _hand_mu_sigma(
    x: torch.Tensor,
    step_index: torch.Tensor,
    epsilon: float,
    *,
    recompute_eps: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DDIM μ and σ at η = 1. x̂₀ is clipped to ±1; ε is recomputed when asked."""
    alphas, alpha_prev = _hand_ddim_tables(_hand_cosine_alpha_bar(_DENOISING_STEPS), _DDIM_STEPS)
    alpha = _take(alphas, step_index, x)
    prev = _take(alpha_prev, step_index, x)
    eps = torch.full_like(x, float(epsilon))
    sqrt_alpha = alpha.sqrt()
    sqrt_one_minus = (1.0 - alpha).sqrt()
    x_recon = (x - sqrt_one_minus * eps) / sqrt_alpha
    raw = x_recon
    x_recon = x_recon.clamp(-_CLIP, _CLIP)
    if recompute_eps:
        eps = (x - sqrt_alpha * x_recon) / sqrt_one_minus
    ratio = ((1.0 - prev) / (1.0 - alpha)) * (1.0 - alpha / prev)
    sigma = _ETA * ratio.clamp(min=0).sqrt()
    sigma = sigma.clamp(min=1e-10)
    direction = (1.0 - prev - sigma.square()).clamp(min=0).sqrt()
    mu = prev.sqrt() * x_recon + direction * eps
    return mu, sigma, raw


def measure_r2() -> tuple[float, float]:
    """Max |μ| and |σ| gaps between ``distribution_at`` and the hand formula."""
    actor = DiffusionModel(
        _ConstantEpsilon(_EPSILON),
        horizon_steps=16,
        action_dim=8,
        denoising_steps=_DENOISING_STEPS,
        ddim_steps=_DDIM_STEPS,
        denoised_clip_value=_CLIP,
    )
    generator = torch.Generator().manual_seed(11)
    x_prev = torch.randn(8, 16, 8, generator=generator)
    step_index = torch.arange(_DDIM_STEPS)
    mu, sigma = distribution_at(actor, x_prev, step_index, {}, eta=_ETA)
    hand_mu, hand_sigma, raw = _hand_mu_sigma(x_prev, step_index, _EPSILON, recompute_eps=True)
    bare_mu, _, _ = _hand_mu_sigma(x_prev, step_index, _EPSILON, recompute_eps=False)
    assert step_index.tolist() == list(range(_DDIM_STEPS))
    assert bool((raw.abs() > _CLIP).any())
    assert not torch.allclose(hand_mu, bare_mu)
    mu_gap = float((mu - hand_mu).abs().max())
    sigma_gap = float((sigma - hand_sigma).abs().max())
    return mu_gap, sigma_gap


def test_r1_load_state_dict_restores_gamma_cliprew_epsilon() -> None:
    source = RunningRewardScaler(num_envs=2, cliprew=4.0, gamma=0.5, epsilon=1e-3)
    reward = np.array([[1.0, -2.0], [0.25, 3.0]], dtype=np.float64)
    first = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    source(reward, first)
    state = source.state_dict()
    restored = RunningRewardScaler(num_envs=2)
    restored.load_state_dict(state)
    assert restored.gamma == source.gamma == 0.5
    assert restored.cliprew == source.cliprew == 4.0
    assert restored.epsilon == source.epsilon == 1e-3
    np.testing.assert_array_equal(restored.ret, source.ret)
    np.testing.assert_array_equal(restored.ret_rms.mean, source.ret_rms.mean)
    np.testing.assert_array_equal(restored.ret_rms.var, source.ret_rms.var)
    assert restored.ret_rms.count == source.ret_rms.count

    nxt_reward = np.array([[0.5, 8.0], [-3.0, 1.5]], dtype=np.float64)
    nxt_first = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    other = RunningRewardScaler(num_envs=2, cliprew=99.0, gamma=0.1, epsilon=1.0)
    other.load_state_dict(state)
    np.testing.assert_array_equal(restored(nxt_reward, nxt_first), other(nxt_reward, nxt_first))

    stale = RunningRewardScaler(num_envs=2)
    stale.ret_rms.mean = np.array(state["mean"], dtype=np.float64)
    stale.ret_rms.var = np.array(state["var"], dtype=np.float64)
    stale.ret_rms.count = float(state["count"])
    stale.ret = np.array(state["ret"], dtype=np.float64)
    fresh = RunningRewardScaler(num_envs=2, cliprew=4.0, gamma=0.5, epsilon=1e-3)
    fresh.load_state_dict(state)
    assert not np.array_equal(fresh(nxt_reward, nxt_first), stale(nxt_reward, nxt_first))


def test_r2_ddim_mean_and_sigma_match_the_hand_formula() -> None:
    mu_gap, sigma_gap = measure_r2()
    assert mu_gap < 1e-6
    assert sigma_gap < 1e-6


def _small_cfg() -> dict:
    return {
        "n_obs_steps": 2,
        "pred_horizon": 16,
        "exec_horizon": 8,
        "action_dim": 8,
        "state_dim": 8,
        "image_size": 32,
        "denoising_steps": 100,
        "ddim_steps": 8,
        "denoised_clip": 1.0,
        "ema_decay": 0.995,
        "augment": True,
        "shift_pad": 4,
        "vit": {"depth": 1, "embed_dim": 32, "num_heads": 4, "embed_norm": 0},
        "unet": {
            "diffusion_step_embed_dim": 16,
            "dim": 32,
            "dim_mults": [1, 2],
            "kernel_size": 5,
            "n_groups": 8,
            "cond_predict_scale": True,
            "spatial_emb": 32,
            "smaller_encoder": True,
            "dropout": 0.0,
        },
    }


def _actor():
    rng = np.random.default_rng(0)
    action = LimitNormalizer().fit(rng.normal(size=(8, 8)).astype(np.float32))
    state = LimitNormalizer().fit(rng.normal(size=(8, 8)).astype(np.float32))
    policy = policy_from_config(_small_cfg(), action, state)
    cfg = {
        "ft_denoising_steps": int(policy.ddim_steps),
        "eta": 1.0,
        "min_sampling_denoising_std": 0.1,
        "min_logprob_denoising_std": 0.1,
        "randn_clip_value": 3.0,
    }
    return DPPOActor(policy, cfg), policy


def _blank_obs(n_envs: int, image: int = 32) -> dict:
    tcp = np.zeros((n_envs, 2, 7), dtype=np.float32)
    tcp[..., 3] = 1.0
    return {
        "agentview": np.zeros((n_envs, 2, image, image, 3), dtype=np.uint8),
        "wrist_cam_left": np.zeros((n_envs, 2, image, image, 3), dtype=np.uint8),
        "tcp_pose": tcp,
        "gripper_opening": np.full((n_envs, 2, 1), 0.02, dtype=np.float32),
    }


def _can(**overrides):
    kwargs = dict(
        reward_horizon=8,
        ft_denoising_steps=8,
        gamma_denoising=0.99,
        clip_ploss_coef=0.01,
        clip_ploss_coef_base=0.001,
        clip_ploss_coef_rate=3.0,
        norm_adv=True,
        clip_advantage_lower_quantile=0.0,
        clip_advantage_upper_quantile=1.0,
        clip_vloss_coef=None,
        vf_coef=0.5,
    )
    kwargs.update(overrides)
    return kwargs


def measure_r3() -> tuple[float, float, int]:
    """Max |ratio − 1| over rows, max clipfrac, and how many minibatches were seen."""
    actor, policy = _actor()
    feat_dim = int(policy.actor_feature_dim())
    critic = PrivilegedCritic(30, feat_dim)
    n_steps, n_envs = 2, 2
    buf = RolloutBuffer(n_steps, n_envs, image_hw=(32, 32), feat_dim=feat_dim)
    rng = np.random.default_rng(4)
    for _t in range(n_steps):
        obs = _blank_obs(n_envs)
        obs["agentview"] = rng.integers(0, 256, size=obs["agentview"].shape, dtype=np.uint8)
        obs["wrist_cam_left"] = rng.integers(0, 256, size=obs["wrist_cam_left"].shape, dtype=np.uint8)
        chain = rng.normal(size=(n_envs, 9, 16, 8)).astype(np.float32)
        priv = rng.normal(size=(n_envs, 30)).astype(np.float32)
        feat = rng.normal(size=(n_envs, feat_dim)).astype(np.float32)
        buf.add(
            obs,
            chain,
            priv,
            feat,
            np.zeros(n_envs),
            np.zeros(n_envs, dtype=bool),
            np.zeros(n_envs, dtype=bool),
            priv,
            feat,
        )
    buf.set_after_last(
        rng.normal(size=(n_envs, 30)).astype(np.float32),
        rng.normal(size=(n_envs, feat_dim)).astype(np.float32),
    )
    generator = torch.Generator().manual_seed(7)
    buf.finalize(actor, critic, augment=True, generator=generator, logprob_batch_size=4)
    batches = list(buf.minibatches(10, torch.Generator().manual_seed(8)))
    assert len(batches) >= 3
    max_gap = 0.0
    max_clipfrac = 0.0
    for batch in batches:
        new_logp, _std, _mean = actor.log_prob(
            batch["cond"],
            batch["chains_prev"],
            batch["chains_next"],
            batch["denoising_index"],
        )
        new_mean = _reduced_logp(new_logp, 8)
        old_mean = _reduced_logp(batch["old_logp"], 8)
        ratio = (new_mean - old_mean).exp()
        assert ratio.shape == (new_logp.shape[0],)
        max_gap = max(max_gap, float((ratio - 1.0).detach().abs().max()))
        out = ppo_surrogate(
            new_logp,
            batch["old_logp"],
            batch["advantages"],
            batch["returns"],
            batch["old_values"],
            batch["old_values"],
            batch["denoising_index"],
            **_can(),
        )
        max_clipfrac = max(max_clipfrac, float(out["clipfrac"]))
    return max_gap, max_clipfrac, len(batches)


def test_r3_per_row_ratio_is_one_across_minibatches() -> None:
    max_gap, max_clipfrac, n_batches = measure_r3()
    assert n_batches >= 3
    assert max_gap < 1e-5
    assert max_clipfrac == 0.0
