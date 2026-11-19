"""DPPO actor: eta 0 matches M6, Gaussian log-prob, chain, grads, privileged fields."""

from __future__ import annotations

import math

import numpy as np
import torch

from aloha_pp.dppo import DPPOActor, Eta0Policy
from aloha_pp.policy.checkpoint import policy_from_config
from aloha_pp.policy.normalizer import LimitNormalizer
from aloha_pp.rl.spec import ACTOR_FORBIDDEN_FIELDS


def _small_cfg() -> dict:
    # ddim_steps 8 and a 100-step table match M6, so the chain is (B, 9, 16, 8)
    # and both std-floor regimes show up. The network stays the M7 test size.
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


def _actor_cfg(policy) -> dict:
    return {
        "ft_denoising_steps": int(policy.ddim_steps),
        "eta": 1.0,
        "min_sampling_denoising_std": 0.1,
        "min_logprob_denoising_std": 0.1,
        "randn_clip_value": 3.0,
    }


def _policy():
    rng = np.random.default_rng(0)
    action = LimitNormalizer().fit(rng.normal(size=(8, 8)).astype(np.float32))
    state = LimitNormalizer().fit(rng.normal(size=(8, 8)).astype(np.float32))
    return policy_from_config(_small_cfg(), action, state)


def _obs(batch: int = 2, image: int = 32, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    tcp = rng.normal(size=(batch, 2, 7)).astype(np.float32)
    tcp[..., 3] = 1.0
    tcp[..., 4:] = 0.0
    return {
        "agentview": rng.integers(0, 256, size=(batch, 2, image, image, 3), dtype=np.uint8),
        "wrist_cam_left": rng.integers(0, 256, size=(batch, 2, image, image, 3), dtype=np.uint8),
        "tcp_pose": tcp,
        "gripper_opening": np.full((batch, 2, 1), 0.02, dtype=np.float32),
    }


def _dirty(obs: dict) -> dict:
    dirty = dict(obs)
    batch, steps = obs["tcp_pose"].shape[:2]
    dirty["can_pose"] = np.full((batch, steps, 7), 9.0, np.float32)
    dirty["can_linvel"] = np.full((batch, steps, 3), -4.0, np.float32)
    dirty["q"] = np.full((batch, steps, 6), 3.0, np.float32)
    dirty["qvel"] = np.full((batch, steps, 6), -2.0, np.float32)
    return dirty


def _actor():
    policy = _policy()
    return DPPOActor(policy, _actor_cfg(policy)), policy


def _hand_log_prob(value: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Closed form of an independent Gaussian log-density, element by element."""
    var = std.square()
    return -((value - mean).square()) / (2.0 * var) - std.log() - math.log(math.sqrt(2.0 * math.pi))


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def test_eta0_matches_m6_sample() -> None:
    actor, policy = _actor()
    assert actor.actor_ft is not policy.ema
    assert all(not p.requires_grad for p in policy.parameters())
    assert all(p.requires_grad for p in actor.actor_ft.parameters())
    assert not policy.training
    assert not actor.actor_ft.training
    for left, right in zip(actor.actor_ft.parameters(), policy.ema.parameters()):
        assert torch.equal(left, right)
        assert left.data_ptr() != right.data_ptr()
    actor.train()
    assert not policy.training
    assert not actor.actor_ft.training
    obs = _obs()
    noise = torch.randn(2, 16, 8)
    via_actor = actor.sample_eta0(obs, noise.clone())
    via_bc = policy.sample(obs, noise.clone())
    via_wrap = Eta0Policy(actor).sample(obs, noise.clone())
    assert torch.equal(via_actor, via_bc)
    assert torch.equal(via_wrap, via_bc)


def test_log_prob_matches_hand_gaussian_and_std_floor() -> None:
    actor, policy = _actor()
    obs = _obs()
    cond = actor._cond(obs)
    x_prev = torch.randn(2, 16, 8)
    x_next = x_prev + 0.5
    saw_below = False
    saw_above = False
    with torch.no_grad():
        for index in range(int(policy.ddim_steps)):
            step = torch.full((2,), index, dtype=torch.long)
            mu, sigma = actor.mean_at(cond, x_prev, step)
            logp, std, mu_scored = actor.log_prob(cond, x_prev, x_next, step)
            assert logp.shape == (2, 16, 8)
            assert torch.equal(mu, mu_scored)
            hand = _hand_log_prob(x_next, mu, std)
            assert torch.equal(logp, hand)
            if bool(torch.all(sigma < 0.1)):
                saw_below = True
                assert torch.equal(std, torch.full_like(std, 0.1))
                raw = _hand_log_prob(x_next, mu, sigma)
                assert not torch.allclose(logp, raw, rtol=1e-4, atol=1e-4)
            elif bool(torch.all(sigma > 0.1)):
                saw_above = True
                assert torch.equal(std, sigma)
                floored = _hand_log_prob(x_next, mu, torch.full_like(sigma, 0.1))
                assert not torch.allclose(logp, floored, rtol=1e-4, atol=1e-4)
    last = torch.full((2,), int(policy.ddim_steps) - 1, dtype=torch.long)
    with torch.no_grad():
        _mu, last_sigma = actor.mean_at(cond, x_prev, last)
        _logp, last_std, _mu2 = actor.log_prob(cond, x_prev, x_next, last)
    assert torch.all(last_sigma < 0.1)
    assert torch.equal(last_std, torch.full_like(last_std, 0.1))
    assert saw_below
    assert saw_above


def test_stochastic_chain_is_reproducible_and_finite() -> None:
    actor, policy = _actor()
    obs = _obs(seed=1)
    action_a, chain_a = actor.sample_train(obs, generator=_generator(5))
    action_b, chain_b = actor.sample_train(obs, generator=_generator(5))
    steps = int(policy.ddim_steps)
    assert chain_a.shape == (2, steps + 1, 16, 8)
    assert action_a.shape == (2, 16, 8)
    assert torch.equal(chain_a, chain_b)
    assert torch.equal(action_a, action_b)
    probe = _generator(5)
    noise = torch.randn(2, 16, 8, dtype=torch.float32, generator=probe)
    assert torch.equal(chain_a[:, 0], noise)
    cond = actor._cond(obs)
    with torch.no_grad():
        for index in range(steps):
            step = torch.full((2,), index, dtype=torch.long)
            logp, _std, _mu = actor.log_prob(cond, chain_a[:, index], chain_a[:, index + 1], step)
            assert logp.shape == (2, 16, 8)
            assert torch.isfinite(logp).all()


def test_log_prob_grad_reaches_actor_ft_only() -> None:
    actor, policy = _actor()
    before = [p.detach().clone() for p in policy.parameters()]
    obs = _obs(seed=2)
    cond = actor._cond(obs)
    x_prev = torch.randn(2, 16, 8)
    x_next = torch.randn(2, 16, 8)
    step = torch.zeros(2, dtype=torch.long)
    logp, _std, _mu = actor.log_prob(cond, x_prev, x_next, step)
    logp.sum().backward()
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in actor.actor_ft.parameters())
    assert all(p.grad is not None for p in actor.actor_ft.parameters())
    for old, param in zip(before, policy.parameters()):
        assert param.grad is None
        assert torch.equal(param, old)


def test_actor_ignores_forbidden_fields() -> None:
    actor, _policy = _actor()
    obs = _obs(seed=3)
    dirty = _dirty(obs)
    assert set(ACTOR_FORBIDDEN_FIELDS) <= set(dirty)
    noise = torch.randn(2, 16, 8)
    assert torch.equal(actor.sample_eta0(obs, noise.clone()), actor.sample_eta0(dirty, noise.clone()))
    action_a, chain_a = actor.sample_train(obs, generator=_generator(9))
    action_b, chain_b = actor.sample_train(dirty, generator=_generator(9))
    assert torch.equal(action_a, action_b)
    assert torch.equal(chain_a, chain_b)
    x_prev = torch.randn(2, 16, 8)
    x_next = torch.randn(2, 16, 8)
    step = torch.zeros(2, dtype=torch.long)
    clean_cond = actor._cond(obs)
    dirty_cond = actor._cond(dirty)
    assert torch.equal(clean_cond["rgb"], dirty_cond["rgb"])
    assert torch.equal(clean_cond["state"], dirty_cond["state"])
    extra = dict(clean_cond)
    extra["can_pose"] = torch.ones(2, 7)
    extra["qvel"] = torch.full((2, 6), 5.0)
    with torch.no_grad():
        clean_logp = actor.log_prob(clean_cond, x_prev, x_next, step)[0]
        dirty_logp = actor.log_prob(dirty_cond, x_prev, x_next, step)[0]
        extra_logp = actor.log_prob(extra, x_prev, x_next, step)[0]
    assert torch.equal(clean_logp, dirty_logp)
    assert torch.equal(clean_logp, extra_logp)
