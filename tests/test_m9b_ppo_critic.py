"""PPO surrogate, privileged critic, and the M9a chain clip / std floor."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from aloha_pp.dppo.actor import DPPOActor
from aloha_pp.dppo.chain import distribution_at, stochastic_chain
from aloha_pp.dppo.critic import PrivilegedCritic, critic_inputs
from aloha_pp.dppo.mlp import TwoLayerPreActivationResNetLinear
from aloha_pp.dppo.ppo import ppo_surrogate
from aloha_pp.policy.checkpoint import policy_from_config
from aloha_pp.policy.normalizer import LimitNormalizer
from aloha_pp.rl.spec import pack_privileged, privileged_dim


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


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _actor():
    policy = _policy()
    return DPPOActor(policy, _actor_cfg(policy)), policy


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


def _formula_clip(index: int) -> float:
    t = index / 7.0
    return 0.001 + (0.01 - 0.001) * (math.exp(3.0 * t) - 1.0) / (math.exp(3.0) - 1.0)


def _reduced(logp: torch.Tensor) -> torch.Tensor:
    """Hand reduction: clamp, first 8 action steps, mean over 8 x 8."""
    return logp[:, :8].clamp(-5.0, 2.0).mean(dim=(-1, -2))


def test_b1_clip_coef_matches_the_exponential_schedule() -> None:
    recovered = []
    for index in range(8):
        new = torch.full((1, 16, 8), 1.0)
        old = torch.zeros(1, 16, 8)
        out = ppo_surrogate(
            new,
            old,
            torch.ones(1),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            torch.tensor([index]),
            **_can(norm_adv=False),
        )
        discount = 0.99 ** (8 - index - 1)
        # Advantage 1 and ratio = e sit above every clip, so the surrogate is -(1 + clip).
        clip = -out["pg_loss"].item() / discount - 1.0
        assert abs(clip - _formula_clip(index)) < 1e-5
        recovered.append(clip)
    assert abs(recovered[0] - 0.001) < 1e-6
    assert abs(recovered[7] - 0.01) < 1e-6
    assert all(recovered[i] < recovered[i + 1] for i in range(7))


def test_b2_denoising_discount_ends_at_one() -> None:
    zeros = torch.zeros(1, 16, 8)
    targets = torch.zeros(1)
    last = ppo_surrogate(
        zeros, zeros, torch.ones(1), targets, targets, targets, torch.tensor([7]), **_can(norm_adv=False)
    )
    first = ppo_surrogate(
        zeros, zeros, torch.ones(1), targets, targets, targets, torch.tensor([0]), **_can(norm_adv=False)
    )
    assert abs(last["pg_loss"].item() - (-1.0)) < 1e-6
    assert abs(first["pg_loss"].item() - (-(0.99 ** 7))) < 1e-5


def test_b3_logprob_is_clamped_then_averaged_over_the_executed_window() -> None:
    executed = torch.full((2, 16, 8), 0.25)
    executed[:, 0, 0] = 10.0
    executed[:, 0, 1] = -9.0
    executed[:, 8:] = 50.0
    old = torch.zeros(2, 16, 8)
    zeros = torch.zeros(2)
    # Wide clip so the ratio exp(mean) is not clipped and the loss is -exp(mean).
    wide = _can(norm_adv=False, clip_ploss_coef=10.0, clip_ploss_coef_base=10.0)
    out = ppo_surrogate(executed, old, torch.ones(2), zeros, zeros, zeros, torch.full((2,), 7), **wide)
    hand = (0.25 * 62 + 2.0 + (-5.0)) / 64.0
    assert abs(hand - 12.5 / 64.0) < 1e-12
    assert abs(out["pg_loss"].item() - (-math.exp(hand))) < 1e-5

    tail = executed.clone()
    tail[:, 8:] = -123.0
    out_tail = ppo_surrogate(tail, old, torch.ones(2), zeros, zeros, zeros, torch.full((2,), 7), **wide)
    assert torch.equal(out["pg_loss"], out_tail["pg_loss"])

    preclamped = executed.clone()
    preclamped[:, 0, 0] = 2.0
    preclamped[:, 0, 1] = -5.0
    out_clamp = ppo_surrogate(preclamped, old, torch.ones(2), zeros, zeros, zeros, torch.full((2,), 7), **wide)
    assert torch.equal(out["pg_loss"], out_clamp["pg_loss"])

    inside = torch.full((2, 16, 8), 0.25)
    outside = inside.clone()
    outside[:, 8, 0] = 4.0
    moved = inside.clone()
    moved[:, 7, 0] = 4.0
    base = ppo_surrogate(inside, old, torch.ones(2), zeros, zeros, zeros, torch.full((2,), 7), **wide)
    same = ppo_surrogate(outside, old, torch.ones(2), zeros, zeros, zeros, torch.full((2,), 7), **wide)
    changed = ppo_surrogate(moved, old, torch.ones(2), zeros, zeros, zeros, torch.full((2,), 7), **wide)
    assert torch.equal(base["pg_loss"], same["pg_loss"])
    assert not torch.equal(base["pg_loss"], changed["pg_loss"])
    assert abs(_reduced(executed)[0].item() - hand) < 1e-6


def test_b4_equal_logprobs_have_unit_ratio_and_detached_diagnostics() -> None:
    torch.manual_seed(0)
    new = torch.randn(4, 16, 8, requires_grad=True)
    advantages = torch.tensor([1.0, -0.5, 2.0, -1.5])
    index = torch.tensor([0, 3, 5, 7])
    returns = torch.tensor([0.2, -0.1, 0.0, 0.4])
    old_values = torch.zeros(4)
    new_values = torch.tensor([0.2, -0.1, 0.0, 0.5], requires_grad=True)
    out = ppo_surrogate(new, new.detach(), advantages, returns, old_values, new_values, index, **_can())
    assert out["ratio"].item() == 1.0
    assert out["approx_kl"].item() == 0.0
    assert out["clipfrac"].item() == 0.0
    for key in ("approx_kl", "clipfrac", "ratio"):
        assert out[key].grad_fn is None
        assert not out[key].requires_grad
    assert out["pg_loss"].requires_grad
    assert out["value_loss"].requires_grad
    assert torch.equal(out["loss"], out["pg_loss"] + 0.5 * out["value_loss"])
    assert abs(out["value_loss"].item() - 0.5 * (0.1 ** 2) / 4.0) < 1e-6

    defaults = _can()
    for key in ("clip_advantage_lower_quantile", "clip_advantage_upper_quantile", "clip_vloss_coef", "vf_coef"):
        defaults.pop(key)
    plain = ppo_surrogate(new, new.detach(), advantages, returns, old_values, new_values, index, **defaults)
    assert torch.equal(plain["pg_loss"], out["pg_loss"])
    assert torch.equal(plain["value_loss"], out["value_loss"])
    assert torch.equal(plain["loss"], out["loss"])

    scaled = ppo_surrogate(new, new.detach(), advantages, returns, old_values, new_values, index, **_can(vf_coef=0.25))
    assert torch.equal(scaled["pg_loss"], out["pg_loss"])
    assert torch.equal(scaled["value_loss"], out["value_loss"])
    assert torch.equal(scaled["loss"], scaled["pg_loss"] + 0.25 * scaled["value_loss"])


def test_value_clip_and_advantage_quantiles_follow_the_official_rules() -> None:
    zeros = torch.zeros(2, 16, 8)
    new_values = torch.tensor([1.0, 1.0])
    old_values = torch.tensor([0.0, 0.0])
    returns = torch.tensor([1.0, 1.0])
    advantages = torch.zeros(2)
    index = torch.zeros(2, dtype=torch.long)
    bare = ppo_surrogate(zeros, zeros, advantages, returns, old_values, new_values, index, **_can())
    clipped = ppo_surrogate(
        zeros, zeros, advantages, returns, old_values, new_values, index, **_can(clip_vloss_coef=0.2)
    )
    assert abs(bare["value_loss"].item()) < 1e-6
    assert abs(clipped["value_loss"].item() - 0.32) < 1e-6

    level = torch.full((3, 16, 8), 0.2)
    old = torch.zeros(3, 16, 8)
    spread = torch.tensor([-10.0, 0.0, 10.0])
    step = torch.full((3,), 7)
    z = torch.zeros(3)
    full = ppo_surrogate(level, old, spread, z, z, z, step, **_can(norm_adv=False))
    tight = ppo_surrogate(
        level,
        old,
        spread,
        z,
        z,
        z,
        step,
        **_can(norm_adv=False, clip_advantage_lower_quantile=0.5, clip_advantage_upper_quantile=0.5),
    )
    ratio = math.exp(0.2)
    clip = _formula_clip(7)
    hand = (10.0 * ratio + 0.0 + (-10.0 * (1.0 + clip))) / 3.0
    assert abs(full["pg_loss"].item() - hand) < 1e-4
    assert abs(tight["pg_loss"].item()) < 1e-6


def test_b5_one_ppo_step_follows_the_advantage_sign() -> None:
    torch.manual_seed(0)
    actor, _policy = _actor()
    obs = _obs(batch=2, seed=4)
    _action, chain = actor.sample_train(obs, generator=_generator(11))
    step = torch.full((2,), 3, dtype=torch.long)
    cond = actor._cond(obs)
    x_prev = chain[:, 3]
    x_next = chain[:, 4]
    with torch.no_grad():
        old_logp, _std, _mu = actor.log_prob(cond, x_prev, x_next, step)
    new_logp, _std2, _mu2 = actor.log_prob(cond, x_prev, x_next, step)
    assert torch.allclose(new_logp, old_logp)
    zeros = torch.zeros(2)
    parts = ppo_surrogate(
        new_logp,
        old_logp,
        torch.tensor([1.0, -1.0]),
        zeros,
        zeros,
        zeros,
        step,
        **_can(),
    )
    opt = torch.optim.SGD(actor.actor_ft.parameters(), lr=1e-2)
    parts["pg_loss"].backward()
    opt.step()
    with torch.no_grad():
        updated, _std3, _mu3 = actor.log_prob(cond, x_prev, x_next, step)
    delta = _reduced(updated) - _reduced(old_logp)
    assert float(delta[0]) > 0.0, delta.tolist()
    assert float(delta[1]) < 0.0, delta.tolist()


def _privileged_history(batch: int, steps: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "can_pose": rng.normal(size=(batch, steps, 7)).astype(np.float32),
        "can_linvel": rng.normal(size=(batch, steps, 3)).astype(np.float32),
        "q": rng.normal(size=(batch, steps, 6)).astype(np.float32),
        "qvel": rng.normal(size=(batch, steps, 6)).astype(np.float32),
    }


def test_b6_value_and_policy_gradients_stay_apart() -> None:
    actor, policy = _actor()
    obs = _obs(batch=2, seed=2)
    privileged = _privileged_history(2, 2, seed=2)
    priv, feat = critic_inputs(actor, obs, privileged)
    assert priv.shape == (2, 30)
    assert feat.shape == (2, policy.actor_feature_dim())
    assert feat.grad_fn is None and not feat.requires_grad
    assert torch.equal(feat, policy.encode_actor_obs(obs))
    expected = []
    for index in range(2):
        one_obs = {
            "tcp_pose": obs["tcp_pose"][index, -1],
            "gripper_opening": obs["gripper_opening"][index, -1],
            "q": privileged["q"][index, -1],
            "qvel": privileged["qvel"][index, -1],
        }
        one_priv = {
            "can_pose": privileged["can_pose"][index, -1],
            "can_linvel": privileged["can_linvel"][index, -1],
        }
        expected.append(pack_privileged(one_obs, one_priv))
    packed = np.stack(expected)
    assert torch.equal(priv, torch.as_tensor(packed))
    priv_again, feat_again = critic_inputs(actor, obs, packed)
    assert torch.equal(priv_again, priv)
    assert torch.equal(feat_again, feat)

    single_obs = {key: value[0] for key, value in obs.items()}
    single_priv = {key: value[0] for key, value in privileged.items()}
    priv_one, feat_one = critic_inputs(actor, single_obs, single_priv)
    assert priv_one.shape == (1, 30)
    assert torch.equal(priv_one, priv[:1])
    assert torch.allclose(feat_one, feat[:1], rtol=1e-5, atol=1e-5)

    critic = PrivilegedCritic(privileged_dim(), int(feat.shape[-1]))
    cond = actor._cond(obs)
    x_prev = torch.randn(2, 16, 8)
    x_next = torch.randn(2, 16, 8)
    step = torch.zeros(2, dtype=torch.long)
    with torch.no_grad():
        old_logp, _std, _mu = actor.log_prob(cond, x_prev, x_next, step)
    new_logp, _std2, _mu2 = actor.log_prob(cond, x_prev, x_next, step)
    value = critic(priv, feat)
    returns = torch.zeros_like(value)
    parts = ppo_surrogate(
        new_logp,
        old_logp,
        torch.tensor([1.0, -1.0]),
        returns,
        torch.zeros_like(value),
        value,
        step,
        **_can(),
    )
    parts["value_loss"].backward(retain_graph=True)
    assert all(param.grad is None for param in actor.actor_ft.parameters())
    assert all(param.grad is None for param in actor.bc.parameters())
    assert any(param.grad is not None and torch.any(param.grad != 0) for param in critic.parameters())
    critic.zero_grad(set_to_none=True)
    parts["pg_loss"].backward()
    assert all(param.grad is None for param in critic.parameters())
    assert any(param.grad is not None and torch.any(param.grad != 0) for param in actor.actor_ft.parameters())

    frozen = feat.detach().clone()
    with torch.no_grad():
        for param in actor.actor_ft.parameters():
            param.add_(1.0)
    _priv_after, feat_after = critic_inputs(actor, obs, privileged)
    assert torch.equal(frozen, feat_after)
    with torch.no_grad():
        saved = [param.detach().clone() for param in actor.bc.ema.parameters()]
        for param in actor.bc.ema.parameters():
            param.add_(0.25)
        _priv_ema, feat_ema = critic_inputs(actor, obs, privileged)
        for param, old in zip(actor.bc.ema.parameters(), saved):
            param.copy_(old)
    assert not torch.equal(frozen, feat_ema)


def test_b7_critic_trunk_is_one_residual_block() -> None:
    assert privileged_dim() == 30
    critic = PrivilegedCritic(30, 272)
    learned = [layer for layer in critic.mlp.layers if not isinstance(layer, nn.Identity)]
    assert [type(layer) for layer in learned] == [nn.Linear, TwoLayerPreActivationResNetLinear, nn.Linear]
    assert learned[0].in_features == 302 and learned[0].out_features == 256
    assert isinstance(learned[1].act, nn.Mish)
    assert not hasattr(learned[1], "norm1")
    assert learned[2].in_features == 256 and learned[2].out_features == 1
    assert isinstance(critic.mlp.layers[-1], nn.Identity)
    assert not any(isinstance(module, nn.LayerNorm) for module in critic.modules())
    priv = torch.randn(4, 30)
    feat = torch.randn(4, 272)
    out = critic(priv, feat)
    assert out.shape == (4,)
    fused = torch.cat([priv, feat], dim=-1)
    assert torch.allclose(out, critic.mlp(fused).squeeze(-1))


def test_b8_chain_clips_each_shock_and_floors_the_sampling_std(monkeypatch) -> None:
    actor, policy = _actor()
    obs = _obs(batch=2, seed=6)
    cond = actor._cond(obs)
    noise = torch.full((2, 16, 8), 5.0)
    recorded = []

    def fake_randn(*args, **kwargs):
        shape = args[0]
        raw = torch.zeros(shape, device=kwargs.get("device", "cpu"), dtype=kwargs.get("dtype", torch.float32))
        raw[..., 0] = 9.0
        raw[..., 1] = -9.0
        raw[..., 2] = 1.25
        recorded.append(raw.detach().clone())
        return raw

    monkeypatch.setattr("aloha_pp.dppo.chain.torch.randn", fake_randn)
    chain = stochastic_chain(
        actor.actor_ft,
        cond,
        noise,
        eta=1.0,
        min_sampling_std=0.1,
        randn_clip=3.0,
    )
    steps = int(policy.ddim_steps)
    assert len(recorded) == steps
    assert torch.equal(chain[:, 0], noise)
    saw_below = False
    saw_above = False
    x = chain[:, 0]
    for index, raw in enumerate(recorded):
        step = torch.full((2,), index, dtype=torch.long)
        mu, sigma = distribution_at(actor.actor_ft, x, step, cond, eta=1.0)
        std = sigma.clamp(min=0.1)
        shock = raw.clamp(-3.0, 3.0)
        assert torch.equal(shock[..., 0], torch.full_like(shock[..., 0], 3.0))
        assert torch.equal(shock[..., 1], torch.full_like(shock[..., 1], -3.0))
        assert torch.equal(shock[..., 2], raw[..., 2])
        assert torch.all(shock.abs() <= 3.0)
        assert torch.all(std >= 0.1)
        if bool(torch.any(sigma < 0.1)):
            saw_below = True
            assert torch.allclose(std[sigma < 0.1], torch.full_like(std[sigma < 0.1], 0.1))
        if bool(torch.any(sigma > 0.1)):
            saw_above = True
            assert torch.allclose(std[sigma > 0.1], sigma[sigma > 0.1])
        assert torch.allclose(chain[:, index + 1], mu + std * shock, rtol=1e-5, atol=1e-5)
        x = chain[:, index + 1]
    assert saw_below
    assert saw_above
