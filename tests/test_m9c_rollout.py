"""Rollout buffer, GAE, and the running reward scaler. Synthetic data only."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from aloha_pp.dppo.actor import DPPOActor
from aloha_pp.dppo.augment import apply_shift_nhwc, augment_rgb_uint8
from aloha_pp.dppo.buffer import RolloutBuffer
from aloha_pp.dppo.critic import PrivilegedCritic
from aloha_pp.dppo.gae import RunningMeanStd, RunningRewardScaler, gae_advantages
from aloha_pp.dppo.ppo import ppo_surrogate
from aloha_pp.policy.checkpoint import policy_from_config
from aloha_pp.policy.modules import RandomShiftsAug
from aloha_pp.policy.normalizer import LimitNormalizer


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


class _AxisCritic(nn.Module):
    """Value is the first privileged component plus the first feature component."""

    def forward(self, privileged: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        return privileged[:, 0] + feature[:, 0]


def _blank_obs(n_envs: int, image: int = 32) -> dict:
    tcp = np.zeros((n_envs, 2, 7), dtype=np.float32)
    tcp[..., 3] = 1.0
    return {
        "agentview": np.zeros((n_envs, 2, image, image, 3), dtype=np.uint8),
        "wrist_cam_left": np.zeros((n_envs, 2, image, image, 3), dtype=np.uint8),
        "tcp_pose": tcp,
        "gripper_opening": np.full((n_envs, 2, 1), 0.02, dtype=np.float32),
    }


def _chains(n_envs: int, code: float = 0.0) -> np.ndarray:
    chain = np.full((n_envs, 9, 16, 8), code, dtype=np.float32)
    for step in range(9):
        chain[:, step, 0, 0] = float(step)
    return chain


def _fill(buf: RolloutBuffer, reward, terminated, truncated, priv0, end0, feature0=None) -> None:
    """One step per row of ``reward``, which is ``(n_steps, n_envs)``."""
    reward = np.asarray(reward, dtype=np.float64)
    terminated = np.asarray(terminated, dtype=bool)
    truncated = np.asarray(truncated, dtype=bool)
    priv0 = np.asarray(priv0, dtype=np.float32)
    end0 = np.asarray(end0, dtype=np.float32)
    n_steps, n_envs = reward.shape
    for t in range(n_steps):
        priv = np.zeros((n_envs, buf.priv_dim), dtype=np.float32)
        end = np.zeros((n_envs, buf.priv_dim), dtype=np.float32)
        priv[:, 0] = priv0[t]
        end[:, 0] = end0[t]
        obs = _blank_obs(n_envs, buf.image_hw[0])
        buf.add(
            obs,
            _chains(n_envs),
            priv,
            np.zeros((n_envs, buf.feat_dim), dtype=np.float32) if feature0 is None else _row_feature(buf, feature0, t),
            reward[t],
            terminated[t],
            truncated[t],
            end,
            np.zeros((n_envs, buf.feat_dim), dtype=np.float32),
        )


def _row_feature(buf: RolloutBuffer, feature0, t: int) -> np.ndarray:
    feat = np.zeros((buf.n_envs, buf.feat_dim), dtype=np.float32)
    feat[:, 0] = np.asarray(feature0[t], dtype=np.float32)
    return feat


def _finish(buf: RolloutBuffer, last0, last_feat0=None) -> None:
    priv = np.zeros((buf.n_envs, buf.priv_dim), dtype=np.float32)
    feat = np.zeros((buf.n_envs, buf.feat_dim), dtype=np.float32)
    priv[:, 0] = np.asarray(last0, dtype=np.float32)
    if last_feat0 is not None:
        feat[:, 0] = np.asarray(last_feat0, dtype=np.float32)
    buf.set_after_last(priv, feat)


def _episode_gae(rewards, values, kind: str, bootstrap: float, gamma: float, lam: float):
    """One episode, walked backwards. ``kind`` is success, timeout, or cut."""
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    adv = np.zeros(rewards.shape[0], dtype=np.float64)
    carry = 0.0
    for t in range(rewards.shape[0] - 1, -1, -1):
        if t < rewards.shape[0] - 1:
            next_v = float(values[t + 1])
            nonterminal = 1.0
            stopped = False
        elif kind == "success":
            next_v = 0.0
            nonterminal = 0.0
            stopped = True
        elif kind == "timeout":
            next_v = float(bootstrap)
            nonterminal = 1.0
            stopped = True
        else:
            next_v = float(bootstrap)
            nonterminal = 1.0
            stopped = False
        delta = float(rewards[t]) + gamma * next_v * nonterminal - float(values[t])
        carry = delta if stopped else delta + gamma * lam * carry
        adv[t] = carry
    return adv, adv + values


def _split(terminated: np.ndarray, truncated: np.ndarray):
    cuts = [i for i in range(len(terminated)) if terminated[i] or truncated[i]]
    episodes = []
    start = 0
    for cut in cuts:
        kind = "success" if terminated[cut] else "timeout"
        episodes.append((start, cut, kind))
        start = cut + 1
    if start < len(terminated):
        episodes.append((start, len(terminated) - 1, "cut"))
    return episodes


def test_c1_gae_stops_at_success_and_bootstraps_timeout() -> None:
    gamma, lam = 0.5, 0.5
    # Env 0: success, then a timeout, then an episode cut by the iteration.
    # Env 1: success before the final step, then a cut.
    # Env 2: a timeout on the final step. last_value must not be used there.
    reward = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.25, 0.0],
        ]
    )
    values = np.array(
        [
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [4.0, 1.0, 0.0],
            [1.0, 5.0, 0.0],
            [8.0, 1.0, 0.0],
        ]
    )
    terminated = np.zeros((5, 3), dtype=bool)
    truncated = np.zeros((5, 3), dtype=bool)
    terminated[1, 0] = True
    truncated[3, 0] = True
    terminated[3, 1] = True
    truncated[4, 2] = True
    bootstrap = np.zeros((5, 3))
    bootstrap[1, 0] = 50.0
    bootstrap[3, 0] = 3.0
    bootstrap[4, 2] = 2.0
    last = np.array([2.0, 4.0, 100.0])

    advantages, returns = gae_advantages(
        reward, values, terminated, truncated, bootstrap, gamma=gamma, lam=lam, last_value=last
    )

    # Hand expansion of env 0. Success does not bootstrap the stored 50.
    # The timeout uses 3, not the next episode's value 8. The cut uses last_value 2.
    np.testing.assert_allclose(advantages[:, 0], [-0.25, -1.0, -3.375, 0.5, -6.5], atol=1e-12)
    np.testing.assert_allclose(returns[:, 0], [0.75, 1.0, 0.625, 1.5, 1.5], atol=1e-12)
    assert advantages[3, 1] == -4.0
    assert advantages[4, 1] == 1.25
    assert advantages[4, 2] == 1.0
    assert advantages[4, 2] != 50.0

    for env in range(3):
        for start, end, kind in _split(terminated[:, env], truncated[:, env]):
            if kind == "timeout":
                boot = float(bootstrap[end, env])
            elif kind == "cut":
                boot = float(last[env])
            else:
                boot = 0.0
            adv, ret = _episode_gae(reward[start : end + 1, env], values[start : end + 1, env], kind, boot, gamma, lam)
            np.testing.assert_allclose(advantages[start : end + 1, env], adv, atol=1e-12)
            np.testing.assert_allclose(returns[start : end + 1, env], ret, atol=1e-12)

    leaked = values.copy()
    leaked[4, 0] = 123.0
    leaked_adv, _leaked_ret = gae_advantages(
        reward, leaked, terminated, truncated, bootstrap, gamma=gamma, lam=lam, last_value=last
    )
    np.testing.assert_allclose(leaked_adv[:4, 0], advantages[:4, 0], atol=1e-12)
    assert leaked_adv[4, 0] != advantages[4, 0]

    wrong = bootstrap.copy()
    wrong[3, 0] = values[4, 0]
    wrong_adv, _wrong_ret = gae_advantages(
        reward, values, terminated, truncated, wrong, gamma=gamma, lam=lam, last_value=last
    )
    assert wrong_adv[3, 0] != advantages[3, 0]

    actor, _policy = _actor()
    buf = RolloutBuffer(5, 3, image_hw=(32, 32), priv_dim=30, feat_dim=4)
    _fill(buf, reward, terminated, truncated, values, bootstrap)
    _finish(buf, last)
    assert buf.firsts[0].tolist() == [1.0, 1.0, 1.0]
    done = terminated | truncated
    np.testing.assert_array_equal(buf.firsts[1:], done.astype(np.float64))
    buf.finalize(
        actor,
        _AxisCritic(),
        augment=False,
        reward_scale_running=False,
        gamma=gamma,
        gae_lambda=lam,
        logprob_batch_size=8,
    )
    np.testing.assert_allclose(buf.values, values, atol=1e-12)
    np.testing.assert_allclose(buf.bootstrap_values[3, 0], 3.0, atol=1e-12)
    np.testing.assert_allclose(buf.last_values, last, atol=1e-12)
    np.testing.assert_allclose(buf.advantages, advantages, atol=1e-12)
    np.testing.assert_allclose(buf.returns, returns, atol=1e-12)


def _backward(prev, reward, first, gamma):
    prev = np.array(prev, dtype=np.float64, copy=True)
    out = np.zeros_like(reward, dtype=np.float64)
    for t in range(reward.shape[1]):
        prev = reward[:, t] + (1.0 - first[:, t]) * gamma * prev
        out[:, t] = prev
    return out


def _moments(mean, var, count, samples):
    samples = np.asarray(samples, dtype=np.float64).reshape(-1)
    batch_mean = np.mean(samples)
    batch_var = np.var(samples)
    batch_count = samples.shape[0]
    delta = batch_mean - mean
    total = count + batch_count
    new_mean = mean + delta * batch_count / total
    m2 = var * count + batch_var * batch_count + delta**2 * count * batch_count / total
    return new_mean, m2 / (total - 1), total


def _expected_scale(scaler: RunningRewardScaler, reward, first):
    mean = float(np.asarray(scaler.ret_rms.mean))
    var = float(np.asarray(scaler.ret_rms.var))
    count = float(scaler.ret_rms.count)
    rets = _backward(scaler.ret, reward, first, scaler.gamma)
    new_mean, new_var, new_count = _moments(mean, var, count, rets)
    scale = np.sqrt(new_var + scaler.epsilon)
    clipped = np.clip(reward / scale, -scaler.cliprew, scaler.cliprew)
    return rets, new_mean, new_var, new_count, clipped


def _assert_scaler_step(scaler: RunningRewardScaler, reward, first) -> None:
    rets, mean, var, count, clipped = _expected_scale(scaler, reward, first)
    out = scaler(reward, first)
    np.testing.assert_array_equal(out, clipped)
    np.testing.assert_allclose(scaler.ret, rets[:, -1], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(scaler.ret_rms.mean, mean, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(scaler.ret_rms.var, var, atol=0.0, rtol=0.0)
    assert scaler.ret_rms.count == count


def test_c2_reward_scaler_matches_the_hand_formula() -> None:
    scaler = RunningRewardScaler(2)
    assert scaler.gamma == 0.99
    assert scaler.cliprew == 10.0
    assert isinstance(scaler.ret_rms, RunningMeanStd)
    reward = np.array([[1.0, 2.0, 3.0], [0.5, 0.0, 1.0]], dtype=np.float64)
    first = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    carried = scaler.ret.copy()
    _assert_scaler_step(scaler, reward, first)
    # The carried return is the last discounted sum, and the next call keeps it.
    assert not np.allclose(scaler.ret, carried)
    reward2 = np.array([[1.0, 1.0], [4.0, -1.0]], dtype=np.float64)
    first2 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    continued = _backward(scaler.ret, reward2, first2, scaler.gamma)
    reset = _backward(np.zeros(2), reward2, np.ones_like(first2), scaler.gamma)
    assert not np.allclose(continued[:, 0], reset[:, 0])
    _assert_scaler_step(scaler, reward2, first2)

    fresh = RunningRewardScaler(1)
    fresh.ret[:] = 100.0
    cleared_reward = np.array([[1.0, 1.0]], dtype=np.float64)
    cleared_first = np.array([[1.0, 0.0]], dtype=np.float64)
    cleared_ret = _backward(np.array([100.0]), cleared_reward, cleared_first, fresh.gamma)
    assert cleared_ret[0, 0] == 1.0
    kept = _backward(np.array([100.0]), cleared_reward, np.zeros_like(cleared_first), fresh.gamma)
    assert kept[0, 0] != 1.0
    _assert_scaler_step(fresh, cleared_reward, cleared_first)

    wide = RunningRewardScaler(2)
    _assert_scaler_step(wide, np.zeros((2, 4000)), np.ones((2, 4000)))
    huge = np.array([[5000.0], [-5000.0]], dtype=np.float64)
    huge_first = np.zeros((2, 1))
    _rets, _mean, var, _count, clipped = _expected_scale(wide, huge, huge_first)
    scale = np.sqrt(var + wide.epsilon)
    assert np.all(np.abs(huge / scale) > 10.0)
    np.testing.assert_array_equal(clipped, np.array([[10.0], [-10.0]]))
    _assert_scaler_step(wide, huge, huge_first)

    actor, _policy = _actor()
    reward_b = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    terminated = np.array([[True, False], [False, False], [False, True]])
    truncated = np.array([[False, False], [True, False], [False, False]])
    values = np.zeros_like(reward_b)
    buf = RolloutBuffer(3, 2, image_hw=(32, 32), priv_dim=4, feat_dim=2)
    _fill(buf, reward_b, terminated, truncated, values, np.zeros_like(reward_b))
    _finish(buf, np.zeros(2))
    buf.finalize(
        actor,
        _AxisCritic(),
        augment=False,
        reward_scale_running=True,
        reward_scale_const=1.0,
        gamma=0.999,
        gae_lambda=0.95,
        logprob_batch_size=16,
    )
    assert buf.scaler is not None
    assert buf.scaler.gamma == 0.99
    assert buf.scaler.cliprew == 10.0
    parallel = RunningRewardScaler(2)
    scaled = np.asarray(parallel(buf.reward.T.copy(), buf.firsts[:-1].T.copy()), dtype=np.float64).T
    np.testing.assert_allclose(buf.scaled_reward, scaled, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(buf.scaler.ret, parallel.ret, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(buf.scaler.ret_rms.var, parallel.ret_rms.var, atol=0.0, rtol=0.0)
    expected_adv, expected_ret = gae_advantages(
        scaled,
        buf.values,
        buf.terminated,
        buf.truncated,
        buf.bootstrap_values,
        gamma=0.999,
        lam=0.95,
        last_value=buf.last_values,
    )
    np.testing.assert_allclose(buf.advantages, expected_adv, atol=1e-12)
    np.testing.assert_allclose(buf.returns, expected_ret, atol=1e-12)
    assert not np.allclose(scaled, reward_b)


def test_c3_first_epoch_ratio_is_one() -> None:
    actor, policy = _actor()
    critic = PrivilegedCritic(30, int(policy.actor_feature_dim()))
    n_steps, n_envs = 2, 2
    buf = RolloutBuffer(n_steps, n_envs, image_hw=(32, 32), feat_dim=int(policy.actor_feature_dim()))
    rng = np.random.default_rng(4)
    for _t in range(n_steps):
        obs = _blank_obs(n_envs)
        obs["agentview"] = rng.integers(0, 256, size=obs["agentview"].shape, dtype=np.uint8)
        obs["wrist_cam_left"] = rng.integers(0, 256, size=obs["wrist_cam_left"].shape, dtype=np.uint8)
        chain = rng.normal(size=(n_envs, 9, 16, 8)).astype(np.float32)
        priv = rng.normal(size=(n_envs, 30)).astype(np.float32)
        feat = rng.normal(size=(n_envs, buf.feat_dim)).astype(np.float32)
        buf.add(obs, chain, priv, feat, np.zeros(n_envs), np.zeros(n_envs, dtype=bool), np.zeros(n_envs, dtype=bool), priv, feat)
    buf.set_after_last(rng.normal(size=(n_envs, 30)).astype(np.float32), rng.normal(size=(n_envs, buf.feat_dim)).astype(np.float32))
    generator = torch.Generator()
    generator.manual_seed(7)
    buf.finalize(actor, critic, augment=True, generator=generator, logprob_batch_size=4)
    # The finalize batches are replayed bit for bit. A shuffled minibatch is a
    # different grouping, and the ViT matmuls are not bitwise batch-invariant.
    n = n_steps * n_envs
    flat_chain = buf.chains.reshape(n, 9, 16, 8)
    stored = buf.logprobs.reshape(n, 8, 16, 8)
    for step in range(8):
        cond = actor._cond(buf._obs_at(np.arange(n)))
        prev = torch.as_tensor(flat_chain[:, step], dtype=torch.float32)
        nxt = torch.as_tensor(flat_chain[:, step + 1], dtype=torch.float32)
        index = torch.full((n,), step, dtype=torch.long)
        live, _std, _mean = actor.log_prob(cond, prev, nxt, index)
        assert torch.equal(live.detach(), torch.as_tensor(stored[:, step]))
    batch = next(buf.minibatches(10, torch.Generator().manual_seed(8)))
    new_logp, _std, _mean = actor.log_prob(
        batch["cond"], batch["chains_prev"], batch["chains_next"], batch["denoising_index"]
    )
    # Measured on this setup: element gap about 6e-5, reduced mean about 5e-7,
    # ratio within one float32 ulp of 1, approx_kl exactly 0.
    assert torch.allclose(new_logp, batch["old_logp"], rtol=0.0, atol=1e-4)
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
    assert abs(out["ratio"].item() - 1.0) < 1e-5
    assert abs(out["approx_kl"].item()) < 1e-10


def test_c4_minibatches_are_a_shuffle_without_replacement() -> None:
    actor, _policy = _actor()
    n_steps, n_envs = 3, 2
    buf = RolloutBuffer(n_steps, n_envs, image_hw=(32, 32), priv_dim=4, feat_dim=2)
    reward = np.arange(n_steps * n_envs, dtype=np.float64).reshape(n_steps, n_envs)
    _fill(buf, reward, np.zeros_like(reward, dtype=bool), np.zeros_like(reward, dtype=bool), reward, reward)
    _finish(buf, np.arange(n_envs))
    buf.finalize(actor, _AxisCritic(), augment=False, reward_scale_running=False, logprob_batch_size=8)
    total = n_steps * n_envs * buf.denoising_steps
    batch_size = 20
    num_batch = max(1, total // batch_size)
    first = list(buf.minibatches(batch_size, torch.Generator().manual_seed(3)))
    second = list(buf.minibatches(batch_size, torch.Generator().manual_seed(3)))
    assert len(first) == num_batch == 2
    seen = set()
    n = n_steps * n_envs
    flat_chain = buf.chains.reshape(n, buf.chain_steps, buf.horizon, buf.action_dim)
    flat_logp = buf.logprobs.reshape(n, buf.denoising_steps, buf.horizon, buf.action_dim)
    flat_adv = buf.advantages.reshape(n)
    flat_ret = buf.returns.reshape(n)
    for left, right in zip(first, second):
        assert torch.equal(left["transition_index"], right["transition_index"])
        assert torch.equal(left["denoising_index"], right["denoising_index"])
        ti = left["transition_index"].cpu().numpy()
        di = left["denoising_index"].cpu().numpy()
        assert left["chains_prev"].shape[0] == batch_size
        assert left["old_logp"].shape == (batch_size, 16, 8)
        np.testing.assert_array_equal(left["chains_prev"].cpu().numpy(), flat_chain[ti, di])
        np.testing.assert_array_equal(left["chains_next"].cpu().numpy(), flat_chain[ti, di + 1])
        np.testing.assert_array_equal(left["chains_prev"][:, 0, 0].cpu().numpy(), di.astype(np.float32))
        np.testing.assert_array_equal(left["chains_next"][:, 0, 0].cpu().numpy(), (di + 1).astype(np.float32))
        np.testing.assert_array_equal(left["old_logp"].cpu().numpy(), flat_logp[ti, di])
        expected_adv = torch.as_tensor(np.ascontiguousarray(flat_adv[ti]), dtype=torch.float32)
        expected_ret = torch.as_tensor(np.ascontiguousarray(flat_ret[ti]), dtype=torch.float32)
        assert torch.equal(left["advantages"].cpu(), expected_adv)
        assert torch.equal(left["returns"].cpu(), expected_ret)
        for pair in zip(ti.tolist(), di.tolist()):
            assert pair not in seen
            seen.add(pair)
    assert len(seen) == num_batch * batch_size
    assert len(seen) < total

    whole = list(buf.minibatches(total + 10, torch.Generator().manual_seed(1)))
    assert len(whole) == 1
    covered = set(
        zip(
            whole[0]["transition_index"].cpu().tolist(),
            whole[0]["denoising_index"].cpu().tolist(),
        )
    )
    assert len(covered) == total


def _grid_uint8(images: np.ndarray, shifts_xy: np.ndarray, pad: int) -> tuple[np.ndarray, float]:
    """``RandomShiftsAug`` with fixed shifts, then round back to uint8."""
    n, t, h, w, _c = images.shape
    x = torch.as_tensor(images).permute(0, 1, 4, 2, 3).float().reshape(n, t * 3, h, w)
    holder = torch.as_tensor(shifts_xy, dtype=torch.float32).view(n, 1, 1, 2)
    real = torch.randint

    def fake_randint(*_args, **kwargs):
        return holder.to(device=kwargs.get("device", "cpu"), dtype=kwargs.get("dtype", torch.float32)).clone()

    torch.randint = fake_randint
    try:
        raw = RandomShiftsAug(pad)(x)
    finally:
        torch.randint = real
    rounded = raw.round().clamp(0, 255)
    gap = float((raw - rounded).abs().max())
    back = rounded.to(torch.uint8).reshape(n, t, 3, h, w).permute(0, 1, 3, 4, 2).numpy()
    return back, gap


def _mark(images: np.ndarray, frame: int, y: int, x: int) -> None:
    images[:, frame, y, x, 0] = 255


def _delta(original: np.ndarray, shifted: np.ndarray) -> tuple[int, int]:
    y0, x0 = np.argwhere(original[..., 0] == 255)[0]
    y1, x1 = np.argwhere(shifted[..., 0] == 255)[0]
    return int(y1 - y0), int(x1 - x0)


def test_c5_augmentation_is_once_and_shared_across_history() -> None:
    rng = np.random.default_rng(2)
    for height in (32, 96):
        images = rng.integers(0, 256, size=(4, 2, height, height, 3), dtype=np.uint8)
        images[:, :, 0, 0, 0] = 7
        pad = 4
        identity = apply_shift_nhwc(images, np.full((4, 2), pad, dtype=np.int64), pad)
        np.testing.assert_array_equal(identity, images)
        shifts = np.array([[0, 0], [8, 1], [3, 8], [4, 4]], dtype=np.int64)
        got = apply_shift_nhwc(images, shifts, pad)
        back, gap = _grid_uint8(images, shifts, pad)
        assert gap < 1e-2
        np.testing.assert_array_equal(got, back)
        # Both history frames move by the same crop. The two calls below are one camera.
        marked = np.zeros_like(images)
        _mark(marked, 0, height // 2 - 6, height // 2 - 4)
        _mark(marked, 1, height // 2 + 5, height // 2 + 3)
        shifted = apply_shift_nhwc(marked, shifts, pad)
        for index in range(4):
            d0 = _delta(marked[index, 0], shifted[index, 0])
            d1 = _delta(marked[index, 1], shifted[index, 1])
            assert d0 == d1
            assert d0 == (pad - int(shifts[index, 1]), pad - int(shifts[index, 0]))

    marked_agent = np.zeros((6, 2, 32, 32, 3), dtype=np.uint8)
    marked_wrist = np.zeros_like(marked_agent)
    _mark(marked_agent, 0, 12, 14)
    _mark(marked_agent, 1, 20, 18)
    _mark(marked_wrist, 0, 13, 15)
    _mark(marked_wrist, 1, 19, 17)
    generator = torch.Generator()
    generator.manual_seed(5)
    aug_agent, aug_wrist, agent_shift, wrist_shift = augment_rgb_uint8(
        marked_agent, marked_wrist, pad=4, generator=generator
    )
    assert not np.array_equal(agent_shift, wrist_shift)
    for index in range(6):
        assert _delta(marked_agent[index, 0], aug_agent[index, 0]) == _delta(marked_agent[index, 1], aug_agent[index, 1])
        assert _delta(marked_wrist[index, 0], aug_wrist[index, 0]) == _delta(marked_wrist[index, 1], aug_wrist[index, 1])

    actor, _policy = _actor()
    n_steps, n_envs = 2, 4
    buf = RolloutBuffer(n_steps, n_envs, image_hw=(32, 32), priv_dim=4, feat_dim=2)
    raw_agent = []
    raw_wrist = []
    for _t in range(n_steps):
        obs = _blank_obs(n_envs)
        obs["agentview"] = np.zeros_like(obs["agentview"])
        obs["wrist_cam_left"] = np.zeros_like(obs["wrist_cam_left"])
        _mark(obs["agentview"], 0, 12, 14)
        _mark(obs["agentview"], 1, 20, 18)
        _mark(obs["wrist_cam_left"], 0, 13, 15)
        _mark(obs["wrist_cam_left"], 1, 19, 17)
        raw_agent.append(obs["agentview"].copy())
        raw_wrist.append(obs["wrist_cam_left"].copy())
        zeros = np.zeros((n_envs, 4), dtype=np.float32)
        feat = np.zeros((n_envs, 2), dtype=np.float32)
        buf.add(obs, _chains(n_envs, 0.2), zeros, feat, np.zeros(n_envs), np.zeros(n_envs, dtype=bool), np.zeros(n_envs, dtype=bool), zeros, feat)
    buf.set_after_last(np.zeros((n_envs, 4), np.float32), np.zeros((n_envs, 2), np.float32))
    shift_gen = torch.Generator()
    shift_gen.manual_seed(9)
    buf.finalize(actor, _AxisCritic(), augment=True, generator=shift_gen, reward_scale_running=False, logprob_batch_size=8)
    np.testing.assert_array_equal(buf.agentview, np.stack(raw_agent))
    np.testing.assert_array_equal(buf.wrist_cam_left, np.stack(raw_wrist))
    assert buf.agent_shift is not None and buf.wrist_shift is not None
    assert not np.array_equal(buf.agent_shift, buf.wrist_shift)
    replay_agent = apply_shift_nhwc(
        buf.agentview.reshape(-1, *buf.agentview.shape[2:]), buf.agent_shift.reshape(-1, 2), 4
    )
    np.testing.assert_array_equal(replay_agent, buf.aug_agentview.reshape(replay_agent.shape))
    for step in range(n_steps):
        for env in range(n_envs):
            d0 = _delta(buf.agentview[step, env, 0], buf.aug_agentview[step, env, 0])
            d1 = _delta(buf.agentview[step, env, 1], buf.aug_agentview[step, env, 1])
            w0 = _delta(buf.wrist_cam_left[step, env, 0], buf.aug_wrist_cam_left[step, env, 0])
            w1 = _delta(buf.wrist_cam_left[step, env, 1], buf.aug_wrist_cam_left[step, env, 1])
            assert d0 == d1
            assert w0 == w1
            shift = buf.agent_shift[step, env]
            assert d0 == (4 - int(shift[1]), 4 - int(shift[0]))
    frozen = buf.aug_agentview.copy()
    batches = list(buf.minibatches(10, torch.Generator().manual_seed(11)))
    np.testing.assert_array_equal(buf.aug_agentview, frozen)
    sample = batches[0]
    ti = sample["transition_index"].cpu().numpy()
    again = actor._cond(buf._obs_at(ti))
    assert torch.equal(sample["cond"]["rgb"], again["rgb"])
    assert torch.equal(sample["cond"]["state"], again["state"])
    new_logp, _std, _mean = actor.log_prob(
        sample["cond"], sample["chains_prev"], sample["chains_next"], sample["denoising_index"]
    )
    # Same augmented condition. The element gap is the minibatch grouping, see C3.
    assert torch.allclose(new_logp, sample["old_logp"], rtol=0.0, atol=1e-4)

    plain = RolloutBuffer(1, 1, image_hw=(32, 32), priv_dim=4, feat_dim=2)
    obs = _blank_obs(1)
    obs["agentview"] = rng.integers(0, 256, size=obs["agentview"].shape, dtype=np.uint8)
    obs["wrist_cam_left"] = rng.integers(0, 256, size=obs["wrist_cam_left"].shape, dtype=np.uint8)
    original = obs["agentview"].copy()
    zeros = np.zeros((1, 4), np.float32)
    feat = np.zeros((1, 2), np.float32)
    plain.add(obs, _chains(1), zeros, feat, np.zeros(1), np.zeros(1, dtype=bool), np.zeros(1, dtype=bool), zeros, feat)
    plain.set_after_last(zeros, feat)
    plain.finalize(actor, _AxisCritic(), augment=False, reward_scale_running=False, logprob_batch_size=4)
    assert plain.aug_agentview is plain.agentview
    np.testing.assert_array_equal(plain.agentview[0], original)
    batch = next(plain.minibatches(8, torch.Generator().manual_seed(0)))
    again = actor._cond(plain._obs_at(batch["transition_index"].cpu().numpy()))
    assert torch.equal(batch["cond"]["rgb"], again["rgb"])
    assert torch.equal(batch["cond"]["state"], again["state"])


def test_c6_timeout_bootstraps_the_stored_terminal_state() -> None:
    actor, _policy = _actor()
    # t=1 times out. Its bootstrap is end_priv, not the next episode's priv at t=2.
    reward = np.zeros((3, 1))
    terminated = np.zeros((3, 1), dtype=bool)
    truncated = np.array([[False], [True], [False]])
    values = np.array([[1.0], [1.0], [9.0]])
    end = np.array([[0.0], [5.0], [0.0]])
    buf = RolloutBuffer(3, 1, image_hw=(32, 32), priv_dim=4, feat_dim=2)
    _fill(buf, reward, terminated, truncated, values, end)
    _finish(buf, np.array([4.0]))
    kwargs = dict(augment=False, reward_scale_running=False, gamma=0.5, gae_lambda=0.5, logprob_batch_size=4)
    buf.finalize(actor, _AxisCritic(), **kwargs)
    assert buf.bootstrap_values[1, 0] == 5.0
    assert buf.values[2, 0] == 9.0
    assert buf.advantages[1, 0] == 1.5
    assert buf.advantages[0, 0] == -0.125

    buf.priv[2, 0, 0] = 100.0
    buf.finalize(actor, _AxisCritic(), **kwargs)
    assert buf.values[2, 0] == 100.0
    assert buf.advantages[1, 0] == 1.5
    assert buf.advantages[0, 0] == -0.125

    buf.priv[2, 0, 0] = 9.0
    buf.end_priv[1, 0, 0] = 7.0
    buf.finalize(actor, _AxisCritic(), **kwargs)
    assert buf.bootstrap_values[1, 0] == 7.0
    assert buf.advantages[1, 0] == 2.5


def test_c7_images_stay_uint8_on_cpu() -> None:
    actor, _policy = _actor()
    buf = RolloutBuffer(1, 2, image_hw=(32, 32), priv_dim=4, feat_dim=2)
    obs = _blank_obs(2)
    obs["agentview"] = np.arange(2 * 2 * 32 * 32 * 3, dtype=np.uint8).reshape(obs["agentview"].shape)
    obs["wrist_cam_left"] = obs["agentview"].copy()
    zeros = np.zeros((2, 4), np.float32)
    feat = np.zeros((2, 2), np.float32)
    buf.add(obs, _chains(2), zeros, feat, np.zeros(2), np.zeros(2, dtype=bool), np.array([False, True]), zeros, feat)
    buf.set_after_last(zeros, feat)
    assert isinstance(buf.agentview, np.ndarray)
    assert isinstance(buf.wrist_cam_left, np.ndarray)
    assert buf.agentview.dtype == np.uint8
    assert buf.wrist_cam_left.dtype == np.uint8
    assert not isinstance(buf.agentview, torch.Tensor)
    buf.finalize(
        actor,
        _AxisCritic(),
        augment=True,
        generator=torch.Generator().manual_seed(1),
        reward_scale_running=False,
        logprob_batch_size=4,
    )
    assert isinstance(buf.aug_agentview, np.ndarray)
    assert isinstance(buf.aug_wrist_cam_left, np.ndarray)
    assert buf.aug_agentview.dtype == np.uint8
    assert buf.aug_wrist_cam_left.dtype == np.uint8
    assert buf.aug_agentview is not buf.agentview
    batch = next(buf.minibatches(4, torch.Generator().manual_seed(2)))
    assert batch["cond"]["rgb"].device.type == "cpu"
    assert batch["chains_prev"].device.type == "cpu"
