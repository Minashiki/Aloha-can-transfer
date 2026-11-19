"""GAE and the running reward scaler.

Reward scaler source: https://github.com/irom-princeton/dppo
Commit: cc7234ad7ff39a8f32de3af903606723a16f0648
Path: util/reward_scaling.py
License: MIT (see THIRD_PARTY_LICENSES). DPPO credits OpenAI Phasic Policy Gradient.

The GAE loop follows ``train_ppo_diffusion_img_agent.py`` with one change:
a timeout bootstraps ``V`` of the state where the episode stopped, and the
advantage chain does not cross into the next episode. A success is terminal
and does not bootstrap. See the delivery note.
"""

from __future__ import annotations

import numpy as np


class RunningMeanStd:
    def __init__(self, epsilon: float = 1e-4, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        self.update_from_moments(batch_mean, batch_var, x.shape[0])

    def update_from_moments(self, batch_mean, batch_var, batch_count) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        self.mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count * batch_count / tot_count
        self.var = m2 / (tot_count - 1)
        self.count = tot_count


class RunningRewardScaler:
    """Divide rewards by the running std of a discounted return. Mean is not removed."""

    def __init__(self, num_envs: int, cliprew: float = 10.0, gamma: float = 0.99, epsilon: float = 1e-8):
        self.ret_rms = RunningMeanStd(shape=())
        self.cliprew = float(cliprew)
        self.ret = np.zeros(int(num_envs), dtype=np.float64)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)

    def __call__(self, reward: np.ndarray, first: np.ndarray) -> np.ndarray:
        # reward, first: (n_envs, n_steps)
        rets = np.zeros_like(reward, dtype=np.float64)
        prev = self.ret
        for t in range(reward.shape[1]):
            prev = reward[:, t] + (1.0 - first[:, t]) * self.gamma * prev
            rets[:, t] = prev
        self.ret = rets[:, -1]
        self.ret_rms.update(rets.reshape(-1))
        return self.transform(reward)

    def transform(self, reward: np.ndarray) -> np.ndarray:
        scale = np.sqrt(self.ret_rms.var + self.epsilon)
        return np.clip(reward / scale, -self.cliprew, self.cliprew)

    def state_dict(self) -> dict:
        return {
            "mean": self.ret_rms.mean.copy(),
            "var": self.ret_rms.var.copy(),
            "count": self.ret_rms.count,
            "ret": self.ret.copy(),
            "gamma": self.gamma,
            "cliprew": self.cliprew,
            "epsilon": self.epsilon,
        }

    def load_state_dict(self, state: dict) -> None:
        self.ret_rms.mean = np.array(state["mean"], dtype=np.float64)
        self.ret_rms.var = np.array(state["var"], dtype=np.float64)
        self.ret_rms.count = float(state["count"])
        self.ret = np.array(state["ret"], dtype=np.float64)
        self.gamma = float(state["gamma"])
        self.cliprew = float(state["cliprew"])
        self.epsilon = float(state["epsilon"])


def gae_advantages(
    rewards: np.ndarray,
    values: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    bootstrap: np.ndarray,
    *,
    gamma: float,
    lam: float,
    last_value: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Advantages and returns. Arrays are ``(T, N)``.

    ``terminated`` (success) does not bootstrap. ``truncated`` (timeout, or a
    cut at the end of the iteration) bootstraps ``bootstrap[t]``, which is
    ``V`` at the state where the chunk ended. The λ chain stops at either
    kind of episode boundary so the next episode cannot leak backwards.
    ``last_value`` is ``V`` after the final stored step when that step did
    not end the episode.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    terminated = np.asarray(terminated, dtype=bool)
    truncated = np.asarray(truncated, dtype=bool)
    bootstrap = np.asarray(bootstrap, dtype=np.float64)
    if rewards.shape != values.shape or rewards.shape != terminated.shape:
        raise ValueError("GAE arrays must share shape (T, N)")
    length, width = rewards.shape
    if last_value is None:
        last_value = np.zeros(width, dtype=np.float64)
    else:
        last_value = np.asarray(last_value, dtype=np.float64).reshape(width)
    advantages = np.zeros_like(rewards)
    carry = np.zeros(width, dtype=np.float64)
    for t in range(length - 1, -1, -1):
        ended = terminated[t] | truncated[t]
        if t == length - 1:
            next_value = last_value
        else:
            next_value = values[t + 1]
        use_boot = truncated[t] & ~terminated[t]
        next_value = np.where(use_boot, bootstrap[t], next_value)
        nonterminal = 1.0 - terminated[t].astype(np.float64)
        delta = rewards[t] + float(gamma) * next_value * nonterminal - values[t]
        step_carry = np.where(ended, 0.0, carry)
        carry = delta + float(gamma) * float(lam) * step_carry
        advantages[t] = carry
    returns = advantages + values
    return advantages, returns
