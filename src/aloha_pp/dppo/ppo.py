"""PPO loss for one denoising-step minibatch.

Source: https://github.com/irom-princeton/dppo
Commit: cc7234ad7ff39a8f32de3af903606723a16f0648
Path: model/diffusion/diffusion_ppo.py (PPODiffusion.loss)
License: MIT (see THIRD_PARTY_LICENSES).

The caller supplies elementwise log-probabilities ``(B, horizon, action)``
and the new value. Diagnostics are detached. The total loss uses the Can
``vf_coef`` of 0.5. Entropy and the BC penalty are omitted: Can leaves
``ent_coef`` at 0 and ``use_bc_loss`` off, and eta is fixed.
"""

from __future__ import annotations

import math

import torch


def _reduced_logp(logp: torch.Tensor, reward_horizon: int) -> torch.Tensor:
    """Clamp to [-5, 2], keep the executed action steps, average them."""
    clamped = logp.clamp(-5.0, 2.0)
    window = clamped[:, : int(reward_horizon)]
    return window.mean(dim=(-1, -2)).view(-1)


def _clip_coef(
    denoising_index: torch.Tensor,
    steps: int,
    coef: float,
    base: float,
    rate: float,
) -> torch.Tensor:
    """Exponential interpolation of the PPO clip from ``base`` to ``coef``."""
    steps = int(steps)
    if steps > 1:
        t = denoising_index.float() / float(steps - 1)
        span = math.exp(float(rate)) - 1.0
        return float(base) + (float(coef) - float(base)) * (torch.exp(float(rate) * t) - 1.0) / span
    # K = 1 is not used. Official divides by (K - 1) before this branch.
    return denoising_index.float()


def _denoising_discount(denoising_index: torch.Tensor, steps: int, gamma: float) -> torch.Tensor:
    """``gamma ** (K - i - 1)``. The last denoising step has discount 1."""
    return float(gamma) ** (int(steps) - denoising_index.float() - 1.0)


def _value_loss(
    new_values: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    clip_vloss_coef: float | None,
) -> torch.Tensor:
    if clip_vloss_coef is None:
        return 0.5 * (new_values - returns).square().mean()
    coef = float(clip_vloss_coef)
    unclipped = (new_values - returns).square()
    clipped_values = old_values + (new_values - old_values).clamp(-coef, coef)
    clipped = (clipped_values - returns).square()
    return 0.5 * torch.max(unclipped, clipped).mean()


def ppo_surrogate(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    old_values: torch.Tensor,
    new_values: torch.Tensor,
    denoising_index: torch.Tensor,
    *,
    reward_horizon: int,
    ft_denoising_steps: int,
    gamma_denoising: float,
    clip_ploss_coef: float,
    clip_ploss_coef_base: float,
    clip_ploss_coef_rate: float,
    norm_adv: bool = True,
    clip_advantage_lower_quantile: float = 0.0,
    clip_advantage_upper_quantile: float = 1.0,
    clip_vloss_coef: float | None = None,
    vf_coef: float = 0.5,
) -> dict[str, torch.Tensor]:
    """One PPO minibatch.

    ``new_logp`` and ``old_logp`` are ``(B, horizon, action)`` for a single
    denoising index per row. ``denoising_index`` is ``(B,)`` with values in
    ``0 .. ft_denoising_steps - 1``. Advantages, returns, and values are ``(B,)``.
    """
    new_mean = _reduced_logp(new_logp, reward_horizon)
    old_mean = _reduced_logp(old_logp, reward_horizon)
    adv = advantages
    if norm_adv:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    # Quantile clip. Can uses 0 and 1, which keeps the whole batch.
    low = torch.quantile(adv, float(clip_advantage_lower_quantile))
    high = torch.quantile(adv, float(clip_advantage_upper_quantile))
    adv = adv.clamp(min=low, max=high)
    steps = int(ft_denoising_steps)
    discount = _denoising_discount(denoising_index, steps, gamma_denoising)
    adv = adv * discount
    logratio = new_mean - old_mean
    ratio = logratio.exp()
    clip = _clip_coef(
        denoising_index,
        steps,
        clip_ploss_coef,
        clip_ploss_coef_base,
        clip_ploss_coef_rate,
    )
    with torch.no_grad():
        # k3 estimator: (ratio - 1) - log(ratio). Detached, same as the official no_grad block.
        approx_kl = ((ratio - 1.0) - logratio).mean().detach()
        clipfrac = ((ratio - 1.0).abs() > clip).float().mean().detach()
        ratio_mean = ratio.mean().detach()
    unclipped = -adv * ratio
    clipped = -adv * torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
    pg_loss = torch.max(unclipped, clipped).mean()
    value_loss = _value_loss(new_values, old_values, returns, clip_vloss_coef)
    loss = pg_loss + float(vf_coef) * value_loss
    return {
        "pg_loss": pg_loss,
        "value_loss": value_loss,
        "approx_kl": approx_kl,
        "clipfrac": clipfrac,
        "ratio": ratio_mean,
        "loss": loss,
    }
