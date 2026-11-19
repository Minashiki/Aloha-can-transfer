"""Denoising-chain mean and Gaussian log-probability.

Source: https://github.com/irom-princeton/dppo
Commit: cc7234ad7ff39a8f32de3af903606723a16f0648
Path: model/diffusion/diffusion_vpg.py (p_mean_var, forward, get_logprobs_subsample)
License: MIT (see THIRD_PARTY_LICENSES).

Eta = 0 uses ``DiffusionModel.ddim_sample`` (the M6 sampler) so the action
matches ``DiffusionPolicy.sample``. Eta = 1 follows the DDIM Gaussian in
``VPGDiffusion.p_mean_var``: x0 is clipped to [-1, 1], epsilon is recomputed,
and sigma uses eta. Sampling draws an unclipped initial noise, then clips
each later shock and floors the sampling std. The log-probability uses the
same mean and a std floored at ``min_logprob_denoising_std``. Nothing here
clamps or reduces the log-probability; that belongs to ``ppo.py``.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.distributions import Normal

from aloha_pp.policy.diffusion import ddim_indices, extract


@contextmanager
def m6_sample_flags():
    """The same backend switches ``DiffusionPolicy.sample`` uses."""
    flags = (
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        (
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark,
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        ) = flags


def _tables(actor, steps: int):
    t_all, alphas, alpha_prev = ddim_indices(actor.alphas_cumprod, int(steps))
    return t_all, alphas, alpha_prev


def p_mean_var(
    actor,
    x: torch.Tensor,
    t: torch.Tensor,
    cond: dict,
    alpha: torch.Tensor,
    alpha_prev: torch.Tensor,
    eta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DDIM mean and the un-floored sigma. ``actor`` is a ``DiffusionModel``."""
    eps = actor.network(x, t, cond=cond)
    sqrt_one_minus = (1.0 - alpha).sqrt()
    x_recon = (x - sqrt_one_minus * eps) / alpha.sqrt()
    clip = actor.denoised_clip_value
    if clip is not None:
        x_recon = x_recon.clamp(-float(clip), float(clip))
        eps = (x - alpha.sqrt() * x_recon) / sqrt_one_minus
    # sigma = eta * sqrt( (1-a_prev)/(1-a) * (1 - a/a_prev) ), then >= 1e-10.
    ratio = (1.0 - alpha_prev) / (1.0 - alpha) * (1.0 - alpha / alpha_prev)
    sigma = float(eta) * ratio.clamp(min=0).sqrt()
    sigma = sigma.clamp(min=1e-10)
    direction = (1.0 - alpha_prev - sigma.square()).clamp(min=0).sqrt()
    mu = alpha_prev.sqrt() * x_recon + direction * eps
    return mu, sigma


def gaussian_log_prob(value: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Elementwise log-density of an independent Gaussian. Same as ``Normal.log_prob``."""
    return Normal(mean, std).log_prob(value)


def distribution_at(
    actor,
    x_prev: torch.Tensor,
    step_index: torch.Tensor,
    cond: dict,
    *,
    eta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and un-floored sigma at one denoising index per row."""
    steps = int(actor.ddim_steps)
    t_all, alphas, alpha_prev = _tables(actor, steps)
    if int(step_index.max()) >= steps:
        raise ValueError(f"denoising index {int(step_index.max())} is outside 0..{steps - 1}")
    t = t_all.to(device=x_prev.device)[step_index]
    alpha = extract(alphas.to(x_prev.device), step_index, x_prev.shape)
    prev = extract(alpha_prev.to(x_prev.device), step_index, x_prev.shape)
    return p_mean_var(actor, x_prev, t, cond, alpha, prev, eta)


def log_prob_at(
    actor,
    x_prev: torch.Tensor,
    x_next: torch.Tensor,
    step_index: torch.Tensor,
    cond: dict,
    *,
    eta: float,
    min_logprob_std: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-element log-prob, the std that was scored, and the mean.

    The std is ``max(sigma, min_logprob_std)``. The log-prob is not clamped
    and is not reduced over the horizon or the action axis.
    """
    mu, sigma = distribution_at(actor, x_prev, step_index, cond, eta=eta)
    std = sigma.clamp(min=float(min_logprob_std))
    return gaussian_log_prob(x_next, mu, std), std, mu


def stochastic_chain(
    actor,
    cond: dict,
    noise: torch.Tensor,
    *,
    eta: float,
    min_sampling_std: float,
    randn_clip: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """DDIM chain with eta > 0. Shape ``(B, K+1, horizon, action)``.

    The initial noise is not clipped. Each later noise sample is clipped to
    ``[-randn_clip, randn_clip]`` before it is scaled, matching
    ``VPGDiffusion.forward``. The mean uses the un-floored sigma; the sample
    std is floored at ``min_sampling_std``. ``generator`` makes the shocks
    reproducible from one generator state. It is not applied to ``noise``.
    """
    if float(eta) == 0.0:
        raise ValueError("eta = 0 goes through DiffusionModel.ddim_sample")
    steps = int(actor.ddim_steps)
    t_all, alphas, alpha_prev = _tables(actor, steps)
    x = noise
    chain = [x]
    batch = x.shape[0]
    for i in range(steps):
        t = torch.full((batch,), int(t_all[i].item()), device=x.device, dtype=torch.long)
        index = torch.full((batch,), i, device=x.device, dtype=torch.long)
        alpha = extract(alphas, index, x.shape)
        prev = extract(alpha_prev, index, x.shape)
        mu, sigma = p_mean_var(actor, x, t, cond, alpha, prev, float(eta))
        std = sigma.clamp(min=float(min_sampling_std))
        shock = torch.randn(
            x.shape,
            device=x.device,
            dtype=x.dtype,
            generator=generator,
        ).clamp(-float(randn_clip), float(randn_clip))
        x = mu + std * shock
        chain.append(x)
    return torch.stack(chain, dim=1)
