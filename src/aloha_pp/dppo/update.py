"""One PPO iteration on a finalized rollout buffer.

Source of the loop: https://github.com/irom-princeton/dppo
Commit: cc7234ad7ff39a8f32de3af903606723a16f0648
Path: agent/finetune/train_ppo_diffusion_img_agent.py
License: MIT (see THIRD_PARTY_LICENSES).

The Can training loop steps the actor only after critic warmup, steps
the critic on every accumulation boundary, then clears both gradients.
``target_kl`` is compared with the last stepped batch and can stop the
rest of the iteration. This project also steps a short tail at the end
of an epoch so those gradients do not leak into the next epoch.
Advantage normalization, the denoising discount, and ``vf_coef`` stay
inside ``ppo_surrogate``. The backward pass uses that function's
``loss`` tensor and does not scale it again.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from aloha_pp.dppo.collect import sync_device
from aloha_pp.dppo.ppo import ppo_surrogate
from aloha_pp.dppo.schedule import CosineAnnealingWarmupRestarts


def explained_variance(returns, values) -> float:
    """``1 - Var(returns - values) / Var(returns)``. Population variance.

    ``Var(returns) == 0`` returns NaN, matching the official diagnostic.
    """
    returns = np.asarray(returns, dtype=np.float64).reshape(-1)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    var_returns = float(np.var(returns))
    if var_returns == 0.0:
        return float("nan")
    return float(1.0 - np.var(returns - values) / var_returns)


def loss_kwargs_from_config(cfg: dict) -> dict:
    """Keyword arguments for ``ppo_surrogate``. ``vf_coef`` is applied once, inside it."""
    clip_v = cfg.get("clip_vloss_coef", None)
    return {
        "reward_horizon": int(cfg["reward_horizon"]),
        "ft_denoising_steps": int(cfg["ft_denoising_steps"]),
        "gamma_denoising": float(cfg["gamma_denoising"]),
        "clip_ploss_coef": float(cfg["clip_ploss_coef"]),
        "clip_ploss_coef_base": float(cfg["clip_ploss_coef_base"]),
        "clip_ploss_coef_rate": float(cfg["clip_ploss_coef_rate"]),
        "norm_adv": bool(cfg.get("norm_adv", True)),
        "clip_advantage_lower_quantile": float(cfg.get("clip_advantage_lower_quantile", 0.0)),
        "clip_advantage_upper_quantile": float(cfg.get("clip_advantage_upper_quantile", 1.0)),
        "clip_vloss_coef": None if clip_v is None else float(clip_v),
        "vf_coef": float(cfg.get("vf_coef", 0.5)),
    }


def build_optimizers(
    actor,
    critic,
    *,
    actor_lr: float = 5e-5,
    critic_lr: float = 1e-3,
    actor_weight_decay: float = 0.0,
    critic_weight_decay: float = 0.0,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """AdamW on every ``actor_ft`` parameter and on the critic. Can uses weight decay 0."""
    actor_opt = torch.optim.AdamW(
        actor.actor_ft.parameters(),
        lr=float(actor_lr),
        weight_decay=float(actor_weight_decay),
    )
    critic_opt = torch.optim.AdamW(
        critic.parameters(),
        lr=float(critic_lr),
        weight_decay=float(critic_weight_decay),
    )
    return actor_opt, critic_opt


def build_schedulers(
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    *,
    n_train_itr: int,
    actor_lr: float = 5e-5,
    critic_lr: float = 1e-3,
    warmup_steps: int = 10,
) -> tuple[CosineAnnealingWarmupRestarts, CosineAnnealingWarmupRestarts]:
    """Cosine schedule with ``min_lr`` equal to the base learning rate (flat after warmup)."""
    steps = int(n_train_itr)
    warm = int(warmup_steps)
    actor_sch = CosineAnnealingWarmupRestarts(
        actor_optimizer,
        first_cycle_steps=steps,
        warmup_steps=warm,
        max_lr=float(actor_lr),
        min_lr=float(actor_lr),
    )
    critic_sch = CosineAnnealingWarmupRestarts(
        critic_optimizer,
        first_cycle_steps=steps,
        warmup_steps=warm,
        max_lr=float(critic_lr),
        min_lr=float(critic_lr),
    )
    return actor_sch, critic_sch


def _apply_grads(actor_optimizer, critic_optimizer, update_actor: bool) -> None:
    """Step, then clear. Actor is skipped during critic warmup; its gradient is still cleared."""
    if update_actor:
        actor_optimizer.step()
    critic_optimizer.step()
    actor_optimizer.zero_grad(set_to_none=True)
    critic_optimizer.zero_grad(set_to_none=True)


def _kl_stop(approx_kl: float, target_kl: float | None, update_actor: bool) -> bool:
    """KL is checked only after a step, and only once the actor is being updated."""
    if not update_actor or target_kl is None:
        return False
    return float(approx_kl) > float(target_kl)


def ppo_update(
    actor,
    critic,
    buffer,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    actor_scheduler,
    critic_scheduler,
    *,
    iteration: int,
    update_epochs: int,
    batch_size: int,
    grad_accumulate: int,
    target_kl: float | None,
    n_critic_warmup_itr: int,
    loss_kwargs: dict,
    minibatch_generator: torch.Generator | None = None,
) -> dict:
    """Run every epoch of one iteration on a buffer that has already been finalized.

    ``iteration`` is zero-based. Actor optimizer and actor scheduler steps
    start when ``iteration >= n_critic_warmup_itr``. The critic scheduler
    steps once at the end of every iteration, including an early KL stop.
    """
    if int(update_epochs) < 1:
        raise ValueError("update_epochs must be positive")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be positive")
    if int(grad_accumulate) < 1:
        raise ValueError("grad_accumulate must be positive")
    if int(iteration) < 0:
        raise ValueError("iteration must be >= 0")
    if not buffer._finalized:
        raise RuntimeError("ppo_update expects a finalized RolloutBuffer")

    update_actor = int(iteration) >= int(n_critic_warmup_itr)
    sync_device(actor.device)
    started = time.perf_counter()
    ev = explained_variance(buffer.returns, buffer.values)
    sums = {"pg_loss": 0.0, "value_loss": 0.0, "approx_kl": 0.0, "clipfrac": 0.0, "ratio": 0.0}
    n_batches = 0
    kl_early_stop = False

    for _epoch in range(int(update_epochs)):
        if kl_early_stop:
            break
        pending = 0
        last_kl = 0.0
        for batch in buffer.minibatches(int(batch_size), minibatch_generator):
            new_logp, _std, _mean = actor.log_prob(
                batch["cond"],
                batch["chains_prev"],
                batch["chains_next"],
                batch["denoising_index"],
            )
            new_values = critic(batch["privileged"], batch["feature"])
            out = ppo_surrogate(
                new_logp,
                batch["old_logp"],
                batch["advantages"],
                batch["returns"],
                batch["old_values"],
                new_values,
                batch["denoising_index"],
                **loss_kwargs,
            )
            # One scale factor, the one inside ppo_surrogate. Do not multiply vf_coef again.
            out["loss"].backward()
            n_batches += 1
            for key in sums:
                sums[key] += float(out[key].detach())
            last_kl = float(out["approx_kl"])
            pending += 1
            if pending == int(grad_accumulate):
                _apply_grads(actor_optimizer, critic_optimizer, update_actor)
                pending = 0
                if _kl_stop(last_kl, target_kl, update_actor):
                    kl_early_stop = True
                    break
        if kl_early_stop:
            break
        if pending:
            _apply_grads(actor_optimizer, critic_optimizer, update_actor)
            pending = 0
            if _kl_stop(last_kl, target_kl, update_actor):
                kl_early_stop = True
                break

    if update_actor:
        actor_scheduler.step()
    critic_scheduler.step()
    sync_device(actor.device)

    if n_batches < 1:
        raise RuntimeError("ppo_update ran no minibatches")
    elapsed = time.perf_counter() - started
    averaged = {key: value / n_batches for key, value in sums.items()}
    averaged.update(
        {
            "n_batches": n_batches,
            "kl_early_stop": kl_early_stop,
            "explained_variance": ev,
            "update_seconds": float(elapsed),
            "actor_updated": update_actor,
        }
    )
    return averaged
