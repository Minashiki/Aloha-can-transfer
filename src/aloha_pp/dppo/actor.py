"""Fine-tuned diffusion actor.

``actor_ft`` is a full copy of the frozen M6 EMA network (ViT, SpatialEmb,
and UNet1D). Every parameter requires grad. The base policy stays frozen and
in eval mode. The actor reads images and proprioception only.

Eta = 0 sampling calls ``DiffusionModel.ddim_sample`` with the same backend
flags, unnormalization, and quaternion finalize as ``DiffusionPolicy.sample``.
Eta = 1 sampling follows ``VPGDiffusion.forward``: the initial noise is not
clipped, later noises are clipped, and the sampling std is floored. The
log-probability is the elementwise Gaussian density, with its own std floor,
and is not reduced.

Source behavior: https://github.com/irom-princeton/dppo
Commit: cc7234ad7ff39a8f32de3af903606723a16f0648
Path: model/diffusion/diffusion_vpg.py
License: MIT (see THIRD_PARTY_LICENSES).
"""

from __future__ import annotations

import copy

import torch
from torch import nn

from aloha_pp.dppo.chain import distribution_at, log_prob_at, m6_sample_flags, stochastic_chain
from aloha_pp.policy.policy import DiffusionPolicy


class DPPOActor(nn.Module):
    def __init__(self, bc: DiffusionPolicy, cfg: dict) -> None:
        super().__init__()
        self.bc = bc
        self.bc.requires_grad_(False)
        self.bc.eval()
        ft_steps = int(cfg["ft_denoising_steps"])
        if ft_steps != int(bc.ddim_steps):
            raise ValueError(
                f"ft_denoising_steps {ft_steps} must equal the BC ddim_steps {bc.ddim_steps}"
            )
        self.ft_denoising_steps = ft_steps
        # Copy after the caller has loaded the checkpoint. requires_grad_ does not touch buffers.
        self.actor_ft = copy.deepcopy(bc.ema)
        self.actor_ft.requires_grad_(True)
        self.actor_ft.eval()
        self.actor_ft.to(bc.action_lo.device)
        self.eta_train = float(cfg["eta"])
        self.min_sampling_std = float(cfg["min_sampling_denoising_std"])
        self.min_logprob_std = float(cfg["min_logprob_denoising_std"])
        self.randn_clip = float(cfg["randn_clip_value"])

    def train(self, mode: bool = True):
        super().train(mode)
        # Random shift inside the UNet runs only in train mode. Keep both
        # networks in eval so eta = 0 stays on the M6 sampler.
        self.bc.eval()
        self.actor_ft.eval()
        return self

    @property
    def device(self) -> torch.device:
        return self.bc.action_lo.device

    def _cond(self, obs: dict) -> dict[str, torch.Tensor]:
        return self.bc._cond(obs, state_is_normalized=False)

    def sample_eta0(
        self,
        obs: dict,
        noise: torch.Tensor | None = None,
        *,
        ddim_steps: int | None = None,
    ) -> torch.Tensor:
        """Eta = 0 DDIM through ``actor_ft``. Same flags and post-process as M6."""
        was_bc = self.bc.training
        was_ft = self.actor_ft.training
        self.bc.eval()
        self.actor_ft.eval()
        try:
            with m6_sample_flags():
                cond = self._cond(obs)
                batch = cond["state"].shape[0]
                if noise is None:
                    noise_t = torch.randn(
                        batch,
                        self.bc.pred_horizon,
                        self.bc.action_dim,
                        device=self.device,
                        dtype=torch.float32,
                    )
                else:
                    noise_t = torch.as_tensor(noise, dtype=torch.float32, device=self.device)
                    if noise_t.ndim == 2:
                        noise_t = noise_t.unsqueeze(0)
                    expected = (batch, self.bc.pred_horizon, self.bc.action_dim)
                    if tuple(noise_t.shape) != expected:
                        raise ValueError(f"noise shape {tuple(noise_t.shape)} != {expected}")
                steps = self.bc.ddim_steps if ddim_steps is None else int(ddim_steps)
                normalized = self.actor_ft.ddim_sample(cond, noise_t, ddim_steps=steps)
                return self.bc._finalize(self.bc.unnormalize_action(normalized))
        finally:
            self.bc.train(was_bc)
            self.actor_ft.train(was_ft)
            self.actor_ft.eval()

    @torch.no_grad()
    def sample_train(
        self,
        obs: dict,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stochastic DDIM (eta = 1). Returns the env chunk and the normalized chain.

        ``generator`` supplies the initial noise and every later shock. The
        same generator state reproduces the chain bit for bit.
        """
        self.actor_ft.eval()
        cond = self._cond(obs)
        batch = cond["state"].shape[0]
        noise = torch.randn(
            batch,
            self.bc.pred_horizon,
            self.bc.action_dim,
            device=self.device,
            dtype=torch.float32,
            generator=generator,
        )
        chain = stochastic_chain(
            self.actor_ft,
            cond,
            noise,
            eta=self.eta_train,
            min_sampling_std=self.min_sampling_std,
            randn_clip=self.randn_clip,
            generator=generator,
        )
        action = self.bc._finalize(self.bc.unnormalize_action(chain[:, -1]))
        return action, chain

    def log_prob(
        self,
        cond: dict,
        x_prev: torch.Tensor,
        x_next: torch.Tensor,
        step_index: torch.Tensor,
    ):
        """Elementwise Gaussian log-prob ``(B, horizon, action)``, plus std and mean.

        The mean matches eta = 1 sampling. The std is ``max(sigma, min_logprob_std)``.
        Gradients flow only through ``actor_ft``.
        """
        self.actor_ft.eval()
        return log_prob_at(
            self.actor_ft,
            x_prev,
            x_next,
            step_index,
            cond,
            eta=self.eta_train,
            min_logprob_std=self.min_logprob_std,
        )

    def mean_at(self, cond: dict, x_prev: torch.Tensor, step_index: torch.Tensor):
        """Eta = 1 mean and the un-floored sigma."""
        self.actor_ft.eval()
        return distribution_at(self.actor_ft, x_prev, step_index, cond, eta=self.eta_train)


class Eta0Policy:
    """Object ``rollout_episode`` can call. ``sample`` is eta = 0 through ``actor_ft``."""

    def __init__(self, actor: DPPOActor) -> None:
        bc = actor.bc
        self.actor = actor
        self.action_lo = bc.action_lo
        self.n_obs_steps = bc.n_obs_steps
        self.exec_horizon = bc.exec_horizon
        self.pred_horizon = bc.pred_horizon
        self.action_dim = bc.action_dim
        self.noise_shape = bc.noise_shape

    def sample(self, obs: dict, noise: torch.Tensor | None = None, *, ddim_steps: int | None = None) -> torch.Tensor:
        return self.actor.sample_eta0(obs, noise, ddim_steps=ddim_steps)
