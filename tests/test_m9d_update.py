"""PPO update loop on a tiny actor, a tiny critic, and a synthetic buffer. CPU only."""

from __future__ import annotations

import copy
import importlib.util

import numpy as np
import torch
from torch import nn

from aloha_pp.dppo.buffer import RolloutBuffer
from aloha_pp.dppo.checkpoint import bc_digest, build_payload, load_training, restore_training, save_training
from aloha_pp.dppo.collect import make_sampling_generator, make_seed_stream
from aloha_pp.dppo.critic import PrivilegedCritic
from aloha_pp.dppo.gae import RunningRewardScaler
from aloha_pp.dppo.ppo import ppo_surrogate
from aloha_pp.dppo.update import build_optimizers, build_schedulers, ppo_update


class TinyActor(nn.Module):
    """log_prob depends on actor_ft and matches itself when the weights do not change."""

    def __init__(self, horizon: int = 4, action_dim: int = 2) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.actor_ft = nn.Linear(self.action_dim, self.action_dim)
        self.device = torch.device("cpu")

    def _cond(self, obs: dict) -> dict:
        return obs

    def log_prob(self, cond, x_prev, x_next, step_index):
        # Stay inside the PPO clamp [-5, 2] so a weight change has a gradient.
        pred = self.actor_ft(x_prev)
        logp = 0.05 * torch.tanh(pred)
        std = torch.full_like(x_next, 0.1)
        return logp, std, pred


class TraceAdamW(torch.optim.AdamW):
    def __init__(self, params, *, tag: str, log: list, **kwargs):
        super().__init__(params, **kwargs)
        self.tag = tag
        self.log = log

    def step(self, closure=None):
        self.log.append((self.tag, "step"))
        return super().step(closure)

    def zero_grad(self, set_to_none=True):
        self.log.append((self.tag, "zero"))
        return super().zero_grad(set_to_none=set_to_none)


def _loss_kwargs(k: int = 2) -> dict:
    return {
        "reward_horizon": 2,
        "ft_denoising_steps": int(k),
        "gamma_denoising": 0.99,
        "clip_ploss_coef": 0.01,
        "clip_ploss_coef_base": 0.001,
        "clip_ploss_coef_rate": 3.0,
        "norm_adv": True,
        "clip_advantage_lower_quantile": 0.0,
        "clip_advantage_upper_quantile": 1.0,
        "clip_vloss_coef": None,
        "vf_coef": 0.5,
    }


def _obs(n_envs: int, n_obs: int, image: int, rng: np.random.Generator) -> dict:
    return {
        "agentview": rng.integers(0, 256, size=(n_envs, n_obs, image, image, 3), dtype=np.uint8),
        "wrist_cam_left": rng.integers(0, 256, size=(n_envs, n_obs, image, image, 3), dtype=np.uint8),
        "tcp_pose": rng.normal(size=(n_envs, n_obs, 7)).astype(np.float32),
        "gripper_opening": np.full((n_envs, n_obs, 1), 0.02, dtype=np.float32),
    }


def _make_buffer(
    actor: TinyActor,
    critic: PrivilegedCritic,
    *,
    n_steps: int,
    n_envs: int,
    chain_steps: int,
    seed: int = 0,
) -> RolloutBuffer:
    rng = np.random.default_rng(seed)
    horizon = actor.horizon
    action = actor.action_dim
    priv_dim = critic.priv_dim
    feat_dim = critic.feat_dim
    buffer = RolloutBuffer(
        n_steps,
        n_envs,
        image_hw=(4, 4),
        n_obs_steps=1,
        horizon=horizon,
        action_dim=action,
        chain_steps=chain_steps,
        priv_dim=priv_dim,
        feat_dim=feat_dim,
    )
    for _ in range(n_steps):
        obs = _obs(n_envs, 1, 4, rng)
        chain = rng.normal(size=(n_envs, chain_steps, horizon, action)).astype(np.float32)
        priv = rng.normal(size=(n_envs, priv_dim)).astype(np.float32)
        feat = rng.normal(size=(n_envs, feat_dim)).astype(np.float32)
        reward = rng.uniform(0.0, 5.0, size=(n_envs,)).astype(np.float64)
        buffer.add(
            obs,
            chain,
            priv,
            feat,
            reward,
            np.zeros(n_envs, dtype=bool),
            np.zeros(n_envs, dtype=bool),
            priv + 0.1,
            feat + 0.1,
        )
    buffer.set_after_last(
        rng.normal(size=(n_envs, priv_dim)).astype(np.float32),
        rng.normal(size=(n_envs, feat_dim)).astype(np.float32),
    )
    buffer.finalize(
        actor,
        critic,
        augment=False,
        reward_scale_running=False,
        reward_scale_const=1.0,
        gamma=0.999,
        gae_lambda=0.95,
        logprob_batch_size=8,
    )
    return buffer


def _critic() -> PrivilegedCritic:
    return PrivilegedCritic(4, 4, hidden=(16, 16, 16))


def _clone(module: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def _same(before: list[torch.Tensor], module: nn.Module) -> bool:
    return all(torch.equal(a, b.detach()) for a, b in zip(before, module.parameters()))


def _grads_cleared(module: nn.Module) -> bool:
    return all(p.grad is None for p in module.parameters())


def _opts(actor, critic, log: list):
    actor_opt = TraceAdamW(actor.actor_ft.parameters(), tag="actor", log=log, lr=5e-5, weight_decay=0.0)
    critic_opt = TraceAdamW(critic.parameters(), tag="critic", log=log, lr=1e-3, weight_decay=0.0)
    actor_sch, critic_sch = build_schedulers(
        actor_opt,
        critic_opt,
        n_train_itr=20,
        actor_lr=5e-5,
        critic_lr=1e-3,
        warmup_steps=2,
    )
    return actor_opt, critic_opt, actor_sch, critic_sch


def _run(actor, critic, buffer, log, **kwargs):
    actor_opt, critic_opt, actor_sch, critic_sch = _opts(actor, critic, log)
    stats = ppo_update(
        actor,
        critic,
        buffer,
        actor_opt,
        critic_opt,
        actor_sch,
        critic_sch,
        loss_kwargs=_loss_kwargs(buffer.denoising_steps),
        minibatch_generator=torch.Generator().manual_seed(1),
        **kwargs,
    )
    return stats, actor_sch, critic_sch


def test_warmup_keeps_actor_weights_and_clears_actor_grad():
    torch.manual_seed(0)
    actor = TinyActor()
    critic = _critic()
    # 2 * 2 * 2 denoising steps = 8 rows. batch 2 -> 4 batches. accumulate 2 -> two steps.
    buffer = _make_buffer(actor, critic, n_steps=2, n_envs=2, chain_steps=3)
    buffer.logprobs.fill(4.0)
    before_actor = _clone(actor.actor_ft)
    before_critic = _clone(critic)
    log: list = []
    stats, actor_sch, critic_sch = _run(
        actor,
        critic,
        buffer,
        log,
        iteration=0,
        update_epochs=1,
        batch_size=2,
        grad_accumulate=2,
        target_kl=1e-6,
        n_critic_warmup_itr=2,
    )
    assert stats["n_batches"] == 4
    assert stats["kl_early_stop"] is False
    assert _same(before_actor, actor.actor_ft)
    assert not _same(before_critic, critic)
    assert _grads_cleared(actor.actor_ft)
    assert _grads_cleared(critic)
    assert log == [
        ("critic", "step"),
        ("actor", "zero"),
        ("critic", "zero"),
        ("critic", "step"),
        ("actor", "zero"),
        ("critic", "zero"),
    ]
    assert actor_sch.last_epoch == 0
    assert critic_sch.last_epoch == 1


def test_grad_accumulate_steps_and_epoch_tail():
    torch.manual_seed(0)
    actor = TinyActor()
    critic = _critic()
    # 8 rows, batch 2 -> 4 batches. accumulate 3 -> one full group and a tail of 1.
    buffer = _make_buffer(actor, critic, n_steps=2, n_envs=2, chain_steps=3)
    log: list = []
    stats, _, _ = _run(
        actor,
        critic,
        buffer,
        log,
        iteration=2,
        update_epochs=1,
        batch_size=2,
        grad_accumulate=3,
        target_kl=None,
        n_critic_warmup_itr=2,
    )
    group = [("actor", "step"), ("critic", "step"), ("actor", "zero"), ("critic", "zero")]
    assert stats["n_batches"] == 4
    assert stats["kl_early_stop"] is False
    assert log == group + group

    actor_b = TinyActor()
    critic_b = _critic()
    # 6 rows, batch 2 -> 3 batches. accumulate 3 -> one group and no tail.
    buffer_b = _make_buffer(actor_b, critic_b, n_steps=3, n_envs=1, chain_steps=3)
    log_b: list = []
    stats_b, _, _ = _run(
        actor_b,
        critic_b,
        buffer_b,
        log_b,
        iteration=2,
        update_epochs=1,
        batch_size=2,
        grad_accumulate=3,
        target_kl=None,
        n_critic_warmup_itr=2,
    )
    assert stats_b["n_batches"] == 3
    assert log_b == group


def test_kl_stops_after_the_step_and_clears_grads():
    torch.manual_seed(0)
    actor = TinyActor()
    critic = _critic()
    buffer = _make_buffer(actor, critic, n_steps=2, n_envs=2, chain_steps=3)
    buffer.logprobs += 0.4
    flat = buffer.advantages.reshape(-1)
    flat[:] = np.linspace(-1.0, 4.0, flat.size)
    before_actor = _clone(actor.actor_ft)
    before_critic = _clone(critic)
    log: list = []
    stats, _, _ = _run(
        actor,
        critic,
        buffer,
        log,
        iteration=2,
        update_epochs=3,
        batch_size=2,
        grad_accumulate=2,
        target_kl=1e-6,
        n_critic_warmup_itr=2,
    )
    assert stats["kl_early_stop"] is True
    assert stats["n_batches"] == 2
    assert not _same(before_actor, actor.actor_ft)
    assert not _same(before_critic, critic)
    assert _grads_cleared(actor.actor_ft)
    assert _grads_cleared(critic)
    assert log == [
        ("actor", "step"),
        ("critic", "step"),
        ("actor", "zero"),
        ("critic", "zero"),
    ]


def test_loss_is_the_surrogate_tensor_without_an_extra_scale():
    torch.manual_seed(0)
    actor = TinyActor()
    critic = _critic()
    buffer = _make_buffer(actor, critic, n_steps=1, n_envs=1, chain_steps=3)
    buffer.advantages.fill(4.0)
    seen = {}

    def wrapped(new_logp, old_logp, advantages, returns, old_values, new_values, denoising_index, **kwargs):
        assert torch.allclose(advantages, torch.full_like(advantages, 4.0))
        assert kwargs["norm_adv"] is True
        assert kwargs["vf_coef"] == 0.5
        out = ppo_surrogate(
            new_logp,
            old_logp,
            advantages,
            returns,
            old_values,
            new_values,
            denoising_index,
            **kwargs,
        )
        loss = new_values.sum()
        params = [p for p in critic.parameters() if p.requires_grad]
        seen["expected"] = [
            g.detach().clone() for g in torch.autograd.grad(loss, params, retain_graph=True)
        ]
        out = dict(out)
        out["pg_loss"] = out["pg_loss"].detach()
        out["value_loss"] = out["value_loss"].detach()
        out["loss"] = loss
        return out

    import aloha_pp.dppo.update as update_mod

    original = update_mod.ppo_surrogate
    update_mod.ppo_surrogate = wrapped
    try:
        log: list = []
        actor_opt, critic_opt, actor_sch, critic_sch = _opts(actor, critic, log)

        class Grab(TraceAdamW):
            def step(self, closure=None):
                if self.tag == "critic":
                    seen["actual"] = [
                        p.grad.detach().clone() for p in critic.parameters() if p.grad is not None
                    ]
                return super().step(closure)

        # Rebuild so the grab subclass records the gradient that backward wrote.
        log.clear()
        actor_opt = Grab(actor.actor_ft.parameters(), tag="actor", log=log, lr=5e-5, weight_decay=0.0)
        critic_opt = Grab(critic.parameters(), tag="critic", log=log, lr=1e-3, weight_decay=0.0)
        actor_sch, critic_sch = build_schedulers(
            actor_opt, critic_opt, n_train_itr=20, warmup_steps=2, actor_lr=5e-5, critic_lr=1e-3
        )
        ppo_update(
            actor,
            critic,
            buffer,
            actor_opt,
            critic_opt,
            actor_sch,
            critic_sch,
            iteration=2,
            update_epochs=1,
            batch_size=8,
            grad_accumulate=1,
            target_kl=None,
            n_critic_warmup_itr=2,
            loss_kwargs=_loss_kwargs(buffer.denoising_steps),
            minibatch_generator=torch.Generator().manual_seed(0),
        )
    finally:
        update_mod.ppo_surrogate = original

    assert len(seen["actual"]) == len(seen["expected"])
    for actual, expected in zip(seen["actual"], seen["expected"]):
        assert torch.allclose(actual, expected)
        assert not torch.allclose(actual, expected * 0.5)


def test_first_batch_ratio_matches_stored_logprob():
    torch.manual_seed(0)
    actor = TinyActor()
    critic = _critic()
    buffer = _make_buffer(actor, critic, n_steps=2, n_envs=2, chain_steps=3)
    ratios = []
    import aloha_pp.dppo.update as update_mod

    original = update_mod.ppo_surrogate

    def wrapped(*args, **kwargs):
        out = original(*args, **kwargs)
        ratios.append(float(out["ratio"]))
        return out

    update_mod.ppo_surrogate = wrapped
    try:
        log: list = []
        _run(
            actor,
            critic,
            buffer,
            log,
            iteration=0,
            update_epochs=1,
            batch_size=2,
            grad_accumulate=4,
            target_kl=None,
            n_critic_warmup_itr=2,
        )
    finally:
        update_mod.ppo_surrogate = original
    assert ratios
    assert abs(ratios[0] - 1.0) < 1e-5


def test_actor_scheduler_steps_only_after_warmup():
    torch.manual_seed(0)
    actor = TinyActor()
    critic = _critic()
    buffer = _make_buffer(actor, critic, n_steps=1, n_envs=1, chain_steps=3)
    log: list = []
    actor_opt, critic_opt, actor_sch, critic_sch = _opts(actor, critic, log)
    common = dict(
        update_epochs=1,
        batch_size=4,
        grad_accumulate=1,
        target_kl=None,
        n_critic_warmup_itr=2,
        loss_kwargs=_loss_kwargs(buffer.denoising_steps),
        minibatch_generator=torch.Generator().manual_seed(0),
    )
    ppo_update(
        actor, critic, buffer, actor_opt, critic_opt, actor_sch, critic_sch, iteration=1, **common
    )
    assert actor_sch.last_epoch == 0
    assert critic_sch.last_epoch == 1
    ppo_update(
        actor, critic, buffer, actor_opt, critic_opt, actor_sch, critic_sch, iteration=2, **common
    )
    assert actor_sch.last_epoch == 1
    assert critic_sch.last_epoch == 2


def test_build_optimizers_use_adamw_and_zero_decay():
    actor = TinyActor()
    critic = _critic()
    actor_opt, critic_opt = build_optimizers(actor, critic)
    assert isinstance(actor_opt, torch.optim.AdamW)
    assert isinstance(critic_opt, torch.optim.AdamW)
    assert actor_opt.param_groups[0]["lr"] == 5e-5
    assert critic_opt.param_groups[0]["lr"] == 1e-3
    assert actor_opt.param_groups[0]["weight_decay"] == 0.0
    assert critic_opt.param_groups[0]["weight_decay"] == 0.0
    assert sum(1 for _ in actor_opt.param_groups[0]["params"]) == sum(
        1 for _ in actor.actor_ft.parameters()
    )


def _same_tree(left, right) -> None:
    if isinstance(left, torch.Tensor):
        assert torch.equal(left.detach().cpu(), right.detach().cpu())
        return
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same_tree(left[key], right[key])
        return
    if isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            _same_tree(a, b)
        return
    assert left == right


def _resume_cfg() -> dict:
    path = __import__("pathlib").Path(__file__).resolve().with_name("test_m9d_checkpoint.py")
    spec = importlib.util.spec_from_file_location("m9d_checkpoint_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._cfg()


def _stack():
    actor = TinyActor()
    critic = _critic()
    actor_opt, critic_opt = build_optimizers(actor, critic, actor_lr=5e-5, critic_lr=1e-3)
    actor_sch, critic_sch = build_schedulers(
        actor_opt, critic_opt, n_train_itr=20, actor_lr=5e-5, critic_lr=1e-3, warmup_steps=0
    )
    sampling = make_sampling_generator("cpu", 11)
    augment = make_sampling_generator("cpu", 12)
    minibatch = make_sampling_generator("cpu", 13)
    torch.randn(4, generator=sampling)
    torch.randn(4, generator=augment)
    torch.randn(4, generator=minibatch)
    return actor, critic, actor_opt, critic_opt, actor_sch, critic_sch, sampling, augment, minibatch


def _load_stack(actor_sd, critic_sd, aopt_sd, copt_sd, asch_sd, csch_sd, gens):
    actor = TinyActor()
    actor.load_state_dict(actor_sd)
    critic = _critic()
    critic.load_state_dict(critic_sd)
    actor_opt, critic_opt = build_optimizers(actor, critic, actor_lr=5e-5, critic_lr=1e-3)
    actor_opt.load_state_dict(aopt_sd)
    critic_opt.load_state_dict(copt_sd)
    actor_sch, critic_sch = build_schedulers(
        actor_opt, critic_opt, n_train_itr=20, actor_lr=5e-5, critic_lr=1e-3, warmup_steps=0
    )
    actor_sch.load_state_dict(asch_sd)
    critic_sch.load_state_dict(csch_sd)
    sampling = make_sampling_generator("cpu", 0)
    augment = make_sampling_generator("cpu", 0)
    minibatch = make_sampling_generator("cpu", 0)
    sampling.set_state(gens[0])
    augment.set_state(gens[1])
    minibatch.set_state(gens[2])
    return actor, critic, actor_opt, critic_opt, actor_sch, critic_sch, sampling, augment, minibatch


def test_resume_second_update_matches_continuous(tmp_path):
    """Two updates match one update, a checkpoint, a fresh restore, and one more update."""
    torch.manual_seed(0)
    np.random.seed(0)
    actor, critic, actor_opt, critic_opt, actor_sch, critic_sch, sampling, augment, minibatch = _stack()
    buffer = _make_buffer(actor, critic, n_steps=2, n_envs=2, chain_steps=3, seed=4)
    init = {
        "actor": copy.deepcopy(actor.state_dict()),
        "critic": copy.deepcopy(critic.state_dict()),
        "actor_opt": copy.deepcopy(actor_opt.state_dict()),
        "critic_opt": copy.deepcopy(critic_opt.state_dict()),
        "actor_sch": copy.deepcopy(actor_sch.state_dict()),
        "critic_sch": copy.deepcopy(critic_sch.state_dict()),
        "gens": (sampling.get_state().clone(), augment.get_state().clone(), minibatch.get_state().clone()),
    }
    common = dict(
        update_epochs=1,
        batch_size=4,
        grad_accumulate=1,
        target_kl=None,
        n_critic_warmup_itr=0,
        loss_kwargs=_loss_kwargs(buffer.denoising_steps),
    )
    ppo_update(
        actor, critic, buffer, actor_opt, critic_opt, actor_sch, critic_sch,
        iteration=0, minibatch_generator=minibatch, **common,
    )
    ppo_update(
        actor, critic, buffer, actor_opt, critic_opt, actor_sch, critic_sch,
        iteration=1, minibatch_generator=minibatch, **common,
    )
    parts = _load_stack(
        init["actor"], init["critic"], init["actor_opt"], init["critic_opt"],
        init["actor_sch"], init["critic_sch"], init["gens"],
    )
    actor_b, critic_b, aopt_b, copt_b, asch_b, csch_b, sampling_b, augment_b, minibatch_b = parts
    ppo_update(
        actor_b, critic_b, buffer, aopt_b, copt_b, asch_b, csch_b,
        iteration=0, minibatch_generator=minibatch_b, **common,
    )
    cfg = _resume_cfg()
    bc = tmp_path / "m6.pt"
    bc.write_bytes(b"m6")
    digest = bc_digest(bc)
    scaler = RunningRewardScaler(2, cliprew=10.0, gamma=0.99)
    stream = make_seed_stream(cfg)
    payload = build_payload(
        actor=actor_b,
        critic=critic_b,
        actor_opt=aopt_b,
        critic_opt=copt_b,
        actor_sched=asch_b,
        critic_sched=csch_b,
        scaler=scaler,
        stream=stream,
        sampling_gen=sampling_b,
        augment_gen=augment_b,
        minibatch_gen=minibatch_b,
        cfg=cfg,
        bc_path=bc,
        bc_sha256=digest,
        completed_iterations=1,
        transitions=8,
        best_val=0,
    )
    path = tmp_path / "ckpt_last.pt"
    save_training(path, payload)
    # Different seeds from path A, so a missed restore cannot pass by accident.
    fresh_actor = TinyActor()
    fresh_critic = _critic()
    fresh_aopt, fresh_copt = build_optimizers(fresh_actor, fresh_critic, actor_lr=5e-5, critic_lr=1e-3)
    fresh_asch, fresh_csch = build_schedulers(
        fresh_aopt, fresh_copt, n_train_itr=20, actor_lr=5e-5, critic_lr=1e-3, warmup_steps=0
    )
    fresh_sampling = make_sampling_generator("cpu", 1)
    fresh_augment = make_sampling_generator("cpu", 2)
    fresh_minibatch = make_sampling_generator("cpu", 3)
    fresh = (
        fresh_actor, fresh_critic, fresh_aopt, fresh_copt, fresh_asch, fresh_csch,
        fresh_sampling, fresh_augment, fresh_minibatch,
    )
    loaded = load_training(path, torch.device("cpu"))
    restore_training(
        actor=fresh[0],
        critic=fresh[1],
        actor_opt=fresh[2],
        critic_opt=fresh[3],
        actor_sched=fresh[4],
        critic_sched=fresh[5],
        scaler=RunningRewardScaler(2, cliprew=10.0, gamma=0.99),
        stream=make_seed_stream(cfg),
        sampling_gen=fresh[6],
        augment_gen=fresh[7],
        minibatch_gen=fresh[8],
        payload=loaded,
        bc_sha256=digest,
        cfg=cfg,
    )
    ppo_update(
        fresh[0], fresh[1], buffer, fresh[2], fresh[3], fresh[4], fresh[5],
        iteration=1, minibatch_generator=fresh[8], **common,
    )
    _same_tree(actor.actor_ft.state_dict(), fresh[0].actor_ft.state_dict())
    _same_tree(critic.state_dict(), fresh[1].state_dict())
    _same_tree(actor_opt.state_dict(), fresh[2].state_dict())
    _same_tree(critic_opt.state_dict(), fresh[3].state_dict())
    _same_tree(sampling.get_state(), fresh[6].get_state())
    _same_tree(augment.get_state(), fresh[7].get_state())
    _same_tree(minibatch.get_state(), fresh[8].get_state())
