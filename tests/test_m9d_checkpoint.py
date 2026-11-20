"""Checkpoint round-trip and the M6 sha256 resume guard. No environment."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from aloha_pp.dppo.checkpoint import (
    FORMAT,
    assert_eval_source,
    assert_resume_directory,
    bc_digest,
    build_payload,
    load_training,
    restore_training,
    save_training,
    seed_everything,
)
from aloha_pp.dppo.collect import make_sampling_generator, make_seed_stream
from aloha_pp.dppo.critic import PrivilegedCritic
from aloha_pp.dppo.gae import RunningRewardScaler
from aloha_pp.dppo.update import build_optimizers, build_schedulers


class _Actor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.actor_ft = nn.Linear(3, 3)
        self.device = torch.device("cpu")


def _cfg() -> dict:
    return {
        "seed": 0,
        "n_envs": 2,
        "n_steps": 4,
        "n_train_itr": 20,
        "total_transitions": 160,
        "gamma": 0.999,
        "gae_lambda": 0.95,
        "gamma_denoising": 0.99,
        "clip_ploss_coef": 0.01,
        "clip_ploss_coef_base": 0.001,
        "clip_ploss_coef_rate": 3.0,
        "norm_adv": True,
        "clip_advantage_lower_quantile": 0.0,
        "clip_advantage_upper_quantile": 1.0,
        "clip_vloss_coef": None,
        "target_kl": 1.0,
        "update_epochs": 2,
        "batch_size": 8,
        "grad_accumulate": 1,
        "logprob_batch_size": 8,
        "actor_lr": 5e-5,
        "critic_lr": 1e-3,
        "actor_weight_decay": 0.0,
        "critic_weight_decay": 0.0,
        "max_grad_norm": None,
        "n_critic_warmup_itr": 2,
        "vf_coef": 0.5,
        "ent_coef": 0.0,
        "use_bc_loss": False,
        "reward_scale_running": True,
        "reward_scale_const": 1.0,
        "reward_scale_gamma": 0.99,
        "reward_scale_clip": 10.0,
        "augment": True,
        "shift_pad": 4,
        "reward_horizon": 8,
        "ft_denoising_steps": 8,
        "ddim_steps": 8,
        "eta": 1.0,
        "eta_eval": 0.0,
        "min_sampling_denoising_std": 0.1,
        "min_logprob_denoising_std": 0.1,
        "randn_clip_value": 3.0,
        "n_obs_steps": 2,
        "pred_horizon": 16,
        "exec_horizon": 8,
        "action_dim": 8,
        "priv_dim": 4,
        "feat_dim": 4,
        "critic_hidden": [8, 8, 8],
        "timeout_s": 25.0,
        "shaped_reward": False,
        "success_reward": 1.0,
        "staged_reward": {"enabled": False, "both_contact": 0.1},
        "train_seed_start": 10000,
        "val_seed_start": 20000,
        "n_val_episodes": 16,
        "val_video_seed": 20000,
        "eval_seed_start": 0,
        "eval_seed_count": 50,
        "lr_scheduler": "cosine",
        "lr_warmup_steps": 2,
        "checkpoint_select": "best_val",
    }


def _bundle(cfg):
    torch.manual_seed(2)
    np.random.seed(2)
    actor = _Actor()
    critic = PrivilegedCritic(4, 4, hidden=(8, 8, 8))
    actor_opt, critic_opt = build_optimizers(actor, critic, actor_lr=5e-5, critic_lr=1e-3)
    actor_sched, critic_sched = build_schedulers(
        actor_opt, critic_opt, n_train_itr=20, warmup_steps=2, actor_lr=5e-5, critic_lr=1e-3
    )
    scaler = RunningRewardScaler(2, cliprew=10.0, gamma=0.99)
    scaler(np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    stream = make_seed_stream(cfg)
    stream.take(5)
    sampling = make_sampling_generator("cpu", 7)
    augment = make_sampling_generator("cpu", 8)
    minibatch = make_sampling_generator("cpu", 9)
    torch.randn(3, generator=sampling)
    torch.randn(3, generator=augment)
    loss = critic(torch.zeros(2, 4), torch.zeros(2, 4)).sum() + actor.actor_ft(torch.zeros(2, 3)).sum()
    loss.backward()
    actor_opt.step()
    critic_opt.step()
    actor_sched.step()
    critic_sched.step()
    return actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch


def _snapshot(actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch):
    return {
        "actor": {k: v.detach().clone() for k, v in actor.actor_ft.state_dict().items()},
        "critic": {k: v.detach().clone() for k, v in critic.state_dict().items()},
        "actor_opt": copy.deepcopy(actor_opt.state_dict()),
        "critic_opt": copy.deepcopy(critic_opt.state_dict()),
        "actor_sched": copy.deepcopy(actor_sched.state_dict()),
        "critic_sched": copy.deepcopy(critic_sched.state_dict()),
        "scaler": scaler.state_dict(),
        "stream": int(stream.next),
        "sampling": sampling.get_state().clone(),
        "augment": augment.get_state().clone(),
        "minibatch": minibatch.get_state().clone(),
        "torch": torch.get_rng_state().clone(),
        "numpy": copy.deepcopy(np.random.get_state()),
    }


def _same_tree(left, right) -> None:
    if isinstance(left, torch.Tensor):
        assert torch.equal(left.cpu(), right.cpu())
        return
    if isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
        return
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same_tree(left[key], right[key])
        return
    if isinstance(left, tuple):
        assert isinstance(right, tuple) and len(left) == len(right)
        for a, b in zip(left, right):
            _same_tree(a, b)
        return
    assert left == right


def test_save_load_restores_every_state(tmp_path):
    cfg = _cfg()
    parts = _bundle(cfg)
    actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch = parts
    bc = tmp_path / "m6.pt"
    bc.write_bytes(b"m6-bytes")
    digest = bc_digest(bc)
    payload = build_payload(
        actor=actor,
        critic=critic,
        actor_opt=actor_opt,
        critic_opt=critic_opt,
        actor_sched=actor_sched,
        critic_sched=critic_sched,
        scaler=scaler,
        stream=stream,
        sampling_gen=sampling,
        augment_gen=augment,
        minibatch_gen=minibatch,
        cfg=cfg,
        bc_path=bc,
        bc_sha256=digest,
        completed_iterations=3,
        transitions=24,
        best_val=1,
    )
    path = tmp_path / "ckpt_last.pt"
    save_training(path, payload)
    expected = _snapshot(
        actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch
    )
    with torch.no_grad():
        actor.actor_ft.weight.add_(1)
        critic.mlp.layers[0].weight.add_(1)
    actor_opt.param_groups[0]["lr"] = 1.0
    stream.next = 1
    sampling.manual_seed(99)
    augment.manual_seed(98)
    minibatch.manual_seed(97)
    torch.manual_seed(50)
    np.random.seed(50)
    scaler.ret[:] = 9
    loaded = load_training(path, torch.device("cpu"))
    restored = restore_training(
        actor=actor,
        critic=critic,
        actor_opt=actor_opt,
        critic_opt=critic_opt,
        actor_sched=actor_sched,
        critic_sched=critic_sched,
        scaler=scaler,
        stream=stream,
        sampling_gen=sampling,
        augment_gen=augment,
        minibatch_gen=minibatch,
        payload=loaded,
        bc_sha256=digest,
        cfg=cfg,
    )
    assert restored == {"completed_iterations": 3, "transitions": 24, "best_val": 1}
    got = _snapshot(
        actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch
    )
    _same_tree(expected, got)


def test_resume_rejects_a_different_m6_sha256(tmp_path):
    cfg = _cfg()
    parts = _bundle(cfg)
    actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch = parts
    first = tmp_path / "m6.pt"
    second = tmp_path / "other.pt"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    payload = build_payload(
        actor=actor,
        critic=critic,
        actor_opt=actor_opt,
        critic_opt=critic_opt,
        actor_sched=actor_sched,
        critic_sched=critic_sched,
        scaler=scaler,
        stream=stream,
        sampling_gen=sampling,
        augment_gen=augment,
        minibatch_gen=minibatch,
        cfg=cfg,
        bc_path=first,
        bc_sha256=bc_digest(first),
        completed_iterations=1,
        transitions=8,
        best_val=0,
    )
    try:
        restore_training(
            actor=actor,
            critic=critic,
            actor_opt=actor_opt,
            critic_opt=critic_opt,
            actor_sched=actor_sched,
            critic_sched=critic_sched,
            scaler=scaler,
            stream=stream,
            sampling_gen=sampling,
            augment_gen=augment,
            minibatch_gen=minibatch,
            payload=payload,
            bc_sha256=bc_digest(second),
            cfg=cfg,
        )
        raise AssertionError("different M6 sha256 was accepted")
    except RuntimeError as exc:
        assert "sha256" in str(exc)


def test_resume_rejects_a_training_config_change(tmp_path):
    cfg = _cfg()
    parts = _bundle(cfg)
    actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch = parts
    bc = tmp_path / "m6.pt"
    bc.write_bytes(b"m6")
    digest = bc_digest(bc)
    payload = build_payload(
        actor=actor,
        critic=critic,
        actor_opt=actor_opt,
        critic_opt=critic_opt,
        actor_sched=actor_sched,
        critic_sched=critic_sched,
        scaler=scaler,
        stream=stream,
        sampling_gen=sampling,
        augment_gen=augment,
        minibatch_gen=minibatch,
        cfg=cfg,
        bc_path=bc,
        bc_sha256=digest,
        completed_iterations=1,
        transitions=8,
        best_val=0,
    )
    changed = dict(cfg)
    changed["gamma"] = 0.9
    try:
        restore_training(
            actor=actor,
            critic=critic,
            actor_opt=actor_opt,
            critic_opt=critic_opt,
            actor_sched=actor_sched,
            critic_sched=critic_sched,
            scaler=scaler,
            stream=stream,
            sampling_gen=sampling,
            augment_gen=augment,
            minibatch_gen=minibatch,
            payload=payload,
            bc_sha256=digest,
            cfg=changed,
        )
        raise AssertionError("changed gamma was accepted")
    except RuntimeError as exc:
        assert "gamma" in str(exc)


def _restore_kwargs(payload):
    return dict(
        actor=None,
        critic=None,
        actor_opt=None,
        critic_opt=None,
        actor_sched=None,
        critic_sched=None,
        scaler=None,
        stream=None,
        sampling_gen=None,
        augment_gen=None,
        minibatch_gen=None,
        payload=payload,
        bc_sha256="unused",
        cfg={},
    )


def test_same_config_seed_builds_identical_critic_first_layer():
    """Two constructions from one seed match. A burned RNG cannot leak in."""

    def first_weight(seed: int) -> torch.Tensor:
        torch.manual_seed(999)
        np.random.seed(999)
        _ = torch.randn(64)
        seed_everything(seed)
        # Policy init consumes the global RNG before the critic. A linear stands in.
        _ = nn.Linear(8, 8)
        critic = PrivilegedCritic(4, 4, hidden=(8, 8, 8))
        return critic.mlp.layers[0].weight.detach().cpu().clone()

    left = first_weight(0)
    right = first_weight(0)
    assert torch.equal(left, right)
    assert not torch.equal(left, first_weight(1))


def test_train_and_benchmark_seed_before_network_init():
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    main = (root / "scripts" / "m9_train.py").read_text(encoding="utf-8").split("def main", 1)[1]
    assert main.index("seed_everything(") < main.index("load_checkpoint(")
    assert main.index("load_checkpoint(") < main.index("_build(")
    assert main.index("_build(") < main.index("restore_training(")
    benchmark = (root / "src" / "aloha_pp" / "dppo" / "benchmark.py").read_text(encoding="utf-8")
    body = benchmark.split("def run_benchmark", 1)[1]
    assert body.index("seed_everything(") < body.index("load_checkpoint(")
    assert body.index("load_checkpoint(") < body.index("PrivilegedCritic(")


def test_resume_rejects_a_non_train_purpose():
    for purpose in ("benchmark", None):
        payload = {"format": FORMAT, "purpose": purpose}
        try:
            restore_training(**_restore_kwargs(payload))
            raise AssertionError(f"purpose {purpose!r} was accepted")
        except RuntimeError as exc:
            assert "purpose" in str(exc)


def test_eval_refuses_wrong_purpose_or_bc_sha256(tmp_path):
    bc = tmp_path / "m6.pt"
    bc.write_bytes(b"m6-bytes")
    digest = bc_digest(bc)
    try:
        assert_eval_source({"purpose": "benchmark", "bc_sha256": digest}, digest)
        raise AssertionError("benchmark purpose was accepted")
    except RuntimeError as exc:
        assert "purpose" in str(exc)
    try:
        assert_eval_source({"purpose": "train", "bc_sha256": "0" * 64}, digest)
        raise AssertionError("sha mismatch was accepted")
    except RuntimeError as exc:
        assert "sha256" in str(exc)
    assert_eval_source({"purpose": "train", "bc_sha256": digest}, digest) is None


def test_resume_out_must_be_the_checkpoint_directory(tmp_path):
    out = tmp_path / "train"
    out.mkdir()
    resume = out / "ckpt_last.pt"
    assert_resume_directory(out, resume) is None
    other = tmp_path / "elsewhere"
    other.mkdir()
    try:
        assert_resume_directory(other, resume)
        raise AssertionError("a different --out was accepted")
    except SystemExit as exc:
        assert "must be the directory" in str(exc)


def test_failed_save_keeps_the_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "ckpt_last.pt"
    path.write_bytes(b"previous")

    def boom(*_args, **_kwargs):
        raise RuntimeError("disk")

    monkeypatch.setattr("aloha_pp.dppo.checkpoint.torch.save", boom)
    try:
        save_training(path, {"format": FORMAT})
        raise AssertionError("the failed save returned")
    except RuntimeError as exc:
        assert "disk" in str(exc)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.glob(".*tmp")) == []
