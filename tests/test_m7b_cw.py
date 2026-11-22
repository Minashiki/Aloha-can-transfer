"""M7b-CW critic warmup. CPU and synthetic batches. Nothing here steps a simulator."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from aloha_pp.rl.checkpoint import build_models, load_training
from aloha_pp.rl.nets import SquashedGaussianActor, TwinCritic
from aloha_pp.rl.sac import SAC, sac_step
from aloha_pp.rl.spec import privileged_dim
from aloha_pp.rl.trainer import train
from aloha_pp.robot import repo_root


def _nets() -> tuple[SquashedGaussianActor, TwinCritic]:
    actor = SquashedGaussianActor(
        4, 3, hidden=8, n_layers=1, noise_scale=1.5, use_layer_norm=False,
    )
    critic = TwinCritic(
        privileged_dim(), 4, 3, hidden=8, n_layers=1, use_layer_norm=False,
    )
    return actor, critic


def _agent(lr: float = 1e-2) -> SAC:
    actor, critic = _nets()
    return SAC(actor, critic, lr=lr, gamma=0.99, tau=0.005, target_entropy=0.0)


def _pair() -> tuple[SAC, SAC]:
    torch.manual_seed(0)
    first = _agent()
    torch.manual_seed(0)
    second = _agent()
    return first, second


def _batch(seed: int, feat: int = 4, act: int = 3, n: int = 8) -> dict[str, torch.Tensor]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    priv = privileged_dim()

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator)

    return {
        "reward": draw(n, 1),
        "terminated": torch.zeros(n, 1),
        "next_feat": draw(n, feat),
        "next_priv": draw(n, priv),
        "priv": draw(n, priv),
        "feat": draw(n, feat),
        "action": draw(n, act),
    }


def _cloned(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


def _same_tensors(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> bool:
    if left.keys() != right.keys():
        return False
    return all(torch.equal(left[key], right[key]) for key in left)


def _adam_equal(left: torch.optim.Optimizer, right: torch.optim.Optimizer) -> bool:
    one = left.state_dict()
    two = right.state_dict()
    if len(one["state"]) != len(two["state"]):
        return False
    for left_state, right_state in zip(one["state"].values(), two["state"].values()):
        if left_state.keys() != right_state.keys():
            return False
        for key in left_state:
            if torch.is_tensor(left_state[key]):
                if not torch.equal(left_state[key], right_state[key]):
                    return False
            elif left_state[key] != right_state[key]:
                return False
    return one["param_groups"][0]["lr"] == two["param_groups"][0]["lr"]


def test_n0_update_matches_the_direct_path() -> None:
    direct, wrapped = _pair()
    assert _same_tensors(_cloned(direct.actor), _cloned(wrapped.actor))
    assert torch.equal(direct.log_alpha, wrapped.log_alpha)
    for step in range(3):
        batch = _batch(100 + step)
        torch.manual_seed(10 + step)
        direct.update(batch)
        torch.manual_seed(10 + step)
        sac_step(wrapped, batch, updates_done=step, warmup_updates=0)
    assert _same_tensors(_cloned(direct.actor), _cloned(wrapped.actor))
    assert _same_tensors(_cloned(direct.critic), _cloned(wrapped.critic))
    assert _same_tensors(_cloned(direct.target), _cloned(wrapped.target))
    assert torch.equal(direct.log_alpha, wrapped.log_alpha)
    assert _adam_equal(direct.actor_opt, wrapped.actor_opt)
    assert _adam_equal(direct.critic_opt, wrapped.critic_opt)
    assert _adam_equal(direct.alpha_opt, wrapped.alpha_opt)


def test_warmup_freezes_actor_and_alpha_until_the_next_update() -> None:
    torch.manual_seed(0)
    agent = _agent()
    actor_before = _cloned(agent.actor)
    critic_before = _cloned(agent.critic)
    target_before = _cloned(agent.target)
    alpha_before = agent.log_alpha.detach().clone()
    warmup = 3
    for step in range(warmup):
        stats = sac_step(agent, _batch(step), updates_done=step, warmup_updates=warmup)
        assert stats["actor_loss"] is None
        assert stats["alpha_loss"] is None
        assert stats["logp_mean"] is None
        assert stats["actor_abs_mean"] is None
        assert stats["alpha"] == pytest.approx(1.0)
        assert math.isfinite(stats["critic_loss"])
    assert _same_tensors(_cloned(agent.actor), actor_before)
    assert torch.equal(agent.log_alpha.detach(), alpha_before)
    assert agent.actor_opt.state_dict()["state"] == {}
    assert agent.alpha_opt.state_dict()["state"] == {}
    assert not _same_tensors(_cloned(agent.critic), critic_before)
    assert not _same_tensors(_cloned(agent.target), target_before)
    released = sac_step(agent, _batch(99), updates_done=warmup, warmup_updates=warmup)
    assert released["actor_loss"] is not None
    assert released["logp_mean"] is not None
    assert not _same_tensors(_cloned(agent.actor), actor_before)
    assert agent.actor_opt.state_dict()["state"] != {}


class _Policy:
    noise_shape = (2, 2)

    def eval(self) -> None:
        return None

    def requires_grad_(self, _enabled: bool) -> None:
        return None

    def encode_actor_obs(self, obs: dict) -> torch.Tensor:
        n = int(next(iter(obs.values())).shape[0])
        return torch.zeros((n, 4), dtype=torch.float32)

    def sample(self, _obs, noise) -> torch.Tensor:
        return torch.zeros((int(noise.shape[0]), *self.noise_shape), dtype=torch.float32)


class _Vec:
    def reset(self, seeds, indices=None, record_index=None):
        del indices, record_index
        n = len(seeds)
        return {
            "obs": {"agentview": np.zeros((n, 1), dtype=np.float32)},
            "priv": np.zeros((n, privileged_dim()), dtype=np.float32),
        }

    def step(self, chunks, active=None):
        del active
        n = int(np.asarray(chunks).shape[0])
        return {
            "obs": {"agentview": np.zeros((n, 1), dtype=np.float32)},
            "priv": np.zeros((n, privileged_dim()), dtype=np.float32),
            "reward": np.ones(n, dtype=np.float32),
            "terminated": np.ones(n, dtype=bool),
            "truncated": np.zeros(n, dtype=bool),
            "info": [{"n_control": 1} for _ in range(n)],
        }

    def close(self) -> None:
        return None


def _model_cfg() -> dict:
    return {
        "noise_scale": 1.5,
        "sac": {
            "layer_size": 8,
            "num_layers": 1,
            "log_std_init": 0.0,
            "log_std_min": -20.0,
            "log_std_max": 2.0,
            "use_layer_norm": False,
            "actor_lr": 1e-2,
            "discount": 0.99,
            "tau": 0.005,
            "target_entropy": 0.0,
            "batch_size": 4,
            "utd": 1,
        },
    }


def _train_cfg(bc: Path, **updates) -> dict:
    cfg = {
        "n_envs": 4,
        "total_env_steps": 4,
        "init_rollout_steps": 0,
        "sac": _model_cfg()["sac"],
        "val_every": 0,
        "n_val_episodes": 2,
        "eval_seed_start": 0,
        "eval_seed_count": 50,
        "val_seed_start": 20000,
        "train_seed_start": 10000,
        "seed": 0,
        "replay_capacity": 32,
        "log_every": 4,
        "val_at_end": False,
        "video_fps": 10,
        "video_max_mb": 2.0,
        "checkpoint_select": "best_val",
        "save_every": 0,
        "save_replay": False,
        "noise_scale": 1.5,
        "timeout_s": 25.0,
        "staged_reward": {"enabled": False},
        "n_obs_steps": 2,
        "pred_horizon": 16,
        "exec_horizon": 8,
        "action_dim": 4,
        "bc_checkpoint": str(bc),
        "bc_checkpoint_resolved": str(bc),
    }
    warmup = updates.pop("critic_warmup_updates", None)
    cfg.update(updates)
    if warmup is not None:
        cfg["sac"] = dict(cfg["sac"])
        cfg["sac"]["critic_warmup_updates"] = int(warmup)
    return cfg


def _run(tmp_path: Path, monkeypatch, *, resumed=None, actor=None, agent=None, **updates):
    monkeypatch.setattr("aloha_pp.rl.trainer.make_vec", lambda n, setup, live_viewer: _Vec())
    tmp_path.mkdir(parents=True, exist_ok=True)
    bc = tmp_path / "bc.pt"
    if not bc.is_file():
        bc.write_bytes(b"bc")
    out = tmp_path / "out"
    if actor is None or agent is None:
        torch.manual_seed(0)
        np.random.seed(0)
        actor, agent = build_models(4, 4, _model_cfg(), torch.device("cpu"))
    train(
        _train_cfg(bc, **updates),
        policy=_Policy(),
        actor=actor,
        agent=agent,
        out_dir=out,
        device=torch.device("cpu"),
        live_viewer=False,
        resumed=resumed,
    )
    return out, actor, agent


def _train_records(out: Path) -> list[dict]:
    records = []
    for line in (out / "train_log.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("event") == "train":
            records.append(record)
    return records


def test_disabled_warmup_checkpoint_matches_a_run_without_the_key(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    actor, agent = build_models(4, 4, _model_cfg(), torch.device("cpu"))
    before = _cloned(actor)
    out, actor, _agent = _run(
        tmp_path, monkeypatch, actor=actor, agent=agent, total_env_steps=8,
    )
    assert not _same_tensors(_cloned(actor), before)
    blob = torch.load(out / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert "n_updates" not in blob
    for record in _train_records(out):
        assert "critic_warmup" not in record
        assert set(record) >= {
            "event", "env_steps", "vec_steps", "replay", "episodes", "episode_successes",
            "steps_per_s", "warming", "critic_loss", "actor_loss", "alpha", "logp_mean",
            "q_mean", "q_max", "target_q_mean", "target_q_max", "actor_abs_mean",
        }


def test_enabled_warmup_logs_the_flag_and_keeps_actor_fields_null(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    actor, agent = build_models(4, 4, _model_cfg(), torch.device("cpu"))
    before = _cloned(actor)
    alpha_before = agent.log_alpha.detach().clone()
    out, actor, agent = _run(
        tmp_path,
        monkeypatch,
        actor=actor,
        agent=agent,
        total_env_steps=16,
        init_rollout_steps=1,
        critic_warmup_updates=2,
    )
    records = _train_records(out)
    # The flag is false once N updates have finished, including the log line
    # whose own update was the Nth critic-only step.
    assert [record["critic_warmup"] for record in records] == [True, True, False, False]
    learning = [record for record in records if record["critic_loss"] is not None]
    assert learning[0]["critic_warmup"] is True
    assert learning[0]["actor_loss"] is None
    assert learning[0]["logp_mean"] is None
    assert learning[0]["actor_abs_mean"] is None
    assert learning[0]["alpha"] == pytest.approx(1.0)
    assert learning[-1]["critic_warmup"] is False
    assert learning[-1]["actor_loss"] is not None
    blob = torch.load(out / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert blob["n_updates"] == 3
    assert not _same_tensors(_cloned(actor), before)
    assert not torch.equal(agent.log_alpha.detach(), alpha_before)


def test_resume_restores_the_update_count(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    actor, agent = build_models(4, 4, _model_cfg(), torch.device("cpu"))
    before = _cloned(actor)
    first, actor, agent = _run(
        tmp_path / "first",
        monkeypatch,
        actor=actor,
        agent=agent,
        total_env_steps=4,
        critic_warmup_updates=2,
    )
    assert _same_tensors(_cloned(actor), before)
    first_blob = torch.load(first / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert first_blob["n_updates"] == 1

    actor, agent, blob = load_training(first / "ckpt_last.pt", "cpu")
    held = _cloned(actor)
    second, actor, agent = _run(
        tmp_path / "second",
        monkeypatch,
        actor=actor,
        agent=agent,
        resumed=blob,
        total_env_steps=int(blob["env_steps"]) + 4,
        critic_warmup_updates=2,
    )
    assert _same_tensors(_cloned(actor), held)
    second_blob = torch.load(second / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert second_blob["n_updates"] == 2

    actor, agent, blob = load_training(second / "ckpt_last.pt", "cpu")
    held = _cloned(actor)
    third, actor, _agent = _run(
        tmp_path / "third",
        monkeypatch,
        actor=actor,
        agent=agent,
        resumed=blob,
        total_env_steps=int(blob["env_steps"]) + 4,
        critic_warmup_updates=2,
    )
    assert not _same_tensors(_cloned(actor), held)
    third_blob = torch.load(third / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert third_blob["n_updates"] == 3


def test_legacy_checkpoint_does_not_reenter_warmup(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    actor, agent = build_models(4, 4, _model_cfg(), torch.device("cpu"))
    first, _actor, _agent = _run(
        tmp_path / "first",
        monkeypatch,
        actor=actor,
        agent=agent,
        total_env_steps=4,
        critic_warmup_updates=5,
    )
    actor, agent, blob = load_training(first / "ckpt_last.pt", "cpu")
    assert blob["n_updates"] == 1
    blob.pop("n_updates")
    held = _cloned(actor)
    out, actor, _agent = _run(
        tmp_path / "resume",
        monkeypatch,
        actor=actor,
        agent=agent,
        resumed=blob,
        total_env_steps=int(blob["env_steps"]) + 4,
        critic_warmup_updates=5,
    )
    assert not _same_tensors(_cloned(actor), held)
    saved = torch.load(out / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert saved["n_updates"] == 6


def _load_script(filename: str, module_name: str):
    path = repo_root() / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_override_stays_off_unless_passed() -> None:
    train_script = _load_script("m7_train.py", "m7_train_cw_under_test")
    cfg = {"seed": 0, "sac": {"batch_size": 256, "utd": 20}, "val_at_end": True}
    bare = argparse.Namespace(
        smoke=False,
        n_envs=None,
        total_env_steps=None,
        init_rollout_steps=None,
        val_every=None,
        n_val_episodes=None,
        bc_checkpoint=None,
        batch_size=None,
        utd=None,
        no_val_at_end=False,
        seed=None,
    )
    assert "critic_warmup_updates" not in train_script._apply(copy.deepcopy(cfg), bare)["sac"]
    bare.critic_warmup_updates = None
    assert "critic_warmup_updates" not in train_script._apply(copy.deepcopy(cfg), bare)["sac"]
    bare.critic_warmup_updates = 40
    bare.smoke = True
    applied = train_script._apply(copy.deepcopy(cfg), bare)
    assert applied["sac"]["critic_warmup_updates"] == 40
    assert applied["sac"]["utd"] == 2


def test_screen_configs_differ_only_in_the_listed_keys() -> None:
    root = repo_root()
    da = yaml.safe_load((root / "configs" / "m7b_da.yaml").read_text(encoding="utf-8"))
    expected = {
        "v1": {"critic_warmup_updates": 20000, "init_alpha": 1.0, "target_entropy": 0.0},
        "v2": {"critic_warmup_updates": 20000, "init_alpha": 1.0e-4, "target_entropy": 0.0},
        "v3": {"critic_warmup_updates": 0, "init_alpha": 1.0e-4, "target_entropy": 64.0},
    }
    for name, keys in expected.items():
        text = (root / "configs" / f"m7b_{name}.yaml").read_text(encoding="utf-8")
        assert text.startswith("# M7b-CW")
        assert "configs/m7b_da.yaml" in text
        assert "M7b_cw_dispatch.md" in text
        if name == "v3":
            assert "E[log π] = -64" in text
            assert "0.5 nat" in text
        else:
            assert "20008" in text
            assert "8000" in text
        loaded = yaml.safe_load(text)
        assert loaded["select_after_warmup"] is True
        assert loaded["snapshot_actor_only"] is True
        assert loaded["snapshot_min_val_success"] == 14
        assert loaded["sac"]["critic_warmup_updates"] == keys["critic_warmup_updates"]
        assert loaded["sac"]["init_alpha"] == pytest.approx(keys["init_alpha"])
        assert loaded["sac"]["target_entropy"] == pytest.approx(keys["target_entropy"])
        stripped = copy.deepcopy(loaded)
        stripped["sac"].pop("critic_warmup_updates")
        stripped["sac"]["init_alpha"] = da["sac"]["init_alpha"]
        stripped["sac"]["target_entropy"] = da["sac"]["target_entropy"]
        assert stripped == da
