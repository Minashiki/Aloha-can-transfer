"""M7b-D switches: initial temperature, warmup selection, actor-only snapshots.

CPU and synthetic data only. Nothing here steps a simulator.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from aloha_pp.rl.checkpoint import (
    _RESUME_KEYS,
    _RESUME_SAC_KEYS,
    build_models,
    load_actor,
    load_training,
    save_training,
)
from aloha_pp.rl.nets import SquashedGaussianActor, TwinCritic
from aloha_pp.rl.sac import SAC
from aloha_pp.rl.spec import privileged_dim
from aloha_pp.rl.trainer import load_resumed, train
from aloha_pp.robot import repo_root


def _load_script(filename: str, module_name: str):
    path = repo_root() / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _nets() -> tuple[SquashedGaussianActor, TwinCritic]:
    actor = SquashedGaussianActor(
        4, 3, hidden=8, n_layers=1, noise_scale=1.5, use_layer_norm=False,
    )
    critic = TwinCritic(
        privileged_dim(), 4, 3, hidden=8, n_layers=1, use_layer_norm=False,
    )
    return actor, critic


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
            "actor_lr": 1e-3,
            "discount": 0.99,
            "tau": 0.005,
            "target_entropy": 0.0,
            "batch_size": 4,
            "utd": 1,
        },
    }


def test_init_alpha_default_is_bitwise_zero_and_small_value_is_its_log() -> None:
    actor, critic = _nets()
    plain = SAC(actor, critic, lr=1e-3, gamma=0.99, tau=0.005, target_entropy=0.0)
    assert torch.equal(plain.log_alpha.detach().cpu(), torch.zeros(()))
    actor, critic = _nets()
    explicit = SAC(actor, critic, lr=1e-3, gamma=0.99, tau=0.005, target_entropy=0.0, init_alpha=1.0)
    assert torch.equal(explicit.log_alpha.detach().cpu(), torch.zeros(()))
    actor, critic = _nets()
    small = SAC(actor, critic, lr=1e-3, gamma=0.99, tau=0.005, target_entropy=0.0, init_alpha=1.0e-4)
    expected = torch.tensor(math.log(1.0e-4), dtype=torch.float32)
    assert torch.equal(small.log_alpha.detach().cpu(), expected)
    _actor, agent = build_models(4, 3, _model_cfg(), torch.device("cpu"))
    assert torch.equal(agent.log_alpha.detach().cpu(), torch.zeros(()))
    cfg = _model_cfg()
    cfg["sac"]["init_alpha"] = 1.0e-4
    _actor, agent = build_models(4, 3, cfg, torch.device("cpu"))
    assert torch.equal(agent.log_alpha.detach().cpu(), expected)
    assert "init_alpha" not in _RESUME_KEYS
    assert "init_alpha" not in _RESUME_SAC_KEYS


def test_actor_only_snapshot_matches_full_actor_and_refuses_resume(tmp_path: Path) -> None:
    cfg = _model_cfg()
    actor, agent = build_models(4, 3, cfg, torch.device("cpu"))
    with torch.no_grad():
        actor.mean_head.bias.fill_(0.3)
    extra = {"feat_dim": 4, "action_dim": 3, "env_steps": 12, "vec_steps": 3}
    full = tmp_path / "full.pt"
    snap = tmp_path / "snap.pt"
    save_training(full, actor=actor, agent=agent, cfg=cfg, extra=extra)
    save_training(snap, actor=actor, agent=agent, cfg=cfg, extra=extra, actor_only=True)
    loaded, blob = load_actor(snap, "cpu")
    full_actor, full_blob = load_actor(full, "cpu")
    feat = torch.zeros(2, 4)
    assert torch.equal(loaded.deterministic(feat), actor.deterministic(feat))
    assert torch.equal(loaded.deterministic(feat), full_actor.deterministic(feat))
    torch.manual_seed(0)
    loaded_action, loaded_logp = loaded.sample(feat)
    torch.manual_seed(0)
    full_action, full_logp = full_actor.sample(feat)
    assert torch.equal(loaded_action, full_action)
    assert torch.equal(loaded_logp, full_logp)
    for key in ("critic", "critic_target", "log_alpha", "actor_opt", "critic_opt", "alpha_opt", "rng"):
        assert key not in blob
    assert blob["actor_only"] is True
    assert blob["config"]["noise_scale"] == 1.5
    assert blob["env_steps"] == 12
    assert "critic" in full_blob
    with pytest.raises(SystemExit, match="actor-only"):
        load_training(snap, "cpu")
    with pytest.raises(SystemExit, match="actor-only"):
        load_resumed(snap, "cpu", "unused-hash")
    restored, _restored_agent, restored_blob = load_training(full, "cpu")
    assert torch.equal(restored.deterministic(feat), actor.deterministic(feat))
    assert "critic" in restored_blob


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


def _train_cfg(bc: Path, **updates) -> dict:
    cfg = {
        "n_envs": 4,
        "total_env_steps": 4,
        "init_rollout_steps": 10,
        "sac": _model_cfg()["sac"],
        "val_every": 4,
        "n_val_episodes": 2,
        "eval_seed_start": 0,
        "eval_seed_count": 50,
        "val_seed_start": 20000,
        "train_seed_start": 10000,
        "seed": 0,
        "replay_capacity": 16,
        "log_every": 1000,
        "val_at_end": True,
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
    cfg.update(updates)
    return cfg


def _run_train(tmp_path: Path, monkeypatch, **updates):
    monkeypatch.delenv("M7B_SNAPSHOT_MIN_VAL_SUCCESS", raising=False)
    monkeypatch.setattr("aloha_pp.rl.trainer.make_vec", lambda n, setup, live_viewer: _Vec())
    tmp_path.mkdir(parents=True, exist_ok=True)
    bc = tmp_path / "bc.pt"
    bc.write_bytes(b"bc")
    out = tmp_path / "out"
    torch.manual_seed(0)
    np.random.seed(0)
    actor, agent = build_models(4, 4, _model_cfg(), torch.device("cpu"))
    summary = train(
        _train_cfg(bc, **updates),
        policy=_Policy(),
        actor=actor,
        agent=agent,
        out_dir=out,
        device=torch.device("cpu"),
        live_viewer=False,
        resumed=None,
    )
    return out, summary


def _val_records(out: Path) -> list[dict]:
    records = []
    for line in (out / "train_log.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("event") == "val":
            records.append(record)
    return records


def test_select_after_warmup_skips_best_and_snapshots_only_while_warming(tmp_path, monkeypatch) -> None:
    off, _off_summary = _run_train(tmp_path / "off", monkeypatch, snapshot_min_val_success=1)
    on, _on_summary = _run_train(
        tmp_path / "on", monkeypatch, snapshot_min_val_success=1, select_after_warmup=True,
    )
    assert _val_records(off)[0]["n_success"] == 2
    assert _val_records(on)[0]["n_success"] == 2
    assert [record["env_steps"] for record in _val_records(off)] == [4]
    off_best = torch.load(off / "ckpt_best.pt", map_location="cpu", weights_only=False)
    assert off_best["env_steps"] == 4
    assert (off / "snapshots" / "ckpt_val_step00000004.pt").is_file()
    assert not (on / "ckpt_best.pt").exists()
    assert not (on / "snapshots").exists()
    selected = json.loads((on / "selected.json").read_text(encoding="utf-8"))
    assert selected["selected"] == "ckpt_last.pt"
    assert selected["best_val_success"] is None
    later, _later_summary = _run_train(
        tmp_path / "later",
        monkeypatch,
        total_env_steps=8,
        init_rollout_steps=2,
        snapshot_min_val_success=1,
        select_after_warmup=True,
        snapshot_actor_only=True,
    )
    assert [record["env_steps"] for record in _val_records(later)] == [4, 8]
    assert not (later / "snapshots" / "ckpt_val_step00000004.pt").exists()
    snap_path = later / "snapshots" / "ckpt_val_step00000008.pt"
    assert snap_path.is_file()
    best = torch.load(later / "ckpt_best.pt", map_location="cpu", weights_only=False)
    last = torch.load(later / "ckpt_last.pt", map_location="cpu", weights_only=False)
    snap = torch.load(snap_path, map_location="cpu", weights_only=False)
    assert best["env_steps"] == 8
    assert "critic" in best and "log_alpha" in best and "rng" in best
    assert "critic" in last and "actor_opt" in last
    assert snap["actor_only"] is True
    for key in ("critic", "critic_target", "log_alpha", "actor_opt", "critic_opt", "alpha_opt", "rng"):
        assert key not in snap
    snap_actor, _snap_blob = load_actor(snap_path, "cpu")
    best_actor, _best_blob = load_actor(later / "ckpt_best.pt", "cpu")
    feat = torch.zeros(2, 4)
    assert torch.equal(snap_actor.deterministic(feat), best_actor.deterministic(feat))
    with pytest.raises(SystemExit, match="actor-only"):
        load_training(snap_path, "cpu")


def test_min_train_val_filters_and_reports_the_distribution(tmp_path, monkeypatch) -> None:
    select = _load_script("m7_select.py", "m7_select_d_under_test")
    snapshots = [
        (100, Path("a.pt")),
        (200, Path("b.pt")),
        (300, Path("c.pt")),
        (400, Path("d.pt")),
    ]
    validations = {
        100: {"n_success": 16, "n": 16},
        200: {"n_success": 14, "n": 16},
        300: {"n_success": 10, "n": 16},
    }
    kept, described = select.filter_snapshots_by_train_val(snapshots, validations, 16)
    assert [step for step, _path in kept] == [100]
    assert described == [
        (100, "16/16"),
        (200, "14/16"),
        (300, "10/16"),
        (400, "no val record"),
    ]
    kept, _described = select.filter_snapshots_by_train_val(snapshots, validations, 14)
    assert [step for step, _path in kept] == [100, 200]
    with pytest.raises(SystemExit, match="no snapshots") as caught:
        select.raise_if_no_train_val_candidate(17, described)
    message = str(caught.value)
    assert "16/16" in message and "14/16" in message and "10/16" in message
    assert "no val record" in message and "distribution:" in message

    train = tmp_path / "train"
    snap_dir = train / "snapshots"
    snap_dir.mkdir(parents=True)
    cfg = {"val_seed_start": 20000, "n_val_episodes": 16, "noise_scale": 1.5}
    for step, n_success in ((100, 16), (200, 14)):
        torch.save({"config": cfg, "actor": {}}, snap_dir / f"ckpt_val_step{step:08d}.pt")
    records = [
        {"event": "episode", "seed": 10000, "success": False},
        {"event": "val", "env_steps": 100, "n": 16, "n_success": 16},
        {"event": "val", "env_steps": 200, "n": 16, "n_success": 14},
    ]
    (train / "train_log.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    out = repo_root() / "outputs" / "m7b" / "smoke_d" / "pytest_select_filter"
    shutil.rmtree(out, ignore_errors=True)
    try:
        _write_complete(
            out / "step100",
            [
                {"seed": 900000, "success": True, "duration_s": 4.0},
                {"seed": 900001, "success": False, "duration_s": 5.0},
            ],
        )
        _call_select(monkeypatch, select, train, out, min_train_val=None)
        payload = json.loads((out / "select.json").read_text(encoding="utf-8"))
        assert payload["min_train_val"] == 16
        assert [row["env_steps"] for row in payload["ranking"]] == [100]
        assert payload["ranking"][0]["train_val_n_success"] == 16
        empty = repo_root() / "outputs" / "m7b" / "smoke_d" / "pytest_select_empty"
        shutil.rmtree(empty, ignore_errors=True)
        with pytest.raises(SystemExit, match="distribution:") as empty_caught:
            _call_select(monkeypatch, select, train, empty, min_train_val=17)
        assert "14/16" in str(empty_caught.value) and "16/16" in str(empty_caught.value)
        assert not (empty / "select.json").exists()
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(repo_root() / "outputs" / "m7b" / "smoke_d" / "pytest_select_empty", ignore_errors=True)


def _write_complete(directory: Path, episodes: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "bc_dsrl",
        "n": len(episodes),
        "n_success": sum(1 for episode in episodes if episode["success"] is True),
        "episodes": episodes,
    }
    (directory / "eval.json").write_text(json.dumps(summary), encoding="utf-8")
    with (directory / "episodes.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "success", "duration_s"])
        writer.writeheader()
        for episode in episodes:
            writer.writerow(episode)


def _call_select(monkeypatch, select, train: Path, out: Path, *, min_train_val: int | None) -> None:
    argv = [
        "m7_select.py",
        "--train-dir",
        str(train),
        "--seeds",
        "900000-900001",
        "--out",
        str(out),
        "--bc-checkpoint",
        str(train / "missing-bc.pt"),
        "--device",
        "cpu",
    ]
    if min_train_val is not None:
        argv.extend(["--min-train-val", str(min_train_val)])
    monkeypatch.setattr(sys, "argv", argv)
    select.main()


def test_seed_flag_overrides_and_configs_match_the_source() -> None:
    train = _load_script("m7_train.py", "m7_train_d_under_test")
    cfg = {"seed": 0, "sac": {}, "val_at_end": True}
    args = argparse.Namespace(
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
    assert train._apply(dict(cfg), args)["seed"] == 0
    args.seed = 7
    assert train._apply(dict(cfg), args)["seed"] == 7

    root = repo_root()
    base = yaml.safe_load((root / "configs" / "m7b_dsrl.yaml").read_text(encoding="utf-8"))
    da_text = (root / "configs" / "m7b_da.yaml").read_text(encoding="utf-8")
    db_text = (root / "configs" / "m7b_db.yaml").read_text(encoding="utf-8")
    assert da_text.startswith("# M7b-D")
    assert db_text.startswith("# M7b-D")
    assert "M7b_d_dispatch.md" in da_text
    assert "M7b_d_dispatch.md" in db_text
    da = yaml.safe_load(da_text)
    db = yaml.safe_load(db_text)
    assert da["seed"] == db["seed"] == base["seed"] == 0
    assert da["total_env_steps"] == db["total_env_steps"] == base["total_env_steps"] == 2000000
    for loaded in (da, db):
        assert loaded["select_after_warmup"] is True
        assert loaded["snapshot_actor_only"] is True
        assert loaded["snapshot_min_val_success"] == 14
        assert loaded["sac"]["init_alpha"] == pytest.approx(1.0e-4)
    assert da["sac"]["target_entropy"] == 0.0
    assert db["sac"]["target_entropy"] == -64.0

    def stripped(loaded: dict) -> dict:
        copied = dict(loaded)
        sac = dict(copied["sac"])
        sac.pop("init_alpha")
        sac["target_entropy"] = 0.0
        copied["sac"] = sac
        copied.pop("select_after_warmup")
        copied.pop("snapshot_actor_only")
        copied["snapshot_min_val_success"] = 16
        return copied

    assert stripped(da) == base
    assert stripped(db) == base
