"""M9 actor snapshots, selection ranking, snapshot eval, and the V6 compare rows.

The training loop is stubbed. Nothing here steps a simulator.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from aloha_pp.dppo.checkpoint import (
    SNAPSHOT_FORMAT,
    actor_cfg_from_payload,
    assert_eval_payload,
    bc_digest,
    build_payload,
    build_snapshot_payload,
    load_training,
    restore_training,
    save_training,
    snapshot_filename,
)
from aloha_pp.dppo.collect import make_sampling_generator, make_seed_stream
from aloha_pp.dppo.compare import build_dppo_report, write_dppo_report
from aloha_pp.dppo.critic import PrivilegedCritic
from aloha_pp.dppo.evaluate import load_eval_actor
from aloha_pp.dppo.gae import RunningRewardScaler
from aloha_pp.dppo.trainer import snapshot_min_success, train
from aloha_pp.dppo.update import build_optimizers, build_schedulers
from aloha_pp.robot import repo_root


LOG_KEYS = [
    "event",
    "itr",
    "completed_iterations",
    "transitions",
    "episodes",
    "episode_successes",
    "pg_loss",
    "value_loss",
    "approx_kl",
    "clipfrac",
    "ratio",
    "eta",
    "kl_early_stop",
    "explained_variance",
    "n_batches",
    "actor_updated",
    "val_success",
    "val_n",
    "val_rate",
    "val_video",
    "video_in_success",
    "best_val",
    "best_updated",
    "critic_inputs",
    "timing",
    "actor_lr",
    "critic_lr",
    "iter_wall_s",
]
TIMING_KEYS = [
    "sample_s",
    "encode_s",
    "env_s",
    "augment_s",
    "value_s",
    "logprob_s",
    "finalize_s",
    "update_s",
    "val_s",
    "io_s",
]
RESUME_STATE_KEYS = (
    "critic",
    "actor_opt",
    "critic_opt",
    "actor_sched",
    "critic_sched",
    "reward_scaler",
    "sampling_generator",
    "augment_generator",
    "minibatch_generator",
    "rng",
)


def _load_script(filename: str, module_name: str):
    path = repo_root() / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Actor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.actor_ft = nn.Linear(3, 3)
        self.device = torch.device("cpu")
        self.eta_train = 1.0


def _cfg() -> dict:
    return {
        "seed": 0,
        "n_envs": 2,
        "n_steps": 2,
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
    stream = make_seed_stream(cfg)
    sampling = make_sampling_generator("cpu", 7)
    augment = make_sampling_generator("cpu", 8)
    minibatch = make_sampling_generator("cpu", 9)
    return actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch


class _Vec:
    def close(self) -> None:
        return None


def _install(monkeypatch, *, val_success: int, warmup: int) -> None:
    def make_vec(n, setup, *, live_viewer):
        del n, setup, live_viewer
        return _Vec()

    def collect_iteration(*args, **kwargs):
        del args, kwargs
        return {
            "episodes": 1,
            "successes": 0,
            "critic_inputs": {},
            "timing": {"sample_s": 0.0, "encode_s": 0.0, "env_s": 0.0},
        }

    def finalize(*args, **kwargs):
        del args, kwargs
        return {"augment_s": 0.0, "value_s": 0.0, "logprob_s": 0.0, "finalize_s": 0.0}

    def ppo_update(*args, **kwargs):
        del args
        iteration = int(kwargs["iteration"])
        return {
            "pg_loss": 0.1,
            "value_loss": 0.2,
            "approx_kl": 0.0,
            "clipfrac": 0.0,
            "ratio": 1.0,
            "kl_early_stop": False,
            "explained_variance": 0.0,
            "n_batches": 1,
            "actor_updated": iteration >= int(warmup),
            "update_seconds": 0.0,
        }

    def run_validation(*args, **kwargs):
        del args, kwargs
        return {
            "n_success": int(val_success),
            "n": 2,
            "success_rate": float(val_success) / 2.0,
            "video": None,
            "val_s": 0.0,
        }

    monkeypatch.setattr("aloha_pp.dppo.trainer.assert_m9_output", lambda *args, **kwargs: None)
    monkeypatch.setattr("aloha_pp.dppo.trainer.make_vec", make_vec)
    monkeypatch.setattr("aloha_pp.dppo.trainer.collect_iteration", collect_iteration)
    monkeypatch.setattr("aloha_pp.dppo.trainer._timed_finalize", finalize)
    monkeypatch.setattr("aloha_pp.dppo.trainer.ppo_update", ppo_update)
    monkeypatch.setattr("aloha_pp.dppo.trainer.run_validation", run_validation)


def _run(
    tmp_path: Path,
    monkeypatch,
    *,
    iterations: int = 1,
    completed: int = 0,
    val_success: int = 1,
    clear_env: bool = True,
    **updates,
):
    if clear_env:
        monkeypatch.delenv("M9_SNAPSHOT_MIN_VAL_SUCCESS", raising=False)
    cfg = _cfg()
    cfg.update(updates)
    _install(monkeypatch, val_success=val_success, warmup=int(cfg["n_critic_warmup_itr"]))
    tmp_path.mkdir(parents=True, exist_ok=True)
    bc = tmp_path / "bc.pt"
    bc.write_bytes(b"m6")
    out = tmp_path / "out"
    parts = _bundle(cfg)
    actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch = parts
    train(
        cfg,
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
        out_dir=out,
        bc_path=bc,
        bc_sha256=bc_digest(bc),
        completed=completed,
        transitions=completed * int(cfg["n_envs"]) * int(cfg["n_steps"]),
        best_val=-1 if completed == 0 else 0,
        run_iterations=iterations,
    )
    return out, cfg, bc


def _records(out: Path) -> list[dict]:
    lines = (out / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


def _files(out: Path) -> list[str]:
    return sorted(path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file())


def _stable(record: dict) -> dict:
    kept = {key: record[key] for key in record if key not in {"timing", "iter_wall_s"}}
    return kept


def test_formal_configs_leave_snapshots_off() -> None:
    root = repo_root()
    for name in ("m9_dppo.yaml", "m9_dppo_std0p01.yaml"):
        text = (root / "configs" / name).read_text(encoding="utf-8")
        assert "snapshot_min_val_success" not in text
    assert snapshot_min_success({}) is None
    assert snapshot_min_success({"snapshot_min_val_success": None}) is None


def test_switch_off_keeps_the_log_and_the_checkpoint_names(tmp_path, monkeypatch) -> None:
    missing, _, _ = _run(tmp_path / "missing", monkeypatch)
    explicit, _, _ = _run(tmp_path / "null", monkeypatch, snapshot_min_val_success=None)
    for out in (missing, explicit):
        assert _files(out) == ["ckpt_best.pt", "ckpt_last.pt", "selected.json", "train_log.jsonl"]
        records = _records(out)
        assert len(records) == 1
        assert list(records[0]) == LOG_KEYS
        assert list(records[0]["timing"]) == TIMING_KEYS
        assert "snapshot" not in records[0]
        selected = json.loads((out / "selected.json").read_text(encoding="utf-8"))
        assert list(selected) == [
            "primary",
            "checkpoint_select",
            "declared_result",
            "best_val_success",
            "completed_iterations",
        ]
        assert selected["primary"] == "ckpt_best.pt"
    assert _stable(_records(missing)[0]) == _stable(_records(explicit)[0])
    assert json.loads((missing / "selected.json").read_text(encoding="utf-8")) == json.loads(
        (explicit / "selected.json").read_text(encoding="utf-8")
    )


def test_snapshot_requires_the_threshold_and_an_actor_update(tmp_path, monkeypatch) -> None:
    out, _, _ = _run(tmp_path / "warm", monkeypatch, iterations=3, snapshot_min_val_success=0, val_success=1)
    records = _records(out)
    assert [record["actor_updated"] for record in records] == [False, False, True]
    assert [record["snapshot"] for record in records] == [None, None, "ckpt_val_itr0003.pt"]
    names = [path.name for path in (out / "snapshots").glob("*.pt")]
    assert names == ["ckpt_val_itr0003.pt"]
    blob = load_training(out / "snapshots" / "ckpt_val_itr0003.pt", "cpu")
    assert blob["format"] == SNAPSHOT_FORMAT
    assert blob["purpose"] == "snapshot"
    assert blob["val_success"] == 1
    assert blob["completed_iterations"] == 3
    assert blob["git_commit"]
    assert isinstance(blob["git_dirty"], bool)
    assert set(blob["actor_cfg"]) == {
        "ft_denoising_steps",
        "eta",
        "min_sampling_denoising_std",
        "min_logprob_denoising_std",
        "randn_clip_value",
    }
    for key in RESUME_STATE_KEYS:
        assert key not in blob
    below, _, _ = _run(
        tmp_path / "below",
        monkeypatch,
        iterations=1,
        completed=2,
        val_success=1,
        snapshot_min_val_success=5,
    )
    assert _records(below)[0]["actor_updated"] is True
    assert _records(below)[0]["snapshot"] is None
    assert not (below / "snapshots").exists()


def test_an_existing_snapshot_is_not_overwritten(tmp_path, monkeypatch, capsys) -> None:
    out, _, _ = _run(tmp_path / "keep", monkeypatch, iterations=1, completed=2, snapshot_min_val_success=0)
    path = out / "snapshots" / "ckpt_val_itr0003.pt"
    path.write_bytes(b"keep-me")
    _run_into = out
    # A second call would need a fresh bundle. Re-run into the same directory
    # by invoking train again through _run's directory setup is a new folder,
    # so write the sentinel and train once more from completed 2 in place.
    del _run_into
    cfg = _cfg()
    cfg["snapshot_min_val_success"] = 0
    _install(monkeypatch, val_success=1, warmup=2)
    bc = tmp_path / "keep" / "bc.pt"
    parts = _bundle(cfg)
    actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch = parts
    train(
        cfg,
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
        out_dir=out,
        bc_path=bc,
        bc_sha256=bc_digest(bc),
        completed=2,
        transitions=8,
        best_val=0,
        run_iterations=1,
    )
    assert path.read_bytes() == b"keep-me"
    assert "left unchanged" in capsys.readouterr().out
    assert _records(out)[-1]["snapshot"] is None


def test_env_var_overrides_the_config(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("M9_SNAPSHOT_MIN_VAL_SUCCESS", "0")
    out, _, _ = _run(
        tmp_path / "env-on",
        monkeypatch,
        iterations=1,
        completed=2,
        snapshot_min_val_success=100,
        clear_env=False,
    )
    assert (out / "snapshots" / snapshot_filename(3)).is_file()
    monkeypatch.setenv("M9_SNAPSHOT_MIN_VAL_SUCCESS", "5")
    blocked, _, _ = _run(
        tmp_path / "env-off",
        monkeypatch,
        iterations=1,
        completed=2,
        snapshot_min_val_success=0,
        clear_env=False,
    )
    assert not (blocked / "snapshots").exists()
    assert _records(blocked)[0]["snapshot"] is None
    monkeypatch.setenv("M9_SNAPSHOT_MIN_VAL_SUCCESS", "")
    assert snapshot_min_success({"snapshot_min_val_success": None}) is None
    assert snapshot_min_success({"snapshot_min_val_success": 0}) == 0


def test_old_checkpoint_format_still_resumes(tmp_path) -> None:
    cfg = _cfg()
    assert "snapshot_min_val_success" not in cfg
    parts = _bundle(cfg)
    actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch = parts
    bc = tmp_path / "bc.pt"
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
        completed_iterations=4,
        transitions=16,
        best_val=2,
    )
    assert "snapshot_min_val_success" not in payload["cfg"]
    current = dict(cfg)
    current["snapshot_min_val_success"] = 8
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
        payload=payload,
        bc_sha256=digest,
        cfg=current,
    )
    assert restored == {"completed_iterations": 4, "transitions": 16, "best_val": 2}
    snap = build_snapshot_payload(
        actor=actor,
        cfg=cfg,
        bc_path=bc,
        bc_sha256=digest,
        completed_iterations=4,
        transitions=16,
        val_success=2,
        seed_stream_next=10004,
        snapshot_min_val_success=0,
        snapshot_min_val_success_source="config",
    )
    with pytest.raises(RuntimeError, match="format"):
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
            payload=snap,
            bc_sha256=digest,
            cfg=cfg,
        )


def _summary(seeds, successes) -> dict:
    episodes = []
    for seed in seeds:
        ok = int(seed) in successes
        episodes.append(
            {
                "seed": int(seed),
                "success": ok,
                "place_xy": 0.01,
                "duration_s": 1.0 + int(seed),
                "failure": None if ok else "timeout",
                "video": None,
            }
        )
    n_success = sum(1 for episode in episodes if episode["success"])
    n = len(episodes)
    return {
        "n": n,
        "n_success": n_success,
        "success_rate": float(n_success) / float(n),
        "wilson_95": [0.0, 1.0],
        "failure_counts": {},
        "place_xy_median": 0.01,
        "duration_s_median": 1.0,
        "videos": "none",
        "video_seeds": [],
        "episodes": episodes,
    }


def _section(name, seeds, successes):
    summary = _summary(seeds, successes)
    success = {int(episode["seed"]): bool(episode["success"]) for episode in summary["episodes"]}
    return name, summary, success


def test_v6_rows_pair_with_the_selected_dppo_result(tmp_path) -> None:
    seeds = [0, 1]
    sections = [
        _section("bc_zero", seeds, {0}),
        _section("bc_seeded", seeds, set()),
        _section("dsrl_v6_selected", seeds, {0, 1}),
        _section("dsrl_v6_last", seeds, {1}),
        _section("dppo_selected_seeded", seeds, {0}),
        _section("dppo_selected_zero", seeds, {0, 1}),
    ]
    report = build_dppo_report(
        sections,
        baselines=("bc_seeded", "bc_zero", "dsrl_v6_selected"),
        primary="dppo_selected_seeded",
        expected_seeds=seeds,
        selected_baseline="dsrl_v6_selected",
    )
    names = [row["method"] for row in report["rows"]]
    assert names[:4] == ["bc_zero", "bc_seeded", "dsrl_v6_selected", "dsrl_v6_last"]
    assert "dsrl_best" not in names
    assert "dsrl_last" not in names
    role = {row["method"]: row["role"] for row in report["rows"]}
    assert role["dppo_selected_seeded"] == "主结果（事先声明）"
    assert role["dsrl_v6_selected"] == ""
    assert report["rows"][names.index("dsrl_v6_selected")]["noise"] == "确定性 actor"
    pairs = {(pair["left"], pair["right"]) for pair in report["paired"]}
    assert ("bc_seeded", "dppo_selected_seeded") in pairs
    assert ("bc_seeded", "dppo_selected_zero") not in pairs
    assert ("bc_zero", "dppo_selected_zero") in pairs
    assert ("bc_zero", "dppo_selected_seeded") not in pairs
    assert ("dsrl_v6_selected", "dppo_selected_seeded") in pairs
    assert ("dsrl_v6_selected", "dppo_selected_zero") in pairs
    assert all(pair["left"] != "dsrl_v6_last" for pair in report["paired"])
    out = tmp_path / "compare"
    write_dppo_report(report, out)
    text = (out / "compare.md").read_text(encoding="utf-8")
    assert "dsrl_v6_selected" in text
    assert "dsrl_v6_last" in text
    script = _load_script("m9_compare.py", "m9_compare_under_test")
    assert script.DEFAULT_DSRL_SELECTED == "outputs/m7b/select_v6/eval_selected/eval.json"
    assert script.DEFAULT_DSRL_LAST == "outputs/m7b/select_v6/eval_last/eval.json"
    assert script.DEFAULT_DSRL_SELECTED_NAME == "dsrl_v6_selected"
    assert script.DEFAULT_DSRL_LAST_NAME == "dsrl_v6_last"


def test_exact_seed_match_still_rejects_extra_seeds_and_cover_keeps_the_subset() -> None:
    wide = [0, 1, 2]
    narrow = [0, 1]
    sections = [
        _section("bc_seeded", wide, {0}),
        _section("dppo_selected_seeded", wide, {0, 1}),
    ]
    with pytest.raises(ValueError, match="differs"):
        build_dppo_report(
            sections,
            baselines=("bc_seeded",),
            expected_seeds=narrow,
            seed_match="exact",
        )
    report = build_dppo_report(
        sections,
        baselines=("bc_seeded",),
        expected_seeds=narrow,
        seed_match="cover",
    )
    assert report["rows"][0]["n"] == 2
    assert report["paired"][0]["n_compared"] == 2
    legacy = build_dppo_report(
        [
            _section("bc_seeded", narrow, set()),
            _section("dsrl_best", narrow, {0}),
            _section("dppo_best_seeded", narrow, {1}),
        ],
        expected_seeds=narrow,
    )
    assert {pair["left"] for pair in legacy["paired"]} >= {"dsrl_best", "bc_seeded"}


def test_selection_ranking_and_seed_checks() -> None:
    select = _load_script("m9_select.py", "m9_select_under_test")
    rows = [
        {
            "n_success": 1,
            "n": 3,
            "mean_success_duration_s": 0.5,
            "completed_iterations": 3,
            "transitions": 10,
            "train_val_success": 1,
            "train_val_n": 2,
            "snapshot": "snapshots/ckpt_val_itr0003.pt",
        },
        {
            "n_success": 2,
            "n": 3,
            "mean_success_duration_s": 3.0,
            "completed_iterations": 8,
            "transitions": 40,
            "train_val_success": 2,
            "train_val_n": 2,
            "snapshot": "snapshots/ckpt_val_itr0008.pt",
        },
        {
            "n_success": 2,
            "n": 3,
            "mean_success_duration_s": 3.0,
            "completed_iterations": 4,
            "transitions": 20,
            "train_val_success": 2,
            "train_val_n": 2,
            "snapshot": "snapshots/ckpt_val_itr0004.pt",
        },
        {
            "n_success": 2,
            "n": 3,
            "mean_success_duration_s": 9.0,
            "completed_iterations": 9,
            "transitions": 50,
            "train_val_success": 2,
            "train_val_n": 2,
            "snapshot": "snapshots/ckpt_val_itr0009.pt",
        },
    ]
    ranked = select.rank_candidates(rows)
    assert [row["completed_iterations"] for row in ranked] == [4, 8, 9, 3]
    assert ranked[0]["rank"] == 1
    payload = select.build_select_payload(
        ranked,
        seeds=[900000, 900001],
        val_seeds={20000, 20001},
        noise="seeded",
    )
    assert payload["selected_path"] == "snapshots/ckpt_val_itr0004.pt"
    assert payload["noise"] == "seeded"
    assert "return" in payload["rule"]
    with pytest.raises(SystemExit, match="0-49"):
        select.assert_selection_seeds([0, 900000], val_seeds={20000}, episode_seeds=set())
    with pytest.raises(SystemExit, match="validation"):
        select.assert_selection_seeds([20000], val_seeds={20000}, episode_seeds=set())
    with pytest.raises(SystemExit, match="training episode"):
        select.assert_selection_seeds([10000], val_seeds={20000}, episode_seeds={10000})
    with pytest.raises(SystemExit, match="duplicates"):
        select.assert_selection_seeds([900000, 900000], val_seeds={20000}, episode_seeds=set())
    cfg = _cfg()
    assert select.training_episode_seeds(cfg, 10003) == {10000, 10001, 10002}


def test_select_skips_a_finished_directory_and_errors_without_snapshots(tmp_path, monkeypatch) -> None:
    select = _load_script("m9_select.py", "m9_select_skip_under_test")
    monkeypatch.setattr(select, "assert_m9_output", lambda *args, **kwargs: None)
    monkeypatch.setattr(select, "evaluate_dppo", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("eval ran")))
    train_dir = tmp_path / "train"
    snap = train_dir / "snapshots"
    snap.mkdir(parents=True)
    cfg = _cfg()
    cfg["n_val_episodes"] = 2
    blob = {
        "format": SNAPSHOT_FORMAT,
        "purpose": "snapshot",
        "completed_iterations": 3,
        "transitions": 12,
        "val_success": 1,
        "cfg": cfg,
        "actor_ft": {},
        "actor_cfg": actor_cfg_from_payload({"cfg": cfg, "purpose": "train"}),
        "bc_sha256": "abc",
        "seed_stream_next": 10002,
    }
    torch.save(blob, snap / snapshot_filename(3))
    torch.save(
        {"seed_stream_next": 10002, "cfg": cfg, "completed_iterations": 3, "bc_sha256": "abc"},
        train_dir / "ckpt_last.pt",
    )
    (train_dir / "train_log.jsonl").write_text("", encoding="utf-8")
    out = tmp_path / "select"
    step = out / "ckpt_val_itr0003"
    step.mkdir(parents=True)
    summary = _summary([900000, 900001], {900000})
    summary["format"] = "aloha_pp.eval.v1"
    summary["method"] = "dppo_select_seeded"
    summary["noise"] = "seeded"
    summary["episode_timeout_s"] = 25.0
    (step / "eval.json").write_text(json.dumps(summary), encoding="utf-8")
    (step / "episodes.csv").write_text("seed,success\n900000,true\n900001,false\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "m9_select.py",
            "--train-dir",
            str(train_dir),
            "--seeds",
            "900000-900001",
            "--noise",
            "seeded",
            "--out",
            str(out),
        ],
    )
    select.main()
    payload = json.loads((out / "select.json").read_text(encoding="utf-8"))
    assert payload["selected_path"] == "snapshots/ckpt_val_itr0003.pt"
    assert payload["ranking"][0]["train_val_success"] == 1
    assert payload["ranking"][0]["n_success"] == 1
    assert (out / "select.md").is_file()
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "snapshots").mkdir()
    with pytest.raises(SystemExit, match="no ckpt_val_itr"):
        select.list_snapshots(empty)


class _FakePolicy:
    exec_horizon = 8
    ddim_steps = 8

    def eval(self) -> None:
        return None

    def requires_grad_(self, _enabled: bool) -> None:
        return None


class _FakeActor:
    def __init__(self, policy, cfg) -> None:
        self.policy = policy
        self.cfg = cfg
        self.actor_ft = self
        self.loaded = None

    def load_state_dict(self, state) -> None:
        self.loaded = state

    def eval(self) -> None:
        return None


def test_m9_eval_reads_a_snapshot_and_keeps_ckpt_best_names(tmp_path, monkeypatch) -> None:
    cfg = _cfg()
    actor = _Actor()
    bc = tmp_path / "bc.pt"
    bc.write_bytes(b"m6")
    digest = bc_digest(bc)
    snap = build_snapshot_payload(
        actor=actor,
        cfg=cfg,
        bc_path=bc,
        bc_sha256=digest,
        completed_iterations=3,
        transitions=12,
        val_success=1,
        seed_stream_next=10003,
        snapshot_min_val_success=0,
        snapshot_min_val_success_source="config",
    )
    path = tmp_path / snapshot_filename(3)
    save_training(path, snap)
    assert_eval_payload(load_training(path, "cpu"), digest)
    monkeypatch.setattr("aloha_pp.dppo.evaluate.load_checkpoint", lambda *args, **kwargs: (_FakePolicy(), {}))
    monkeypatch.setattr("aloha_pp.dppo.evaluate.DPPOActor", _FakeActor)
    loaded, policy = load_eval_actor(path, torch.device("cpu"), tmp_path)
    assert policy.exec_horizon == 8
    assert loaded.cfg["ft_denoising_steps"] == 8
    assert torch.equal(loaded.loaded["weight"], actor.actor_ft.weight.detach())
    module = _load_script("m9_eval.py", "m9_eval_under_test")
    seen = {}

    def fake_load(checkpoint, device, root, bc_checkpoint=None, **kwargs):
        del device, root, kwargs
        seen["checkpoint"] = Path(checkpoint)
        seen["bc_checkpoint"] = None if bc_checkpoint is None else Path(bc_checkpoint)
        return _FakeActor(_FakePolicy(), {}), _FakePolicy()

    def fake_eval(actor_obj, seeds, **kwargs):
        del actor_obj
        seen["seeds"] = list(seeds)
        seen["kwargs"] = kwargs

    monkeypatch.setattr(module, "load_eval_actor", fake_load)
    monkeypatch.setattr(module, "evaluate_dppo", fake_eval)
    monkeypatch.setattr(module, "assert_m9_output", lambda *args, **kwargs: None)
    out = tmp_path / "eval"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "m9_eval.py",
            "--checkpoint",
            str(path),
            "--noise",
            "seeded",
            "--method",
            "dppo_selected_seeded",
            "--seeds",
            "0,1",
            "--videos",
            "none",
            "--timeout-s",
            "25",
            "--out",
            str(out),
        ],
    )
    module.main()
    assert seen["kwargs"]["label"] == "dppo_selected_seeded"
    assert seen["kwargs"]["noise"] == "seeded"
    assert seen["kwargs"]["videos"] == "none"
    assert seen["kwargs"]["timeout_s"] == 25.0
    assert seen["seeds"] == [0, 1]
    assert seen["bc_checkpoint"] == Path("outputs/m6/train/ckpt_last.pt")
    best = tmp_path / "ckpt_best.pt"
    best.write_bytes(b"unused")
    monkeypatch.setattr(
        sys,
        "argv",
        ["m9_eval.py", "--checkpoint", str(best), "--noise", "zero", "--seeds", "3", "--out", str(out)],
    )
    module.main()
    assert seen["kwargs"]["label"] == "dppo_best_zero"


def test_missing_git_does_not_stop_training(tmp_path, monkeypatch, capsys) -> None:
    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        raise FileNotFoundError("git not installed")

    monkeypatch.setattr("aloha_pp.dppo.checkpoint.git_stamp", boom)
    out, _, _ = _run(
        tmp_path / "nogit",
        monkeypatch,
        iterations=1,
        completed=2,
        snapshot_min_val_success=0,
    )
    assert calls["n"] == 1
    assert _records(out)
    last = load_training(out / "ckpt_last.pt", "cpu")
    snap = load_training(out / "snapshots" / "ckpt_val_itr0003.pt", "cpu")
    for blob in (last, snap):
        assert blob["git_commit"] is None
        assert blob["git_dirty"] is None
        assert blob["git_error"].startswith("FileNotFoundError:")
        assert "git not installed" in blob["git_error"]
    assert "git_error" not in last["cfg"]
    warning = capsys.readouterr().out
    assert "git stamp unavailable" in warning
    off, _, _ = _run(tmp_path / "nogit-off", monkeypatch)
    assert calls["n"] == 2
    off_last = load_training(off / "ckpt_last.pt", "cpu")
    assert off_last["git_commit"] is None
    assert off_last["git_dirty"] is None
    assert "git_error" in off_last
    assert not (off / "snapshots").exists()


def test_snapshot_records_the_threshold_and_its_source(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("M9_SNAPSHOT_MIN_VAL_SUCCESS", "0")
    out, _, _ = _run(
        tmp_path / "from-env",
        monkeypatch,
        iterations=1,
        completed=2,
        snapshot_min_val_success=9,
        clear_env=False,
    )
    blob = load_training(out / "snapshots" / snapshot_filename(3), "cpu")
    assert blob["snapshot_min_val_success"] == 0
    assert blob["snapshot_min_val_success_source"] == "env"
    assert blob["seed_stream_next"] == 10000
    assert "snapshot_min_val_success=0 source=env" in capsys.readouterr().out
    configured, _, _ = _run(
        tmp_path / "from-config",
        monkeypatch,
        iterations=1,
        completed=2,
        snapshot_min_val_success=0,
    )
    blob = load_training(configured / "snapshots" / snapshot_filename(3), "cpu")
    assert blob["snapshot_min_val_success"] == 0
    assert blob["snapshot_min_val_success_source"] == "config"
    assert "snapshot_min_val_success=0 source=config" in capsys.readouterr().out


def test_snapshot_is_written_before_ckpt_last(tmp_path, monkeypatch) -> None:
    order = []
    real_save = __import__("aloha_pp.dppo.trainer", fromlist=["save_training"]).save_training

    def spy(path, payload):
        order.append(Path(path).name)
        return real_save(path, payload)

    monkeypatch.setattr("aloha_pp.dppo.trainer.save_training", spy)
    out, _, _ = _run(
        tmp_path / "order",
        monkeypatch,
        iterations=1,
        completed=2,
        snapshot_min_val_success=0,
    )
    assert (out / "snapshots" / "ckpt_val_itr0003.pt").is_file()
    assert order.index("ckpt_val_itr0003.pt") < order.index("ckpt_last.pt")
    order.clear()
    off, _, _ = _run(tmp_path / "order-off", monkeypatch)
    assert order == ["ckpt_best.pt", "ckpt_last.pt"]
    assert not (off / "snapshots").exists()
    record = _records(off)[0]
    assert list(record) == LOG_KEYS
    assert "snapshot" not in record


def test_assert_m9_output_rejects_a_path_that_leaves_m9() -> None:
    from aloha_pp.dppo.trainer import assert_m9_output

    with pytest.raises(SystemExit, match="outside"):
        assert_m9_output(repo_root() / "outputs" / "m9" / ".." / "m7b")


def test_result_refuses_a_different_seed_list_or_timeout(tmp_path, monkeypatch) -> None:
    select = _load_script("m9_select.py", "m9_select_mismatch_under_test")
    directory = tmp_path / "done"
    directory.mkdir()
    summary = _summary([900000, 900001], {900000})
    summary["format"] = "aloha_pp.eval.v1"
    summary["method"] = "dppo_select_seeded"
    summary["noise"] = "seeded"
    summary["episode_timeout_s"] = 25.0
    text = json.dumps(summary)
    (directory / "eval.json").write_text(text, encoding="utf-8")
    (directory / "episodes.csv").write_text("seed,success\n900000,true\n900001,false\n", encoding="utf-8")
    assert select.result_is_complete(directory, [900000, 900001], "seeded", 25.0) is True
    (directory / "episodes.csv").write_text("seed,success\n900001,false\n900000,true\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="episodes.csv"):
        select.result_is_complete(directory, [900000, 900001], "seeded", 25.0)
    (directory / "episodes.csv").write_text("seed,success\n900000,true\n900001,false\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="episode_timeout_s"):
        select.result_is_complete(directory, [900000, 900001], "seeded", 1.0)
    with pytest.raises(SystemExit, match="noise"):
        select.result_is_complete(directory, [900000, 900001], "zero", 25.0)
    summary["method"] = "dppo_select_zero"
    (directory / "eval.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(SystemExit, match="method"):
        select.result_is_complete(directory, [900000, 900001], "seeded", 25.0)
    summary["method"] = "dppo_select_seeded"
    summary["episodes"][0]["seed"] = 900002
    (directory / "eval.json").write_text(json.dumps(summary), encoding="utf-8")
    held = (directory / "eval.json").read_text(encoding="utf-8")
    monkeypatch.setattr(select, "assert_m9_output", lambda *args, **kwargs: None)
    train_dir = tmp_path / "train"
    snap = train_dir / "snapshots"
    snap.mkdir(parents=True)
    cfg = _cfg()
    cfg["n_val_episodes"] = 2
    torch.save(
        {
            "format": SNAPSHOT_FORMAT,
            "purpose": "snapshot",
            "completed_iterations": 3,
            "transitions": 12,
            "val_success": 1,
            "cfg": cfg,
            "actor_ft": {"keep": 1},
            "bc_sha256": "abc",
            "seed_stream_next": 10002,
        },
        snap / snapshot_filename(3),
    )
    torch.save(
        {"seed_stream_next": 10002, "cfg": cfg, "completed_iterations": 3, "bc_sha256": "abc"},
        train_dir / "ckpt_last.pt",
    )
    (train_dir / "train_log.jsonl").write_text("", encoding="utf-8")
    step = tmp_path / "select" / "ckpt_val_itr0003"
    step.mkdir(parents=True)
    (step / "eval.json").write_text(held, encoding="utf-8")
    (step / "episodes.csv").write_text("seed,success\n900000,true\n900001,false\n", encoding="utf-8")
    monkeypatch.setattr(select, "evaluate_dppo", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("eval ran")))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "m9_select.py",
            "--train-dir",
            str(train_dir),
            "--seeds",
            "900000-900001",
            "--out",
            str(tmp_path / "select"),
        ],
    )
    with pytest.raises(SystemExit, match="refusing"):
        select.main()
    assert (step / "eval.json").read_text(encoding="utf-8") == held


def test_selection_uses_the_max_stream_and_rejects_a_disagreement() -> None:
    select = _load_script("m9_select.py", "m9_select_cohort_under_test")
    cfg = _cfg()
    cfg["n_val_episodes"] = 2
    other = dict(cfg)
    other["n_val_episodes"] = 16
    early = {
        "cfg": cfg,
        "bc_sha256": "abc",
        "seed_stream_next": 10010,
        "completed_iterations": 3,
    }
    late = {
        "cfg": cfg,
        "bc_sha256": "abc",
        "seed_stream_next": 10020,
        "completed_iterations": 8,
    }
    last = {"seed_stream_next": 10005, "completed_iterations": 8, "bc_sha256": "abc"}
    assert select.selection_stream_next([early, late], last) == 10020
    short = dict(last)
    short["completed_iterations"] = 7
    with pytest.raises(SystemExit, match="less than"):
        select.selection_stream_next([early, late], short)
    drifted = dict(late)
    drifted["cfg"] = other
    with pytest.raises(SystemExit, match="validation seed set"):
        select.selection_stream_next([early, drifted], last)
    other_hash = dict(late)
    other_hash["bc_sha256"] = "other"
    with pytest.raises(SystemExit, match="bc_sha256"):
        select.selection_stream_next([early, other_hash], last)


def test_select_evaluates_pending_snapshots_and_loads_m6_once(tmp_path, monkeypatch) -> None:
    select = _load_script("m9_select.py", "m9_select_pending_under_test")
    monkeypatch.setattr(select, "assert_m9_output", lambda *args, **kwargs: None)
    calls = {"bc": 0, "eval": 0, "policies": []}

    def fake_bc(path, device):
        del device
        calls["bc"] += 1
        calls["bc_path"] = Path(path)
        return _FakePolicy(), "digest-1"

    def fake_load(checkpoint, device, root, bc_checkpoint=None, policy=None, bc_sha256=None):
        del checkpoint, device, root, bc_checkpoint
        calls["policies"].append(policy)
        calls["digest"] = bc_sha256
        return _FakeActor(policy, {"ft_denoising_steps": 8}), policy

    def fake_eval(actor_obj, seeds, **kwargs):
        del actor_obj
        calls["eval"] += 1
        out_dir = Path(kwargs["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = _summary(list(seeds), set())
        summary["format"] = "aloha_pp.eval.v1"
        summary["method"] = kwargs["label"]
        summary["noise"] = kwargs["noise"]
        summary["episode_timeout_s"] = kwargs["timeout_s"]
        (out_dir / "eval.json").write_text(json.dumps(summary), encoding="utf-8")
        lines = ["seed,success"]
        for episode in summary["episodes"]:
            lines.append(f"{episode['seed']},{str(episode['success']).lower()}")
        (out_dir / "episodes.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    monkeypatch.setattr(select, "load_shared_bc", fake_bc)
    monkeypatch.setattr(select, "load_eval_actor", fake_load)
    monkeypatch.setattr(select, "evaluate_dppo", fake_eval)
    train_dir = tmp_path / "train"
    snap_dir = train_dir / "snapshots"
    snap_dir.mkdir(parents=True)
    cfg = _cfg()
    cfg["n_val_episodes"] = 2
    for completed, stream_next in ((3, 10002), (4, 10008)):
        torch.save(
            {
                "format": SNAPSHOT_FORMAT,
                "purpose": "snapshot",
                "completed_iterations": completed,
                "transitions": completed * 4,
                "val_success": 1,
                "cfg": cfg,
                "actor_ft": {"resident": completed},
                "bc_sha256": "abc",
                "seed_stream_next": stream_next,
            },
            snap_dir / snapshot_filename(completed),
        )
    torch.save(
        {"seed_stream_next": 10004, "cfg": cfg, "completed_iterations": 4, "bc_sha256": "abc"},
        train_dir / "ckpt_last.pt",
    )
    (train_dir / "train_log.jsonl").write_text("", encoding="utf-8")
    kept = select.read_snapshot(snap_dir / snapshot_filename(3))
    assert "actor_ft" not in kept
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "m9_select.py",
            "--train-dir",
            str(train_dir),
            "--seeds",
            "900000-900001",
            "--out",
            str(tmp_path / "select"),
            "--bc-checkpoint",
            str(tmp_path / "m6.pt"),
        ],
    )
    select.main()
    assert calls["bc"] == 1
    assert calls["eval"] == 2
    assert calls["policies"][0] is calls["policies"][1]
    assert calls["digest"] == "digest-1"
    assert calls["bc_path"] == tmp_path / "m6.pt"
    payload = json.loads((tmp_path / "select" / "select.json").read_text(encoding="utf-8"))
    assert payload["ranking"][0]["n"] == 2


def _write_eval_dir(directory: Path, seeds: list[int], successes: set[int]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    summary = _summary(seeds, successes)
    summary["format"] = "aloha_pp.eval.v1"
    summary["method"] = directory.name
    summary["noise"] = "seeded"
    (directory / "eval.json").write_text(json.dumps(summary), encoding="utf-8")
    lines = ["seed,success"]
    for episode in summary["episodes"]:
        lines.append(f"{episode['seed']},{str(episode['success']).lower()}")
    (directory / "episodes.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory / "eval.json"


def test_compare_main_writes_a_report_and_dsrl_best_needs_a_name(tmp_path, monkeypatch) -> None:
    module = _load_script("m9_compare.py", "m9_compare_main_under_test")
    monkeypatch.setattr(module, "assert_m9_output", lambda *args, **kwargs: None)
    seeds = [0, 1]
    bc_zero = _write_eval_dir(tmp_path / "bc_zero", seeds, {0})
    bc_seeded = _write_eval_dir(tmp_path / "bc_seeded", seeds, set())
    dsrl = _write_eval_dir(tmp_path / "dsrl", seeds, {0, 1})
    last = _write_eval_dir(tmp_path / "dsrl_last", seeds, {1})
    dppo = _write_eval_dir(tmp_path / "dppo", seeds, {0})
    out = tmp_path / "compare"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "m9_compare.py",
            "--bc-zero",
            str(bc_zero),
            "--bc-seeded",
            str(bc_seeded),
            "--dsrl-selected",
            str(dsrl),
            "--dsrl-last",
            str(last),
            "--dppo",
            f"dppo_selected_seeded={dppo}",
            "--primary",
            "dppo_selected_seeded",
            "--seeds",
            "0-1",
            "--out",
            str(out),
        ],
    )
    module.main()
    report = json.loads((out / "compare.json").read_text(encoding="utf-8"))
    assert [row["method"] for row in report["rows"][:4]] == [
        "bc_zero",
        "bc_seeded",
        "dsrl_v6_selected",
        "dsrl_v6_last",
    ]
    assert (out / "compare.md").is_file()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "m9_compare.py",
            "--dsrl-best",
            str(dsrl),
            "--dppo",
            f"dppo_best_seeded={dppo}",
            "--seeds",
            "0-1",
            "--out",
            str(out),
        ],
    )
    with pytest.raises(SystemExit, match="dsrl-selected-name"):
        module.main()
    named = tmp_path / "named"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "m9_compare.py",
            "--bc-zero",
            str(bc_zero),
            "--bc-seeded",
            str(bc_seeded),
            "--dsrl-best",
            str(dsrl),
            "--dsrl-last",
            str(last),
            "--dsrl-selected-name",
            "dsrl_best",
            "--dsrl-last-name",
            "dsrl_last",
            "--dppo",
            f"dppo_best_seeded={dppo}",
            "--seeds",
            "0-1",
            "--out",
            str(named),
        ],
    )
    module.main()
    named_report = json.loads((named / "compare.json").read_text(encoding="utf-8"))
    assert named_report["rows"][2]["method"] == "dsrl_best"


def test_cover_recomputes_ik_sums_and_video_seeds() -> None:
    wide = [0, 1, 2]

    def section(name: str):
        summary = _summary(wide, {0})
        summary["videos"] = "all"
        summary["video_seeds"] = [2]
        summary["ik_current_fail_ticks_sum"] = 999
        summary["ik_preview_fail_ticks_sum"] = 999
        summary["ik_fail_ticks_sum"] = 999
        for episode in summary["episodes"]:
            seed = int(episode["seed"])
            episode["ik_current_fail_ticks"] = seed + 1
            episode["ik_preview_fail_ticks"] = 10
            episode["ik_fail_ticks"] = 100 + seed
            episode["video"] = "clip.mp4" if seed == 0 else None
        success = {int(episode["seed"]): bool(episode["success"]) for episode in summary["episodes"]}
        return name, summary, success

    report = build_dppo_report(
        [section("bc_seeded"), section("dppo_selected_seeded")],
        baselines=("bc_seeded",),
        expected_seeds=[0, 1],
        seed_match="cover",
    )
    row = report["rows"][0]
    assert row["ik_current_fail_ticks_sum"] == 3
    assert row["ik_preview_fail_ticks_sum"] == 20
    assert row["ik_fail_ticks_sum"] == 201
    assert row["recorded"] == "含录像 0"
    assert row["n"] == 2


def test_bc_checkpoint_sha_is_required_and_a_missing_file_is_not_replaced(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("aloha_pp.dppo.evaluate.load_checkpoint", lambda *args, **kwargs: (_FakePolicy(), {}))
    monkeypatch.setattr("aloha_pp.dppo.evaluate.DPPOActor", _FakeActor)
    good = tmp_path / "good.pt"
    bad = tmp_path / "bad.pt"
    good.write_bytes(b"m6-good")
    bad.write_bytes(b"m6-bad")
    cfg = _cfg()
    actor = _Actor()
    digest = bc_digest(good)
    snap = build_snapshot_payload(
        actor=actor,
        cfg=cfg,
        bc_path=good,
        bc_sha256=digest,
        completed_iterations=3,
        transitions=12,
        val_success=1,
        seed_stream_next=10003,
        snapshot_min_val_success=0,
        snapshot_min_val_success_source="config",
    )
    path = tmp_path / snapshot_filename(3)
    save_training(path, snap)
    loaded, _policy = load_eval_actor(path, torch.device("cpu"), tmp_path, bc_checkpoint=good)
    assert torch.equal(loaded.loaded["weight"], actor.actor_ft.weight.detach())
    with pytest.raises(SystemExit, match="sha256"):
        load_eval_actor(path, torch.device("cpu"), tmp_path, bc_checkpoint=bad)
    with pytest.raises(SystemExit, match="not found"):
        load_eval_actor(path, torch.device("cpu"), tmp_path, bc_checkpoint=tmp_path / "missing.pt")


def test_load_eval_actor_reads_a_training_checkpoint(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("aloha_pp.dppo.evaluate.load_checkpoint", lambda *args, **kwargs: (_FakePolicy(), {}))
    monkeypatch.setattr("aloha_pp.dppo.evaluate.DPPOActor", _FakeActor)
    cfg = _cfg()
    parts = _bundle(cfg)
    actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch = parts
    bc = tmp_path / "bc.pt"
    bc.write_bytes(b"m6-train")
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
        completed_iterations=2,
        transitions=8,
        best_val=1,
    )
    assert payload["purpose"] == "train"
    path = tmp_path / "ckpt_last.pt"
    save_training(path, payload)
    loaded, policy = load_eval_actor(path, torch.device("cpu"), tmp_path, bc_checkpoint=bc)
    assert policy.exec_horizon == 8
    assert loaded.cfg["ft_denoising_steps"] == int(cfg["ft_denoising_steps"])
    assert torch.equal(loaded.loaded["weight"], actor.actor_ft.weight.detach())


def test_snapshot_eval_without_method_exits(tmp_path, monkeypatch) -> None:
    module = _load_script("m9_eval.py", "m9_eval_method_under_test")
    monkeypatch.setattr(module, "assert_m9_output", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "m9_eval.py",
            "--checkpoint",
            str(tmp_path / "ckpt_val_itr0003.pt"),
            "--noise",
            "seeded",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(SystemExit, match="--method"):
        module.main()


def _selection_train(tmp_path: Path, rows: list[tuple[int, int, int]]) -> Path:
    """``rows`` are ``(completed_iterations, val_success, seed_stream_next)``."""
    train_dir = tmp_path / "train"
    snap_dir = train_dir / "snapshots"
    snap_dir.mkdir(parents=True)
    cfg = _cfg()
    cfg["n_val_episodes"] = 2
    newest = 0
    for completed, val_success, stream_next in rows:
        newest = max(newest, int(completed))
        torch.save(
            {
                "format": SNAPSHOT_FORMAT,
                "purpose": "snapshot",
                "completed_iterations": int(completed),
                "transitions": int(completed) * 4,
                "val_success": int(val_success),
                "cfg": cfg,
                "actor_ft": {"resident": int(completed)},
                "bc_sha256": "abc",
                "seed_stream_next": int(stream_next),
            },
            snap_dir / snapshot_filename(completed),
        )
    torch.save(
        {"seed_stream_next": 10002, "cfg": cfg, "completed_iterations": newest, "bc_sha256": "abc"},
        train_dir / "ckpt_last.pt",
    )
    (train_dir / "train_log.jsonl").write_text("", encoding="utf-8")
    return train_dir


def _install_select_fakes(select, monkeypatch, calls: dict) -> None:
    monkeypatch.setattr(select, "assert_m9_output", lambda *args, **kwargs: None)

    def fake_bc(path, device):
        del path, device
        calls["bc"] = calls.get("bc", 0) + 1
        return _FakePolicy(), "digest-1"

    def fake_load(checkpoint, device, root, bc_checkpoint=None, policy=None, bc_sha256=None):
        del device, root, bc_checkpoint, bc_sha256
        return _FakeActor(policy, {"ft_denoising_steps": 8}), policy

    def fake_eval(actor_obj, seeds, **kwargs):
        del actor_obj
        name = Path(kwargs["checkpoint"]).name
        calls["names"].append(name)
        out_dir = Path(kwargs["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        successes = {int(seeds[0])} if "0003" in name else set()
        summary = _summary(list(seeds), successes)
        summary["format"] = "aloha_pp.eval.v1"
        summary["method"] = kwargs["label"]
        summary["noise"] = kwargs["noise"]
        summary["episode_timeout_s"] = kwargs["timeout_s"]
        (out_dir / "eval.json").write_text(json.dumps(summary), encoding="utf-8")
        lines = ["seed,success"]
        for episode in summary["episodes"]:
            lines.append(f"{episode['seed']},{str(episode['success']).lower()}")
        (out_dir / "episodes.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    monkeypatch.setattr(select, "load_shared_bc", fake_bc)
    monkeypatch.setattr(select, "load_eval_actor", fake_load)
    monkeypatch.setattr(select, "evaluate_dppo", fake_eval)


def _run_select(select, monkeypatch, train_dir: Path, out: Path, *extra: str) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "m9_select.py",
            "--train-dir",
            str(train_dir),
            "--seeds",
            "900000-900001",
            "--out",
            str(out),
            "--bc-checkpoint",
            str(out.parent / "m6.pt"),
            *extra,
        ],
    )
    select.main()


def test_min_train_val_defaults_to_every_snapshot(tmp_path, monkeypatch) -> None:
    select = _load_script("m9_select.py", "m9_select_filter_default")
    calls = {"names": []}
    _install_select_fakes(select, monkeypatch, calls)
    train_dir = _selection_train(tmp_path, [(3, 0, 10004), (4, 2, 10008)])
    out = tmp_path / "select"
    _run_select(select, monkeypatch, train_dir, out)
    assert calls["names"] == ["ckpt_val_itr0003.pt", "ckpt_val_itr0004.pt"]
    payload = json.loads((out / "select.json").read_text(encoding="utf-8"))
    assert payload["min_train_val"] is None
    assert payload["n_candidates"] == 2
    assert payload["n_filtered"] == 0
    assert payload["filtered"] == []
    assert [row["completed_iterations"] for row in payload["ranking"]] == [3, 4]
    assert "min_train_val `none`" in (out / "select.md").read_text(encoding="utf-8")


def test_min_train_val_keeps_candidates_and_a_lower_rerun_adds_only_new_ones(tmp_path, monkeypatch) -> None:
    select = _load_script("m9_select.py", "m9_select_filter_rerun")
    calls = {"names": []}
    _install_select_fakes(select, monkeypatch, calls)
    train_dir = _selection_train(tmp_path, [(3, 0, 10004), (4, 2, 10008)])
    out = tmp_path / "select"
    _run_select(select, monkeypatch, train_dir, out, "--min-train-val", "2")
    assert calls["names"] == ["ckpt_val_itr0004.pt"]
    payload = json.loads((out / "select.json").read_text(encoding="utf-8"))
    assert payload["min_train_val"] == 2
    assert payload["n_candidates"] == 1
    assert payload["n_filtered"] == 1
    assert payload["filtered"] == [
        {
            "snapshot": "snapshots/ckpt_val_itr0003.pt",
            "completed_iterations": 3,
            "val_success": 0,
        }
    ]
    assert payload["selected"] == "ckpt_val_itr0004.pt"
    text = (out / "select.md").read_text(encoding="utf-8")
    assert "Filtered out 1." in text
    assert "ckpt_val_itr0003.pt" in text
    assert "val_success 0" in text
    calls["names"].clear()
    _run_select(select, monkeypatch, train_dir, out, "--min-train-val", "0")
    assert calls["names"] == ["ckpt_val_itr0003.pt"]
    widened = json.loads((out / "select.json").read_text(encoding="utf-8"))
    assert widened["n_candidates"] == 2
    assert widened["n_filtered"] == 0
    assert widened["selected"] == "ckpt_val_itr0003.pt"
    calls["names"].clear()
    _run_select(select, monkeypatch, train_dir, out, "--min-train-val", "2")
    assert calls["names"] == []
    narrowed = json.loads((out / "select.json").read_text(encoding="utf-8"))
    assert [row["completed_iterations"] for row in narrowed["ranking"]] == [4]
    assert narrowed["selected"] == "ckpt_val_itr0004.pt"


def test_min_train_val_errors_when_nothing_qualifies(tmp_path, monkeypatch) -> None:
    select = _load_script("m9_select.py", "m9_select_filter_empty")
    calls = {"names": []}
    _install_select_fakes(select, monkeypatch, calls)
    train_dir = _selection_train(tmp_path, [(3, 0, 10004), (4, 1, 10008)])
    out = tmp_path / "select"
    with pytest.raises(SystemExit, match=r">= 5") as caught:
        _run_select(select, monkeypatch, train_dir, out, "--min-train-val", "5")
    message = str(caught.value)
    assert "val_success 0/2" in message
    assert "val_success 1/2" in message
    assert "distribution: 0 x1, 1 x1" in message
    assert calls["names"] == []
    assert not (out / "select.json").exists()


def test_train_val_filter_still_checks_every_snapshot(tmp_path, monkeypatch) -> None:
    select = _load_script("m9_select.py", "m9_select_filter_seeds")
    calls = {"names": []}
    _install_select_fakes(select, monkeypatch, calls)
    train_dir = _selection_train(tmp_path, [(4, 8, 10010), (8, 0, 900003)])
    with pytest.raises(SystemExit, match="training episode"):
        _run_select(select, monkeypatch, train_dir, tmp_path / "select", "--min-train-val", "5")
    assert calls["names"] == []
