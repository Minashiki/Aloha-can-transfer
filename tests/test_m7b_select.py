"""M7b snapshot switch, selection-seed checks, and the three-level ranking.

CPU and synthetic data only. Nothing here steps a simulator.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from aloha_pp.rl.spec import privileged_dim
from aloha_pp.rl.trainer import train
from aloha_pp.robot import repo_root


def _load_script(filename: str, module_name: str):
    path = repo_root() / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


select = _load_script("m7_select.py", "m7_select_under_test")
compare = _load_script("m7_compare.py", "m7_compare_under_test")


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


class _Actor:
    feat_dim = 4
    action_dim = 4

    def eval(self) -> None:
        return None

    def train(self) -> None:
        return None

    def deterministic(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.zeros((int(feat.shape[0]), self.action_dim), dtype=torch.float32)


class _Vec:
    def __init__(self, succeed: bool) -> None:
        self.succeed = succeed

    def reset(self, seeds, indices=None, record_index=None):
        del indices, record_index
        n = len(seeds)
        obs = {"agentview": np.zeros((n, 1), dtype=np.float32)}
        priv = np.zeros((n, privileged_dim()), dtype=np.float32)
        return {"obs": obs, "priv": priv}

    def step(self, chunks, active=None):
        del active
        n = int(np.asarray(chunks).shape[0])
        if self.succeed:
            terminated = np.ones(n, dtype=bool)
            truncated = np.zeros(n, dtype=bool)
        else:
            terminated = np.zeros(n, dtype=bool)
            truncated = np.ones(n, dtype=bool)
        return {
            "obs": {"agentview": np.zeros((n, 1), dtype=np.float32)},
            "priv": np.zeros((n, privileged_dim()), dtype=np.float32),
            "reward": np.zeros(n, dtype=np.float32),
            "terminated": terminated,
            "truncated": truncated,
            "info": [{"n_control": 1} for _ in range(n)],
        }

    def close(self) -> None:
        return None


def _cfg(bc: Path, **updates) -> dict:
    cfg = {
        "n_envs": 8,
        "total_env_steps": 8,
        "init_rollout_steps": 100,
        "sac": {"batch_size": 4, "utd": 1},
        "val_every": 8,
        "n_val_episodes": 2,
        "eval_seed_start": 0,
        "eval_seed_count": 50,
        "val_seed_start": 20000,
        "train_seed_start": 10000,
        "seed": 0,
        "replay_capacity": 8,
        "log_every": 1000,
        "val_at_end": True,
        "video_fps": 10,
        "video_max_mb": 2.0,
        "checkpoint_select": "best_val",
        "save_every": 0,
        "save_replay": True,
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


def _install(monkeypatch, records: list[tuple[Path, bool]], succeed: bool) -> None:
    def make_vec(n, setup, *, live_viewer):
        del n, setup, live_viewer
        return _Vec(succeed)

    def fake_save(path, actor, agent, cfg, extra, replay):
        del actor, agent, cfg, extra
        path = Path(path)
        records.append((path, replay is None))
        if "snapshots" in path.parts:
            time.sleep(0.05)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"overwritten")

    monkeypatch.setattr("aloha_pp.rl.trainer.make_vec", make_vec)
    monkeypatch.setattr("aloha_pp.rl.trainer._save", fake_save)


def _run(tmp_path: Path, monkeypatch, *, succeed: bool = True, clear_env: bool = True, **updates):
    if clear_env:
        monkeypatch.delenv("M7B_SNAPSHOT_MIN_VAL_SUCCESS", raising=False)
    tmp_path.mkdir(parents=True, exist_ok=True)
    bc = tmp_path / "bc.pt"
    bc.write_bytes(b"bc")
    out = tmp_path / "out"
    records: list[tuple[Path, bool]] = []
    _install(monkeypatch, records, succeed)
    summary = train(
        _cfg(bc, **updates),
        policy=_Policy(),
        actor=_Actor(),
        agent=object(),
        out_dir=out,
        device=torch.device("cpu"),
        live_viewer=False,
        resumed=None,
    )
    return out, records, summary


def _log_text(out: Path) -> str:
    return (out / "train_log.jsonl").read_text(encoding="utf-8")


def _selected(out: Path) -> dict:
    return json.loads((out / "selected.json").read_text(encoding="utf-8"))


def test_m7b_yaml_adds_only_the_snapshot_key() -> None:
    root = repo_root()
    text = (root / "configs" / "m7b_dsrl.yaml").read_text(encoding="utf-8")
    assert text.startswith("# M7b")
    assert "M7b_dispatch.md" in text
    m7 = yaml.safe_load((root / "configs" / "m7_dsrl.yaml").read_text(encoding="utf-8"))
    m7b = yaml.safe_load(text)
    assert m7b.pop("snapshot_min_val_success") == m7b["n_val_episodes"] == 16
    assert "snapshot_min_val_success" not in m7
    assert m7b == m7


def test_switch_off_writes_no_snapshot_and_keeps_the_old_log(tmp_path, monkeypatch) -> None:
    off, off_saved, off_summary = _run(tmp_path / "a", monkeypatch, succeed=True)
    again, _again_saved, _again_summary = _run(tmp_path / "b", monkeypatch, succeed=True)
    blocked, blocked_saved, blocked_summary = _run(
        tmp_path / "c", monkeypatch, succeed=True, snapshot_min_val_success=3,
    )
    assert not (off / "snapshots").exists()
    assert not (again / "snapshots").exists()
    assert not (blocked / "snapshots").exists()
    assert _log_text(off) == _log_text(again) == _log_text(blocked)
    assert _selected(off) == _selected(again) == _selected(blocked)
    assert _selected(off)["selected"] == "ckpt_best.pt"
    assert _selected(off)["eval_seeds_used_for_selection"] is False
    for saved in (off_saved, blocked_saved):
        assert [path.name for path, _replay_is_none in saved] == ["ckpt_best.pt", "ckpt_last.pt"]
        assert all("snapshots" not in path.parts for path, _replay_is_none in saved)
    assert off_summary["timing"]["n_checkpoints"] == 2
    assert blocked_summary["timing"]["n_checkpoints"] == 2


def test_switch_on_saves_padded_name_without_replay(tmp_path, monkeypatch) -> None:
    out, saved, summary = _run(tmp_path, monkeypatch, succeed=True, snapshot_min_val_success=2)
    snap = out / "snapshots" / "ckpt_val_step00000008.pt"
    assert snap.is_file()
    assert [(path.name, replay_is_none) for path, replay_is_none in saved] == [
        ("ckpt_best.pt", False),
        ("ckpt_val_step00000008.pt", True),
        ("ckpt_last.pt", False),
    ]
    assert summary["timing"]["n_checkpoints"] == 3
    assert summary["timing"]["checkpoint_s"] >= 0.04
    (out / "snapshots" / "keep.pt").write_bytes(b"keep")
    assert (out / "snapshots" / "keep.pt").read_bytes() == b"keep"


def test_existing_snapshot_is_not_overwritten(tmp_path, monkeypatch) -> None:
    bc = tmp_path / "bc.pt"
    bc.write_bytes(b"bc")
    out = tmp_path / "out"
    snap = out / "snapshots" / "ckpt_val_step00000008.pt"
    snap.parent.mkdir(parents=True)
    snap.write_bytes(b"keep")
    (out / "snapshots" / "keep.pt").write_bytes(b"other")
    monkeypatch.delenv("M7B_SNAPSHOT_MIN_VAL_SUCCESS", raising=False)
    records: list[tuple[Path, bool]] = []
    _install(monkeypatch, records, succeed=True)
    summary = train(
        _cfg(bc, snapshot_min_val_success=2),
        policy=_Policy(),
        actor=_Actor(),
        agent=object(),
        out_dir=out,
        device=torch.device("cpu"),
        live_viewer=False,
        resumed=None,
    )
    assert snap.read_bytes() == b"keep"
    assert (out / "snapshots" / "keep.pt").read_bytes() == b"other"
    assert "ckpt_val_step00000008.pt" not in [path.name for path, _replay_is_none in records]
    assert summary["timing"]["n_checkpoints"] == 2


def test_smoke_env_override_lowers_the_threshold(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("M7B_SNAPSHOT_MIN_VAL_SUCCESS", "0")
    out, saved, _summary = _run(
        tmp_path, monkeypatch, succeed=False, clear_env=False, snapshot_min_val_success=16,
    )
    assert (out / "snapshots" / "ckpt_val_step00000008.pt").is_file()
    assert "ckpt_val_step00000008.pt" in [path.name for path, _replay_is_none in saved]


def test_null_threshold_stays_off(tmp_path, monkeypatch) -> None:
    out, saved, _summary = _run(tmp_path, monkeypatch, succeed=True, snapshot_min_val_success=None)
    assert not (out / "snapshots").exists()
    assert [path.name for path, _replay_is_none in saved] == ["ckpt_best.pt", "ckpt_last.pt"]


def test_seed_parser_matches_inclusive_ranges() -> None:
    assert select.parse_seeds("900000-900002") == [900000, 900001, 900002]
    assert select.parse_seeds("900000,900002") == [900000, 900002]
    full = select.parse_seeds("900000-900049")
    assert full[0] == 900000 and full[-1] == 900049 and len(full) == 50


def test_seed_check_rejects_eval_val_train_and_duplicates() -> None:
    val = set(range(20000, 20016))
    episodes = {10000, 900010}
    with pytest.raises(SystemExit, match="eval set"):
        select.assert_selection_seeds([49], val_seeds=val, episode_seeds=episodes)
    with pytest.raises(SystemExit, match="validation set"):
        select.assert_selection_seeds([20005], val_seeds=val, episode_seeds=episodes)
    with pytest.raises(SystemExit, match="training episode"):
        select.assert_selection_seeds([900010], val_seeds=val, episode_seeds=episodes)
    with pytest.raises(SystemExit, match="duplicates"):
        select.assert_selection_seeds([900000, 900000], val_seeds=val, episode_seeds=episodes)
    select.assert_selection_seeds([900000, 900001], val_seeds=val, episode_seeds=episodes)


def test_mean_duration_uses_successes_only() -> None:
    episodes = [
        {"success": True, "duration_s": 10.0},
        {"success": False, "duration_s": 1.0},
    ]
    assert select.mean_success_duration(episodes) == 10.0
    assert select.mean_success_duration([{"success": False, "duration_s": 1.0}]) is None
    assert select.mean_success_duration([{"success": "True", "duration_s": 1.0}]) is None


def test_rank_breaks_ties_on_success_then_duration_then_step() -> None:
    rows = [
        _row(300, 11, 9.0),
        _row(200, 10, 4.0),
        _row(100, 10, 5.0),
        _row(50, 10, 5.0),
        _row(40, 0, None),
        _row(10, 0, None),
    ]
    ranked = select.rank_candidates(rows)
    assert [row["env_steps"] for row in ranked] == [300, 200, 50, 100, 10, 40]
    assert [row["rank"] for row in ranked] == [1, 2, 3, 4, 5, 6]
    payload = select.build_select_payload(
        ranked,
        seeds=list(range(900000, 900050)),
        val_seeds=set(range(20000, 20016)),
    )
    assert payload["selected"] == "ckpt_val_step00000300.pt"
    assert payload["selected_path"] == "snapshots/ckpt_val_step00000300.pt"
    assert payload["eval_seeds_used_for_selection"] is False
    assert payload["compare_label"] == compare._primary(payload["selected"])
    assert payload["compare_label"] == "bc_dsrl_val_step00000300"
    for key in (
        "checkpoint_select",
        "selected",
        "reason",
        "best_val_success",
        "best_val_step",
        "eval_seeds_used_for_selection",
        "val_seeds",
    ):
        assert key in payload
    text = select.render_select_md(payload)
    assert any(line.startswith("| 1 | 300 |") for line in text.splitlines())
    assert "return is not used" in payload["rule"].lower()


def _row(env_steps: int, n_success: int, mean) -> dict:
    return {
        "env_steps": env_steps,
        "snapshot": f"snapshots/ckpt_val_step{env_steps:08d}.pt",
        "n_success": n_success,
        "n": 20,
        "mean_success_duration_s": mean,
        "train_val_n_success": 16,
        "train_val_n": 16,
    }


def test_output_must_stay_under_m7b() -> None:
    root = repo_root()
    select.assert_m7b_out(root / "outputs" / "m7b" / "select", root)
    with pytest.raises(SystemExit, match="outputs/m7b"):
        select.assert_m7b_out(root / "outputs" / "m7" / "train", root)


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
            writer.writerow({"seed": episode["seed"], "success": episode["success"], "duration_s": episode["duration_s"]})


def _train_fixture(train: Path) -> None:
    snap = train / "snapshots"
    snap.mkdir(parents=True)
    cfg = {"val_seed_start": 20000, "n_val_episodes": 16}
    for step in (100, 200):
        torch.save({"config": cfg}, snap / f"ckpt_val_step{step:08d}.pt")
    records = [
        {"event": "episode", "seed": 10000, "success": False},
        {"event": "val", "env_steps": 100, "n": 16, "n_success": 16},
        {"event": "val", "env_steps": 200, "n": 16, "n_success": 15},
    ]
    (train / "train_log.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def test_result_is_complete_requires_both_files_and_the_seed_count(tmp_path) -> None:
    episodes = [
        {"seed": 900000, "success": True, "duration_s": 4.0},
        {"seed": 900001, "success": False, "duration_s": 25.0},
    ]
    directory = tmp_path / "step100"
    assert select.result_is_complete(directory, 2) is False
    _write_complete(directory, episodes)
    assert select.result_is_complete(directory, 2) is True
    assert select.result_is_complete(directory, 3) is False
    summary = json.loads((directory / "eval.json").read_text(encoding="utf-8"))
    summary["method"] = "bc_zero"
    (directory / "eval.json").write_text(json.dumps(summary), encoding="utf-8")
    assert select.result_is_complete(directory, 2) is False


def _call_main(monkeypatch, train: Path, out: Path, seeds: str) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "m7_select.py",
            "--train-dir",
            str(train),
            "--seeds",
            seeds,
            # Default 16 would drop this fixture's 15/16 snapshot.
            "--min-train-val",
            "0",
            "--out",
            str(out),
            "--bc-checkpoint",
            str(train / "missing-bc.pt"),
            "--device",
            "cpu",
        ],
    )
    select.main()


def test_main_rejects_each_seed_collision(tmp_path, monkeypatch) -> None:
    train = tmp_path / "train"
    _train_fixture(train)
    out_root = repo_root() / "outputs" / "m7b" / "pytest_m7b_select"
    shutil.rmtree(out_root, ignore_errors=True)
    out_root.mkdir(parents=True)
    try:
        cases = (
            ("0-1", "eval set"),
            ("20000", "validation set"),
            ("10000", "training episode"),
            ("900000,900000", "duplicates"),
        )
        for seeds, message in cases:
            out = out_root / seeds.replace(",", "_")
            with pytest.raises(SystemExit, match=message):
                _call_main(monkeypatch, train, out, seeds)
            assert not (out / "select.json").exists()
    finally:
        shutil.rmtree(out_root, ignore_errors=True)


def test_main_skips_complete_results_and_writes_the_table(tmp_path, monkeypatch) -> None:
    train = tmp_path / "train"
    _train_fixture(train)
    out = repo_root() / "outputs" / "m7b" / "pytest_m7b_select_skip"
    shutil.rmtree(out, ignore_errors=True)
    try:
        _write_complete(
            out / "step100",
            [
                {"seed": 900000, "success": True, "duration_s": 8.0},
                {"seed": 900001, "success": True, "duration_s": 8.0},
            ],
        )
        _write_complete(
            out / "step200",
            [
                {"seed": 900000, "success": True, "duration_s": 3.0},
                {"seed": 900001, "success": False, "duration_s": 1.0},
            ],
        )
        _call_main(monkeypatch, train, out, "900000-900001")
        payload = json.loads((out / "select.json").read_text(encoding="utf-8"))
        compat = json.loads((out / "selected.json").read_text(encoding="utf-8"))
        assert payload == compat
        assert payload["selected"] == "ckpt_val_step00000100.pt"
        assert payload["ranking"][0]["n_success"] == 2
        assert payload["ranking"][0]["train_val_n_success"] == 16
        assert payload["ranking"][1]["env_steps"] == 200
        assert payload["ranking"][1]["train_val_n_success"] == 15
        assert "ckpt_val_step00000100.pt" in (out / "select.md").read_text(encoding="utf-8")
        assert payload["eval_seeds_used_for_selection"] is False
        assert compare._primary(payload["selected"]) == payload["compare_label"]
    finally:
        shutil.rmtree(out, ignore_errors=True)
