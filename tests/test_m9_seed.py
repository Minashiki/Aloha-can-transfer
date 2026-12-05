"""--seed overrides only the network seed. Resume still checks RESUME_KEYS."""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess

import pytest

from aloha_pp.dppo.checkpoint import RESUME_KEYS, assert_resume_config
from aloha_pp.robot import repo_root


def _train():
    path = repo_root() / "scripts" / "m9_train.py"
    spec = importlib.util.spec_from_file_location("m9_train_seed_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(**overrides) -> argparse.Namespace:
    values = {"smoke": False, "n_envs": None, "bc_checkpoint": None, "seed": None}
    values.update(overrides)
    return argparse.Namespace(**values)


def test_seed_flag_overrides_config_and_leaves_episode_seeds() -> None:
    train = _train()
    cfg = {"seed": 0, "train_seed_start": 10000, "n_envs": 16}
    overridden = train._apply(dict(cfg), _args(seed=3))
    assert overridden["seed"] == 3
    assert overridden["train_seed_start"] == 10000
    assert overridden["n_envs"] == 16
    kept = train._apply(dict(cfg), _args(seed=None))
    assert kept["seed"] == 0
    assert kept["train_seed_start"] == 10000


def test_seed_is_applied_before_network_init() -> None:
    text = (repo_root() / "scripts" / "m9_train.py").read_text(encoding="utf-8")
    apply = text.split("def _apply", 1)[1].split("def _actor_cfg", 1)[0]
    main = text.split("def main", 1)[1]
    assert 'cfg["seed"] = int(args.seed)' in apply
    assert main.index("_apply(") < main.index("seed_everything(")
    assert main.index("seed_everything(") < main.index("_build(")
    assert 'print(f"seed {int(cfg[\'seed\'])}"' in main


def test_resume_rejects_a_different_seed() -> None:
    assert "seed" in RESUME_KEYS
    saved = {"seed": 3}
    assert_resume_config(saved, {"seed": 3})
    with pytest.raises(RuntimeError, match="seed"):
        assert_resume_config(saved, {"seed": 4})


def test_formal_script_rejects_a_bad_seed() -> None:
    script = repo_root() / "scripts" / "m9_train_formal.sh"
    for bad in ("-1", "3.5", "abc", "+3", ""):
        env = os.environ.copy()
        env["SEED"] = bad
        env.pop("OUT", None)
        proc = subprocess.run(
            ["bash", str(script)],
            cwd=repo_root(),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, bad
        assert "SEED" in proc.stderr
        assert not (repo_root() / "outputs" / "m9" / "train_formal_s-1_stdout.log").exists()


def test_formal_script_seed_picks_its_directory_unless_out_or_smoke(tmp_path) -> None:
    script = repo_root() / "scripts" / "m9_train_formal.sh"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "conda"
    fake.write_text("#!/bin/bash\nexit 1\n")
    fake.chmod(0o755)

    def run(extra: dict) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
        env.pop("OUT", None)
        env.pop("SMOKE", None)
        env.pop("SEED", None)
        env.update(extra)
        return subprocess.run(
            ["bash", str(script)],
            cwd=repo_root(),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    logs = [
        repo_root() / "outputs" / "m9" / "train_formal_s3_stdout.log",
        repo_root() / "outputs" / "m9" / "seed_cli_explicit_stdout.log",
        repo_root() / "outputs" / "m9" / "smoke_server_stdout.log",
    ]
    occupied = [path for path in logs if path.exists()]
    if occupied:
        pytest.fail(f"refusing to touch existing logs: {occupied}")
    try:
        seeded = run({"SEED": "3"})
        assert seeded.returncode != 0
        assert "SEED 3" in seeded.stdout
        assert "OUT outputs/m9/train_formal_s3" in seeded.stdout
        explicit = run({"SEED": "3", "OUT": "outputs/m9/seed_cli_explicit"})
        assert "OUT outputs/m9/seed_cli_explicit" in explicit.stdout
        assert "OUT outputs/m9/train_formal_s3" not in explicit.stdout
        smoke = run({"SEED": "3", "SMOKE": "1", "OUT": "outputs/m9/seed_cli_ignored"})
        assert "OUT outputs/m9/smoke_server" in smoke.stdout
        assert "SEED 3" in smoke.stdout
        text = script.read_text(encoding="utf-8")
        assert 'cmd+=(--seed "$SEED")' in text
        assert "outputs/m9/train_formal_s${SEED}" in text
        assert 'OUT="outputs/m9/train_formal"' in text
        assert "SEED unset" in text
    finally:
        for path in logs:
            if path.is_file():
                path.unlink()
