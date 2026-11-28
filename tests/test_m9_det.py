"""DPPO eval repeats once the MuJoCo GL context is restored around each env call."""

from __future__ import annotations

import csv

import pytest
import torch

from aloha_pp.dppo.evaluate import evaluate_dppo, load_eval_actor
from aloha_pp.robot import repo_root

_SNAPSHOT = repo_root() / "outputs/m9/pipeline/train/snapshots/ckpt_val_itr0004.pt"
# These seeds changed duration between two unfixed official runs.
_SEEDS = [7, 9]
_COLUMNS = ("success", "failure", "duration_s", "n_control_steps", "place_xy", "n_chunks")


def _rows(path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.skipif(not _SNAPSHOT.is_file(), reason="itr0004 snapshot is not in this workspace")
def test_dppo_eval_repeats_on_the_seeds_that_used_to_diverge(tmp_path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor, policy = load_eval_actor(_SNAPSHOT, device, repo_root())
    kwargs = dict(
        timeout_s=25.0,
        label="dppo_det",
        noise="seeded",
        checkpoint=str(_SNAPSHOT),
        videos="none",
        exec_horizon=int(policy.exec_horizon),
    )
    evaluate_dppo(actor, _SEEDS, out_dir=tmp_path / "a", **kwargs)
    evaluate_dppo(actor, _SEEDS, out_dir=tmp_path / "b", **kwargs)
    left = _rows(tmp_path / "a" / "episodes.csv")
    right = _rows(tmp_path / "b" / "episodes.csv")
    assert [row["seed"] for row in left] == [str(seed) for seed in _SEEDS]
    for a, b in zip(left, right):
        for column in _COLUMNS:
            assert a[column] == b[column], (column, a, b)
