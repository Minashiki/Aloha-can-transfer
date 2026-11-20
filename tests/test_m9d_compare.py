"""Seed-set guards and the paired n_compared column. No environment."""

from __future__ import annotations

import csv
import json

from aloha_pp.dppo.compare import (
    build_dppo_report,
    load_pair,
    parse_seed_spec,
    write_dppo_report,
)


def _summary(seeds, successes) -> dict:
    episodes = []
    for seed in seeds:
        episodes.append(
            {
                "seed": int(seed),
                "success": int(seed) in successes,
                "place_xy": 0.01,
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


def _success_map(summary) -> dict[int, bool]:
    return {int(episode["seed"]): bool(episode["success"]) for episode in summary["episodes"]}


def _section(name, seeds, successes):
    summary = _summary(seeds, successes)
    return name, summary, _success_map(summary)


def test_parse_seed_spec_accepts_a_range_and_a_list():
    assert parse_seed_spec("0-2") == [0, 1, 2]
    assert parse_seed_spec("4,1") == [4, 1]


def test_compare_requires_one_seed_set_and_reports_n_compared(tmp_path):
    seeds = [0, 1, 2]
    sections = [
        _section("bc_seeded", seeds, {0}),
        _section("dppo_best_seeded", seeds, {0, 1}),
    ]
    report = build_dppo_report(sections, baselines=("bc_seeded",), expected_seeds=seeds)
    assert report["paired"][0]["n_compared"] == 3
    out = tmp_path / "compare"
    write_dppo_report(report, out)
    text = (out / "compare.md").read_text(encoding="utf-8")
    assert "| bc_seeded | dppo_best_seeded | 3 |" in text
    assert "比较 3 个种子。" in text


def test_compare_rejects_a_different_seed_set_duplicates_and_the_default():
    seeds = [0, 1, 2]
    try:
        build_dppo_report(
            [_section("bc_seeded", seeds, set()), _section("dppo_best_seeded", [0, 1], set())],
            baselines=(),
            expected_seeds=seeds,
        )
        raise AssertionError("a shorter seed set was accepted")
    except ValueError as exc:
        assert "differs" in str(exc)
    try:
        build_dppo_report(
            [_section("bc_seeded", [0, 0, 1], set())],
            baselines=(),
            expected_seeds=[0, 1],
        )
        raise AssertionError("duplicate seeds were accepted")
    except ValueError as exc:
        assert "duplicate" in str(exc)
    try:
        build_dppo_report([_section("bc_seeded", seeds, set())], baselines=())
        raise AssertionError("a non-default seed set was accepted")
    except ValueError as exc:
        assert "differs" in str(exc)
    try:
        build_dppo_report(
            [_section("bc_seeded", [0, 1], set())],
            baselines=(),
            expected_seeds=[0, 0, 1],
        )
        raise AssertionError("a duplicate requested set was accepted")
    except ValueError as exc:
        assert "duplicate" in str(exc)


def test_load_pair_rejects_duplicate_seeds(tmp_path):
    summary = _summary([0, 1], {0})
    summary["episodes"].append(dict(summary["episodes"][0]))
    (tmp_path / "eval.json").write_text(json.dumps(summary), encoding="utf-8")
    with (tmp_path / "episodes.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "success"])
        writer.writeheader()
        writer.writerow({"seed": 0, "success": "true"})
        writer.writerow({"seed": 1, "success": "false"})
        writer.writerow({"seed": 0, "success": "true"})
    try:
        load_pair(tmp_path / "eval.json")
        raise AssertionError("duplicate seeds were loaded")
    except ValueError as exc:
        assert "duplicate" in str(exc)
