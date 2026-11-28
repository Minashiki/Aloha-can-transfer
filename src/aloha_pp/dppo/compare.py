"""Wilson table and exact McNemar tests for DPPO against the M7 baselines.

Uses ``aloha_pp.rl.compare`` for the interval, the paired counts, and the
exact test. This module does not modify that file. ``episodes.csv`` is read
beside each ``eval.json`` and must agree with the json on success per seed.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from aloha_pp.rl.compare import (
    load_eval,
    mcnemar_p,
    recorded_label,
    render_table,
    row_from_eval,
    success_by_seed,
    transitions,
)


def _csv_success(eval_json: Path) -> dict[int, bool]:
    path = Path(eval_json).with_name("episodes.csv")
    if not path.is_file():
        raise FileNotFoundError(f"missing episodes.csv beside {eval_json}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = {}
    for row in rows:
        flag = str(row["success"]).strip().lower()
        if flag not in {"true", "false", "1", "0"}:
            raise ValueError(f"success {row['success']!r} in {path}")
        seed = int(row["seed"])
        if seed in out:
            raise ValueError(f"duplicate seed {seed} in {path}")
        out[seed] = flag in {"true", "1"}
    return out


def _unique_seeds(episodes, label) -> list[int]:
    seeds = []
    seen = set()
    for episode in episodes:
        seed = int(episode["seed"])
        if seed in seen:
            raise ValueError(f"{label} has duplicate seed {seed}")
        seen.add(seed)
        seeds.append(seed)
    return seeds


def parse_seed_spec(text: str) -> list[int]:
    """``0-49`` or a comma-separated list such as ``0,1,2``."""
    raw = str(text).strip()
    if not raw:
        raise ValueError("seed set is empty")
    if "-" in raw and "," not in raw:
        lo, hi = raw.split("-")
        seeds = list(range(int(lo), int(hi) + 1))
    else:
        seeds = [int(part) for part in raw.split(",") if part.strip()]
    if not seeds:
        raise ValueError("seed set is empty")
    return seeds


def require_same_seeds(sections: list[tuple[str, dict, dict]], expected: list[int]) -> None:
    """Every input must contain exactly ``expected``, with no repeated seed."""
    required = [int(seed) for seed in expected]
    if len(required) != len(set(required)):
        dup = sorted({seed for seed in required if required.count(seed) > 1})
        raise ValueError(f"seed set contains duplicates: {dup}")
    target = set(required)
    for name, summary, _success in sections:
        found = set(_unique_seeds(summary["episodes"], name))
        if found != target:
            missing = sorted(target - found)
            extra = sorted(found - target)
            raise ValueError(f"{name} seed set differs; missing {missing} extra {extra}")


def load_pair(path: Path) -> tuple[dict, dict[int, bool]]:
    summary = load_eval(path)
    _unique_seeds(summary["episodes"], path)
    csv_map = _csv_success(path)
    json_map = success_by_seed(summary)
    if csv_map != json_map:
        raise ValueError(f"episodes.csv and eval.json disagree for {path}")
    return summary, csv_map


def _noise(name: str) -> str:
    if name == "bc_zero":
        return "w = 0"
    if name == "bc_seeded":
        return "按种子固定的 N(0, I)"
    if "zero" in name:
        return "w = 0，η = 0"
    if "seeded" in name:
        return "按种子固定的 N(0, I)，η = 0"
    if name.startswith("dsrl") or name.startswith("bc_dsrl"):
        return "确定性 actor"
    return ""


def _paired_with(base: str, dppo_names: list[str], selected: str) -> list[str]:
    """bc_seeded only with seeded DPPO, bc_zero only with zero, the selected DSRL row with every DPPO row."""
    if base == "bc_seeded":
        return [name for name in dppo_names if name.endswith("_seeded")]
    if base == "bc_zero":
        return [name for name in dppo_names if name.endswith("_zero")]
    if base == selected:
        return list(dppo_names)
    return []


def resolve_selected_baseline(baselines: tuple[str, ...] | list[str], selected_baseline: str) -> str:
    """``dsrl_best`` stays the selected row when it is one of the baselines.

    A caller that passes ``dsrl_v6_selected`` (and not ``dsrl_best``) is the
    V6 selected row. An explicit ``selected_baseline`` that is in ``baselines``
    wins.
    """
    if selected_baseline in baselines:
        return selected_baseline
    for base in baselines:
        if str(base).endswith("_selected"):
            return str(base)
    return selected_baseline


def _retarget_summary(summary: dict, episodes: list[dict]) -> dict:
    """Recompute the success table, IK tick sums, and video seeds for a subset.

    Episode records store ``ik_current_fail_ticks``, ``ik_preview_fail_ticks``,
    and ``ik_fail_ticks`` (see ``rollout_episode``). The summary stores the
    sums under the ``*_sum`` names. ``video`` on an episode is the video path
    or empty; ``video_seeds`` lists seeds whose ``video`` is set.
    """
    from aloha_pp.planning.metrics import wilson_interval

    updated = dict(summary)
    updated["episodes"] = episodes
    n = len(episodes)
    n_success = sum(1 for episode in episodes if episode["success"] is True)
    updated["n"] = n
    updated["n_success"] = n_success
    updated["success_rate"] = float(n_success) / float(n)
    low, high = wilson_interval(n_success, n)
    updated["wilson_95"] = [low, high]
    counts: dict[str, int] = {}
    for episode in episodes:
        if episode["success"] is True:
            continue
        reason = episode.get("failure")
        if reason:
            counts[str(reason)] = counts.get(str(reason), 0) + 1
    updated["failure_counts"] = counts
    if episodes and "duration_s" in episodes[0]:
        updated["duration_s_median"] = float(statistics.median(float(episode["duration_s"]) for episode in episodes))
    if episodes and "place_xy" in episodes[0]:
        updated["place_xy_median"] = float(statistics.median(float(episode["place_xy"]) for episode in episodes))
    updated["ik_current_fail_ticks_sum"] = int(
        sum(int(episode.get("ik_current_fail_ticks", 0)) for episode in episodes)
    )
    updated["ik_preview_fail_ticks_sum"] = int(
        sum(int(episode.get("ik_preview_fail_ticks", 0)) for episode in episodes)
    )
    updated["ik_fail_ticks_sum"] = int(sum(int(episode.get("ik_fail_ticks", 0)) for episode in episodes))
    updated["video_seeds"] = [int(episode["seed"]) for episode in episodes if episode.get("video")]
    return updated


def cover_sections(sections: list[tuple[str, dict, dict[int, bool]]], expected: list[int]):
    """Keep ``expected`` from each section. Extra seeds are dropped. Missing seeds are an error.

    This is the smoke relaxation. Formal compares use ``exact`` and still
    require every file to contain only the requested seeds.
    """
    required = [int(seed) for seed in expected]
    if len(required) != len(set(required)):
        dup = sorted({seed for seed in required if required.count(seed) > 1})
        raise ValueError(f"seed set contains duplicates: {dup}")
    target = set(required)
    narrowed = []
    for name, summary, success in sections:
        found = set(_unique_seeds(summary["episodes"], name))
        missing = sorted(target - found)
        if missing:
            raise ValueError(f"{name} seed set differs; missing {missing} extra []")
        by_seed = {int(episode["seed"]): episode for episode in summary["episodes"] if int(episode["seed"]) in target}
        ordered = [by_seed[seed] for seed in required]
        new_success = {}
        for seed in required:
            if seed in success:
                new_success[seed] = bool(success[seed])
            else:
                new_success[seed] = ordered[required.index(seed)]["success"] is True
        narrowed.append((name, _retarget_summary(summary, ordered), new_success))
    return narrowed


def build_dppo_report(
    sections: list[tuple[str, dict, dict[int, bool]]],
    *,
    baselines: tuple[str, ...] = ("bc_seeded", "bc_zero", "dsrl_best"),
    primary: str = "dppo_best_seeded",
    expected_seeds: list[int] | None = None,
    selected_baseline: str = "dsrl_best",
    seed_match: str = "exact",
) -> dict:
    """Rows in ``sections`` order. Pairing follows the noise each method actually uses.

    Every section must contain the same seeds, with no duplicates. The default
    set is 0–49. ``expected_seeds`` replaces that set. ``seed_match='cover'``
    allows a file to hold a superset and compares only ``expected_seeds``.
    ``selected_baseline`` is the DSRL row paired with every DPPO row. The
    default remains ``dsrl_best``.
    """
    if seed_match not in {"exact", "cover"}:
        raise ValueError(f"seed_match must be exact or cover, got {seed_match!r}")
    if expected_seeds is None:
        expected_seeds = list(range(50))
    if seed_match == "cover":
        sections = cover_sections(sections, expected_seeds)
    require_same_seeds(sections, expected_seeds)
    selected = resolve_selected_baseline(baselines, selected_baseline)
    rows = []
    maps = {}
    for name, summary, success in sections:
        row = row_from_eval(name, summary)
        row["noise"] = _noise(name)
        row["recorded"] = recorded_label(summary)
        row["role"] = "主结果（事先声明）" if name == primary else ""
        rows.append(row)
        maps[name] = success
    dppo_names = [name for name, _summary, _success in sections if name.startswith("dppo")]
    paired = []
    for base in baselines:
        if base not in maps:
            continue
        for name in _paired_with(base, dppo_names, selected):
            pair = transitions(maps[base], maps[name])
            improve = len(pair["right_only"])
            regress = len(pair["left_only"])
            pair["left"] = base
            pair["right"] = name
            pair["improve"] = improve
            pair["regress"] = regress
            pair["mcnemar_p"] = mcnemar_p(improve, regress)
            paired.append(pair)
    return {
        "rows": rows,
        "paired": paired,
        "primary": primary,
        "wilson_is_descriptive_only": True,
        "baselines": [base for base in baselines if base in maps],
        "dppo": dppo_names,
    }


def write_dppo_report(report: dict, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = render_table(report["rows"])
    lines = [
        "Wilson 区间只描述成功率。配对检验是精确 McNemar（二项），比较的是两边都有的种子。",
        "",
        table,
        "",
        "## 配对比较",
        "",
        "| left | right | n_compared | improve | regress | mcnemar_p |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    if not report["paired"]:
        lines.append("|  |  |  |  |  |  |")
    for pair in report["paired"]:
        lines.append(
            f"| {pair['left']} | {pair['right']} | {pair['n_compared']} | "
            f"{pair['improve']} | {pair['regress']} | {pair['mcnemar_p']:.8g} |"
        )
    lines.append("")
    if not report["paired"]:
        lines.append("没有可配对的基线。")
        lines.append("")
    for pair in report["paired"]:
        lines.append(f"### {pair['left']} → {pair['right']}")
        lines.append("")
        lines.append(
            f"比较 {pair['n_compared']} 个种子。"
            f"提升（{pair['right']} 成功且 {pair['left']} 失败）{pair['improve']}。"
            f"退化（{pair['right']} 失败且 {pair['left']} 成功）{pair['regress']}。"
        )
        lines.append("")
        lines.append(f"精确 McNemar（二项）p = {pair['mcnemar_p']:.8g}。")
        lines.append("")
        lines.append(f"- 提升种子: `{pair['right_only']}`")
        lines.append(f"- 退化种子: `{pair['left_only']}`")
        lines.append(f"- 双方成功 ({len(pair['both_success'])}): `{pair['both_success']}`")
        lines.append(f"- 双方失败 ({len(pair['both_fail'])}): `{pair['both_fail']}`")
        lines.append("")
    text = "\n".join(lines)
    (out_dir / "compare.md").write_text(text, encoding="utf-8")
    (out_dir / "compare.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(text, flush=True)
