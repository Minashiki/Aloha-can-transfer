"""Rank M7b validation snapshots on seeds that training never used.

The eval call matches ``scripts/m7_eval.py --method bc_dsrl --videos none``:
same ``evaluate_latent`` arguments, including the 25 s timeout and ``videos="none"``.
A snapshot directory that already has ``eval.json`` and ``episodes.csv`` for this
seed list is left as it is, so a stopped run can continue.

Run:
  conda run -n AIControl --no-capture-output python -u scripts/m7_select.py \
    --train-dir outputs/m7b/train --out outputs/m7b/select
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import torch

from aloha_pp.policy.checkpoint import load_checkpoint
from aloha_pp.rl.checkpoint import load_actor
from aloha_pp.rl.evaluate import evaluate_latent
from aloha_pp.robot import repo_root

# Final report seeds. Selection must not use them.
EVAL_SEED_START = 0
EVAL_SEED_COUNT = 50

RULE = (
    "Rank by selection-seed successes (more first), then by the mean duration_s "
    "of successful episodes (shorter first), then by env_steps (earlier first). "
    "Episode return is not used."
)


def parse_seeds(text: str) -> list[int]:
    """Same ranges as ``scripts/m7_eval.py``."""
    if "-" in text and "," not in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(part) for part in text.split(",") if part]


def eval_seed_set() -> set[int]:
    return set(range(EVAL_SEED_START, EVAL_SEED_START + EVAL_SEED_COUNT))


def assert_m7b_out(path: Path, root: Path) -> None:
    resolved = Path(path).resolve()
    base = (Path(root) / "outputs" / "m7b").resolve()
    try:
        resolved.relative_to(base)
    except ValueError:
        raise SystemExit(f"refusing to write outside outputs/m7b: {resolved}") from None


def assert_selection_seeds(
    seeds: list[int],
    *,
    val_seeds: set[int],
    episode_seeds: set[int],
) -> None:
    """Reject eval overlap, val overlap, training-episode overlap, or duplicates."""
    chosen = [int(seed) for seed in seeds]
    if not chosen:
        raise SystemExit("selection seeds are empty")
    overlap_eval = sorted(set(chosen) & eval_seed_set())
    if overlap_eval:
        shown = overlap_eval[:8]
        raise SystemExit(f"selection seeds overlap the eval set 0-49: {shown}")
    overlap_val = sorted(set(chosen) & set(int(seed) for seed in val_seeds))
    if overlap_val:
        shown = overlap_val[:8]
        raise SystemExit(f"selection seeds overlap the validation set: {shown}")
    overlap_train = sorted(set(chosen) & set(int(seed) for seed in episode_seeds))
    if overlap_train:
        shown = overlap_train[:8]
        raise SystemExit(f"selection seeds overlap training episode seeds: {shown}")
    if len(chosen) != len(set(chosen)):
        dupes = sorted(seed for seed, count in Counter(chosen).items() if count > 1)
        raise SystemExit(f"selection seeds contain duplicates: {dupes[:8]}")


def val_seeds_from_config(cfg: dict) -> set[int]:
    start = int(cfg["val_seed_start"])
    count = int(cfg["n_val_episodes"])
    if count < 1:
        raise SystemExit("n_val_episodes must be positive")
    return set(range(start, start + count))


def read_train_log(path: Path) -> tuple[set[int], dict[int, dict]]:
    if not path.is_file():
        raise SystemExit(f"missing train log: {path}")
    episodes: set[int] = set()
    validations: dict[int, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            record = json.loads(text)
            event = record.get("event")
            if event == "episode":
                episodes.add(int(record["seed"]))
            elif event == "val":
                validations[int(record["env_steps"])] = record
    return episodes, validations


def list_snapshots(train_dir: Path) -> list[tuple[int, Path]]:
    snap_dir = Path(train_dir) / "snapshots"
    if not snap_dir.is_dir():
        raise SystemExit(f"no snapshots directory: {snap_dir}")
    found: list[tuple[int, Path]] = []
    for path in snap_dir.glob("ckpt_val_step*.pt"):
        stem = path.stem
        prefix = "ckpt_val_step"
        if not stem.startswith(prefix):
            continue
        digits = stem[len(prefix):]
        if len(digits) != 8 or not digits.isdigit():
            continue
        found.append((int(digits), path))
    if not found:
        raise SystemExit(f"no ckpt_val_step snapshots in {snap_dir}")
    found.sort(key=lambda item: item[0])
    return found


def load_run_config(snapshot: Path) -> dict:
    blob = torch.load(Path(snapshot), map_location="cpu", weights_only=False)
    cfg = blob.get("config") if isinstance(blob, dict) else None
    if not isinstance(cfg, dict) or "val_seed_start" not in cfg or "n_val_episodes" not in cfg:
        raise SystemExit(f"snapshot is missing val config: {snapshot}")
    return cfg


def mean_success_duration(episodes: list[dict]) -> float | None:
    # Identity check: ``bool("False")`` is True, and eval.json stores real bools.
    values = [float(episode["duration_s"]) for episode in episodes if episode["success"] is True]
    if not values:
        return None
    return float(sum(values) / len(values))


def result_is_complete(directory: Path, n_seeds: int) -> bool:
    eval_path = Path(directory) / "eval.json"
    csv_path = Path(directory) / "episodes.csv"
    if not eval_path.is_file() or not csv_path.is_file():
        return False
    summary = json.loads(eval_path.read_text(encoding="utf-8"))
    if summary.get("method") != "bc_dsrl":
        return False
    if int(summary.get("n", -1)) != int(n_seeds):
        return False
    episodes = summary.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != int(n_seeds):
        return False
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return len(rows) == int(n_seeds)


def rank_candidates(rows: list[dict]) -> list[dict]:
    """More successes, then shorter successful episodes, then earlier env_steps."""

    def sort_key(row: dict) -> tuple:
        mean = row.get("mean_success_duration_s")
        if mean is None:
            mean = float("inf")
        return (-int(row["n_success"]), float(mean), int(row["env_steps"]))

    ordered = sorted(rows, key=sort_key)
    ranked = []
    for index, row in enumerate(ordered, start=1):
        item = dict(row)
        item["rank"] = index
        ranked.append(item)
    return ranked


def compare_label(selected_name: str) -> str:
    """Same mapping as ``scripts/m7_compare.py`` ``_primary``."""
    stem = Path(str(selected_name)).stem
    if stem.startswith("ckpt_"):
        return "bc_dsrl_" + stem[len("ckpt_"):]
    return "bc_dsrl_" + stem


def row_from_eval(env_steps: int, summary: dict, train_val: dict | None) -> dict:
    name = f"ckpt_val_step{int(env_steps):08d}.pt"
    train_n = None if train_val is None else int(train_val["n"])
    train_success = None if train_val is None else int(train_val["n_success"])
    return {
        "env_steps": int(env_steps),
        "snapshot": f"snapshots/{name}",
        "n_success": int(summary["n_success"]),
        "n": int(summary["n"]),
        "mean_success_duration_s": mean_success_duration(summary["episodes"]),
        "train_val_n_success": train_success,
        "train_val_n": train_n,
    }


def _reason(winner: dict) -> str:
    base = f"most selection-seed successes {winner['n_success']}/{winner['n']}"
    mean = winner["mean_success_duration_s"]
    step = int(winner["env_steps"])
    if mean is None:
        return f"{base}; no successful episode to time; earliest env step {step}"
    return (
        f"{base}, then shortest mean success duration {float(mean):.4f}s, "
        f"then earliest env step {step}"
    )


def filter_snapshots_by_train_val(
    snapshots: list[tuple[int, Path]],
    validations: dict[int, dict],
    min_train_val: int,
) -> tuple[list[tuple[int, Path]], list[tuple[int, str]]]:
    """Keep snapshots whose training validation successes meet ``min_train_val``.

    The second value lists every considered snapshot as ``(env_steps, label)``,
    where ``label`` is ``n_success/n`` or ``no val record``.
    """
    kept: list[tuple[int, Path]] = []
    described: list[tuple[int, str]] = []
    for env_steps, path in snapshots:
        record = validations.get(int(env_steps))
        if record is None:
            described.append((int(env_steps), "no val record"))
            continue
        n_success = int(record["n_success"])
        described.append((int(env_steps), f"{n_success}/{int(record['n'])}"))
        if n_success >= int(min_train_val):
            kept.append((int(env_steps), path))
    return kept, described


def raise_if_no_train_val_candidate(min_train_val: int, described: list[tuple[int, str]]) -> None:
    """Exit when no snapshot reached the training-validation bar."""
    counts = Counter(label for _step, label in described)
    lines = [
        f"no snapshots with train validation successes >= {int(min_train_val)}",
        "train validation success counts:",
    ]
    for env_steps, label in described:
        lines.append(f"  env_steps {env_steps}: {label}")
    summary = ", ".join(f"{label} x{counts[label]}" for label in sorted(counts))
    lines.append(f"distribution: {summary}")
    raise SystemExit("\n".join(lines))


def build_select_payload(
    ranked: list[dict],
    *,
    seeds: list[int],
    val_seeds: set[int],
    min_train_val: int = 16,
) -> dict:
    if not ranked:
        raise SystemExit("no snapshot results to rank")
    winner = ranked[0]
    name = f"ckpt_val_step{int(winner['env_steps']):08d}.pt"
    train_n = winner.get("train_val_n")
    train_success = winner.get("train_val_n_success")
    if train_n is None or train_success is None or int(train_n) <= 0:
        best_rate = None
    else:
        best_rate = float(train_success) / float(train_n)
    return {
        "checkpoint_select": "m7b_selection_seeds",
        "selected": name,
        "selected_path": f"snapshots/{name}",
        "reason": _reason(winner),
        "best_val_success": best_rate,
        "best_val_step": int(winner["env_steps"]),
        "eval_seeds_used_for_selection": False,
        "val_seeds": sorted(int(seed) for seed in val_seeds),
        "selection_seeds": [int(seed) for seed in seeds],
        "min_train_val": int(min_train_val),
        "rule": RULE,
        "compare_label": compare_label(name),
        "ranking": ranked,
    }


def render_select_md(payload: dict) -> str:
    lines = [
        "# M7b snapshot selection",
        "",
        payload["rule"],
        "",
        f"Selected `{payload['selected']}` (`{payload['selected_path']}`).",
        "",
        payload["reason"],
        "",
        "Eval seeds 0-49 were not used.",
        "",
        "| rank | env_steps | n_success | n | mean_success_duration_s | train_val_n_success | train_val_n | snapshot |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["ranking"]:
        mean = row["mean_success_duration_s"]
        mean_text = "" if mean is None else f"{float(mean):.4f}"
        train_success = "" if row["train_val_n_success"] is None else str(row["train_val_n_success"])
        train_n = "" if row["train_val_n"] is None else str(row["train_val_n"])
        lines.append(
            f"| {row['rank']} | {row['env_steps']} | {row['n_success']} | {row['n']} | "
            f"{mean_text} | {train_success} | {train_n} | {row['snapshot']} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_selection(out_dir: Path, payload: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    (out_dir / "select.json").write_text(text, encoding="utf-8")
    # Same object ``m7_compare.py --selected`` reads. ``selected`` is the filename,
    # so the compare label is ``bc_dsrl_`` plus the stem without the ``ckpt_`` prefix.
    (out_dir / "selected.json").write_text(text, encoding="utf-8")
    (out_dir / "select.md").write_text(render_select_md(payload), encoding="utf-8")


def _resolve(root: Path, text: str) -> Path:
    path = Path(text)
    if not path.is_absolute():
        path = root / path
    return path


def evaluate_snapshot(policy, bc_cfg: dict, actor_path: Path, seeds: list[int], out_dir: Path, device, bc_path: Path) -> dict:
    """``m7_eval.py --method bc_dsrl --videos none`` for one actor checkpoint."""
    actor, _actor_blob = load_actor(actor_path, device)
    return evaluate_latent(
        policy,
        list(seeds),
        out_dir=out_dir,
        timeout_s=25.0,
        method="bc_dsrl",
        checkpoint=f"{bc_path} actor {actor_path}",
        actor=actor,
        videos="none",
        live_viewer=False,
        video_fps=int(bc_cfg.get("video_fps", 10)),
        video_max_mb=float(bc_cfg.get("video_max_mb", 2.0)),
        exec_horizon=int(bc_cfg["exec_horizon"]),
    )


def _rows_from_disk(snapshots: list[tuple[int, Path]], out_dir: Path, validations: dict[int, dict]) -> list[dict]:
    rows = []
    for env_steps, _path in snapshots:
        eval_path = out_dir / f"step{env_steps}" / "eval.json"
        if not eval_path.is_file():
            raise SystemExit(f"missing eval.json for env step {env_steps}: {eval_path}")
        summary = json.loads(eval_path.read_text(encoding="utf-8"))
        rows.append(row_from_eval(env_steps, summary, validations.get(env_steps)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--seeds", default="900000-900049")
    parser.add_argument("--min-train-val", type=int, default=16)
    parser.add_argument("--out", required=True)
    parser.add_argument("--bc-checkpoint", default="outputs/m6/train/ckpt_last.pt")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    root = repo_root()
    train_dir = _resolve(root, args.train_dir)
    out = _resolve(root, args.out)
    assert_m7b_out(out, root)
    seeds = parse_seeds(args.seeds)
    snapshots = list_snapshots(train_dir)
    run_cfg = load_run_config(snapshots[0][1])
    val_seeds = val_seeds_from_config(run_cfg)
    episode_seeds, validations = read_train_log(train_dir / "train_log.jsonl")
    assert_selection_seeds(seeds, val_seeds=val_seeds, episode_seeds=episode_seeds)
    min_train_val = int(args.min_train_val)
    eligible, described = filter_snapshots_by_train_val(snapshots, validations, min_train_val)
    if not eligible:
        raise_if_no_train_val_candidate(min_train_val, described)
    snapshots = eligible
    pending = []
    for env_steps, path in snapshots:
        step_dir = out / f"step{env_steps}"
        if result_is_complete(step_dir, len(seeds)):
            print(f"skip step {env_steps}: {step_dir} already has {len(seeds)} episodes", flush=True)
            continue
        pending.append((env_steps, path, step_dir))
    if pending:
        bc = _resolve(root, args.bc_checkpoint)
        if args.device:
            device = torch.device(args.device)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        policy, blob = load_checkpoint(bc, device)
        policy.eval()
        bc_cfg = blob["extra"]["config"]
        for env_steps, path, step_dir in pending:
            print(f"evaluate step {env_steps} seeds {seeds[0]}-{seeds[-1]} -> {step_dir}", flush=True)
            started = time.perf_counter()
            evaluate_snapshot(policy, bc_cfg, path, seeds, step_dir, device, bc)
            elapsed = time.perf_counter() - started
            per_seed = elapsed / float(len(seeds))
            print(
                f"evaluated step {env_steps} in {elapsed:.2f}s ({per_seed:.2f}s/seed)",
                flush=True,
            )
    payload = build_select_payload(
        rank_candidates(_rows_from_disk(snapshots, out, validations)),
        seeds=seeds,
        val_seeds=val_seeds,
        min_train_val=min_train_val,
    )
    write_selection(out, payload)
    print(
        f"selected {payload['selected']}: {payload['reason']}",
        flush=True,
    )
    print(f"compare label {payload['compare_label']}", flush=True)
    print(f"wrote {out / 'select.json'}", flush=True)


if __name__ == "__main__":
    main()
