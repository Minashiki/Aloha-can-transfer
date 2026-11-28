"""Rank M9 validation snapshots on seeds that training never used.

The eval call matches ``scripts/m9_eval.py``: same ``evaluate_dppo`` arguments,
including the 25 s timeout, ``videos="none"``, and the seeded or zero noise
stream. A snapshot directory that already has ``eval.json`` and ``episodes.csv``
for this seed list, noise, method, and timeout is left as it is, so a stopped
run can continue. A directory that already has both files but does not match
those conditions is an error: it is not reused and it is not overwritten.

Snapshot files are ``snapshots/ckpt_val_itrXXXX.pt``. ``XXXX`` is the
completed-iteration count after that iteration (four digits minimum) and does
not include the transition count.

``--min-train-val N`` evaluates only snapshots whose training ``val_success``
is at least ``N``. Omitting it evaluates every snapshot. Seed checks and the
snapshot-agreement checks still see every snapshot. A later run with a lower
threshold evaluates only the snapshots that newly qualify; ranking uses the
current candidates.

Run:
  conda run -n AIControl --no-capture-output python -u scripts/m9_select.py \
    --train-dir outputs/m9/train --out outputs/m9/select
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

from aloha_pp.dppo.checkpoint import is_snapshot_payload, load_training, snapshot_filename
from aloha_pp.dppo.collect import banned_seed_set
from aloha_pp.dppo.evaluate import evaluate_dppo, load_eval_actor, load_shared_bc
from aloha_pp.dppo.trainer import assert_m9_output
from aloha_pp.robot import repo_root
from aloha_pp.rl.spec import eval_seed_set

RULE = (
    "Rank by selection-seed successes (more first), then by the mean duration_s "
    "of successful episodes (shorter first), then by completed iteration "
    "(earlier first). Episode return is not used."
)


def parse_seeds(text: str) -> list[int]:
    if "-" in text and "," not in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(part) for part in text.split(",") if part]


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


def training_episode_seeds(cfg: dict, stream_next: int) -> set[int]:
    """Seeds the training stream handed out before ``stream_next``.

    ``SeedStream`` skips the validation and evaluation sets, so those integers
    are not training episode seeds even when they sit in the numeric range.
    """
    start = int(cfg["train_seed_start"])
    nxt = int(stream_next)
    if nxt < start:
        return set()
    banned = banned_seed_set(cfg)
    return {seed for seed in range(start, nxt) if seed not in banned}


def logged_episode_seeds(path: Path) -> set[int]:
    if not path.is_file():
        raise SystemExit(f"missing train log: {path}")
    episodes: set[int] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            record = json.loads(text)
            if record.get("event") == "episode":
                episodes.add(int(record["seed"]))
    return episodes


def list_snapshots(train_dir: Path) -> list[Path]:
    snap_dir = Path(train_dir) / "snapshots"
    if not snap_dir.is_dir():
        raise SystemExit(f"no snapshots directory: {snap_dir}")
    found = []
    for path in snap_dir.glob("ckpt_val_itr*.pt"):
        digits = path.stem[len("ckpt_val_itr"):]
        if not digits.isdigit():
            continue
        found.append(path)
    if not found:
        raise SystemExit(f"no ckpt_val_itr snapshots in {snap_dir}")
    found.sort(key=lambda path: int(path.stem[len("ckpt_val_itr"):]))
    return found


def read_snapshot(path: Path) -> dict:
    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or not is_snapshot_payload(blob):
        raise SystemExit(f"not a DPPO snapshot: {path}")
    completed = int(blob["completed_iterations"])
    expected = snapshot_filename(completed)
    if path.name != expected:
        raise SystemExit(
            f"snapshot name {path.name} does not match completed_iterations {completed} ({expected})"
        )
    cfg = blob.get("cfg")
    if not isinstance(cfg, dict) or "val_seed_start" not in cfg or "n_val_episodes" not in cfg:
        raise SystemExit(f"snapshot is missing val config: {path}")
    # Weights are reloaded one snapshot at a time during eval.
    blob.pop("actor_ft", None)
    return blob


def read_last_checkpoint(path: Path) -> dict:
    """Keep the fields selection needs and drop the weight tensors."""
    if not path.is_file():
        raise SystemExit(f"missing ckpt_last.pt: {path}")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict):
        raise SystemExit(f"ckpt_last is not a checkpoint: {path}")
    keep = {}
    for key in ("seed_stream_next", "completed_iterations", "cfg", "bc_sha256"):
        if key in blob:
            keep[key] = blob[key]
    return keep


def selection_stream_next(snapshots: list[dict], last: dict) -> int:
    """Max ``seed_stream_next`` after the snapshots and ``ckpt_last`` agree.

    Every snapshot must share one validation seed set and one ``bc_sha256``.
    ``ckpt_last`` must have reached the newest snapshot iteration.
    """
    if not snapshots:
        raise SystemExit("no snapshots to select")
    val_sets = []
    hashes = []
    streams = []
    completed = []
    for blob in snapshots:
        val_sets.append(tuple(sorted(val_seeds_from_config(blob["cfg"]))))
        if "bc_sha256" not in blob:
            raise SystemExit("snapshot is missing bc_sha256")
        hashes.append(str(blob["bc_sha256"]))
        if "seed_stream_next" not in blob:
            raise SystemExit("snapshot is missing seed_stream_next")
        streams.append(int(blob["seed_stream_next"]))
        completed.append(int(blob["completed_iterations"]))
    if len(set(val_sets)) != 1:
        raise SystemExit("snapshots disagree on the validation seed set")
    if len(set(hashes)) != 1:
        raise SystemExit("snapshots disagree on bc_sha256")
    if "seed_stream_next" not in last:
        raise SystemExit("ckpt_last is missing seed_stream_next")
    if "completed_iterations" not in last:
        raise SystemExit("ckpt_last is missing completed_iterations")
    newest = max(completed)
    if int(last["completed_iterations"]) < newest:
        raise SystemExit(
            "ckpt_last completed_iterations "
            f"{int(last['completed_iterations'])} is less than the newest snapshot {newest}"
        )
    return max(streams + [int(last["seed_stream_next"])])


def episode_seeds_for_run(train_dir: Path, cfg: dict, stream_next: int) -> set[int]:
    """Union of the consumed stream and any episode rows in the log."""
    seeds = training_episode_seeds(cfg, int(stream_next))
    seeds |= logged_episode_seeds(Path(train_dir) / "train_log.jsonl")
    return seeds


def mean_success_duration(episodes: list[dict]) -> float | None:
    values = [float(episode["duration_s"]) for episode in episodes if episode["success"] is True]
    if not values:
        return None
    return float(sum(values) / len(values))


def select_method(noise: str) -> str:
    return f"dppo_select_{noise}"


def result_is_complete(directory: Path, seeds: list[int], noise: str, timeout_s: float) -> bool:
    """True when this directory already matches this selection run.

    Both files missing means the eval still has to run. Both files present
    but a different seed order, noise, method, or timeout is an error, so
    the old result is neither reused nor overwritten.
    """
    expected = [int(seed) for seed in seeds]
    eval_path = Path(directory) / "eval.json"
    csv_path = Path(directory) / "episodes.csv"
    if not eval_path.is_file() or not csv_path.is_file():
        return False
    summary = json.loads(eval_path.read_text(encoding="utf-8"))
    problems = []
    if summary.get("format") != "aloha_pp.eval.v1":
        problems.append(f"format {summary.get('format')!r}")
    if summary.get("method") != select_method(noise):
        problems.append(f"method {summary.get('method')!r}")
    if summary.get("noise") != noise:
        problems.append(f"noise {summary.get('noise')!r}")
    try:
        logged_timeout = float(summary.get("episode_timeout_s"))
    except (TypeError, ValueError):
        logged_timeout = None
    if logged_timeout is None or logged_timeout != float(timeout_s):
        problems.append(f"episode_timeout_s {summary.get('episode_timeout_s')!r}")
    episodes = summary.get("episodes")
    json_seeds = [int(episode["seed"]) for episode in episodes] if isinstance(episodes, list) else None
    if json_seeds != expected:
        problems.append(f"eval.json seeds {json_seeds}")
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    csv_seeds = [int(row["seed"]) for row in rows]
    if csv_seeds != expected:
        problems.append(f"episodes.csv seeds {csv_seeds}")
    if problems:
        raise SystemExit(
            f"refusing to reuse or overwrite {directory}: " + "; ".join(problems)
        )
    return True


def candidates_by_train_val(
    loaded: list[tuple[dict, Path]],
    min_train_val: int | None,
) -> tuple[list[tuple[dict, Path]], list[dict]]:
    """Split snapshots into those to rank and those left out.

    ``None`` keeps every snapshot. A snapshot is left out when its training
    ``val_success`` is below ``min_train_val``.
    """
    if min_train_val is None:
        return list(loaded), []
    kept: list[tuple[dict, Path]] = []
    dropped: list[dict] = []
    floor = int(min_train_val)
    for blob, path in loaded:
        if "val_success" not in blob:
            raise SystemExit(f"snapshot is missing val_success: {path.name}")
        success = int(blob["val_success"])
        record = {
            "snapshot": f"snapshots/{path.name}",
            "completed_iterations": int(blob["completed_iterations"]),
            "val_success": success,
        }
        if success >= floor:
            kept.append((blob, path))
        else:
            dropped.append(record)
    return kept, dropped


def raise_if_no_train_val_candidate(min_train_val: int, loaded: list[tuple[dict, Path]]) -> None:
    """Exit when the training-validation bar removes every snapshot."""
    counts: Counter = Counter()
    lines = [
        f"no snapshots with train validation successes >= {int(min_train_val)}",
        "train validation success counts:",
    ]
    for blob, path in loaded:
        success = int(blob["val_success"])
        n_val = int(blob["cfg"]["n_val_episodes"])
        counts[success] += 1
        lines.append(f"  {path.name}: val_success {success}/{n_val}")
    summary = ", ".join(f"{value} x{counts[value]}" for value in sorted(counts))
    lines.append(f"distribution: {summary}")
    raise SystemExit("\n".join(lines))


def rank_candidates(rows: list[dict]) -> list[dict]:
    """More successes, then shorter successful episodes, then earlier iterations."""

    def sort_key(row: dict) -> tuple:
        mean = row.get("mean_success_duration_s")
        if mean is None:
            mean = float("inf")
        return (-int(row["n_success"]), float(mean), int(row["completed_iterations"]))

    ordered = sorted(rows, key=sort_key)
    ranked = []
    for index, row in enumerate(ordered, start=1):
        item = dict(row)
        item["rank"] = index
        ranked.append(item)
    return ranked


def row_from_eval(blob: dict, summary: dict) -> dict:
    completed = int(blob["completed_iterations"])
    name = snapshot_filename(completed)
    return {
        "completed_iterations": completed,
        "transitions": int(blob["transitions"]),
        "snapshot": f"snapshots/{name}",
        "n_success": int(summary["n_success"]),
        "n": int(summary["n"]),
        "mean_success_duration_s": mean_success_duration(summary["episodes"]),
        "train_val_success": int(blob["val_success"]),
        "train_val_n": int(blob["cfg"]["n_val_episodes"]),
    }


def _reason(winner: dict) -> str:
    base = f"most selection-seed successes {winner['n_success']}/{winner['n']}"
    mean = winner["mean_success_duration_s"]
    completed = int(winner["completed_iterations"])
    if mean is None:
        return f"{base}; no successful episode to time; earliest completed iteration {completed}"
    return (
        f"{base}, then shortest mean success duration {float(mean):.4f}s, "
        f"then earliest completed iteration {completed}"
    )


def build_select_payload(
    ranked: list[dict],
    *,
    seeds: list[int],
    val_seeds: set[int],
    noise: str,
    min_train_val: int | None = None,
    filtered: list[dict] | None = None,
) -> dict:
    if not ranked:
        raise SystemExit("no snapshot results to rank")
    winner = ranked[0]
    name = Path(winner["snapshot"]).name
    dropped = [] if filtered is None else list(filtered)
    return {
        "checkpoint_select": "m9_selection_seeds",
        "selected": name,
        "selected_path": winner["snapshot"],
        "reason": _reason(winner),
        "rule": RULE,
        "noise": noise,
        "selection_seeds": [int(seed) for seed in seeds],
        "eval_seeds_used_for_selection": False,
        "val_seeds": sorted(int(seed) for seed in val_seeds),
        "min_train_val": None if min_train_val is None else int(min_train_val),
        "n_candidates": len(ranked),
        "n_filtered": len(dropped),
        "filtered": dropped,
        "ranking": ranked,
    }


def render_select_md(payload: dict) -> str:
    lines = [
        "# M9 snapshot selection",
        "",
        payload["rule"],
        "",
        f"Selected `{payload['selected']}` (`{payload['selected_path']}`).",
        "",
        payload["reason"],
        "",
        f"Noise `{payload['noise']}`. Eval seeds 0-49 were not used.",
        "",
        _filter_note(payload),
        "",
        "| rank | completed_iterations | transitions | n_success | n | mean_success_duration_s | train_val_success | train_val_n | snapshot |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["ranking"]:
        mean = row["mean_success_duration_s"]
        mean_text = "" if mean is None else f"{float(mean):.4f}"
        lines.append(
            f"| {row['rank']} | {row['completed_iterations']} | {row['transitions']} | "
            f"{row['n_success']} | {row['n']} | {mean_text} | {row['train_val_success']} | "
            f"{row['train_val_n']} | {row['snapshot']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _filter_note(payload: dict) -> str:
    minimum = payload.get("min_train_val")
    shown = "none" if minimum is None else str(int(minimum))
    lines = [
        f"min_train_val `{shown}`. Candidates {int(payload.get('n_candidates', len(payload['ranking'])))}. "
        f"Filtered out {int(payload.get('n_filtered', 0))}."
    ]
    for row in payload.get("filtered") or []:
        lines.append(f"- `{row['snapshot']}` val_success {int(row['val_success'])}")
    return "\n".join(lines)


def write_selection(out_dir: Path, payload: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "select.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "select.md").write_text(render_select_md(payload), encoding="utf-8")


def _resolve(root: Path, text: str) -> Path:
    path = Path(text)
    if not path.is_absolute():
        path = root / path
    return path


def _rows_from_disk(snapshots: list[tuple[dict, Path]], out_dir: Path) -> list[dict]:
    rows = []
    for blob, path in snapshots:
        eval_path = out_dir / path.stem / "eval.json"
        if not eval_path.is_file():
            raise SystemExit(f"missing eval.json for {path.name}: {eval_path}")
        summary = json.loads(eval_path.read_text(encoding="utf-8"))
        rows.append(row_from_eval(blob, summary))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--seeds", default="900000-900049")
    parser.add_argument("--noise", default="seeded", choices=("seeded", "zero"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--timeout-s", type=float, default=25.0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--bc-checkpoint",
        default="outputs/m6/train/ckpt_last.pt",
        help="M6 checkpoint used to build each actor. sha256 must match the snapshots.",
    )
    parser.add_argument(
        "--min-train-val",
        type=int,
        default=None,
        help="Evaluate only snapshots whose training val_success is at least this. Default: no filter.",
    )
    args = parser.parse_args()
    root = repo_root()
    train_dir = _resolve(root, args.train_dir)
    out = _resolve(root, args.out)
    assert_m9_output(out, root)
    seeds = parse_seeds(args.seeds)
    noise = str(args.noise)
    paths = list_snapshots(train_dir)
    loaded = [(read_snapshot(path), path) for path in paths]
    last = read_last_checkpoint(train_dir / "ckpt_last.pt")
    blobs = [blob for blob, _path in loaded]
    stream_next = selection_stream_next(blobs, last)
    cfg = blobs[0]["cfg"]
    val_seeds = val_seeds_from_config(cfg)
    episode_seeds = episode_seeds_for_run(train_dir, cfg, stream_next)
    assert_selection_seeds(seeds, val_seeds=val_seeds, episode_seeds=episode_seeds)
    candidates, filtered = candidates_by_train_val(loaded, args.min_train_val)
    if not candidates:
        raise_if_no_train_val_candidate(int(args.min_train_val), loaded)
    if args.min_train_val is not None:
        print(
            f"min_train_val {int(args.min_train_val)}: {len(candidates)} candidates, {len(filtered)} filtered",
            flush=True,
        )
    pending = []
    for blob, path in candidates:
        step_dir = out / path.stem
        if result_is_complete(step_dir, seeds, noise, float(args.timeout_s)):
            print(f"skip {path.name}: {step_dir} already has {len(seeds)} episodes", flush=True)
            continue
        pending.append((blob, path, step_dir))
    if pending:
        if args.device:
            device = torch.device(args.device)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bc_path = _resolve(root, args.bc_checkpoint)
        # One M6 load for every pending snapshot. DPPOActor copies bc.ema.
        policy, digest = load_shared_bc(bc_path, device)
        for _blob, path, step_dir in pending:
            print(
                f"evaluate {path.name} noise {noise} seeds {seeds[0]}-{seeds[-1]} -> {step_dir}",
                flush=True,
            )
            started = time.perf_counter()
            actor, policy = load_eval_actor(
                path,
                device,
                root,
                bc_checkpoint=bc_path,
                policy=policy,
                bc_sha256=digest,
            )
            evaluate_dppo(
                actor,
                list(seeds),
                out_dir=step_dir,
                timeout_s=float(args.timeout_s),
                label=select_method(noise),
                noise=noise,
                checkpoint=str(path),
                videos="none",
                exec_horizon=int(policy.exec_horizon),
            )
            elapsed = time.perf_counter() - started
            per_seed = elapsed / float(len(seeds))
            print(
                f"evaluated {path.name} in {elapsed:.2f}s ({per_seed:.2f}s/seed)",
                flush=True,
            )
    payload = build_select_payload(
        rank_candidates(_rows_from_disk(candidates, out)),
        seeds=seeds,
        val_seeds=val_seeds,
        noise=noise,
        min_train_val=args.min_train_val,
        filtered=filtered,
    )
    write_selection(out, payload)
    print(f"selected {payload['selected']}: {payload['reason']}", flush=True)
    print(f"wrote {out / 'select.json'}", flush=True)


if __name__ == "__main__":
    main()
