"""DPPO iteration: collect, finalize, PPO update, validate, checkpoint.

Validation statistics reuse the training environment pool. Collection
resets every training environment at the next iteration, so that
validation wave does not change the following rollout. The formal pool
has 16 environments and scores seeds 20000–20015 in one wave. The video
episode still uses its own single environment and is not part of the
success count.

The actor scheduler steps only after critic warmup. That step lives in
``ppo_update``, which runs before validation. ``ckpt_best`` is replaced
only when the counted validation successes are strictly greater.
``ckpt_last`` is written every iteration, after the snapshot, so a failed
snapshot does not advance the resume anchor.

``snapshot_min_val_success`` is off when the key is missing or null.
``M9_SNAPSHOT_MIN_VAL_SUCCESS``, when non-empty, overrides the key. While
the switch is off, the checkpoint file names and ``train_log.jsonl``
records stay as they are (checkpoints gain only the git provenance
fields). While it is on, an iteration whose actor actually updated and
whose validation successes meet the threshold writes
``snapshots/ckpt_val_itrXXXX.pt``. Critic-warmup iterations do not.
Git provenance is read once at startup, whether or not the switch is on.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from aloha_pp.dppo.buffer import RolloutBuffer
from aloha_pp.dppo.checkpoint import (
    atomic_write_text,
    build_payload,
    build_snapshot_payload,
    safe_git_stamp,
    save_training,
    snapshot_filename,
)
from aloha_pp.dppo.collect import collect_iteration, env_setup, sync_device
from aloha_pp.dppo.update import loss_kwargs_from_config, ppo_update
from aloha_pp.dppo.validate import run_validation
from aloha_pp.rl.trainer import make_vec
from aloha_pp.robot import repo_root


def assert_m9_output(path: Path, root: Path | None = None) -> None:
    root = repo_root() if root is None else Path(root)
    resolved = Path(path).resolve()
    allowed = (root / "outputs" / "m9").resolve()
    if resolved != allowed and allowed not in resolved.parents:
        raise SystemExit(f"refusing to write outside outputs/m9: {resolved}")


def _log(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()


def _rewrite_last(path: Path, record: dict) -> None:
    """Replace the last jsonl record. The previous lines stay in place."""
    text = path.read_text(encoding="utf-8")
    body = text[:-1] if text.endswith("\n") else text
    prefix, sep, _old = body.rpartition("\n")
    updated = (prefix + sep if sep else "") + json.dumps(record, allow_nan=False) + "\n"
    atomic_write_text(path, updated)


def _finite(name: str, value) -> float:
    number = float(value)
    if not np.isfinite(number):
        raise RuntimeError(f"{name} is not finite: {value}")
    return number


def _json_number(value):
    number = float(value)
    if not np.isfinite(number):
        return None
    return number


def _timed_finalize(buffer, actor, critic, device, **kwargs) -> dict:
    """Time augment, values, and old log-probs inside the committed finalize."""
    times = {"augment_s": 0.0, "value_s": 0.0, "logprob_s": 0.0}

    def _wrap(name, fn):
        def inner(*args, **kw):
            sync_device(device)
            started = time.perf_counter()
            out = fn(*args, **kw)
            sync_device(device)
            times[name] += time.perf_counter() - started
            return out

        return inner

    # Wrappers close over the bound methods they time. A bound method references
    # the buffer, so writing it back as an instance attribute would cycle and
    # keep the images alive until a generational collection. Delete the
    # overrides instead; attribute lookup then uses the class methods again.
    names = ("_augment", "_compute_values", "_compute_logprobs")
    buffer._augment = _wrap("augment_s", buffer._augment)
    buffer._compute_values = _wrap("value_s", buffer._compute_values)
    buffer._compute_logprobs = _wrap("logprob_s", buffer._compute_logprobs)
    try:
        sync_device(device)
        started = time.perf_counter()
        buffer.finalize(actor, critic, **kwargs)
        sync_device(device)
        times["finalize_s"] = time.perf_counter() - started
    finally:
        for name in names:
            if name in buffer.__dict__:
                delattr(buffer, name)
    return times


def snapshot_settings(cfg: dict) -> tuple[int | None, str | None]:
    """Return ``(threshold, source)``. Source is ``config`` or ``env``.

    A missing key or null stays off. A non-empty ``M9_SNAPSHOT_MIN_VAL_SUCCESS``
    replaces the configured value and marks the source ``env``. An empty
    environment variable does not.
    """
    raw = cfg.get("snapshot_min_val_success", None)
    source = "config" if raw is not None else None
    env = os.environ.get("M9_SNAPSHOT_MIN_VAL_SUCCESS")
    if env is not None and env.strip() != "":
        raw = env.strip()
        source = "env"
    if raw is None:
        return None, None
    return int(raw), source


def snapshot_min_success(cfg: dict) -> int | None:
    """Return the snapshot threshold, or None when snapshots are off."""
    value, _source = snapshot_settings(cfg)
    return value


def _write_snapshot(
    out_dir: Path,
    *,
    actor,
    cfg: dict,
    bc_path: Path,
    bc_sha256: str,
    completed: int,
    transitions: int,
    val_success: int,
    actor_updated: bool,
    snap_min: int,
    snap_source: str,
    seed_stream_next: int,
    provenance: dict,
) -> str | None:
    """Write one actor snapshot. Return its file name, or None when nothing was written.

    An existing file is left in place so a resume does not replace it.
    """
    if not actor_updated or int(val_success) < int(snap_min):
        return None
    name = snapshot_filename(completed)
    path = out_dir / "snapshots" / name
    if path.is_file():
        print(f"snapshot exists, left unchanged {path.name}", flush=True)
        return None
    save_training(
        path,
        build_snapshot_payload(
            actor=actor,
            cfg=cfg,
            bc_path=bc_path,
            bc_sha256=bc_sha256,
            completed_iterations=completed,
            transitions=transitions,
            val_success=val_success,
            seed_stream_next=seed_stream_next,
            snapshot_min_val_success=snap_min,
            snapshot_min_val_success_source=snap_source,
            provenance=provenance,
        ),
    )
    print(f"snapshot {path.name} val success {int(val_success)}", flush=True)
    return name


def _write_selected(path: Path, *, best_val: int, completed: int) -> None:
    payload = {
        "primary": "ckpt_best.pt",
        "checkpoint_select": "best_val",
        "declared_result": "dppo_best_seeded",
        "best_val_success": int(best_val),
        "completed_iterations": int(completed),
    }
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _close_created(vecs) -> None:
    """Close env pools that were actually constructed. A later close still runs."""
    first = None
    for vec in vecs:
        if vec is None:
            continue
        try:
            vec.close()
        except Exception as exc:
            if first is None:
                first = exc
    if first is not None:
        raise first


def train(
    cfg: dict,
    *,
    actor,
    critic,
    actor_opt,
    critic_opt,
    actor_sched,
    critic_sched,
    scaler,
    stream,
    sampling_gen,
    augment_gen,
    minibatch_gen,
    out_dir: Path,
    bc_path: Path,
    bc_sha256: str,
    completed: int,
    transitions: int,
    best_val: int,
    run_iterations: int,
    live_viewer: bool = False,
) -> dict:
    """Run ``run_iterations`` more iterations, starting at ``completed``."""
    out_dir = Path(out_dir)
    assert_m9_output(out_dir)
    provenance = safe_git_stamp()
    snap_min, snap_source = snapshot_settings(cfg)
    if snap_min is not None:
        print(
            f"snapshots on: snapshot_min_val_success={int(snap_min)} source={snap_source}",
            flush=True,
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    device = torch.device(actor.device)
    n_envs = int(cfg["n_envs"])
    n_steps = int(cfg["n_steps"])
    setup = env_setup(cfg)
    train_vec = None
    video_vec = None
    loss_kwargs = loss_kwargs_from_config(cfg)
    target = int(completed) + int(run_iterations)
    try:
        train_vec = make_vec(n_envs, setup, live_viewer=bool(live_viewer))
        video_vec = make_vec(1, setup, live_viewer=False)
        while int(completed) < target:
            iteration = int(completed)
            buffer = RolloutBuffer(
                n_steps,
                n_envs,
                n_obs_steps=int(cfg["n_obs_steps"]),
                horizon=int(cfg["pred_horizon"]),
                action_dim=int(cfg["action_dim"]),
                chain_steps=int(cfg["ft_denoising_steps"]) + 1,
                priv_dim=int(cfg["priv_dim"]),
                feat_dim=int(cfg["feat_dim"]),
            )
            iter_started = time.perf_counter()
            collected = collect_iteration(actor, train_vec, stream, buffer, sampling_gen)
            fin = _timed_finalize(
                buffer,
                actor,
                critic,
                device,
                augment=bool(cfg["augment"]),
                shift_pad=int(cfg["shift_pad"]),
                generator=augment_gen,
                reward_scale_running=bool(cfg["reward_scale_running"]),
                reward_scale_const=float(cfg["reward_scale_const"]),
                scaler=scaler,
                gamma=float(cfg["gamma"]),
                gae_lambda=float(cfg["gae_lambda"]),
                logprob_batch_size=int(cfg["logprob_batch_size"]),
            )
            updated = ppo_update(
                actor,
                critic,
                buffer,
                actor_opt,
                critic_opt,
                actor_sched,
                critic_sched,
                iteration=iteration,
                update_epochs=int(cfg["update_epochs"]),
                batch_size=int(cfg["batch_size"]),
                grad_accumulate=int(cfg["grad_accumulate"]),
                target_kl=None if cfg.get("target_kl") is None else float(cfg["target_kl"]),
                n_critic_warmup_itr=int(cfg["n_critic_warmup_itr"]),
                loss_kwargs=loss_kwargs,
                minibatch_generator=minibatch_gen,
            )
            for name in ("pg_loss", "value_loss", "approx_kl", "clipfrac", "ratio"):
                _finite(name, updated[name])
            validated = run_validation(actor, train_vec, video_vec, cfg, out_dir, iteration)
            transitions += n_envs * n_steps
            completed = iteration + 1
            improved = int(validated["n_success"]) > int(best_val)
            if improved:
                best_val = int(validated["n_success"])
            payload = build_payload(
                actor=actor,
                critic=critic,
                actor_opt=actor_opt,
                critic_opt=critic_opt,
                actor_sched=actor_sched,
                critic_sched=critic_sched,
                scaler=scaler,
                stream=stream,
                sampling_gen=sampling_gen,
                augment_gen=augment_gen,
                minibatch_gen=minibatch_gen,
                cfg=cfg,
                bc_path=bc_path,
                bc_sha256=bc_sha256,
                completed_iterations=completed,
                transitions=transitions,
                best_val=best_val,
                purpose="train",
                provenance=provenance,
            )
            sync_device(device)
            io_started = time.perf_counter()
            # Snapshot first, then ckpt_best, then ckpt_last. A failed snapshot
            # leaves the resume anchor on the previous iteration.
            written_snapshot = None
            if snap_min is not None:
                written_snapshot = _write_snapshot(
                    out_dir,
                    actor=actor,
                    cfg=cfg,
                    bc_path=bc_path,
                    bc_sha256=bc_sha256,
                    completed=completed,
                    transitions=transitions,
                    val_success=int(validated["n_success"]),
                    actor_updated=bool(updated["actor_updated"]),
                    snap_min=snap_min,
                    snap_source=str(snap_source),
                    seed_stream_next=int(stream.next),
                    provenance=provenance,
                )
            if improved:
                save_training(out_dir / "ckpt_best.pt", payload)
            _write_selected(out_dir / "selected.json", best_val=best_val, completed=completed)
            save_training(out_dir / "ckpt_last.pt", payload)
            sync_device(device)
            io_s = time.perf_counter() - io_started
            record = {
                "event": "iteration",
                "itr": iteration,
                "completed_iterations": completed,
                "transitions": int(transitions),
                "episodes": int(collected["episodes"]),
                "episode_successes": int(collected["successes"]),
                "pg_loss": _finite("pg_loss", updated["pg_loss"]),
                "value_loss": _finite("value_loss", updated["value_loss"]),
                "approx_kl": _finite("approx_kl", updated["approx_kl"]),
                "clipfrac": _finite("clipfrac", updated["clipfrac"]),
                "ratio": _finite("ratio", updated["ratio"]),
                "eta": _finite("eta", actor.eta_train),
                "kl_early_stop": bool(updated["kl_early_stop"]),
                "explained_variance": _json_number(updated["explained_variance"]),
                "n_batches": int(updated["n_batches"]),
                "actor_updated": bool(updated["actor_updated"]),
                "val_success": int(validated["n_success"]),
                "val_n": int(validated["n"]),
                "val_rate": float(validated["success_rate"]),
                "val_video": validated["video"],
                "video_in_success": False,
                "best_val": int(best_val),
                "best_updated": bool(improved),
                "critic_inputs": collected["critic_inputs"],
                "timing": {
                    "sample_s": float(collected["timing"]["sample_s"]),
                    "encode_s": float(collected["timing"]["encode_s"]),
                    "env_s": float(collected["timing"]["env_s"]),
                    "augment_s": float(fin["augment_s"]),
                    "value_s": float(fin["value_s"]),
                    "logprob_s": float(fin["logprob_s"]),
                    "finalize_s": float(fin["finalize_s"]),
                    "update_s": float(updated["update_seconds"]),
                    "val_s": float(validated["val_s"]),
                    "io_s": float(io_s),
                },
                "actor_lr": float(actor_opt.param_groups[0]["lr"]),
                "critic_lr": float(critic_opt.param_groups[0]["lr"]),
            }
            # Only a turned-on switch adds this key. Off keeps the old record.
            if snap_min is not None:
                record["snapshot"] = written_snapshot
            # Append, then store the clock through that write. The replacement is atomic.
            record["iter_wall_s"] = time.perf_counter() - iter_started
            _log(log_path, record)
            record["iter_wall_s"] = time.perf_counter() - iter_started
            _rewrite_last(log_path, record)
            timing = record["timing"]
            print(
                f"itr {iteration} actor_updated {record['actor_updated']} "
                f"pg {record['pg_loss']:.4g} value {record['value_loss']:.4g} "
                f"kl {record['approx_kl']:.4g} clip {record['clipfrac']:.4g} "
                f"eta {record['eta']} val {record['val_success']}/{record['val_n']} "
                f"best {record['best_val']} "
                f"sample {timing['sample_s']:.2f}s encode {timing['encode_s']:.2f}s "
                f"finalize {timing['finalize_s']:.2f}s update {timing['update_s']:.2f}s "
                f"val {timing['val_s']:.2f}s wall {record['iter_wall_s']:.2f}s",
                flush=True,
            )
    finally:
        _close_created((train_vec, video_vec))
    return {
        "completed_iterations": int(completed),
        "transitions": int(transitions),
        "best_val": int(best_val),
        "log": str(log_path),
    }
