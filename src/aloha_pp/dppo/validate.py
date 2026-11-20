"""Eta = 0 validation. Counted episodes and the video are separate rollouts.

The counted wave uses seeds ``val_seed_start .. + n_val_episodes`` and does
not record. Training passes the training environment pool for that wave:
the formal run has 16 environments and scores seeds 20000–20015 in one
wave. Collection resets those environments at the next iteration, so the
validation wave does not affect training. One extra episode on
``video_vec`` records seed ``val_video_seed`` (the same seed as the first
counted episode) and is not added to the success count. Initial noise is
``seeded_generator(seed).standard_normal``, the same stream as M7
``bc_seeded``. Actions come from ``DPPOActor.sample_eta0``.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from aloha_pp.dppo.collect import sync_device
from aloha_pp.planning.metrics import wilson_interval
from aloha_pp.policy.rollout import write_video
from aloha_pp.rl.noise import seeded_generator
from aloha_pp.rl.spec import eval_seed_set


def validation_seeds(cfg: dict) -> list[int]:
    start = int(cfg["val_seed_start"])
    count = int(cfg["n_val_episodes"])
    return list(range(start, start + count))


def _hold_continuing(state: dict, out: dict, local: int, cursor: int) -> None:
    for key in state["obs"]:
        state["obs"][key][int(local)] = out["obs"][key][cursor]


def validate_wave(
    actor,
    vec,
    seeds: list[int],
    *,
    record: bool,
    video_path: Path | None,
    video_fps: int,
    video_max_mb: float,
) -> dict:
    """Run ``seeds`` to completion. ``record`` writes at most one video."""
    if record and video_path is None:
        raise ValueError("a recorded wave needs video_path")
    shape = tuple(actor.bc.noise_shape)
    generators = [seeded_generator(int(seed)) for seed in seeds]
    state = vec.reset(list(seeds), record_index=0 if record else None)
    n = len(seeds)
    active = np.ones(n, dtype=bool)
    success = np.zeros(n, dtype=bool)
    video = None
    while bool(active.any()):
        index = np.flatnonzero(active)
        packed = {key: value[index] for key, value in state["obs"].items()}
        noise = np.stack(
            [generators[int(local)].standard_normal(shape).astype(np.float32) for local in index]
        )
        chunks = actor.sample_eta0(packed, noise).detach().cpu().numpy()
        full = np.zeros((n,) + tuple(chunks.shape[1:]), dtype=np.float32)
        full[index] = chunks
        out = vec.step(full, active=active)
        cursor = 0
        for local in index:
            ended = bool(out["terminated"][cursor] or out["truncated"][cursor])
            if ended:
                success[int(local)] = bool(out["terminated"][cursor])
                active[int(local)] = False
                frames = out["info"][cursor].get("frames")
                if record and frames is not None and video is None:
                    write_video(
                        [frame for frame in frames],
                        Path(video_path),
                        int(video_fps),
                        float(video_max_mb),
                    )
                    video = str(video_path)
            else:
                _hold_continuing(state, out, int(local), cursor)
            cursor += 1
    if record and video is None:
        raise RuntimeError("validation video was requested and no frame was written")
    if not record and video is not None:
        raise RuntimeError("counted validation wrote a video")
    return {
        "n": n,
        "n_success": int(success.sum()),
        "seeds": [int(seed) for seed in seeds],
        "video": video,
        "recorded": bool(record),
    }


def run_validation(actor, stats_vec, video_vec, cfg: dict, out_dir: Path, itr: int) -> dict:
    """Counted episodes on ``stats_vec``, then one video on ``video_vec``.

    ``stats_vec`` is the training pool. When it has at least
    ``n_val_episodes`` environments, the counted seeds finish in one wave.
    """
    seeds = validation_seeds(cfg)
    evaluation = eval_seed_set(int(cfg.get("eval_seed_start", 0)), int(cfg.get("eval_seed_count", 50)))
    if set(seeds) & evaluation:
        raise RuntimeError("validation seeds overlap the eval set")
    video_seed = int(cfg.get("val_video_seed", seeds[0]))
    video_path = Path(out_dir) / f"val_itr{int(itr):04d}" / "videos" / f"seed{video_seed:05d}.mp4"
    device = torch.device(actor.device)
    sync_device(device)
    started = time.perf_counter()
    pool = min(int(stats_vec.n), len(seeds))
    merged = 0
    for offset in range(0, len(seeds), pool):
        part = validate_wave(
            actor,
            stats_vec,
            seeds[offset : offset + pool],
            record=False,
            video_path=None,
            video_fps=int(cfg.get("video_fps", 10)),
            video_max_mb=float(cfg.get("video_max_mb", 2.0)),
        )
        if part["video"] is not None or part["recorded"]:
            raise RuntimeError("validation statistics recorded a video")
        merged += int(part["n_success"])
    video_part = validate_wave(
        actor,
        video_vec,
        [video_seed],
        record=True,
        video_path=video_path,
        video_fps=int(cfg.get("video_fps", 10)),
        video_max_mb=float(cfg.get("video_max_mb", 2.0)),
    )
    sync_device(device)
    n_val = len(seeds)
    low, high = wilson_interval(merged, n_val)
    return {
        "event": "val",
        "itr": int(itr),
        "n": n_val,
        "n_success": int(merged),
        "success_rate": float(merged) / float(n_val),
        "wilson_95": [low, high],
        "seeds": seeds,
        "video": video_part["video"],
        "video_seed": video_seed,
        "video_success": bool(video_part["n_success"]),
        "video_in_success": False,
        "val_s": time.perf_counter() - started,
    }
