"""BC eta=1 scan of the denoising-std floor on validation seeds 20000-20047.

One new 16-env pool. Sets both ``min_sampling_std`` and ``min_logprob_std``
to 0.03, 0.02, 0.015, then 0.01. Sampling matches ``m9_diag.run_seeds``
at eta 1 (one CUDA generator per seed). Writes only under
``outputs/m9/diag/std/``.

  MUJOCO_GL=egl conda run -n AIControl --no-capture-output python -u scripts/m9_std_sweep.py
"""

from __future__ import annotations

import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import torch

from aloha_pp.robot import repo_root
from m9_diag import (
    S16,
    S48,
    ActionStats,
    _close,
    _episode_public,
    _load_actor,
    _open_vec,
    _sanitize,
    run_seeds,
)


VALUES = (0.03, 0.02, 0.015, 0.01)
CHECKPOINT = "outputs/m9/probe/ckpt_best.pt"
STATS_LIMIT = 200
S16_SET = set(S16)


def _out_dir():
    path = repo_root() / "outputs" / "m9" / "diag" / "std"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _token(value: float) -> str:
    text = f"{float(value):.3f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")


def _write(name: str, payload: dict) -> None:
    path = _out_dir() / f"{name}.json"
    text = json.dumps(_sanitize(payload), indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    print(f"wrote {path}", flush=True)


def _brief(item: dict) -> dict:
    stats = item["action_stats"]
    return {
        "std": item["std"],
        "min_sampling_std": item["min_sampling_std"],
        "min_logprob_std": item["min_logprob_std"],
        "s48_success": item["s48_success"],
        "s48_n": item["s48_n"],
        "s16_success": item["s16_success"],
        "s16_n": item["s16_n"],
        "normalized_outside_frac": stats.get("normalized_outside_frac"),
        "rms_normalized_full_horizon": stats.get("rms_normalized_full_horizon"),
        "rms_executed_full_horizon": stats.get("rms_executed_full_horizon"),
        "rms_executed_env_reads": stats.get("rms_executed_env_reads"),
        "wall_s": item["wall_s"],
        "file": f"outputs/m9/diag/std/std_{_token(item['std'])}.json",
    }


def main() -> None:
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise SystemExit("cuda is required")
    started = time.perf_counter()
    checkpoint = repo_root() / CHECKPOINT
    print(f"load BC {checkpoint}", flush=True)
    actor, cfg, bc = _load_actor(checkpoint, device)
    original_sampling = float(actor.min_sampling_std)
    original_logprob = float(actor.min_logprob_std)
    print(
        f"bc file {bc} original min_sampling_std {original_sampling} "
        f"min_logprob_std {original_logprob}",
        flush=True,
    )
    lo = actor.bc.action_lo.detach().float().cpu().numpy()
    hi = actor.bc.action_hi.detach().float().cpu().numpy()
    vec = _open_vec(cfg)
    conditions = []
    try:
        for value in VALUES:
            actor.min_sampling_std = float(value)
            actor.min_logprob_std = float(value)
            print(
                f"std {value:g} sampling {actor.min_sampling_std:g} "
                f"logprob {actor.min_logprob_std:g}",
                flush=True,
            )
            t0 = time.perf_counter()
            stats = ActionStats(
                STATS_LIMIT,
                int(actor.bc.action_dim),
                int(actor.bc.exec_horizon),
            )
            result = run_seeds(actor, vec, list(S48), eta=1.0, stats=stats)
            public = _episode_public(result)
            episodes = public["episodes"]
            s16_success = sum(
                1
                for episode in episodes
                if int(episode["seed"]) in S16_SET and episode["success"]
            )
            payload = {
                "std": float(value),
                "min_sampling_std": float(actor.min_sampling_std),
                "min_logprob_std": float(actor.min_logprob_std),
                "eta": 1.0,
                "checkpoint": CHECKPOINT,
                "bc_checkpoint": bc,
                "pool": "one new 16-env pool via make_vec, reset between values",
                "path": "m9_diag.run_seeds eta=1, one CUDA generator per seed",
                "s48_n": int(public["n"]),
                "s48_success": int(public["n_success"]),
                "s16_n": len(S16),
                "s16_success": int(s16_success),
                "episodes": episodes,
                "action_stats": stats.as_dict(),
                "vec_steps": int(public["vec_steps"]),
                "wall_s": time.perf_counter() - t0,
                "error": None,
            }
            conditions.append(payload)
            _write(f"std_{_token(value)}", payload)
            outside = payload["action_stats"].get("normalized_outside_frac")
            print(
                f"std {value:g} S48 {payload['s48_success']}/{payload['s48_n']} "
                f"S16 {payload['s16_success']}/{payload['s16_n']} "
                f"outside {outside} wall {payload['wall_s']:.1f}s",
                flush=True,
            )
    finally:
        actor.min_sampling_std = original_sampling
        actor.min_logprob_std = original_logprob
        _close(vec)
    _write(
        "summary",
        {
            "checkpoint": CHECKPOINT,
            "bc_checkpoint": bc,
            "eta": 1.0,
            "seeds": list(S48),
            "pool": "one new 16-env pool via make_vec, reset between values",
            "sampling": "m9_diag.run_seeds eta=1, one CUDA generator per seed",
            "std_restored_to": {
                "min_sampling_std": original_sampling,
                "min_logprob_std": original_logprob,
            },
            "action_lo": lo.tolist(),
            "action_hi": hi.tolist(),
            "action_layout": "dims 0:3 position, 3:7 quaternion wxyz, 7 gripper",
            "conditions": [_brief(item) for item in conditions],
            "wall_s": time.perf_counter() - started,
            "error": None,
        },
    )
    print(f"all done {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
