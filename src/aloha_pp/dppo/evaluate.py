"""Evaluate a DPPO actor with eta = 0 and M7's eval log.

``seeded`` draws the initial noise from ``seeded_generator``, the same stream
as ``bc_seeded``. ``zero`` feeds w = 0, the same tensor as ``bc_zero``.
The log format is ``aloha_pp.eval.v1``.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from aloha_pp.dppo.actor import Eta0Policy
from aloha_pp.policy.rollout import (
    render_environment,
    rollout_episode,
    summarize_episodes,
    task_configs,
    write_eval_log,
)
from aloha_pp.rl.evaluate import chunk_noise_fn, record_episode
from aloha_pp.sim.c3 import make_c3_env


def evaluate_dppo(
    agent,
    seeds: list[int],
    *,
    out_dir: Path,
    timeout_s: float,
    label: str,
    noise: str,
    checkpoint: str,
    videos: str = "none",
    live_viewer: bool = False,
    video_fps: int = 10,
    video_max_mb: float = 2.0,
    mode: str = "random",
    exec_horizon: int = 8,
) -> dict:
    if noise not in {"seeded", "zero"}:
        raise ValueError(f"noise must be seeded or zero, got {noise!r}")
    if videos not in {"none", "all"}:
        raise ValueError(f"videos must be none or all, got {videos!r}")
    policy = Eta0Policy(agent)
    policy.exec_horizon = int(exec_horizon)
    noise_method = "bc_zero" if noise == "zero" else "bc_seeded"
    m1, m3, m4, m5 = task_configs()
    env = make_c3_env(m1, m3, m4)
    hardware = render_environment(env)
    episodes = []
    have_success = False
    have_failure = False
    try:
        for index, seed in enumerate(seeds):
            want = record_episode(videos, index, have_success, have_failure)
            video_path = Path(out_dir) / "videos" / f"seed{int(seed):02d}.mp4" if want else None
            episode = rollout_episode(
                env,
                policy,
                seed=int(seed),
                mode=mode,
                timeout_s=timeout_s,
                live_viewer=live_viewer,
                record=want,
                video_path=video_path,
                video_fps=video_fps,
                video_max_mb=video_max_mb,
                m1=m1,
                m4=m4,
                m5=m5,
                chunk_noise=chunk_noise_fn(noise_method, policy, None, int(seed)),
            )
            episodes.append(episode)
            have_success = have_success or episode["success"]
            have_failure = have_failure or not episode["success"]
            print(
                f"{label} seed {seed} success {episode['success']} failure {episode['failure']} "
                f"ik_ticks {episode['ik_current_fail_ticks']}/{episode['ik_preview_fail_ticks']} "
                f"place_xy {episode['place_xy']:.4f} duration {episode['duration_s']:.2f}s "
                f"video {episode['video']}",
                flush=True,
            )
    finally:
        env.close()
    summary = summarize_episodes(episodes, method=label, checkpoint=checkpoint, timeout_s=timeout_s)
    summary["videos"] = videos
    summary["noise"] = noise
    summary["video_seeds"] = [int(episode["seed"]) for episode in episodes if episode.get("video")]
    summary["render"] = hardware
    summary["runtime"] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "",
        "cudnn": str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "",
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_interop_threads": int(torch.get_num_interop_threads()),
        "cpu_count": os.cpu_count(),
        "driver": hardware.get("driver", ""),
        "gpu": hardware.get("gpu", ""),
        "mujoco": hardware.get("mujoco", ""),
        "MUJOCO_GL": hardware.get("MUJOCO_GL", ""),
    }
    write_eval_log(summary, Path(out_dir))
    print(
        f"{label} success {summary['n_success']}/{summary['n']} "
        f"rate {summary['success_rate']:.3f} wilson {summary['wilson_95']} "
        f"failures {summary['failure_counts']}",
        flush=True,
    )
    return summary
