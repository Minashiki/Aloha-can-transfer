"""Evaluate a DPPO actor with eta = 0 and M7's eval log.

``seeded`` draws the initial noise from ``seeded_generator``, the same stream
as ``bc_seeded``. ``zero`` feeds w = 0, the same tensor as ``bc_zero``.
The log format is ``aloha_pp.eval.v1``.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from aloha_pp.dppo.actor import DPPOActor, Eta0Policy
from aloha_pp.dppo.checkpoint import (
    actor_cfg_from_mapping,
    actor_cfg_from_payload,
    assert_eval_payload,
    assert_eval_source,
    bc_digest,
    is_snapshot_payload,
    load_training,
)
from aloha_pp.policy.checkpoint import load_checkpoint
from aloha_pp.policy.rollout import (
    render_environment,
    rollout_episode,
    summarize_episodes,
    task_configs,
    write_eval_log,
)
from aloha_pp.rl.evaluate import chunk_noise_fn, record_episode
from aloha_pp.robot import repo_root
from aloha_pp.sim.c3 import make_c3_env


def resolve_bc_checkpoint(bc_checkpoint: Path | str, root: Path) -> Path:
    path = Path(bc_checkpoint)
    if not path.is_absolute():
        path = Path(root) / path
    return path


def load_shared_bc(bc_checkpoint: Path, device) -> tuple:
    """Load M6 once and hash it once.

    ``DPPOActor`` deep-copies ``bc.ema`` into ``actor_ft``
    (``src/aloha_pp/dppo/actor.py``). Several actors can share this policy:
    loading a snapshot's ``actor_ft`` does not write back into the BC weights.
    """
    path = Path(bc_checkpoint)
    if not path.is_file():
        raise SystemExit(f"M6 checkpoint not found: {path}")
    digest = bc_digest(path)
    policy, _blob = load_checkpoint(path, device)
    policy.eval()
    policy.requires_grad_(False)
    return policy, digest


def load_eval_actor(
    checkpoint: Path,
    device,
    root: Path | None = None,
    bc_checkpoint: Path | str | None = None,
    policy=None,
    bc_sha256: str | None = None,
):
    """Build an eta-0 actor from a training checkpoint or an actor snapshot.

    A training checkpoint still checks ``purpose == 'train'`` through
    ``assert_eval_source``. A snapshot uses ``actor_cfg`` and the same
    M6 sha256 check. ``bc_checkpoint`` is the M6 file to load. There is no
    fallback when that path is missing. The payload ``bc_sha256`` is always
    compared with the file that was actually opened. Pass ``policy`` and
    ``bc_sha256`` from ``load_shared_bc`` to reuse one M6 load.
    """
    root = repo_root() if root is None else Path(root)
    payload = load_training(checkpoint, device)
    if policy is None:
        if bc_checkpoint is None:
            bc = Path(payload["bc_checkpoint"])
            if not bc.is_absolute():
                bc = root / bc
        else:
            bc = resolve_bc_checkpoint(bc_checkpoint, root)
        policy, bc_sha256 = load_shared_bc(bc, device)
    elif bc_sha256 is None:
        raise ValueError("bc_sha256 is required when policy is already loaded")
    try:
        if is_snapshot_payload(payload):
            assert_eval_payload(payload, bc_sha256)
            cfg = actor_cfg_from_payload(payload)
        else:
            assert_eval_source(payload, bc_sha256)
            cfg = actor_cfg_from_mapping(payload["cfg"])
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    actor = DPPOActor(policy, cfg)
    actor.actor_ft.load_state_dict(payload["actor_ft"])
    actor.actor_ft.eval()
    return actor, policy


class _GLCurrentEnv:
    """Make MuJoCo's EGL context current before ``reset`` and ``step``.

    Eta-0 sampling runs a CUDA network in this same process. After that
    work, a camera image can come back a pixel or two off while the arm
    pose is unchanged, and the episode then diverges. Putting the context
    back and finishing GL before the environment call removes that
    duration flip. A long failed episode can still change a few pixels
    from one process to the next.
    """

    def __init__(self, env) -> None:
        self._env = env

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self, *args, **kwargs):
        self._restore()
        return self._env.reset(*args, **kwargs)

    def step(self, *args, **kwargs):
        self._restore()
        return self._env.step(*args, **kwargs)

    def _restore(self) -> None:
        # CUDA work from sample_eta0 has to finish before EGL touches the same GPU.
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        env = self._env
        renderer = env._get_renderer(int(env.image_height), int(env.image_width))
        renderer._gl_context.make_current()
        from OpenGL import GL

        GL.glFinish()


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
    env = _GLCurrentEnv(env)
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
