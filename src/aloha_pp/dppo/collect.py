"""One DPPO iteration of parallel chunk environments.

The official image PPO agent resets every environment at the start of an
iteration (``reset_at_iteration``, default true). This module does the same.
Finished environments are reset with the next training seed before the next
action. The last step of the iteration is not reset: ``set_after_last`` keeps
the observation the step returned.

The buffer stores ``sample_train``'s normalized denoising chain, not the
environment action. Privileged inputs are recorded and not normalized.

Source behavior: https://github.com/irom-princeton/dppo
Commit: cc7234ad7ff39a8f32de3af903606723a16f0648
Path: agent/finetune/train_ppo_diffusion_img_agent.py
License: MIT (see THIRD_PARTY_LICENSES).
"""

from __future__ import annotations

import time

import numpy as np
import torch

from aloha_pp.rl.spec import SeedStream, assert_seed_ranges, eval_seed_set, val_seed_set


def sync_device(device: torch.device | str) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(torch.device(device))


def env_setup(cfg: dict) -> dict:
    """Worker setup for ``SerialChunkEnv`` / ``SubprocChunkEnv``."""
    staged = cfg.get("staged_reward")
    if staged is None:
        staged = {
            "enabled": bool(cfg.get("shaped_reward", False)),
            "both_contact": 0.1,
            "lifted": 0.2,
            "above_cell": 0.3,
            "released_in_cell": 0.4,
        }
    return {
        "timeout_s": float(cfg["timeout_s"]),
        "staged": staged,
        "n_obs": int(cfg["n_obs_steps"]),
        "pred_horizon": int(cfg["pred_horizon"]),
        "exec_horizon": int(cfg["exec_horizon"]),
        "action_dim": int(cfg["action_dim"]),
        "video_fps": int(cfg.get("video_fps", 10)),
        "trace": False,
    }


def banned_seed_set(cfg: dict) -> set[int]:
    evaluation = eval_seed_set(int(cfg.get("eval_seed_start", 0)), int(cfg.get("eval_seed_count", 50)))
    validation = val_seed_set(int(cfg["val_seed_start"]), int(cfg["n_val_episodes"]))
    assert_seed_ranges(
        int(cfg["train_seed_start"]),
        int(cfg["val_seed_start"]),
        int(cfg["n_val_episodes"]),
        int(cfg.get("eval_seed_start", 0)),
        int(cfg.get("eval_seed_count", 50)),
    )
    return evaluation | validation


def make_seed_stream(cfg: dict, *, start: int | None = None) -> SeedStream:
    begin = int(cfg["train_seed_start"] if start is None else start)
    return SeedStream(begin, banned_seed_set(cfg))


def make_sampling_generator(device: torch.device | str, seed: int) -> torch.Generator:
    """Generator on ``device``. A CUDA actor gets a CUDA generator."""
    device = torch.device(device)
    if device.type == "cuda":
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return generator


def generator_device(generator: torch.Generator) -> torch.device:
    return torch.device(generator.device)


def check_sampling_generator(actor, generator: torch.Generator) -> None:
    if generator is None:
        raise ValueError("sample_train requires a generator on the actor device")
    found = generator_device(generator)
    expected = torch.device(actor.device)
    if found.type != expected.type:
        raise ValueError(f"sampling generator is on {found}, actor is on {expected}")
    if found.type == "cuda" and expected.index is not None and found.index not in (None, expected.index):
        raise ValueError(f"sampling generator is on {found}, actor is on {expected}")


def _as_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def _encode(actor, obs: dict) -> np.ndarray:
    feature = actor.bc.encode_actor_obs(obs)
    return np.asarray(_as_numpy(feature), dtype=np.float32)


def critic_input_stats(priv: np.ndarray, feature: np.ndarray) -> dict:
    """Per-dimension mean, std, and max-abs. No normalization is applied."""

    def _one(array: np.ndarray) -> dict:
        flat = np.asarray(array, dtype=np.float64).reshape(-1, array.shape[-1])
        return {
            "mean": flat.mean(axis=0),
            "std": flat.std(axis=0),
            "max_abs": np.max(np.abs(flat), axis=0),
        }

    return {"priv": _one(priv), "feature": _one(feature)}


def _stats_json(stats: dict) -> dict:
    out = {}
    for name, block in stats.items():
        out[name] = {key: np.asarray(value, dtype=np.float64).tolist() for key, value in block.items()}
    return out


def collect_iteration(
    actor,
    vec,
    stream: SeedStream,
    buffer,
    generator: torch.Generator,
) -> dict:
    """Reset every environment, then fill ``buffer`` for one iteration.

    ``end_priv`` / ``end_feature`` are taken from the step result before any
    reset. ``set_after_last`` uses that same pre-reset observation on the
    final step. Returns the number of training episodes that ended during
    the iteration, and how many of those ended in success (``terminated``).
    """
    check_sampling_generator(actor, generator)
    n_envs = int(vec.n)
    n_steps = int(buffer.n_steps)
    if int(buffer.n_envs) != n_envs:
        raise ValueError(f"buffer n_envs {buffer.n_envs} != vec.n {n_envs}")
    if getattr(buffer, "_cursor", 0) != 0:
        raise RuntimeError("collect_iteration expects an empty rollout buffer")
    device = torch.device(actor.device)
    timing = {"sample_s": 0.0, "encode_s": 0.0, "env_s": 0.0}
    episodes = 0
    successes = 0

    sync_device(device)
    mark = time.perf_counter()
    seeds = stream.take(n_envs)
    state = vec.reset(list(seeds))
    sync_device(device)
    timing["env_s"] += time.perf_counter() - mark
    ep_seed = np.asarray(seeds, dtype=np.int64)

    for step in range(n_steps):
        obs = state["obs"]
        priv = np.asarray(state["priv"], dtype=np.float32)
        sync_device(device)
        mark = time.perf_counter()
        feature = _encode(actor, obs)
        sync_device(device)
        timing["encode_s"] += time.perf_counter() - mark

        sync_device(device)
        mark = time.perf_counter()
        action, chain = actor.sample_train(obs, generator=generator)
        sync_device(device)
        timing["sample_s"] += time.perf_counter() - mark
        action_np = np.asarray(_as_numpy(action), dtype=np.float32)
        chain_np = np.asarray(_as_numpy(chain), dtype=np.float32)

        sync_device(device)
        mark = time.perf_counter()
        out = vec.step(action_np)
        sync_device(device)
        timing["env_s"] += time.perf_counter() - mark

        # Capture the post-step observation before a reset replaces it.
        end_priv = np.asarray(out["priv"], dtype=np.float32).copy()
        sync_device(device)
        mark = time.perf_counter()
        end_feature = _encode(actor, out["obs"])
        sync_device(device)
        timing["encode_s"] += time.perf_counter() - mark
        terminated = np.asarray(out["terminated"], dtype=bool)
        truncated = np.asarray(out["truncated"], dtype=bool)
        buffer.add(
            obs,
            chain_np,
            priv,
            feature,
            out["reward"],
            terminated,
            truncated,
            end_priv,
            end_feature,
        )
        done = terminated | truncated
        episodes += int(done.sum())
        successes += int(terminated.sum())

        if step == n_steps - 1:
            buffer.set_after_last(end_priv, end_feature)
            break

        next_obs = {key: np.array(value, copy=True) for key, value in out["obs"].items()}
        next_priv = end_priv.copy()
        if bool(done.any()):
            indices = [int(i) for i in np.flatnonzero(done)]
            fresh = stream.take(len(indices))
            sync_device(device)
            mark = time.perf_counter()
            reset = vec.reset(fresh, indices=indices)
            sync_device(device)
            timing["env_s"] += time.perf_counter() - mark
            for column, index in enumerate(indices):
                for key in next_obs:
                    next_obs[key][index] = reset["obs"][key][column]
                next_priv[index] = np.asarray(reset["priv"][column], dtype=np.float32)
                ep_seed[index] = int(fresh[column])
        state = {"obs": next_obs, "priv": next_priv}

    stats = critic_input_stats(buffer.priv, buffer.feature)
    return {
        "episodes": episodes,
        "successes": successes,
        "timing": timing,
        "critic_inputs": _stats_json(stats),
        "ep_seed": ep_seed.copy(),
    }
