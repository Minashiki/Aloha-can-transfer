"""K15 diagnostics: why training rollouts never succeed.

Does not modify the library or any config. Writes only under outputs/m9/diag/k15/.

  MUJOCO_GL=egl conda run -n AIControl --no-capture-output python -u scripts/m9_diag.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
import traceback
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from aloha_pp.dppo.actor import DPPOActor
from aloha_pp.dppo.buffer import RolloutBuffer
from aloha_pp.dppo.chain import m6_sample_flags
from aloha_pp.dppo.checkpoint import load_training
from aloha_pp.dppo.collect import (
    collect_iteration,
    env_setup,
    make_sampling_generator,
    make_seed_stream,
)
from aloha_pp.policy.checkpoint import load_checkpoint
from aloha_pp.rl.noise import seeded_generator
from aloha_pp.rl.trainer import make_vec
from aloha_pp.robot import repo_root


S16 = list(range(20000, 20016))
S48 = list(range(20000, 20048))
N_ENVS = 16
STATS_LIMIT = 200
# ChunkExecutor reads indices 0..exec_horizon-1 as commands and index
# exec_horizon as the preview on the last executed step.
ARM_DIMS = 7
GRIPPER_DIM = 7


def _out_dir() -> Path:
    path = repo_root() / "outputs" / "m9" / "diag" / "k15"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _actor_cfg(cfg: dict) -> dict:
    return {
        "ft_denoising_steps": int(cfg["ft_denoising_steps"]),
        "eta": float(cfg["eta"]),
        "min_sampling_denoising_std": float(cfg["min_sampling_denoising_std"]),
        "min_logprob_denoising_std": float(cfg["min_logprob_denoising_std"]),
        "randn_clip_value": float(cfg["randn_clip_value"]),
    }


def _sanitize(value):
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write(name: str, payload: dict) -> Path:
    path = _out_dir() / f"{name}.json"
    text = json.dumps(_sanitize(payload), indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    print(f"wrote {path}", flush=True)
    return path


def _close(vec) -> None:
    if vec is None:
        return
    try:
        vec.close()
    except Exception as exc:
        print(f"env close failed: {exc}", flush=True)


def _open_vec(cfg: dict):
    return make_vec(N_ENVS, env_setup(cfg), live_viewer=False)


def _load_actor(checkpoint: Path, device: torch.device):
    payload = load_training(checkpoint, device)
    bc = Path(payload["bc_checkpoint"])
    if not bc.is_absolute():
        bc = repo_root() / bc
    policy, _blob = load_checkpoint(bc, device)
    policy.eval()
    policy.requires_grad_(False)
    cfg = payload["cfg"]
    actor = DPPOActor(policy, _actor_cfg(cfg))
    actor.actor_ft.load_state_dict(payload["actor_ft"])
    actor.actor_ft.eval()
    actor.eval()
    return actor, cfg, str(bc)


def _hold_continuing(state: dict, out: dict, local: int, cursor: int) -> None:
    """Same assignment as ``aloha_pp.dppo.validate._hold_continuing``."""
    for key in state["obs"]:
        state["obs"][key][int(local)] = out["obs"][key][cursor]


def _copy_obs(obs: dict) -> dict:
    return {key: np.array(value, copy=True) for key, value in obs.items()}


def _failure_name(info: dict):
    if not isinstance(info, dict):
        return None
    for key in ("failure", "fail_reason", "reason", "failure_reason"):
        value = info.get(key)
        if value not in (None, ""):
            if isinstance(value, (str, int, float, bool)):
                return value
    return None


def _info_scalars(info: dict) -> dict:
    if not isinstance(info, dict):
        return {}
    out = {}
    for key, value in info.items():
        if key == "frames":
            out["frames_present"] = value is not None
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        elif isinstance(value, np.generic):
            out[key] = value.item()
    return out


class Eta0CollectActor:
    """``sample_train`` stand-in: eta = 0 action, chain shaped for ``buffer.add``.

    Initial noise is one ``torch.randn`` from the generator ``collect_iteration``
    passes in. The chain stores that noise at step 0. Later denoising rows are
    zeros; the success count does not read the chain.
    """

    def __init__(self, actor: DPPOActor) -> None:
        self._actor = actor
        self.bc = actor.bc

    @property
    def device(self) -> torch.device:
        return self._actor.device

    @torch.no_grad()
    def sample_train(self, obs, generator=None):
        batch = int(np.asarray(obs["tcp_pose"]).shape[0])
        noise = torch.randn(
            batch,
            self.bc.pred_horizon,
            self.bc.action_dim,
            device=self.device,
            dtype=torch.float32,
            generator=generator,
        )
        action = self._actor.sample_eta0(obs, noise)
        steps = int(self._actor.ft_denoising_steps) + 1
        chain = action.new_zeros(batch, steps, self.bc.pred_horizon, self.bc.action_dim)
        chain[:, 0] = noise
        return action, chain


class RecordingStream:
    def __init__(self, stream) -> None:
        self._stream = stream
        self.taken: list[int] = []

    def take(self, n: int = 1):
        seeds = self._stream.take(n)
        self.taken.extend(int(seed) for seed in seeds)
        return seeds


class ActionStats:
    """First ``limit`` eta = 1 decisions versus eta = 0 with the same initial noise."""

    def __init__(self, limit: int, action_dim: int, exec_horizon: int) -> None:
        self.limit = int(limit)
        self.action_dim = int(action_dim)
        self.exec_horizon = int(exec_horizon)
        self.n = 0
        self.outside = 0
        self.outside_n = 0
        self.outside_arm = 0
        self.arm_n = 0
        self.outside_grip = 0
        self.grip_n = 0
        self.ss_exec = np.zeros(self.action_dim, dtype=np.float64)
        self.count_exec = 0
        self.ss_used = np.zeros(self.action_dim, dtype=np.float64)
        self.count_used = 0
        self.ss_norm = np.zeros(self.action_dim, dtype=np.float64)
        self.count_norm = 0
        self.pair_max_abs = None
        self.error = None

    def add(self, norm1, exec1, norm0, exec0) -> None:
        if self.n >= self.limit:
            return
        norm1 = np.asarray(norm1, dtype=np.float64)
        exec1 = np.asarray(exec1, dtype=np.float64)
        norm0 = np.asarray(norm0, dtype=np.float64)
        exec0 = np.asarray(exec0, dtype=np.float64)
        self.outside += int(np.sum(np.abs(norm1) > 1.0))
        self.outside_n += int(norm1.size)
        self.outside_arm += int(np.sum(np.abs(norm1[..., :ARM_DIMS]) > 1.0))
        self.arm_n += int(norm1[..., :ARM_DIMS].size)
        self.outside_grip += int(np.sum(np.abs(norm1[..., GRIPPER_DIM]) > 1.0))
        self.grip_n += int(norm1[..., GRIPPER_DIM].size)
        diff_exec = exec1 - exec0
        self.ss_exec += np.sum(diff_exec * diff_exec, axis=0)
        self.count_exec += int(diff_exec.shape[0])
        used = diff_exec[: self.exec_horizon + 1]
        self.ss_used += np.sum(used * used, axis=0)
        self.count_used += int(used.shape[0])
        diff_norm = norm1 - norm0
        self.ss_norm += np.sum(diff_norm * diff_norm, axis=0)
        self.count_norm += int(diff_norm.shape[0])
        self.n += 1

    def _rms_block(self, ss: np.ndarray, count: int) -> dict:
        per = [float(np.sqrt(ss[dim] / count)) for dim in range(ss.shape[0])]
        arm = float(np.sqrt(float(np.sum(ss[:ARM_DIMS])) / (count * ARM_DIMS)))
        grip = float(np.sqrt(float(ss[GRIPPER_DIM]) / count))
        return {"per_dim": per, "arm": arm, "gripper": grip}

    def as_dict(self) -> dict:
        if self.count_exec == 0:
            return {"n_decisions": int(self.n), "error": self.error}
        return {
            "n_decisions": int(self.n),
            "definition": (
                "one decision is one environment's sample_train call; "
                "the first calls of this condition, in wave order"
            ),
            "normalized_outside_frac": float(self.outside) / float(self.outside_n),
            "normalized_outside_frac_arm": float(self.outside_arm) / float(self.arm_n),
            "normalized_outside_frac_gripper": float(self.outside_grip) / float(self.grip_n),
            "normalized_outside_count": int(self.outside),
            "normalized_element_count": int(self.outside_n),
            "rms_executed_full_horizon": self._rms_block(self.ss_exec, self.count_exec),
            "rms_executed_env_reads": self._rms_block(self.ss_used, self.count_used),
            "env_read_horizon_indices": f"0..{self.exec_horizon} inclusive (commands plus the preview step)",
            "rms_normalized_full_horizon": self._rms_block(self.ss_norm, self.count_norm),
            "eta0_pair_vs_sample_eta0_max_abs": self.pair_max_abs,
            "error": self.error,
        }


@torch.no_grad()
def _eta0_pair(actor: DPPOActor, obs: dict, noise: torch.Tensor):
    """``sample_eta0`` body, also returning the normalized DDIM sample."""
    was_bc = actor.bc.training
    was_ft = actor.actor_ft.training
    actor.bc.eval()
    actor.actor_ft.eval()
    try:
        with m6_sample_flags():
            cond = actor._cond(obs)
            noise_t = torch.as_tensor(noise, dtype=torch.float32, device=actor.device)
            if noise_t.ndim == 2:
                noise_t = noise_t.unsqueeze(0)
            normalized = actor.actor_ft.ddim_sample(cond, noise_t)
            action = actor.bc._finalize(actor.bc.unnormalize_action(normalized))
            return action, normalized
    finally:
        actor.bc.train(was_bc)
        actor.actor_ft.train(was_ft)
        actor.actor_ft.eval()


def _sample_eta0_batch(actor, packed, index, generators, shape) -> np.ndarray:
    noise = np.stack(
        [generators[int(local)].standard_normal(shape).astype(np.float32) for local in index]
    )
    return actor.sample_eta0(packed, noise).detach().cpu().numpy()


def _sample_eta1_rows(actor, packed, index, generators, stats: ActionStats | None) -> np.ndarray:
    rows = []
    horizon = int(actor.bc.pred_horizon)
    action_dim = int(actor.bc.action_dim)
    for row, local in enumerate(index):
        one = {key: value[row : row + 1] for key, value in packed.items()}
        gen = generators[int(local)]
        want = stats is not None and stats.n < stats.limit and stats.error is None
        before = gen.get_state() if want else None
        action, chain = actor.sample_train(one, generator=gen)
        if want:
            after = gen.get_state()
            captured = None
            try:
                gen.set_state(before)
                noise = torch.randn(
                    1,
                    horizon,
                    action_dim,
                    device=actor.device,
                    dtype=torch.float32,
                    generator=gen,
                )
                pair_action, pair_norm = _eta0_pair(actor, one, noise)
                if stats.pair_max_abs is None:
                    ref = actor.sample_eta0(one, noise)
                    stats.pair_max_abs = float((ref - pair_action).abs().max().detach().cpu())
                captured = (
                    chain[0, -1].detach().float().cpu().numpy(),
                    action[0].detach().float().cpu().numpy(),
                    pair_norm[0].detach().float().cpu().numpy(),
                    pair_action[0].detach().float().cpu().numpy(),
                )
            except Exception:
                stats.error = traceback.format_exc()
                print(f"action stats failed:\n{stats.error}", flush=True)
            finally:
                gen.set_state(after)
            if captured is not None:
                stats.add(*captured)
        rows.append(np.asarray(action.detach().cpu().numpy(), dtype=np.float32)[0])
    return np.stack(rows)


def run_wave(actor, vec, seeds: list[int], *, eta: float, stats: ActionStats | None = None, capture_reset: bool = False) -> dict:
    """Counted episode loop matching ``validate_wave`` with ``record=False``.

    Eta = 0 draws ``seeded_generator(seed).standard_normal`` and calls
    ``sample_eta0``. Eta = 1 calls ``sample_train`` with one CUDA generator
    per seed, seeded by that seed.
    """
    seeds = [int(seed) for seed in seeds]
    n = len(seeds)
    if eta not in (0.0, 1.0):
        raise ValueError(f"eta must be 0 or 1, got {eta}")
    shape = tuple(actor.bc.noise_shape)
    if eta == 0.0:
        generators = [seeded_generator(int(seed)) for seed in seeds]
    else:
        generators = [make_sampling_generator(actor.device, int(seed)) for seed in seeds]
    state = vec.reset(list(seeds), record_index=None)
    reset_obs = _copy_obs(state["obs"]) if capture_reset else None
    active = np.ones(n, dtype=bool)
    success = np.zeros(n, dtype=bool)
    terminated = np.zeros(n, dtype=bool)
    truncated = np.zeros(n, dtype=bool)
    decisions = np.zeros(n, dtype=np.int64)
    end_info: list = [None] * n
    vec_steps = 0
    while bool(active.any()):
        index = np.flatnonzero(active)
        packed = {key: value[index] for key, value in state["obs"].items()}
        if eta == 0.0:
            chunks = _sample_eta0_batch(actor, packed, index, generators, shape)
        else:
            chunks = _sample_eta1_rows(actor, packed, index, generators, stats)
        decisions[index] += 1
        full = np.zeros((n,) + tuple(chunks.shape[1:]), dtype=np.float32)
        full[index] = chunks
        out = vec.step(full, active=active)
        vec_steps += 1
        if vec_steps % 10 == 0:
            print(
                f"  seeds {seeds[0]}-{seeds[-1]} eta {eta:g} vec_step {vec_steps} "
                f"active {int(active.sum())}",
                flush=True,
            )
        cursor = 0
        for local in index:
            ended = bool(out["terminated"][cursor] or out["truncated"][cursor])
            if ended:
                success[int(local)] = bool(out["terminated"][cursor])
                terminated[int(local)] = bool(out["terminated"][cursor])
                truncated[int(local)] = bool(out["truncated"][cursor])
                active[int(local)] = False
                end_info[int(local)] = out["info"][cursor]
            else:
                _hold_continuing(state, out, int(local), cursor)
            cursor += 1
    episodes = []
    for i, seed in enumerate(seeds):
        info = end_info[i] if isinstance(end_info[i], dict) else {}
        scalars = _info_scalars(info)
        episodes.append(
            {
                "seed": int(seed),
                "success": bool(success[i]),
                "terminated": bool(terminated[i]),
                "truncated": bool(truncated[i]),
                "decision_steps": int(decisions[i]),
                "control_count": None if "control_count" not in scalars else int(scalars["control_count"]),
                "failure": _failure_name(info),
                "info": scalars,
            }
        )
    return {
        "episodes": episodes,
        "n": n,
        "n_success": int(success.sum()),
        "vec_steps": int(vec_steps),
        "reset_obs": reset_obs,
    }


def run_seeds(actor, vec, seeds: list[int], *, eta: float, stats: ActionStats | None = None, capture_reset: bool = False) -> dict:
    episodes = []
    reset_obs = None
    vec_steps = 0
    for offset in range(0, len(seeds), N_ENVS):
        wave_seeds = seeds[offset : offset + N_ENVS]
        print(f"wave eta {eta:g} seeds {wave_seeds[0]}-{wave_seeds[-1]}", flush=True)
        part = run_wave(
            actor,
            vec,
            wave_seeds,
            eta=eta,
            stats=stats,
            capture_reset=capture_reset and reset_obs is None,
        )
        episodes.extend(part["episodes"])
        vec_steps += int(part["vec_steps"])
        if reset_obs is None:
            reset_obs = part["reset_obs"]
    n_success = int(sum(1 for episode in episodes if episode["success"]))
    return {
        "episodes": episodes,
        "n": len(episodes),
        "n_success": n_success,
        "success_rate": float(n_success) / float(len(episodes)),
        "vec_steps": vec_steps,
        "reset_obs": reset_obs,
    }


def _episode_public(result: dict) -> dict:
    payload = {key: value for key, value in result.items() if key != "reset_obs"}
    return payload


def _compare_obs(left: dict, right: dict, seeds: list[int]) -> dict:
    report = {"all_equal": True, "keys": {}}
    for key in left:
        a = np.asarray(left[key])
        b = np.asarray(right[key])
        entry = {
            "equal": bool(a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)),
            "shape": list(a.shape),
            "dtype": str(a.dtype),
        }
        if a.shape != b.shape or a.dtype != b.dtype:
            entry["equal"] = False
            entry["shape_right"] = list(b.shape)
            entry["dtype_right"] = str(b.dtype)
        elif not entry["equal"]:
            diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
            per_seed = diff.reshape(diff.shape[0], -1).max(axis=1)
            bad = np.flatnonzero(per_seed > 0)
            entry["max_abs"] = float(diff.max())
            entry["seeds"] = [int(seeds[i]) for i in bad]
            entry["max_abs_per_seed"] = {str(int(seeds[i])): float(per_seed[i]) for i in bad}
        if not entry["equal"]:
            report["all_equal"] = False
        report["keys"][key] = entry
    missing = [key for key in right if key not in left]
    if missing:
        report["all_equal"] = False
        report["missing_on_left"] = missing
    return report


def _validation(actor, cfg, seeds, *, eta: float, stats: ActionStats | None = None, capture_reset: bool = False) -> dict:
    vec = _open_vec(cfg)
    try:
        result = run_seeds(actor, vec, seeds, eta=eta, stats=stats, capture_reset=capture_reset)
        return result
    finally:
        _close(vec)
        gc.collect()


def _collect(actor, cfg, n_steps: int, *, eta0_wrapper: bool) -> dict:
    vec = _open_vec(cfg)
    buffer = None
    try:
        buffer = RolloutBuffer(
            int(n_steps),
            N_ENVS,
            n_obs_steps=int(cfg["n_obs_steps"]),
            horizon=int(cfg["pred_horizon"]),
            action_dim=int(cfg["action_dim"]),
            chain_steps=int(cfg["ft_denoising_steps"]) + 1,
            priv_dim=int(cfg["priv_dim"]),
            feat_dim=int(cfg["feat_dim"]),
        )
        stream = RecordingStream(make_seed_stream(cfg))
        generator = make_sampling_generator(actor.device, int(cfg["seed"]))
        runner = Eta0CollectActor(actor) if eta0_wrapper else actor
        collected = collect_iteration(runner, vec, stream, buffer, generator)
        episodes = int(collected["episodes"])
        successes = int(collected["successes"])
        return {
            "episodes": episodes,
            "successes": successes,
            "success_rate": (float(successes) / float(episodes)) if episodes else None,
            "n_envs": N_ENVS,
            "n_steps": int(n_steps),
            "train_seed_start": int(cfg["train_seed_start"]),
            "sampling_generator_seed": int(cfg["seed"]),
            "seeds_taken": stream.taken,
            "buffer_terminated": int(np.sum(buffer.terminated)),
            "buffer_done": int(np.sum(buffer.terminated | buffer.truncated)),
            "ep_seed_at_end": [int(seed) for seed in collected["ep_seed"]],
            "timing_s": {key: float(value) for key, value in collected["timing"].items()},
        }
    finally:
        _close(vec)
        del buffer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_e1_validation(actor, cfg, name: str, seeds, eta: float) -> dict:
    started = time.perf_counter()
    result = _validation(actor, cfg, seeds, eta=eta)
    payload = _episode_public(result)
    payload.update(
        {
            "experiment": name,
            "policy": "bc",
            "checkpoint": "outputs/m9/probe/ckpt_best.pt",
            "eta": eta,
            "pool": "new SubprocChunkEnv via make_vec",
            "path": "validate_wave loop, record=False",
            "wall_s": time.perf_counter() - started,
            "error": None,
        }
    )
    return payload


def _run_e2(actor, cfg) -> dict:
    started = time.perf_counter()
    original = float(actor.min_sampling_std)
    vec = _open_vec(cfg)
    conditions = []
    try:
        for value in (0.1, 0.05, 0.02, 0.0):
            actor.min_sampling_std = float(value)
            print(f"E2 min_sampling_std {actor.min_sampling_std}", flush=True)
            stats = ActionStats(STATS_LIMIT, int(actor.bc.action_dim), int(actor.bc.exec_horizon))
            result = run_seeds(actor, vec, S16, eta=1.0, stats=stats)
            public = _episode_public(result)
            public["min_sampling_denoising_std"] = float(actor.min_sampling_std)
            public["action_stats"] = stats.as_dict()
            conditions.append(public)
    finally:
        actor.min_sampling_std = original
        _close(vec)
        gc.collect()
    lo = actor.bc.action_lo.detach().float().cpu().numpy()
    hi = actor.bc.action_hi.detach().float().cpu().numpy()
    return {
        "experiment": "E2",
        "policy": "bc",
        "checkpoint": "outputs/m9/probe/ckpt_best.pt",
        "eta": 1.0,
        "seeds": S16,
        "pool": "one new pool, reset by each condition",
        "std_restored_to": original,
        "action_lo": lo.tolist(),
        "action_hi": hi.tolist(),
        "action_layout": "dims 0:3 position, 3:7 quaternion wxyz, 7 gripper",
        "requested_prefix": (
            "action_stats on the 0.1 condition are the first 200 decisions of E2; "
            "the other conditions repeat that measurement"
        ),
        "conditions": conditions,
        "wall_s": time.perf_counter() - started,
        "error": None,
    }


def _run_e3(actor, cfg) -> dict:
    started = time.perf_counter()
    print("E3a fresh pool", flush=True)
    part_a = _validation(actor, cfg, S16, eta=0.0, capture_reset=True)
    print("E3b collect then validate on the same pool", flush=True)
    vec = _open_vec(cfg)
    buffer = None
    try:
        buffer = RolloutBuffer(
            100,
            N_ENVS,
            n_obs_steps=int(cfg["n_obs_steps"]),
            horizon=int(cfg["pred_horizon"]),
            action_dim=int(cfg["action_dim"]),
            chain_steps=int(cfg["ft_denoising_steps"]) + 1,
            priv_dim=int(cfg["priv_dim"]),
            feat_dim=int(cfg["feat_dim"]),
        )
        stream = make_seed_stream(cfg)
        generator = make_sampling_generator(actor.device, int(cfg["seed"]))
        collected = collect_iteration(actor, vec, stream, buffer, generator)
        part_b = run_seeds(actor, vec, S16, eta=0.0, capture_reset=True)
        collect_summary = {
            "episodes": int(collected["episodes"]),
            "successes": int(collected["successes"]),
            "n_steps": 100,
            "eta": 1.0,
        }
    finally:
        _close(vec)
        del buffer
        gc.collect()
    print("E3c another fresh pool", flush=True)
    part_c = _validation(actor, cfg, S16, eta=0.0, capture_reset=True)
    compare_ab = _compare_obs(part_a["reset_obs"], part_b["reset_obs"], S16)
    compare_ac = _compare_obs(part_a["reset_obs"], part_c["reset_obs"], S16)
    return {
        "experiment": "E3",
        "policy": "bc",
        "checkpoint": "outputs/m9/probe/ckpt_best.pt",
        "eta_validation": 0.0,
        "seeds": S16,
        "a_fresh": _episode_public(part_a),
        "b_after_collect": _episode_public(part_b),
        "b_collect": collect_summary,
        "c_fresh": _episode_public(part_c),
        "obs_compare_a_vs_b": compare_ab,
        "obs_compare_a_vs_c": compare_ac,
        "wall_s": time.perf_counter() - started,
        "error": None,
    }


def _run_e4(device, cfg_hint) -> dict:
    started = time.perf_counter()
    checkpoint = repo_root() / "outputs" / "m9" / "probe" / "ckpt_last.pt"
    actor, cfg, bc = _load_actor(checkpoint, device)
    try:
        if int(cfg["n_envs"]) != N_ENVS:
            print(f"checkpoint n_envs is {cfg['n_envs']}; diagnostic still uses {N_ENVS}", flush=True)
        eta0 = _validation(actor, cfg, S48, eta=0.0)
        eta1 = _validation(actor, cfg, S16, eta=1.0)
        return {
            "experiment": "E4",
            "policy": "upd",
            "checkpoint": "outputs/m9/probe/ckpt_last.pt",
            "bc_checkpoint": bc,
            "eta0_s48": _episode_public(eta0),
            "eta1_s16": _episode_public(eta1),
            "wall_s": time.perf_counter() - started,
            "error": None,
        }
    finally:
        del actor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        del cfg_hint


def _guard(name: str, fn):
    print(f"=== {name} start ===", flush=True)
    try:
        payload = fn()
    except Exception:
        payload = {
            "experiment": name,
            "error": traceback.format_exc(),
            "wall_s": None,
        }
        print(f"=== {name} FAILED ===\n{payload['error']}", flush=True)
    else:
        print(
            f"=== {name} done wall_s {payload.get('wall_s')} error {payload.get('error')} ===",
            flush=True,
        )
    _write(name, payload)
    return payload


def _brief_episodes(block: dict) -> dict:
    episodes = block.get("episodes") or []
    return {
        "n": block.get("n"),
        "n_success": block.get("n_success"),
        "success_rate": block.get("success_rate"),
        "seeds": [
            {
                "seed": episode["seed"],
                "success": episode["success"],
                "decision_steps": episode["decision_steps"],
                "truncated": episode["truncated"],
                "failure": episode["failure"],
            }
            for episode in episodes
        ],
    }


def _write_summary(started: float) -> None:
    files = {}
    for name in ("e1a", "e1b", "e1c", "e1d", "e2", "e3", "e4"):
        path = _out_dir() / f"{name}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        item = {
            "error": payload.get("error"),
            "wall_s": payload.get("wall_s"),
            "file": f"outputs/m9/diag/k15/{name}.json",
        }
        if name in {"e1a", "e1b"}:
            item.update(_brief_episodes(payload))
        elif name in {"e1c", "e1d"}:
            item.update(
                {
                    "episodes": payload.get("episodes"),
                    "successes": payload.get("successes"),
                    "success_rate": payload.get("success_rate"),
                    "n_steps": payload.get("n_steps"),
                }
            )
        elif name == "e2":
            item["conditions"] = [
                {
                    "min_sampling_denoising_std": cond.get("min_sampling_denoising_std"),
                    "n_success": cond.get("n_success"),
                    "n": cond.get("n"),
                    "action_stats": cond.get("action_stats"),
                }
                for cond in payload.get("conditions") or []
            ]
        elif name == "e3":
            item["a_n_success"] = (payload.get("a_fresh") or {}).get("n_success")
            item["b_n_success"] = (payload.get("b_after_collect") or {}).get("n_success")
            item["c_n_success"] = (payload.get("c_fresh") or {}).get("n_success")
            item["obs_a_vs_b_all_equal"] = (payload.get("obs_compare_a_vs_b") or {}).get("all_equal")
            item["obs_a_vs_c_all_equal"] = (payload.get("obs_compare_a_vs_c") or {}).get("all_equal")
            item["a"] = _brief_episodes(payload.get("a_fresh") or {})
            item["b"] = _brief_episodes(payload.get("b_after_collect") or {})
            item["c"] = _brief_episodes(payload.get("c_fresh") or {})
        elif name == "e4":
            item["eta0_s48"] = _brief_episodes(payload.get("eta0_s48") or {})
            item["eta1_s16"] = _brief_episodes(payload.get("eta1_s16") or {})
        files[name] = item
    _write(
        "summary",
        {
            "files": files,
            "wall_s_process": time.perf_counter() - started,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="comma-separated names, e.g. e1a,e1b")
    args = parser.parse_args()
    selected = {part.strip() for part in args.only.split(",") if part.strip()}
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise SystemExit("cuda is required")
    started = time.perf_counter()
    need_bc = (not selected) or bool(selected & {"e1a", "e1b", "e1c", "e1d", "e2", "e3"})
    actor = None
    cfg = None
    if need_bc:
        checkpoint = repo_root() / "outputs" / "m9" / "probe" / "ckpt_best.pt"
        print(f"load BC {checkpoint}", flush=True)
        actor, cfg, bc = _load_actor(checkpoint, device)
        print(f"bc file {bc} train_seed_start {cfg['train_seed_start']} eta {cfg['eta']}", flush=True)

    def want(name: str) -> bool:
        return not selected or name in selected

    if want("e1a"):
        _guard("e1a", lambda: _run_e1_validation(actor, cfg, "E1a", S48, 0.0))
    if want("e1b"):
        _guard("e1b", lambda: _run_e1_validation(actor, cfg, "E1b", S48, 1.0))
    if want("e1c"):
        def _e1c():
            t0 = time.perf_counter()
            payload = _collect(actor, cfg, 938, eta0_wrapper=True)
            payload.update(
                {
                    "experiment": "E1c",
                    "policy": "bc",
                    "eta_actions": 0.0,
                    "path": "collect_iteration with Eta0CollectActor",
                    "wall_s": time.perf_counter() - t0,
                    "error": None,
                }
            )
            return payload

        _guard("e1c", _e1c)
    if want("e1d"):
        def _e1d():
            t0 = time.perf_counter()
            payload = _collect(actor, cfg, 300, eta0_wrapper=False)
            payload.update(
                {
                    "experiment": "E1d",
                    "policy": "bc",
                    "eta_actions": 1.0,
                    "path": "collect_iteration with the BC actor",
                    "probe_reference_successes": "0/672 over 3 iterations of n_steps 938; this run is n_steps 300",
                    "wall_s": time.perf_counter() - t0,
                    "error": None,
                }
            )
            return payload

        _guard("e1d", _e1d)
    if want("e3"):
        _guard("e3", lambda: _run_e3(actor, cfg))
    if want("e2"):
        _guard("e2", lambda: _run_e2(actor, cfg))
    if actor is not None and (not selected or "e4" in selected):
        del actor
        actor = None
        gc.collect()
        torch.cuda.empty_cache()
    if want("e4"):
        _guard("e4", lambda: _run_e4(device, cfg))
    _write_summary(started)
    print(f"all done {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
