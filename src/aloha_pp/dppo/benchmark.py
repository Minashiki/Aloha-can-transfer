"""Time one full DPPO iteration and extrapolate the 2e6-transition run.

Collection throughput is measured for 8 and 16 environments on a short
rollout. The iteration itself uses the formal step count, batch, epochs,
and the 16 validation episodes. Validation is scored on the unmodified
actor, before the PPO step. A short update on an untrained critic moves
the action enough to turn a working eta = 0 policy into 0/16; the actor
step is still timed, because that backward pass is the expensive part of
a post-warmup iteration.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from aloha_pp.dppo.actor import DPPOActor
from aloha_pp.dppo.buffer import RolloutBuffer, storage_breakdown
from aloha_pp.dppo.checkpoint import bc_digest, build_payload, save_training, seed_everything
from aloha_pp.dppo.collect import (
    collect_iteration,
    env_setup,
    make_sampling_generator,
    make_seed_stream,
    sync_device,
)
from aloha_pp.dppo.critic import PrivilegedCritic
from aloha_pp.dppo.gae import RunningRewardScaler
from aloha_pp.dppo.trainer import _timed_finalize
from aloha_pp.dppo.update import build_optimizers, build_schedulers, loss_kwargs_from_config, ppo_update
from aloha_pp.dppo.validate import run_validation
from aloha_pp.rl.trainer import make_vec


PROBE_STEPS = 8
HOUR = 3600.0
BUDGET_S = 24.0 * HOUR
RSS_LIMIT = 24 * 1024 ** 3
TRANSITIONS_PER_ITER = 15000


def _rss_bytes(pid: int) -> int:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return 0
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def _pids(vec) -> list[int]:
    procs = getattr(vec, "procs", None) or []
    return [int(proc.pid) for proc in procs if proc.is_alive()]


def _rss_total(vecs) -> int:
    pids = [os.getpid()]
    for vec in vecs:
        pids.extend(_pids(vec))
    return sum(_rss_bytes(pid) for pid in pids)


def _gpu() -> dict:
    if not torch.cuda.is_available():
        return {"allocated": 0, "reserved": 0, "peak_allocated": 0, "peak_reserved": 0}
    return {
        "allocated": int(torch.cuda.memory_allocated()),
        "reserved": int(torch.cuda.memory_reserved()),
        "peak_allocated": int(torch.cuda.max_memory_allocated()),
        "peak_reserved": int(torch.cuda.max_memory_reserved()),
    }


def _actor_cfg(cfg: dict) -> dict:
    return {
        "ft_denoising_steps": int(cfg["ft_denoising_steps"]),
        "eta": float(cfg["eta"]),
        "min_sampling_denoising_std": float(cfg["min_sampling_denoising_std"]),
        "min_logprob_denoising_std": float(cfg["min_logprob_denoising_std"]),
        "randn_clip_value": float(cfg["randn_clip_value"]),
    }


def _buffer(cfg: dict, n_steps: int, n_envs: int) -> RolloutBuffer:
    return RolloutBuffer(
        int(n_steps),
        int(n_envs),
        n_obs_steps=int(cfg["n_obs_steps"]),
        horizon=int(cfg["pred_horizon"]),
        action_dim=int(cfg["action_dim"]),
        chain_steps=int(cfg["ft_denoising_steps"]) + 1,
        priv_dim=int(cfg["priv_dim"]),
        feat_dim=int(cfg["feat_dim"]),
    )


def _storage(cfg: dict, n_steps: int, n_envs: int) -> dict:
    return storage_breakdown(
        n_steps=int(n_steps),
        n_envs=int(n_envs),
        n_obs_steps=int(cfg["n_obs_steps"]),
        horizon=int(cfg["pred_horizon"]),
        action_dim=int(cfg["action_dim"]),
        chain_steps=int(cfg["ft_denoising_steps"]) + 1,
        priv_dim=int(cfg["priv_dim"]),
        feat_dim=int(cfg["feat_dim"]),
        batch_size=int(cfg["batch_size"]),
    )


def _full_steps(n_envs: int) -> int:
    return max(1, int(round(TRANSITIONS_PER_ITER / float(n_envs))))


def _rss_estimate(row: dict, cfg: dict) -> int:
    """Probe RSS, plus the full rollout buffer, minus the probe buffer."""
    n_envs = int(row["n_envs"])
    full = _storage(cfg, _full_steps(n_envs), n_envs)
    short = _storage(cfg, PROBE_STEPS, n_envs)
    return int(row["rss_bytes"]) + int(full["cpu_total"]) - int(short["cpu_total"])


def _throughput(actor, cfg: dict, n_envs: int, device) -> dict:
    setup = env_setup(cfg)
    vec = make_vec(int(n_envs), setup, live_viewer=False)
    stream = make_seed_stream(cfg)
    generator = make_sampling_generator(device, int(cfg["seed"]) + int(n_envs))
    buffer = _buffer(cfg, PROBE_STEPS, n_envs)
    peak = 0
    try:
        summary = collect_iteration(actor, vec, stream, buffer, generator)
        peak = _rss_total([vec])
    finally:
        vec.close()
    timing = summary["timing"]
    collect_s = float(timing["sample_s"] + timing["encode_s"] + timing["env_s"])
    transitions = int(PROBE_STEPS * n_envs)
    return {
        "n_envs": int(n_envs),
        "n_steps": PROBE_STEPS,
        "transitions": transitions,
        "sample_s": float(timing["sample_s"]),
        "encode_s": float(timing["encode_s"]),
        "env_s": float(timing["env_s"]),
        "collect_s": collect_s,
        "transitions_per_s": float(transitions) / collect_s if collect_s > 0 else 0.0,
        "rss_bytes": int(peak),
    }


def run_benchmark(cfg: dict, *, bc_path: Path, device: torch.device, out_dir: Path) -> dict:
    from aloha_pp.policy.checkpoint import load_checkpoint

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Before load_checkpoint constructs a policy and before the critic is created.
    seed_everything(int(cfg["seed"]))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    policy, _blob = load_checkpoint(bc_path, device)
    policy.eval()
    policy.requires_grad_(False)
    cfg = dict(cfg)
    cfg["n_obs_steps"] = int(policy.n_obs_steps)
    cfg["pred_horizon"] = int(policy.pred_horizon)
    cfg["exec_horizon"] = int(policy.exec_horizon)
    cfg["action_dim"] = int(policy.action_dim)
    cfg["ddim_steps"] = int(policy.ddim_steps)
    actor = DPPOActor(policy, _actor_cfg(cfg))
    feat_dim = int(policy.actor_feature_dim())
    critic = PrivilegedCritic(int(cfg["priv_dim"]), feat_dim, hidden=tuple(int(h) for h in cfg["critic_hidden"])).to(device)
    print("benchmark throughput n_envs=8", flush=True)
    row8 = _throughput(actor, cfg, 8, device)
    print(f"  {row8['transitions_per_s']:.2f} transitions/s", flush=True)
    print("benchmark throughput n_envs=16", flush=True)
    row16 = _throughput(actor, cfg, 16, device)
    print(f"  {row16['transitions_per_s']:.2f} transitions/s", flush=True)
    est8 = _rss_estimate(row8, cfg)
    est16 = _rss_estimate(row16, cfg)
    faster = 8 if row8["transitions_per_s"] >= row16["transitions_per_s"] else 16
    estimates = {8: est8, 16: est16}
    if estimates[faster] > RSS_LIMIT:
        chosen = 8
        choice_reason = (
            f"n_envs={faster} collects faster but its estimated peak RSS "
            f"{estimates[faster] / 1024 ** 3:.2f}GB exceeds 24GB; using 8"
        )
    else:
        chosen = faster
        choice_reason = (
            f"n_envs={chosen} has the higher collection throughput and the "
            f"estimated peak RSS {estimates[chosen] / 1024 ** 3:.2f}GB stays within 24GB"
        )
    full_steps = _full_steps(chosen)
    transitions_per_iter = chosen * full_steps
    k = int(cfg["ft_denoising_steps"])
    batch = int(cfg["batch_size"])
    print(choice_reason, flush=True)
    print(f"benchmark full iteration n_envs={chosen} n_steps={full_steps}", flush=True)
    setup = env_setup(cfg)
    # Score the unmodified actor. The PPO step below is timed afterwards.
    print("validation on the unmodified actor", flush=True)
    stats_vec = make_vec(min(chosen, int(cfg["n_val_episodes"])), setup, live_viewer=False)
    video_vec = make_vec(1, setup, live_viewer=False)
    rss_peak = _rss_total([stats_vec, video_vec])
    try:
        validated = run_validation(actor, stats_vec, video_vec, cfg, out_dir, 0)
    finally:
        stats_vec.close()
        video_vec.close()
    rss_peak = max(rss_peak, _rss_total([]))
    print(
        f"validation {validated['n_success']}/{validated['n']} in {validated['val_s']:.1f}s",
        flush=True,
    )
    train_vec = make_vec(chosen, setup, live_viewer=False)
    actor_opt, critic_opt = build_optimizers(
        actor,
        critic,
        actor_lr=float(cfg["actor_lr"]),
        critic_lr=float(cfg["critic_lr"]),
        actor_weight_decay=float(cfg["actor_weight_decay"]),
        critic_weight_decay=float(cfg["critic_weight_decay"]),
    )
    actor_sched, critic_sched = build_schedulers(
        actor_opt,
        critic_opt,
        n_train_itr=int(cfg["n_train_itr"]),
        actor_lr=float(cfg["actor_lr"]),
        critic_lr=float(cfg["critic_lr"]),
        warmup_steps=int(cfg["lr_warmup_steps"]),
    )
    scaler = RunningRewardScaler(chosen, cliprew=float(cfg["reward_scale_clip"]), gamma=float(cfg["reward_scale_gamma"]))
    stream = make_seed_stream(cfg)
    sampling = make_sampling_generator(device, int(cfg["seed"]))
    augment = make_sampling_generator("cpu", int(cfg["seed"]) + 1)
    minibatch = make_sampling_generator("cpu", int(cfg["seed"]) + 2)
    try:
        print("collecting the full iteration", flush=True)
        buffer = _buffer(cfg, full_steps, chosen)
        collected = collect_iteration(actor, train_vec, stream, buffer, sampling)
        rss_peak = max(rss_peak, _rss_total([train_vec]))
        print(f"collect done rss {rss_peak / 1024 ** 3:.2f}GB", flush=True)
        fin = _timed_finalize(
            buffer,
            actor,
            critic,
            device,
            augment=bool(cfg["augment"]),
            shift_pad=int(cfg["shift_pad"]),
            generator=augment,
            reward_scale_running=bool(cfg["reward_scale_running"]),
            reward_scale_const=float(cfg["reward_scale_const"]),
            scaler=scaler,
            gamma=float(cfg["gamma"]),
            gae_lambda=float(cfg["gae_lambda"]),
            logprob_batch_size=int(cfg["logprob_batch_size"]),
        )
        rss_peak = max(rss_peak, _rss_total([train_vec]))
        # Past critic warmup, so this step includes the actor backward.
        # Validation above already recorded the unmodified actor.
        updated = ppo_update(
            actor,
            critic,
            buffer,
            actor_opt,
            critic_opt,
            actor_sched,
            critic_sched,
            iteration=int(cfg["n_critic_warmup_itr"]),
            update_epochs=int(cfg["update_epochs"]),
            batch_size=batch,
            grad_accumulate=int(cfg["grad_accumulate"]),
            target_kl=None if cfg.get("target_kl") is None else float(cfg["target_kl"]),
            n_critic_warmup_itr=int(cfg["n_critic_warmup_itr"]),
            loss_kwargs=loss_kwargs_from_config(cfg),
            minibatch_generator=minibatch,
        )
        rss_peak = max(rss_peak, _rss_total([train_vec]))
        gpu_after_update = _gpu()
        print(
            f"update {updated['update_seconds']:.2f}s batches {updated['n_batches']} "
            f"kl {float(updated['approx_kl']):.4g} early_stop {updated['kl_early_stop']}",
            flush=True,
        )
        del buffer
        payload = build_payload(
            actor=actor,
            critic=critic,
            actor_opt=actor_opt,
            critic_opt=critic_opt,
            actor_sched=actor_sched,
            critic_sched=critic_sched,
            scaler=scaler,
            stream=stream,
            sampling_gen=sampling,
            augment_gen=augment,
            minibatch_gen=minibatch,
            cfg=cfg,
            bc_path=bc_path,
            bc_sha256=bc_digest(bc_path),
            completed_iterations=0,
            transitions=int(transitions_per_iter),
            best_val=int(validated["n_success"]),
            purpose="benchmark",
        )
        sync_device(device)
        io_started = time.perf_counter()
        save_training(out_dir / "benchmark_ckpt.pt", payload)
        sync_device(device)
        io_s = time.perf_counter() - io_started
    finally:
        train_vec.close()

    full_rows = full_steps * chosen * k
    nominal_batches = max(1, full_rows // batch) * int(cfg["update_epochs"])
    measured_batches = max(1, int(updated["n_batches"]))
    # A target-KL stop would make this one iteration shorter than a later
    # iteration that runs every epoch. Scale only in that case.
    if measured_batches < nominal_batches:
        update_s = float(updated["update_seconds"]) * float(nominal_batches) / float(measured_batches)
        update_note = "update hit target_kl; time scaled to a full epoch count"
    else:
        update_s = float(updated["update_seconds"])
        update_note = "update ran every epoch"
    collect_full = {
        "sample_s": float(collected["timing"]["sample_s"]),
        "encode_s": float(collected["timing"]["encode_s"]),
        "env_s": float(collected["timing"]["env_s"]),
    }
    finalize_full = {key: float(fin[key]) for key in ("augment_s", "value_s", "logprob_s", "finalize_s")}
    val_s = float(validated["val_s"])
    per_iter = (
        collect_full["sample_s"]
        + collect_full["encode_s"]
        + collect_full["env_s"]
        + finalize_full["finalize_s"]
        + update_s
        + val_s
        + float(io_s)
    )
    target = int(cfg["total_transitions"])
    n_itr = int(np.ceil(target / float(transitions_per_iter)))
    total_s = per_iter * n_itr
    reduced = None
    if total_s > BUDGET_S:
        fit = int(np.floor(BUDGET_S / per_iter))
        reduced = {
            "n_train_itr": fit,
            "transitions": int(fit * transitions_per_iter),
            "seconds": float(fit * per_iter),
            "hours": float(fit * per_iter / HOUR),
            "reason": "extrapolated total exceeds 24h; only the iteration count is reduced",
        }
    storage = storage_breakdown(
        n_steps=full_steps,
        n_envs=chosen,
        n_obs_steps=int(cfg["n_obs_steps"]),
        horizon=int(cfg["pred_horizon"]),
        action_dim=int(cfg["action_dim"]),
        chain_steps=k + 1,
        priv_dim=int(cfg["priv_dim"]),
        feat_dim=int(cfg["feat_dim"]),
        batch_size=batch,
    )
    report = {
        "measured": "full_iteration",
        "chosen_n_envs": int(chosen),
        "choice_reason": choice_reason,
        "full_n_steps": int(full_steps),
        "transitions_per_iteration": int(transitions_per_iter),
        "throughput": [row8, row16],
        "iteration": {
            "collect": collected["timing"],
            "finalize": finalize_full,
            "update_s_measured": float(updated["update_seconds"]),
            "update_s": update_s,
            "update_note": update_note,
            "n_batches": int(updated["n_batches"]),
            "n_batches_nominal": int(nominal_batches),
            "kl_early_stop": bool(updated["kl_early_stop"]),
            "approx_kl": float(updated["approx_kl"]),
            "val_s": val_s,
            "val_success": int(validated["n_success"]),
            "val_n": int(validated["n"]),
            "val_before_actor_step": True,
            "video": validated["video"],
            "io_s": float(io_s),
        },
        "per_iteration_s": {
            **collect_full,
            **finalize_full,
            "update_s": update_s,
            "val_s": val_s,
            "io_s": float(io_s),
            "total_s": per_iter,
            "total_h": per_iter / HOUR,
        },
        "budget": {
            "target_transitions": target,
            "n_train_itr_for_target": n_itr,
            "seconds": total_s,
            "hours": total_s / HOUR,
            "within_24h": bool(total_s <= BUDGET_S),
            "reduced": reduced,
        },
        "memory": {
            "rss_peak_bytes": int(rss_peak),
            "rss_estimate_bytes": {"8": int(est8), "16": int(est16)},
            "rss_limit_bytes": int(RSS_LIMIT),
            "gpu": gpu_after_update,
            "full_buffer_cpu_bytes": int(storage["cpu_total"]),
            "full_buffer_gpu_minibatch_bytes": int(storage["gpu_minibatch"]),
        },
        "notes": [
            "One full iteration was timed. Collect, finalize, and validation are not scaled.",
            update_note,
            "Validation is 16 counted episodes plus one video, on the actor before the PPO step.",
            "The previous short run updated the actor on 128 transitions first and then scored 0/16.",
            "RSS is the parent plus live workers, and already includes the rollout allocated during this iteration.",
            "full_buffer_cpu_bytes is the calculated size of that rollout.",
        ],
    }
    path = out_dir / "benchmark.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["budget"], indent=2), flush=True)
    print(f"wrote {path}", flush=True)
    return report
