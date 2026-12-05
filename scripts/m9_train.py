"""Train DPPO on the M6 Can policy. Formal runs are started by the user.

Run:
  conda run -n AIControl --no-capture-output python -u scripts/m9_train.py --config configs/m9_dppo.yaml --out outputs/m9/train
Smoke (a few minutes, 3 iterations, not the formal budget):
  conda run -n AIControl --no-capture-output python -u scripts/m9_train.py --config configs/m9_dppo.yaml --smoke --out outputs/m9/smoke/train
Resume the smoke checkpoint for one more iteration:
  conda run -n AIControl --no-capture-output python -u scripts/m9_train.py --config configs/m9_dppo.yaml --smoke --resume outputs/m9/smoke/train/ckpt_last.pt --out outputs/m9/smoke/train
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import torch
import yaml

from aloha_pp.dppo.actor import DPPOActor
from aloha_pp.dppo.checkpoint import (
    assert_resume_directory,
    bc_digest,
    load_training,
    restore_training,
    seed_everything,
)
from aloha_pp.dppo.collect import make_sampling_generator, make_seed_stream
from aloha_pp.dppo.critic import PrivilegedCritic
from aloha_pp.dppo.gae import RunningRewardScaler
from aloha_pp.dppo.trainer import assert_m9_output, train
from aloha_pp.dppo.update import build_optimizers, build_schedulers
from aloha_pp.policy.checkpoint import load_checkpoint
from aloha_pp.robot import repo_root


# Short episodes and a small rollout. n_critic_warmup_itr stays 2, so the
# third iteration is the first actor update. --smoke --resume runs one more.
SMOKE = {
    "n_envs": 2,
    "n_steps": 2,
    "n_val_episodes": 2,
    "timeout_s": 0.4,
    "update_epochs": 2,
    "batch_size": 64,
    "grad_accumulate": 1,
    "logprob_batch_size": 32,
}
SMOKE_ITERS = 3
SMOKE_RESUME_ITERS = 1


def _apply(cfg: dict, args: argparse.Namespace) -> dict:
    if args.smoke:
        cfg.update(SMOKE)
    if args.n_envs is not None:
        cfg["n_envs"] = int(args.n_envs)
    if args.bc_checkpoint is not None:
        cfg["bc_checkpoint"] = args.bc_checkpoint
    # None keeps the yaml seed. Episode seeds still start at train_seed_start.
    if getattr(args, "seed", None) is not None:
        cfg["seed"] = int(args.seed)
    return cfg


def _actor_cfg(cfg: dict) -> dict:
    return {
        "ft_denoising_steps": int(cfg["ft_denoising_steps"]),
        "eta": float(cfg["eta"]),
        "min_sampling_denoising_std": float(cfg["min_sampling_denoising_std"]),
        "min_logprob_denoising_std": float(cfg["min_logprob_denoising_std"]),
        "randn_clip_value": float(cfg["randn_clip_value"]),
    }


def _build(cfg: dict, policy, device: torch.device):
    actor = DPPOActor(policy, _actor_cfg(cfg))
    feat_dim = int(policy.actor_feature_dim())
    if feat_dim != int(cfg["feat_dim"]):
        raise SystemExit(f"BC feature width {feat_dim} != config feat_dim {cfg['feat_dim']}")
    hidden = tuple(int(h) for h in cfg["critic_hidden"])
    critic = PrivilegedCritic(int(cfg["priv_dim"]), feat_dim, hidden=hidden).to(device)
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
    scaler = RunningRewardScaler(
        int(cfg["n_envs"]),
        cliprew=float(cfg["reward_scale_clip"]),
        gamma=float(cfg["reward_scale_gamma"]),
    )
    stream = make_seed_stream(cfg)
    sampling = make_sampling_generator(device, int(cfg["seed"]))
    augment = make_sampling_generator("cpu", int(cfg["seed"]) + 1)
    minibatch = make_sampling_generator("cpu", int(cfg["seed"]) + 2)
    return actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m9_dppo.yaml")
    parser.add_argument("--out", default="outputs/m9/train")
    parser.add_argument("--bc-checkpoint", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override cfg seed. Omit to keep the config value. Episode seeds stay on train_seed_start.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--stop-after",
        type=int,
        default=None,
        help="Run this many iterations, save checkpoints, and exit",
    )
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--live-viewer", action="store_true")
    args = parser.parse_args()
    if args.benchmark and args.smoke:
        raise SystemExit("--benchmark uses the formal hyperparameters; do not combine it with --smoke")
    root = repo_root()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    with config_path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg = _apply(cfg, args)
    out = Path(args.out)
    if not out.is_absolute():
        out = root / out
    assert_m9_output(out, root)
    resume_path = None
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = root / resume_path
        assert_resume_directory(out, resume_path)
    out.mkdir(parents=True, exist_ok=True)
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("config asks for cuda but torch.cuda.is_available() is false")
    bc = Path(cfg["bc_checkpoint"])
    if not bc.is_absolute():
        bc = root / bc
    cfg["bc_checkpoint"] = str(bc)
    digest = bc_digest(bc)
    print(f"seed {int(cfg['seed'])}", flush=True)
    print(f"bc {bc} sha256 {digest} device {device}", flush=True)
    if args.benchmark:
        from aloha_pp.dppo.benchmark import run_benchmark

        run_benchmark(cfg, bc_path=bc, device=device, out_dir=out)
        return
    # Before load_checkpoint constructs a policy and before _build creates the critic.
    seed_everything(int(cfg["seed"]))
    policy, _blob = load_checkpoint(bc, device)
    policy.eval()
    policy.requires_grad_(False)
    cfg["n_obs_steps"] = int(policy.n_obs_steps)
    cfg["pred_horizon"] = int(policy.pred_horizon)
    cfg["exec_horizon"] = int(policy.exec_horizon)
    cfg["action_dim"] = int(policy.action_dim)
    cfg["ddim_steps"] = int(policy.ddim_steps)
    parts = _build(cfg, policy, device)
    actor, critic, actor_opt, critic_opt, actor_sched, critic_sched, scaler, stream, sampling, augment, minibatch = parts
    completed = 0
    transitions = 0
    best_val = -1
    if resume_path is not None:
        payload = load_training(resume_path, device)
        restored = restore_training(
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
            payload=payload,
            bc_sha256=digest,
            cfg=cfg,
        )
        completed = int(restored["completed_iterations"])
        transitions = int(restored["transitions"])
        best_val = int(restored["best_val"])
        print(
            f"resumed completed {completed} transitions {transitions} best_val {best_val}",
            flush=True,
        )
    if args.smoke and args.resume:
        run_iterations = SMOKE_RESUME_ITERS
    elif args.smoke:
        run_iterations = SMOKE_ITERS
    else:
        run_iterations = int(cfg["n_train_itr"]) - int(completed)
    if args.stop_after is not None:
        if int(args.stop_after) < 1:
            raise SystemExit("--stop-after must be a positive integer")
        run_iterations = min(int(run_iterations), int(args.stop_after))
        print(f"stop_after {int(args.stop_after)} run_iterations {run_iterations}", flush=True)
    if run_iterations < 1:
        raise SystemExit(f"nothing to run: completed {completed} n_train_itr {cfg['n_train_itr']}")
    summary = train(
        cfg,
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
        out_dir=out,
        bc_path=bc,
        bc_sha256=digest,
        completed=completed,
        transitions=transitions,
        best_val=best_val,
        run_iterations=run_iterations,
        live_viewer=bool(args.live_viewer),
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
