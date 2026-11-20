"""Evaluate a DPPO checkpoint at eta = 0. Do not record videos for the logged statistics.

``--noise seeded`` draws N(0, I) from ``seeded_generator``, the same stream as
M7 ``bc_seeded``. ``--noise zero`` feeds w = 0, the same tensor as ``bc_zero``.
The log format is ``aloha_pp.eval.v1``. Method names are ``dppo_best_seeded``,
``dppo_best_zero``, ``dppo_last_seeded``, and ``dppo_last_zero``.

Formal runs, after training has written both checkpoints:
  conda run -n AIControl --no-capture-output python -u scripts/m9_eval.py --checkpoint outputs/m9/train/ckpt_best.pt --noise seeded --seeds 0-49 --videos none --out outputs/m9/eval_dppo_best_seeded
  conda run -n AIControl --no-capture-output python -u scripts/m9_eval.py --checkpoint outputs/m9/train/ckpt_best.pt --noise zero --seeds 0-49 --videos none --out outputs/m9/eval_dppo_best_zero
  conda run -n AIControl --no-capture-output python -u scripts/m9_eval.py --checkpoint outputs/m9/train/ckpt_last.pt --noise seeded --seeds 0-49 --videos none --out outputs/m9/eval_dppo_last_seeded
  conda run -n AIControl --no-capture-output python -u scripts/m9_eval.py --checkpoint outputs/m9/train/ckpt_last.pt --noise zero --seeds 0-49 --videos none --out outputs/m9/eval_dppo_last_zero
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import torch

from aloha_pp.dppo.actor import DPPOActor
from aloha_pp.dppo.checkpoint import assert_eval_source, bc_digest, load_training
from aloha_pp.dppo.evaluate import evaluate_dppo
from aloha_pp.dppo.trainer import assert_m9_output
from aloha_pp.policy.checkpoint import load_checkpoint
from aloha_pp.robot import repo_root


def _seeds(text: str) -> list[int]:
    if "-" in text and "," not in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(part) for part in text.split(",") if part]


def _method(checkpoint: Path, noise: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    stem = checkpoint.stem
    which = stem[len("ckpt_") :] if stem.startswith("ckpt_") else ""
    if which not in {"best", "last"}:
        raise SystemExit("pass --method; the checkpoint name is not ckpt_best or ckpt_last")
    return f"dppo_{which}_{noise}"


def _actor_cfg(cfg: dict) -> dict:
    return {
        "ft_denoising_steps": int(cfg["ft_denoising_steps"]),
        "eta": float(cfg["eta"]),
        "min_sampling_denoising_std": float(cfg["min_sampling_denoising_std"]),
        "min_logprob_denoising_std": float(cfg["min_logprob_denoising_std"]),
        "randn_clip_value": float(cfg["randn_clip_value"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--noise", required=True, choices=("seeded", "zero"))
    parser.add_argument("--method", default=None)
    parser.add_argument("--seeds", default="0-49")
    parser.add_argument("--videos", choices=("none", "all"), default="none")
    parser.add_argument("--timeout-s", type=float, default=25.0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    root = repo_root()
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    out = Path(args.out)
    if not out.is_absolute():
        out = root / out
    assert_m9_output(out, root)
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label = _method(checkpoint, args.noise, args.method)
    payload = load_training(checkpoint, device)
    bc = Path(payload["bc_checkpoint"])
    if not bc.is_absolute():
        bc = root / bc
    try:
        assert_eval_source(payload, bc_digest(bc))
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    policy, _blob = load_checkpoint(bc, device)
    policy.eval()
    policy.requires_grad_(False)
    actor = DPPOActor(policy, _actor_cfg(payload["cfg"]))
    actor.actor_ft.load_state_dict(payload["actor_ft"])
    actor.actor_ft.eval()
    evaluate_dppo(
        actor,
        _seeds(args.seeds),
        out_dir=out,
        timeout_s=float(args.timeout_s),
        label=label,
        noise=args.noise,
        checkpoint=str(checkpoint),
        videos=args.videos,
        exec_horizon=int(policy.exec_horizon),
    )


if __name__ == "__main__":
    main()
