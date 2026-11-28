"""DPPO checkpoint: fine-tuned actor, critic, optimizers, schedulers, and RNG.

The frozen BC weights stay in the M6 file. Resume refuses a different sha256
of that file, and refuses config changes that would change the training run.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np
import torch

from aloha_pp.dppo.collect import make_sampling_generator
from aloha_pp.policy.checkpoint import git_stamp
from aloha_pp.rl.checkpoint import sha256_file


def safe_git_stamp() -> dict:
    """``git_stamp()`` once, without letting a missing git stop the caller.

    Success keeps ``git_stamp``'s meaning, including untracked files as dirty.
    Any failure returns null provenance plus a short ``git_error`` and prints
    one warning. Training calls this once and reuses the dict.
    """
    try:
        stamp = git_stamp()
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        print(f"warning: git stamp unavailable ({detail}); git_commit and git_dirty are null", flush=True)
        return {"git_commit": None, "git_dirty": None, "git_error": detail}
    return {"git_commit": stamp["git_commit"], "git_dirty": stamp["git_dirty"]}


def provenance_fields(stamp: dict | None = None) -> dict:
    """Copy a stamp onto a checkpoint. ``git_error`` is present only after a failure."""
    record = safe_git_stamp() if stamp is None else stamp
    fields = {"git_commit": record["git_commit"], "git_dirty": record["git_dirty"]}
    if record.get("git_error"):
        fields["git_error"] = record["git_error"]
    return fields


FORMAT = "aloha_pp.dppo.train.v1"
SNAPSHOT_FORMAT = "aloha_pp.dppo.snapshot.v1"

# Keys ``DPPOActor`` needs. A snapshot stores these and not the optimizers.
ACTOR_CFG_KEYS = (
    "ft_denoising_steps",
    "eta",
    "min_sampling_denoising_std",
    "min_logprob_denoising_std",
    "randn_clip_value",
)

# Fields whose change would make a resumed run a different experiment.
# ``n_envs`` is included because the reward scaler keeps one return per env.
RESUME_KEYS = (
    "seed",
    "n_envs",
    "n_steps",
    "n_train_itr",
    "total_transitions",
    "gamma",
    "gae_lambda",
    "gamma_denoising",
    "clip_ploss_coef",
    "clip_ploss_coef_base",
    "clip_ploss_coef_rate",
    "norm_adv",
    "clip_advantage_lower_quantile",
    "clip_advantage_upper_quantile",
    "clip_vloss_coef",
    "target_kl",
    "update_epochs",
    "batch_size",
    "grad_accumulate",
    "logprob_batch_size",
    "actor_lr",
    "critic_lr",
    "actor_weight_decay",
    "critic_weight_decay",
    "max_grad_norm",
    "n_critic_warmup_itr",
    "vf_coef",
    "ent_coef",
    "use_bc_loss",
    "reward_scale_running",
    "reward_scale_const",
    "reward_scale_gamma",
    "reward_scale_clip",
    "augment",
    "shift_pad",
    "reward_horizon",
    "ft_denoising_steps",
    "ddim_steps",
    "eta",
    "eta_eval",
    "min_sampling_denoising_std",
    "min_logprob_denoising_std",
    "randn_clip_value",
    "n_obs_steps",
    "pred_horizon",
    "exec_horizon",
    "action_dim",
    "priv_dim",
    "feat_dim",
    "critic_hidden",
    "timeout_s",
    "shaped_reward",
    "success_reward",
    "staged_reward",
    "train_seed_start",
    "val_seed_start",
    "n_val_episodes",
    "val_video_seed",
    "eval_seed_start",
    "eval_seed_count",
    "lr_scheduler",
    "lr_warmup_steps",
    "checkpoint_select",
)
# ``snapshot_min_val_success`` is not compared. Missing means snapshots stay
# off, so an older ``ckpt_last`` whose cfg has no such key still resumes.
# ``git_commit`` / ``git_dirty`` / ``git_error`` live on the payload, not in
# ``cfg``, and are not compared on resume.


def _temporary(path: Path) -> Path:
    return path.parent / f".{path.name}.{os.getpid()}.tmp"


def _commit_temporary(path: Path, tmp: Path) -> None:
    """``os.replace`` the same-directory temp file onto ``path``. Drop the temp on failure."""
    try:
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temporary(path)
    try:
        tmp.write_text(text, encoding="utf-8")
        _commit_temporary(path, tmp)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_training(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temporary(path)
    try:
        torch.save(payload, tmp)
        _commit_temporary(path, tmp)
    finally:
        if tmp.exists():
            tmp.unlink()


def seed_everything(seed: int) -> None:
    """Seed torch, NumPy, and CUDA before any network is constructed."""
    value = int(seed)
    torch.manual_seed(value)
    np.random.seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def assert_resume_directory(out: Path, resume: Path) -> None:
    """``--out`` must be the directory that contains the resume checkpoint."""
    out_dir = Path(out).resolve()
    resume_path = Path(resume).resolve()
    if out_dir != resume_path.parent:
        raise SystemExit(
            "--out must be the directory that contains --resume: "
            f"out {out_dir} resume {resume_path} is in {resume_path.parent}"
        )


def assert_eval_source(payload: dict, bc_sha256: str) -> None:
    """Refuse an eval checkpoint that is not a training run of this M6 file."""
    purpose = payload.get("purpose")
    if purpose != "train":
        raise RuntimeError(f"eval refused, checkpoint purpose {purpose!r} is not 'train'")
    saved = payload.get("bc_sha256")
    if str(saved) != str(bc_sha256):
        raise RuntimeError(
            "eval refused, M6 checkpoint sha256 differs: "
            f"checkpoint {saved} file {bc_sha256}"
        )


def is_snapshot_payload(payload: dict) -> bool:
    return payload.get("format") == SNAPSHOT_FORMAT or payload.get("purpose") == "snapshot"


def snapshot_filename(completed: int) -> str:
    """``ckpt_val_itr`` plus the completed-iteration count, four digits minimum.

    The count is the iteration number after that iteration finishes (1 for the
    first iteration). The name does not include the transition count.
    """
    return f"ckpt_val_itr{int(completed):04d}.pt"


def actor_cfg_from_mapping(cfg: dict) -> dict:
    missing = [key for key in ACTOR_CFG_KEYS if key not in cfg]
    if missing:
        raise KeyError(f"actor config is missing {missing}")
    return {
        "ft_denoising_steps": int(cfg["ft_denoising_steps"]),
        "eta": float(cfg["eta"]),
        "min_sampling_denoising_std": float(cfg["min_sampling_denoising_std"]),
        "min_logprob_denoising_std": float(cfg["min_logprob_denoising_std"]),
        "randn_clip_value": float(cfg["randn_clip_value"]),
    }


def actor_cfg_from_payload(payload: dict) -> dict:
    """Actor hyperparameters from a snapshot's ``actor_cfg``, or from ``cfg``."""
    if is_snapshot_payload(payload) and isinstance(payload.get("actor_cfg"), dict):
        return actor_cfg_from_mapping(payload["actor_cfg"])
    return actor_cfg_from_mapping(payload["cfg"])


def assert_eval_payload(payload: dict, bc_sha256: str) -> None:
    """Accept a training checkpoint or an actor snapshot of this M6 file.

    A training checkpoint still goes through ``assert_eval_source``.
    """
    if is_snapshot_payload(payload):
        saved = payload.get("bc_sha256")
        if str(saved) != str(bc_sha256):
            raise RuntimeError(
                "eval refused, M6 checkpoint sha256 differs: "
                f"checkpoint {saved} file {bc_sha256}"
            )
        if "actor_ft" not in payload:
            raise RuntimeError("eval refused, snapshot is missing actor_ft")
        return
    assert_eval_source(payload, bc_sha256)


def load_training(path: Path, device: torch.device | str) -> dict:
    return torch.load(Path(path), map_location=device, weights_only=False)


def rng_state() -> dict:
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _byte_cpu(state) -> torch.Tensor:
    """``set_state`` wants a CPU byte tensor. ``map_location`` may have moved it."""
    tensor = state if isinstance(state, torch.Tensor) else torch.as_tensor(state)
    return tensor.detach().cpu().to(dtype=torch.uint8).contiguous()


def set_rng(state: dict) -> None:
    torch.set_rng_state(_byte_cpu(state["torch"]))
    np.random.set_state(state["numpy"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([_byte_cpu(item) for item in state["cuda"]])


def bc_digest(path: Path) -> str:
    return sha256_file(Path(path))


def _canon(value):
    if isinstance(value, dict):
        return {str(key): _canon(value[key]) for key in value}
    if isinstance(value, (list, tuple)):
        return [_canon(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def assert_resume_config(saved: dict, current: dict) -> None:
    """Refuse a resume whose algorithm settings differ from the checkpoint."""
    mismatches = []
    for key in RESUME_KEYS:
        if _canon(saved.get(key)) != _canon(current.get(key)):
            mismatches.append(f"{key}: checkpoint {saved.get(key)!r} current {current.get(key)!r}")
    if mismatches:
        raise RuntimeError("resume refused, training config differs:\n" + "\n".join(mismatches))


def pack_generator(generator: torch.Generator) -> dict:
    return {"device": str(torch.device(generator.device)), "state": generator.get_state()}


def load_generator(packed: dict) -> torch.Generator:
    device = torch.device(packed["device"])
    generator = make_sampling_generator(device, 0)
    generator.set_state(packed["state"])
    return generator


def build_payload(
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
    cfg: dict,
    bc_path: Path,
    bc_sha256: str,
    completed_iterations: int,
    transitions: int,
    best_val: int,
    purpose: str = "train",
    provenance: dict | None = None,
) -> dict:
    payload = {
        "format": FORMAT,
        "purpose": str(purpose),
        "actor_ft": actor.actor_ft.state_dict(),
        "critic": critic.state_dict(),
        "actor_opt": actor_opt.state_dict(),
        "critic_opt": critic_opt.state_dict(),
        "actor_sched": actor_sched.state_dict(),
        "critic_sched": critic_sched.state_dict(),
        "reward_scaler": scaler.state_dict(),
        "sampling_generator": pack_generator(sampling_gen),
        "augment_generator": pack_generator(augment_gen),
        "minibatch_generator": pack_generator(minibatch_gen),
        "seed_stream_next": int(stream.next),
        "rng": rng_state(),
        "completed_iterations": int(completed_iterations),
        "transitions": int(transitions),
        "best_val": int(best_val),
        "bc_checkpoint": str(bc_path),
        "bc_sha256": str(bc_sha256),
        "cfg": cfg,
    }
    payload.update(provenance_fields(provenance))
    return payload


def build_snapshot_payload(
    *,
    actor,
    cfg: dict,
    bc_path: Path,
    bc_sha256: str,
    completed_iterations: int,
    transitions: int,
    val_success: int,
    seed_stream_next: int,
    snapshot_min_val_success: int,
    snapshot_min_val_success_source: str,
    provenance: dict | None = None,
) -> dict:
    """Actor weights and the fields an eval needs. No optimizer, critic, or RNG.

    ``provenance`` is the stamp taken at training start. Omitting it takes a
    new one, still through ``safe_git_stamp``.
    """
    stored_cfg = copy.deepcopy(cfg)
    payload = {
        "format": SNAPSHOT_FORMAT,
        "purpose": "snapshot",
        "actor_ft": actor.actor_ft.state_dict(),
        "actor_cfg": actor_cfg_from_mapping(stored_cfg),
        "cfg": stored_cfg,
        "bc_checkpoint": str(bc_path),
        "bc_sha256": str(bc_sha256),
        "completed_iterations": int(completed_iterations),
        "transitions": int(transitions),
        "val_success": int(val_success),
        "seed_stream_next": int(seed_stream_next),
        "snapshot_min_val_success": int(snapshot_min_val_success),
        "snapshot_min_val_success_source": str(snapshot_min_val_success_source),
    }
    payload.update(provenance_fields(provenance))
    return payload


def restore_training(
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
    payload: dict,
    bc_sha256: str,
    cfg: dict,
) -> dict:
    """Load a checkpoint into the live objects. Returns the counters to continue from."""
    if payload.get("format") != FORMAT:
        raise RuntimeError(f"resume refused, unknown checkpoint format {payload.get('format')!r}")
    if payload.get("purpose") != "train":
        raise RuntimeError(
            f"resume refused, checkpoint purpose {payload.get('purpose')!r} is not 'train'"
        )
    saved_sha = str(payload.get("bc_sha256"))
    if saved_sha != str(bc_sha256):
        raise RuntimeError(
            "resume refused, M6 checkpoint sha256 differs: "
            f"checkpoint {saved_sha} current {bc_sha256}"
        )
    assert_resume_config(payload["cfg"], cfg)
    actor.actor_ft.load_state_dict(payload["actor_ft"])
    critic.load_state_dict(payload["critic"])
    actor_opt.load_state_dict(payload["actor_opt"])
    critic_opt.load_state_dict(payload["critic_opt"])
    actor_sched.load_state_dict(payload["actor_sched"])
    critic_sched.load_state_dict(payload["critic_sched"])
    scaler.load_state_dict(payload["reward_scaler"])
    _copy_generator(sampling_gen, payload["sampling_generator"])
    _copy_generator(augment_gen, payload["augment_generator"])
    _copy_generator(minibatch_gen, payload["minibatch_generator"])
    stream.next = int(payload["seed_stream_next"])
    set_rng(payload["rng"])
    return {
        "completed_iterations": int(payload["completed_iterations"]),
        "transitions": int(payload["transitions"]),
        "best_val": int(payload["best_val"]),
    }


def _copy_generator(target: torch.Generator, packed: dict) -> None:
    found = torch.device(target.device)
    saved = torch.device(packed["device"])
    if found.type != saved.type:
        raise RuntimeError(f"resume refused, generator device {saved} does not match {found}")
    target.set_state(_byte_cpu(packed["state"]))
