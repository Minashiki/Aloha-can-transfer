"""Seed split, a short real collection, and validation that does not record."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import yaml

from aloha_pp.dppo.buffer import RolloutBuffer
from aloha_pp.dppo.collect import (
    check_sampling_generator,
    collect_iteration,
    env_setup,
    make_sampling_generator,
    make_seed_stream,
)
from aloha_pp.dppo.validate import validate_wave
from aloha_pp.rl.spec import eval_seed_set, val_seed_set
from aloha_pp.rl.vec import SerialChunkEnv
from aloha_pp.robot import repo_root


class _StubBC:
    def __init__(self, feat_dim: int) -> None:
        self.feat_dim = int(feat_dim)
        self.noise_shape = (16, 8)

    def encode_actor_obs(self, obs: dict) -> torch.Tensor:
        images = np.asarray(obs["agentview"], dtype=np.float32)
        mean = images.reshape(images.shape[0], -1).mean(axis=1)
        feat = np.zeros((images.shape[0], self.feat_dim), dtype=np.float32)
        feat[:, 0] = mean
        return torch.as_tensor(feat)


class _StubActor:
    """Returns a recognizable chain and a hold-still chunk. The env is real."""

    def __init__(self, device: torch.device) -> None:
        self.device = torch.device(device)
        self.bc = _StubBC(4)
        self.chains: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.gen_devices: list[torch.device] = []

    def sample_train(self, obs: dict, generator: torch.Generator | None = None):
        self.gen_devices.append(torch.device(generator.device))
        batch = int(np.asarray(obs["agentview"]).shape[0])
        chain = torch.randn(batch, 9, 16, 8, device=generator.device, generator=generator)
        tcp = np.asarray(obs["tcp_pose"][:, -1], dtype=np.float32)
        grip = np.asarray(obs["gripper_opening"][:, -1], dtype=np.float32).reshape(batch, 1)
        action = np.repeat(np.concatenate([tcp, grip], axis=-1)[:, None, :], 16, axis=1)
        self.chains.append(chain.detach().float().cpu().numpy())
        self.actions.append(action.copy())
        return torch.as_tensor(action, device=self.device), chain

    def sample_eta0(self, obs: dict, noise, *, ddim_steps: int | None = None) -> torch.Tensor:
        batch = int(np.asarray(obs["agentview"]).shape[0])
        tcp = np.asarray(obs["tcp_pose"][:, -1], dtype=np.float32)
        grip = np.asarray(obs["gripper_opening"][:, -1], dtype=np.float32).reshape(batch, 1)
        action = np.repeat(np.concatenate([tcp, grip], axis=-1)[:, None, :], 16, axis=1)
        return torch.as_tensor(action, device=self.device)


class _SpyVec:
    def __init__(self, vec: SerialChunkEnv) -> None:
        self.vec = vec
        self.n = vec.n
        self.resets: list[dict] = []
        self.steps: list[dict] = []

    def reset(self, seeds, mode: str = "random", record_index: int | None = None, indices=None):
        out = self.vec.reset(seeds, mode=mode, record_index=record_index, indices=indices)
        self.resets.append({
            "seeds": [int(s) for s in seeds],
            "record_index": record_index,
            "priv": np.asarray(out["priv"], dtype=np.float32).copy(),
        })
        return out

    def step(self, chunks, active=None):
        out = self.vec.step(chunks, active=active)
        self.steps.append({
            "chunks": np.asarray(chunks, dtype=np.float32).copy(),
            "priv": np.asarray(out["priv"], dtype=np.float32).copy(),
        })
        return out

    def close(self) -> None:
        self.vec.close()


def _short_cfg() -> dict:
    return {
        "timeout_s": 0.05,
        "n_obs_steps": 2,
        "pred_horizon": 16,
        "exec_horizon": 8,
        "action_dim": 8,
        "video_fps": 10,
        "shaped_reward": False,
        "train_seed_start": 10000,
        "val_seed_start": 20000,
        "n_val_episodes": 16,
        "eval_seed_start": 0,
        "eval_seed_count": 50,
    }


def _load_m9() -> dict:
    path = repo_root() / "configs" / "m9_dppo.yaml"
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_train_val_eval_seeds_are_disjoint():
    cfg = _load_m9()
    stream = make_seed_stream(cfg)
    evaluation = eval_seed_set(int(cfg["eval_seed_start"]), int(cfg["eval_seed_count"]))
    validation = val_seed_set(int(cfg["val_seed_start"]), int(cfg["n_val_episodes"]))
    taken = set(stream.take(2000))
    assert evaluation.isdisjoint(validation)
    assert taken.isdisjoint(evaluation)
    assert taken.isdisjoint(validation)
    assert int(cfg["train_seed_start"]) == 10000
    assert min(validation) == 20000 and max(validation) == 20015
    assert min(evaluation) == 0 and max(evaluation) == 49


def test_cuda_sampling_generator_matches_the_actor():
    cpu = make_sampling_generator("cpu", 3)
    assert torch.device(cpu.device).type == "cpu"
    actor = _StubActor(torch.device("cpu"))
    check_sampling_generator(actor, cpu)
    if not torch.cuda.is_available():
        pytest.skip("no CUDA generator to check")
    gpu_actor = _StubActor(torch.device("cuda"))
    with pytest.raises(ValueError):
        check_sampling_generator(gpu_actor, cpu)
    gpu = make_sampling_generator(gpu_actor.device, 3)
    assert torch.device(gpu.device).type == "cuda"
    check_sampling_generator(gpu_actor, gpu)


def test_collect_stores_chain_and_prereset_priv():
    cfg = _short_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = _StubActor(device)
    vec = _SpyVec(SerialChunkEnv(2, env_setup(cfg)))
    buffer = RolloutBuffer(
        2,
        2,
        image_hw=(96, 96),
        n_obs_steps=2,
        horizon=16,
        action_dim=8,
        chain_steps=9,
        priv_dim=30,
        feat_dim=4,
    )
    stream = make_seed_stream(cfg)
    generator = make_sampling_generator(device, 11)
    try:
        summary = collect_iteration(actor, vec, stream, buffer, generator)
    finally:
        vec.close()
    assert summary["episodes"] == 4
    assert summary["successes"] == 0
    assert len(vec.resets) == 2
    assert np.all(buffer.firsts[0] == 1.0)
    assert np.all(buffer.firsts[1] == 1.0)
    assert buffer.chains.shape == (2, 2, 9, 16, 8)
    assert np.allclose(buffer.chains[0], actor.chains[0])
    assert np.allclose(buffer.chains[1], actor.chains[1])
    assert actor.actions[0].shape == (2, 16, 8)
    assert np.allclose(vec.steps[0]["chunks"], actor.actions[0])
    assert not np.allclose(buffer.chains[0][:, 0], actor.actions[0])
    assert np.allclose(buffer.end_priv[0], vec.steps[0]["priv"])
    assert np.allclose(buffer.final_priv, vec.steps[1]["priv"])
    assert not np.allclose(buffer.end_priv[0], buffer.priv[1])
    assert len(summary["critic_inputs"]["priv"]["mean"]) == 30
    assert len(summary["critic_inputs"]["feature"]["mean"]) == 4
    if device.type == "cuda":
        assert actor.gen_devices[0].type == "cuda"
    assert set(vec.resets[0]["seeds"]).isdisjoint(set(range(20000, 20016)))
    assert set(vec.resets[0]["seeds"]).isdisjoint(set(range(50)))


def test_validation_statistics_do_not_record(monkeypatch):
    def _refuse_video(*_args, **_kwargs):
        raise AssertionError("counted validation called write_video")

    monkeypatch.setattr("aloha_pp.dppo.validate.write_video", _refuse_video)
    cfg = _short_cfg()
    actor = _StubActor(torch.device("cpu"))
    vec = _SpyVec(SerialChunkEnv(2, env_setup(cfg)))
    try:
        result = validate_wave(
            actor,
            vec,
            [20000, 20001],
            record=False,
            video_path=None,
            video_fps=10,
            video_max_mb=2.0,
        )
        assert result["video"] is None
        assert result["recorded"] is False
        assert result["n"] == 2
        assert all(item["record_index"] is None for item in vec.resets)
        assert all(env.record is False for env in vec.vec.envs)
    finally:
        vec.close()
