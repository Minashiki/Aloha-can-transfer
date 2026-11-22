"""M7b-BE critic backup entropy switch. CPU and synthetic batches. No simulator."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import yaml

from aloha_pp.rl.checkpoint import _RESUME_KEYS, assert_resume_config, build_models
from aloha_pp.rl.nets import SquashedGaussianActor, TwinCritic
from aloha_pp.rl.reward import td_target
from aloha_pp.rl.sac import SAC
from aloha_pp.rl.spec import privileged_dim
from aloha_pp.robot import repo_root


_LISTED_SAC_KEYS = (
    "critic_warmup_updates",
    "init_alpha",
    "target_entropy",
    "backup_entropy",
    "discount",
)


def _nets() -> tuple[SquashedGaussianActor, TwinCritic]:
    actor = SquashedGaussianActor(
        4, 3, hidden=8, n_layers=1, noise_scale=1.5, use_layer_norm=False,
    )
    critic = TwinCritic(
        privileged_dim(), 4, 3, hidden=8, n_layers=1, use_layer_norm=False,
    )
    return actor, critic


def _agent(*, backup_entropy: bool | None = None, seed: int = 0) -> SAC:
    torch.manual_seed(seed)
    actor, critic = _nets()
    kwargs = dict(lr=1e-2, gamma=0.99, tau=0.005, target_entropy=0.0)
    if backup_entropy is not None:
        kwargs["backup_entropy"] = backup_entropy
    return SAC(actor, critic, **kwargs)


def _batch(seed: int, feat: int = 4, act: int = 3, n: int = 8) -> dict[str, torch.Tensor]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    priv = privileged_dim()

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator)

    terminated = torch.zeros(n, 1)
    terminated[1::2] = 1.0
    return {
        "reward": draw(n, 1).abs(),
        "terminated": terminated,
        "next_feat": draw(n, feat),
        "next_priv": draw(n, priv),
        "priv": draw(n, priv),
        "feat": draw(n, feat),
        "action": draw(n, act),
    }


def _cloned(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


def _same_tensors(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> bool:
    if left.keys() != right.keys():
        return False
    return all(torch.equal(left[key], right[key]) for key in left)


def _adam_equal(left: torch.optim.Optimizer, right: torch.optim.Optimizer) -> bool:
    one = left.state_dict()
    two = right.state_dict()
    if len(one["state"]) != len(two["state"]):
        return False
    for left_state, right_state in zip(one["state"].values(), two["state"].values()):
        if left_state.keys() != right_state.keys():
            return False
        for key in left_state:
            if torch.is_tensor(left_state[key]):
                if not torch.equal(left_state[key], right_state[key]):
                    return False
            elif left_state[key] != right_state[key]:
                return False
    return one["param_groups"][0]["lr"] == two["param_groups"][0]["lr"]


def _set_alpha(agent: SAC, value: float) -> None:
    with torch.no_grad():
        agent.log_alpha.fill_(math.log(float(value)))


def _no_entropy_backup(agent: SAC, batch: dict[str, torch.Tensor], seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    with torch.no_grad():
        next_action, _next_logp = agent.actor.sample(batch["next_feat"])
        next_q = agent.target.min_q(batch["next_priv"], batch["next_feat"], next_action)
        return td_target(batch["reward"], batch["terminated"], agent.gamma, next_q).detach().clone()


def _model_cfg() -> dict:
    return {
        "noise_scale": 1.5,
        "sac": {
            "layer_size": 8,
            "num_layers": 1,
            "log_std_init": 0.0,
            "log_std_min": -20.0,
            "log_std_max": 2.0,
            "use_layer_norm": False,
            "actor_lr": 1e-3,
            "discount": 0.99,
            "tau": 0.005,
            "target_entropy": 0.0,
            "batch_size": 4,
            "utd": 1,
        },
    }


def test_default_backup_matches_explicit_true_bit_for_bit() -> None:
    batch = _batch(3)
    omitted = _agent(seed=0)
    explicit = _agent(backup_entropy=True, seed=0)
    assert omitted.backup_entropy is True
    assert explicit.backup_entropy is True
    assert _same_tensors(_cloned(omitted.actor), _cloned(explicit.actor))
    for step in range(3):
        torch.manual_seed(20 + step)
        left = omitted.update(batch)
        torch.manual_seed(20 + step)
        right = explicit.update(batch)
        assert left == right
    assert _same_tensors(_cloned(omitted.actor), _cloned(explicit.actor))
    assert _same_tensors(_cloned(omitted.critic), _cloned(explicit.critic))
    assert _same_tensors(_cloned(omitted.target), _cloned(explicit.target))
    assert torch.equal(omitted.log_alpha.detach(), explicit.log_alpha.detach())
    assert _adam_equal(omitted.actor_opt, explicit.actor_opt)
    assert _adam_equal(omitted.critic_opt, explicit.critic_opt)
    assert _adam_equal(omitted.alpha_opt, explicit.alpha_opt)

    omitted = _agent(seed=1)
    explicit = _agent(backup_entropy=True, seed=1)
    for step in range(3):
        torch.manual_seed(40 + step)
        left = omitted.update_critic_only(batch)
        torch.manual_seed(40 + step)
        right = explicit.update_critic_only(batch)
        assert left == right
    assert _same_tensors(_cloned(omitted.actor), _cloned(explicit.actor))
    assert _same_tensors(_cloned(omitted.critic), _cloned(explicit.critic))
    assert _same_tensors(_cloned(omitted.target), _cloned(explicit.target))
    assert torch.equal(omitted.log_alpha.detach(), explicit.log_alpha.detach())
    assert _adam_equal(omitted.critic_opt, explicit.critic_opt)
    assert omitted.actor_opt.state_dict()["state"] == {}
    assert explicit.actor_opt.state_dict()["state"] == {}


def test_disabled_backup_target_is_reward_plus_discounted_min_q(monkeypatch) -> None:
    import aloha_pp.rl.sac as sac_module

    agent = _agent(backup_entropy=False, seed=2)
    _set_alpha(agent, 1.0e6)
    batch = _batch(11)
    expected = _no_entropy_backup(agent, batch, seed=7)
    captured: list[torch.Tensor] = []
    real = sac_module.td_target

    def _record(reward, terminated, gamma, next_q):
        out = real(reward, terminated, gamma, next_q)
        captured.append(out.detach().clone())
        return out

    monkeypatch.setattr(sac_module, "td_target", _record)
    calls = {"n": 0}
    real_sample = agent.actor.sample

    def _count(feat):
        calls["n"] += 1
        return real_sample(feat)

    agent.actor.sample = _count
    torch.manual_seed(7)
    stats = agent.update(batch)
    assert calls["n"] == 2
    assert len(captured) == 1
    assert torch.equal(captured[0], expected)
    assert stats["target_q_mean"] == float(expected.mean())

    # Same weights, same sample, two alphas. The critic target does not move.
    wide = _agent(backup_entropy=False, seed=2)
    narrow = _agent(backup_entropy=False, seed=2)
    _set_alpha(wide, 1.0e6)
    _set_alpha(narrow, 1.0e-4)
    fresh = _batch(19)
    torch.manual_seed(8)
    wide_stats = wide.update(fresh)
    torch.manual_seed(8)
    narrow_stats = narrow.update(fresh)
    assert wide_stats["target_q_mean"] == narrow_stats["target_q_mean"]
    assert _same_tensors(_cloned(wide.critic), _cloned(narrow.critic))
    assert _same_tensors(_cloned(wide.target), _cloned(narrow.target))
    assert wide_stats["actor_loss"] != narrow_stats["actor_loss"]

    entropy_on = _agent(backup_entropy=True, seed=2)
    _set_alpha(entropy_on, 1.0e6)
    held = _no_entropy_backup(entropy_on, fresh, seed=8)
    torch.manual_seed(8)
    with_entropy = entropy_on.update(fresh)
    assert with_entropy["target_q_mean"] != float(held.mean())


def test_disabled_critic_only_target_ignores_alpha(monkeypatch) -> None:
    import aloha_pp.rl.sac as sac_module

    agent = _agent(backup_entropy=False, seed=4)
    _set_alpha(agent, 1.0e6)
    batch = _batch(23)
    expected = _no_entropy_backup(agent, batch, seed=5)
    captured: list[torch.Tensor] = []
    real = sac_module.td_target

    def _record(reward, terminated, gamma, next_q):
        out = real(reward, terminated, gamma, next_q)
        captured.append(out.detach().clone())
        return out

    monkeypatch.setattr(sac_module, "td_target", _record)
    alpha_before = agent.log_alpha.detach().clone()
    actor_before = _cloned(agent.actor)
    torch.manual_seed(5)
    stats = agent.update_critic_only(batch)
    assert torch.equal(captured[0], expected)
    assert stats["target_q_mean"] == float(expected.mean())
    assert stats["actor_loss"] is None
    assert stats["alpha_loss"] is None
    assert torch.equal(agent.log_alpha.detach(), alpha_before)
    assert _same_tensors(_cloned(agent.actor), actor_before)

    wide = _agent(backup_entropy=False, seed=4)
    narrow = _agent(backup_entropy=False, seed=4)
    _set_alpha(wide, 1.0e6)
    _set_alpha(narrow, 1.0e-3)
    narrow_alpha = narrow.log_alpha.detach().clone()
    torch.manual_seed(6)
    wide_stats = wide.update_critic_only(batch)
    torch.manual_seed(6)
    narrow_stats = narrow.update_critic_only(batch)
    assert wide_stats["target_q_mean"] == narrow_stats["target_q_mean"]
    assert _same_tensors(_cloned(wide.critic), _cloned(narrow.critic))
    assert torch.equal(narrow.log_alpha.detach(), narrow_alpha)


def test_disabled_backup_keeps_entropy_in_the_actor_and_updates_temperature() -> None:
    agent = _agent(backup_entropy=False, seed=5)
    _set_alpha(agent, 80.0)
    twin = _agent(backup_entropy=False, seed=5)
    _set_alpha(twin, 2.0)
    batch = _batch(29)
    alpha_before = agent.log_alpha.detach().clone()
    twin_alpha_before = twin.log_alpha.detach().clone()
    wide_alpha = agent.alpha.detach().clone()
    narrow_alpha = twin.alpha.detach().clone()
    torch.manual_seed(9)
    wide = agent.update(batch)
    torch.manual_seed(9)
    narrow = twin.update(batch)
    # Critic step ignores alpha, so both Q terms match. The actor-loss gap is
    # the gap in alpha * log pi, sampled from the shared pre-update actor.
    probe = _agent(backup_entropy=False, seed=5)
    torch.manual_seed(9)
    with torch.no_grad():
        probe.actor.sample(batch["next_feat"])
        _action, log_prob = probe.actor.sample(batch["feat"])
    gap = float(((wide_alpha - narrow_alpha) * log_prob).mean())
    assert wide["actor_loss"] != narrow["actor_loss"]
    assert wide["actor_loss"] - narrow["actor_loss"] == pytest.approx(gap, rel=1e-5, abs=1e-5)
    assert not torch.equal(agent.log_alpha.detach(), alpha_before)
    assert not torch.equal(twin.log_alpha.detach(), twin_alpha_before)
    assert math.isfinite(wide["alpha_loss"])
    assert math.isfinite(narrow["alpha_loss"])
    assert agent.actor_opt.state_dict()["state"] != {}
    assert agent.alpha_opt.state_dict()["state"] != {}


def test_build_models_defaults_backup_entropy_to_true() -> None:
    cfg = _model_cfg()
    _actor, agent = build_models(4, 3, cfg, torch.device("cpu"))
    assert agent.backup_entropy is True
    cfg["sac"]["backup_entropy"] = False
    _actor, agent = build_models(4, 3, cfg, torch.device("cpu"))
    assert agent.backup_entropy is False
    cfg["sac"]["backup_entropy"] = True
    _actor, agent = build_models(4, 3, cfg, torch.device("cpu"))
    assert agent.backup_entropy is True


def test_resume_treats_missing_backup_entropy_as_true() -> None:
    saved = {key: 1 for key in _RESUME_KEYS}
    saved["sac"] = {"discount": 0.99}
    current = copy.deepcopy(saved)
    current["sac"]["backup_entropy"] = True
    assert "backup_entropy" not in saved["sac"]
    assert_resume_config(saved, current)
    assert_resume_config(current, saved)

    refused = copy.deepcopy(saved)
    refused["sac"]["backup_entropy"] = False
    with pytest.raises(SystemExit, match="backup_entropy"):
        assert_resume_config(saved, refused)
    with pytest.raises(SystemExit, match="backup_entropy"):
        assert_resume_config(refused, saved)

    both_off = copy.deepcopy(refused)
    assert_resume_config(refused, both_off)


def test_v4_and_v5_change_only_the_listed_keys() -> None:
    root = repo_root()
    v1_text = (root / "configs" / "m7b_v1.yaml").read_text(encoding="utf-8")
    v1 = yaml.safe_load(v1_text)
    expected = {
        "v4": {"discount": v1["sac"]["discount"], "backup_entropy": False},
        "v5": {"discount": 0.98, "backup_entropy": False},
    }
    for name, keys in expected.items():
        text = (root / "configs" / f"m7b_{name}.yaml").read_text(encoding="utf-8")
        assert text.startswith("# M7b-BE")
        assert "configs/m7b_v1.yaml" in text
        assert "M7b_be_dispatch.md" in text
        assert "pi0/Aloha" in text
        if name == "v5":
            assert "0.999^50" in text
            assert "0.4 s" in text
            assert "0.98" in text
        loaded = yaml.safe_load(text)
        sac = loaded["sac"]
        assert sac["critic_warmup_updates"] == 0
        assert sac["init_alpha"] == pytest.approx(1.0)
        assert sac["target_entropy"] == pytest.approx(0.0)
        assert sac["backup_entropy"] is False
        assert sac["discount"] == pytest.approx(keys["discount"])
        assert loaded["select_after_warmup"] is True
        assert loaded["snapshot_actor_only"] is True
        assert loaded["snapshot_min_val_success"] == 14
        stripped = copy.deepcopy(loaded)
        base = copy.deepcopy(v1)
        for key in _LISTED_SAC_KEYS:
            stripped["sac"].pop(key, None)
            base["sac"].pop(key, None)
        assert stripped == base
