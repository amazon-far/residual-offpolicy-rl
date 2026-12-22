"""CPU smoke tests: the installed dependency set still imports, trains and simulates.

These exist so Dependabot updates can be merged on green CI. They use randomly
initialised, tiny networks and no downloaded datasets or checkpoints; they check
that the dependencies still work together, not training quality.
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

# Parses its CLI at import time; covered by test_bc_script_help instead.
SCRIPT_MODULES = {"resfit.lerobot.scripts.train_bc_dexmg"}


def _modules() -> list[str]:
    names = []
    for path in sorted((REPO_ROOT / "resfit").rglob("*.py")):
        name = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
        if name not in SCRIPT_MODULES:
            names.append(name)
    return names


@pytest.mark.parametrize("name", _modules())
def test_module_imports(name):
    importlib.import_module(name)


def test_bc_script_help():
    result = subprocess.run(
        [sys.executable, "resfit/lerobot/scripts/train_bc_dexmg.py", "--help"],
        cwd=REPO_ROOT,
        # The README runs scripts from the repo root; resfit isn't installed.
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _tiny_agent_config():
    from resfit.rl_finetuning.config.rlpd import (
        ActorConfig,
        CriticConfig,
        QAgentConfig,
        VitEncoderConfig,
    )

    return QAgentConfig(
        device="cpu",
        vit=dataclasses.replace(VitEncoderConfig(), embed_dim=32, num_heads=2),
        critic=dataclasses.replace(
            CriticConfig(), feature_dim=16, hidden_dim=32, spatial_emb=32, num_q=2
        ),
        actor=dataclasses.replace(ActorConfig(), feature_dim=16, hidden_dim=32),
    )


def _obs(batch, cams, action_dim, prop_dim, image_shape):
    obs = {
        cam: torch.randint(0, 255, (batch, *image_shape), dtype=torch.uint8)
        for cam in cams
    }
    obs["observation.state"] = torch.randn(batch, prop_dim)
    obs["observation.base_action"] = torch.rand(batch, action_dim) * 2 - 1
    return obs


def test_residual_td3_update_act_and_checkpoint_roundtrip(tmp_path):
    from tensordict import TensorDict

    from resfit.rl_finetuning.off_policy.rl.q_agent import QAgent

    torch.manual_seed(0)
    cams, action_dim, prop_dim, image_shape, batch = ["agentview"], 7, 9, (3, 84, 84), 4
    agent = QAgent(
        obs_shape=image_shape,
        prop_shape=(prop_dim,),
        action_dim=action_dim,
        rl_cameras=cams,
        cfg=_tiny_agent_config(),
        residual_actor=True,
    )
    agent.train()

    data = TensorDict(
        {
            "obs": _obs(batch, cams, action_dim, prop_dim, image_shape),
            "action": torch.rand(batch, action_dim) * 2 - 1,
            "gamma": torch.full((batch,), 0.99),
            "nonterminal": torch.ones(batch),
            "next": {
                "reward": torch.rand(batch),
                "obs": _obs(batch, cams, action_dim, prop_dim, image_shape),
            },
        },
        batch_size=[batch],
    )
    metrics = agent.update(data, stddev=0.1, update_actor=True)
    assert metrics
    for key, value in metrics.items():
        assert torch.isfinite(torch.as_tensor(value)).all(), key

    agent.eval()
    obs = _obs(1, cams, action_dim, prop_dim, image_shape)
    action = agent.act(obs, eval_mode=True)
    assert action.shape == (1, action_dim)
    assert torch.isfinite(action).all()

    path = tmp_path / "agent.pt"
    torch.save(agent.state_dict(), path)
    restored = QAgent(
        obs_shape=image_shape,
        prop_shape=(prop_dim,),
        action_dim=action_dim,
        rl_cameras=cams,
        cfg=_tiny_agent_config(),
        residual_actor=True,
    )
    restored.load_state_dict(torch.load(path, map_location="cpu"))
    restored.eval()
    torch.testing.assert_close(restored.act(obs, eval_mode=True), action)


@pytest.mark.parametrize("policy_type", ["act", "diffusion"])
def test_bc_policy_train_step(policy_type):
    from lerobot.configs.types import FeatureType, PolicyFeature

    from resfit.lerobot.policies.factory import get_policy_class, make_policy_config

    torch.manual_seed(0)
    state_dim, action_dim, batch = 9, 7, 2
    image_key = "observation.images.agentview"
    config = make_policy_config(policy_type, device="cpu")
    config.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
        image_key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
    }
    config.output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
    }
    if policy_type == "diffusion":
        config.crop_shape = (84, 84)
        config.num_inference_steps = 2
    stats = {
        key: {
            "mean": torch.zeros(ft.shape),
            "std": torch.ones(ft.shape),
            "min": -torch.ones(ft.shape),
            "max": torch.ones(ft.shape),
        }
        for key, ft in {**config.input_features, **config.output_features}.items()
    }
    policy = get_policy_class(policy_type)(config, dataset_stats=stats)
    policy.train()

    n_obs = getattr(config, "n_obs_steps", 1)
    horizon = getattr(config, "horizon", None) or config.chunk_size
    obs_shape = (batch, n_obs) if policy_type == "diffusion" else (batch,)
    data = {
        "observation.state": torch.randn(*obs_shape, state_dim),
        image_key: torch.rand(*obs_shape, 3, 96, 96),
        "action": torch.randn(batch, horizon, action_dim),
        "action_is_pad": torch.zeros(batch, horizon, dtype=torch.bool),
    }
    loss, _ = policy.forward(data)
    assert torch.isfinite(loss)
    loss.backward()


def test_dexmimicgen_env_reset_and_step():
    from resfit.dexmg.environments.dexmg import RobosuiteGymWrapper

    env = RobosuiteGymWrapper(env_name="TwoArmCoffee", camera_size=64)
    try:
        obs, _ = env.reset()
        assert obs
        action = torch.zeros(env.env.action_dim)
        for _ in range(3):
            _obs, reward, _terminated, _truncated, _ = env.step(action)
        assert isinstance(reward, float)
    finally:
        env.env.close()
