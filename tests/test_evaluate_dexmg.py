# SPDX-License-Identifier: CC-BY-NC-4.0

"""run_dexmg_evaluation counts a fixed share of the episodes from every environment.

No simulator is constructed and no checkpoint is loaded: the tests use a scripted
stand-in for the vectorized environment and an agent that returns zeros. They import
the project's evaluation module, so its dependencies must be installed.
"""

from __future__ import annotations

import random
import weakref

import numpy as np
import pytest
import torch

ACTION_DIM = 2


class _ScriptedVecEnv:
    """The parts of VectorizedEnvWrapper that the evaluation loop uses.

    `outcomes` holds one callable per environment; each call says whether that
    environment's next episode succeeds. A success pays reward 1 and ends the episode
    at step `success_steps`, as RobosuiteGymWrapper.step terminates on success. A
    failure runs to `horizon` and is truncated. A finished environment starts its next
    episode on the following step, like the SAME_STEP autoreset of the real one.

    `max_steps`, when set, is how many steps one evaluation may take: a loop whose
    count can never fill then fails an assertion and does not hang.
    """

    def __init__(self, outcomes, *, success_steps, horizon):
        self.outcomes = outcomes
        self.num_envs = len(outcomes)
        self.success_steps = success_steps
        self.horizon = horizon
        self.max_steps = None
        self.max_live_frames = 0
        self._frames = []

    def _obs(self):
        return {"observation.state": torch.zeros(self.num_envs, 4)}

    def reset(self):
        self._succeeds = [draw() for draw in self.outcomes]
        self._steps = [0] * self.num_envs
        self._steps_taken = 0
        return self._obs(), {}

    def step(self, actions):
        self._steps_taken += 1
        assert self.max_steps is None or self._steps_taken <= self.max_steps, "the evaluation did not stop"
        reward = torch.zeros(self.num_envs)
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        for i in range(self.num_envs):
            self._steps[i] += 1
            if self._succeeds[i] and self._steps[i] == self.success_steps:
                reward[i] = 1.0
                terminated[i] = True
            elif self._steps[i] == self.horizon:
                truncated[i] = True
            if terminated[i] or truncated[i]:
                self._succeeds[i] = self.outcomes[i]()
                self._steps[i] = 0
        return self._obs(), reward, terminated, truncated, {}

    def render(self):
        # A fresh array per step, remembered weakly, so a test can see how many
        # rendered frames the evaluation is still holding on to.
        self._frames = [ref for ref in self._frames if ref() is not None]
        self.max_live_frames = max(self.max_live_frames, len(self._frames))
        frames = np.zeros((self.num_envs, 8, 8, 3), dtype=np.uint8)
        self._frames.append(weakref.ref(frames))
        return frames


class _ZeroAgent:
    """Stands in for QAgent: zero actions and zero Q-values."""

    residual_actor = False

    def __init__(self, num_envs):
        self.num_envs = num_envs
        self.critic = self

    def eval(self):
        pass

    def train(self, mode=True):
        pass

    def act(self, obs, *, eval_mode, stddev, cpu):
        return torch.zeros(self.num_envs, ACTION_DIM)

    def _encode(self, obs, *, augment):
        return torch.zeros(self.num_envs, 1)

    def q_value(self, feat, state, actions):
        return torch.zeros(self.num_envs, 1)


def _always(succeeds):
    return lambda: succeeds


def _evaluate(env, num_episodes, **kwargs):
    from resfit.rl_finetuning.utils.evaluate_dexmg import run_dexmg_evaluation

    # No environment needs more steps for its share than the share rounded up, times
    # the horizon. Twice that is the allowance.
    env.max_steps = 2 * env.horizon * -(-num_episodes // env.num_envs)
    return run_dexmg_evaluation(env=env, agent=_ZeroAgent(env.num_envs), num_episodes=num_episodes, **kwargs)


def test_every_environment_contributes_its_share():
    # Environment 0 always succeeds, in 2 steps. Environment 1 always fails, in 10.
    # Four episodes over two environments is two from each, so half of them succeed.
    # Counting the first four to finish would count environment 0 four times.
    env = _ScriptedVecEnv([_always(True), _always(False)], success_steps=2, horizon=10)
    metrics = _evaluate(env, num_episodes=4)
    assert metrics["eval/success_rate"] == 0.5
    assert metrics["eval/mean_successful_episode_length"] == 2.0


def test_spare_episodes_do_not_go_to_whichever_environment_is_fastest():
    # Three episodes over two environments: environment 0 runs one and environment 1
    # runs two, settled before anything runs. So the rate is 1/3 when environment 1 is
    # the one that fails and 2/3 when it is the one that succeeds. Giving the spare
    # episode to the environment that finishes first would give 2/3 both times.
    rates = []
    for outcomes in ([_always(True), _always(False)], [_always(False), _always(True)]):
        env = _ScriptedVecEnv(outcomes, success_steps=2, horizon=10)
        rates.append(_evaluate(env, num_episodes=3)["eval/success_rate"])
    assert rates == pytest.approx([1 / 3, 2 / 3])


def test_fewer_episodes_than_environments():
    # One episode over three environments: the shares are 0, 0 and 1, so the episode
    # comes from environment 2, which always fails. Environments 0 and 1 finish first
    # (they succeed in 2 steps) and are not counted.
    env = _ScriptedVecEnv([_always(True), _always(True), _always(False)], success_steps=2, horizon=10)
    assert _evaluate(env, num_episodes=1)["eval/success_rate"] == 0.0


def test_success_rate_is_not_inflated_at_the_default_settings():
    # The defaults of config/rlpd.py: 8 environments, 50 episodes. Every episode
    # succeeds with probability 0.5; a success takes 2 steps and a failure 10. With
    # a fixed share per environment the mean over 300 seeded evaluations stays
    # within 0.015 of 0.5. Counting the first 50 episodes to finish puts it above.
    rng = random.Random(0)
    env = _ScriptedVecEnv([lambda: rng.random() < 0.5] * 8, success_steps=2, horizon=10)
    rates = [_evaluate(env, num_episodes=50)["eval/success_rate"] for _ in range(300)]
    assert np.mean(rates) == pytest.approx(0.5, abs=0.015)


def test_frames_are_buffered_only_while_an_environment_is_counted():
    # With video on, environment 0 has run its share after 6 steps and environment 1
    # after 30. Environment 0 keeps stepping meanwhile; its frames must not pile up.
    # The most frames held at once is one failed episode of environment 1, plus the
    # frame in hand.
    env = _ScriptedVecEnv([_always(True), _always(False)], success_steps=2, horizon=10)
    _evaluate(env, num_episodes=6, save_video=True)
    assert env.max_live_frames <= env.horizon + 1
