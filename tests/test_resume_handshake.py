"""Handing the environment back to SB3 after a greedy check.

`rl_agent.py` trains in stretches: `model.learn()` returns when the stopping
rule fires, `greedy_extra_steps()` drives the environment DIRECTLY for one
deterministic rollout per start, and if those rollouts disagree with the rule
the loop calls `learn()` again.

The last of those rollouts ends an episode, which sets `Monitor.needs_reset`.
SB3 then skips the environment reset, because that is what
`reset_num_timesteps=False` is for:

    if reset_num_timesteps or self._last_obs is None:
        self._last_obs = self.env.reset()

so the first step of the resumed stretch lands on a finished episode and
Monitor raises "Tried to step environment that needs reset". Job 672991 lost
a converged policy to this, an hour in, with the traceback going to a stderr
that died with the simulator.

`test_stopping_rule.test_it_can_be_resumed_after_a_failed_greedy_check`
already covers the stopper's half of that resume -- the bar being raised so
the next stretch cannot stop on the same window. This file covers the half
that was missing: the environment handshake. The bug sat between two tested
pieces, in the gap where neither looked.

    python3 tests/test_resume_handshake.py
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np                                             # noqa: E402

import gymnasium as gym                                        # noqa: E402
from gymnasium import spaces                                   # noqa: E402
from stable_baselines3 import PPO                               # noqa: E402
from stable_baselines3.common.monitor import Monitor           # noqa: E402

EP_LEN = 8
N_STEPS = 32


class TinyEnv(gym.Env):
    """Fixed-length episodes, no reward, no physics.

    Stands in for WebotsEnv only in the one respect this file is about: it
    terminates, so Monitor marks it as needing a reset. Nothing here depends
    on the arena, the observation or the policy being meaningful.
    """

    observation_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    action_space = spaces.Discrete(2)

    def __init__(self):
        self.t = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        return (np.zeros(2, dtype=np.float32), 0.0,
                self.t >= EP_LEN, False, {})


def trained():
    """A PPO that has run one stretch, as the loop's first learn() leaves it."""
    env = Monitor(TinyEnv(), filename=None)
    model = PPO('MlpPolicy', env, n_steps=N_STEPS, batch_size=N_STEPS,
                verbose=0, seed=0, device='cpu')
    model.learn(total_timesteps=N_STEPS)
    return model, env


def run_a_rollout(env):
    """What greedy_extra_steps does: drive the env itself, to an episode end."""
    env.reset()
    done = False
    while not done:
        _o, _r, term, trunc, _i = env.step(env.action_space.sample())
        done = term or trunc
    return done


# ------------------------------------------------------------ the failure

def test_a_direct_rollout_leaves_the_monitor_needing_a_reset():
    """The precondition, stated on its own so the next test cannot pass for
    the wrong reason."""
    model, env = trained()
    assert not env.needs_reset, 'learn() left the monitor already stale'
    run_a_rollout(env)
    assert env.needs_reset, (
        'a terminated episode did not set needs_reset; this SB3 version does '
        'not have the behaviour the rest of this file is about')
    return 'a greedy-style rollout ends the episode and marks a reset due'


def test_resuming_without_the_handshake_raises():
    """The bug, reproduced: this is what job 672991 hit."""
    model, env = trained()
    run_a_rollout(env)
    try:
        model.learn(total_timesteps=N_STEPS, reset_num_timesteps=False)
    except RuntimeError as exc:
        assert 'needs reset' in str(exc), exc
        return f'resuming raises: {exc}'
    raise AssertionError(
        'resuming after a direct rollout did NOT raise. Either SB3 changed '
        'its consecutive-learn() behaviour or Monitor dropped the guard -- '
        'in which case the fix in rl_agent.py is no longer load-bearing and '
        'this file should say so rather than passing quietly.')


# ---------------------------------------------------------------- the fix

def hand_back(model):
    """The fix as rl_agent.py applies it."""
    model._last_obs = None
    if hasattr(model, '_last_episode_starts'):
        model._last_episode_starts = np.ones((model.n_envs,), dtype=bool)


def test_the_handshake_lets_training_resume():
    model, env = trained()
    before = model.num_timesteps
    run_a_rollout(env)
    hand_back(model)
    model.learn(total_timesteps=N_STEPS, reset_num_timesteps=False)
    assert model.num_timesteps > before, (
        f'resumed but took no steps: {before} -> {model.num_timesteps}')
    return (f'resumed cleanly, {before} -> {model.num_timesteps} steps '
            f'(reset_num_timesteps=False kept the count)')


def test_the_handshake_can_repeat():
    """Several failed checks in a row, which is what the resume branch is
    there to allow: the bar is raised and the policy is given another window,
    as many times as it takes."""
    model, env = trained()
    for i in range(3):
        run_a_rollout(env)
        hand_back(model)
        model.learn(total_timesteps=N_STEPS, reset_num_timesteps=False)
    return f'{i + 1} check-then-resume cycles, none raised'


def test_ppo_gets_its_episode_starts_reset():
    """On-policy advantage estimation must not bootstrap across a boundary
    SB3 never saw. DQN is off-policy and has no such attribute, which is why
    the fix guards on hasattr rather than assuming it."""
    model, env = trained()
    assert hasattr(model, '_last_episode_starts'), 'PPO lost the attribute'
    model._last_episode_starts = np.zeros((model.n_envs,), dtype=bool)
    run_a_rollout(env)
    hand_back(model)
    assert model._last_episode_starts.all(), (
        'episode starts were not reset, so the next advantage bootstraps '
        'across the greedy rollouts')
    return 'episode starts are reset, so no advantage crosses the check'


# --------------------------------------------------- against the real file

def test_rl_agent_applies_this_fix():
    """The test is worthless if the controller stops doing this."""
    src = open(os.path.join(REPO, 'simulation', 'controllers', 'rl_agent',
                            'rl_agent.py'), encoding='utf-8').read()
    assert 'model._last_obs = None' in src, (
        'rl_agent.py no longer clears _last_obs before resuming')
    assert "hasattr(model, '_last_episode_starts')" in src, (
        'rl_agent.py no longer resets _last_episode_starts')
    # It has to sit in the resume branch, not somewhere harmless.
    i_fix = src.index('model._last_obs = None')
    i_resume = src.index('stopper.min_episodes_next = stopper.episodes')
    i_save = src.index('model.save(MODEL_PATH)')
    assert i_resume < i_fix < i_save, (
        'the handshake is no longer between the resume bookkeeping and the '
        'end of the training loop')
    return 'rl_agent.py clears both, inside the resume branch'


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    width = max(len(t.__name__) for t in tests)
    failed = 0
    for t in tests:
        try:
            print(f'  PASS  {t.__name__:<{width}}  {t()}')
        except Exception as exc:                            # noqa: BLE001
            failed += 1
            print(f'  FAIL  {t.__name__:<{width}}  '
                  f'{exc.__class__.__name__}: {exc}')
    print(f'\n{len(tests) - failed}/{len(tests)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
