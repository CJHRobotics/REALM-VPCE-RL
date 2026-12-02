"""The stopping rule, exercised on the failure that prompted it.

A run was declared converged having reached all four starts, while one of
them took 148 actions against an optimum of 10. These tests hold the rule
that would have caught it, and the three properties it rests on:

  * a start is judged on ITS OWN optimum, so starts needing 10 and 18
    actions are comparable;
  * every start must clear the bar, because a pooled mean lets three good
    starts carry a bad one;
  * a timeout costs the full episode cap, so failure is inside the metric
    and needs no separate success threshold.

Then the progress log, which replaced SB3's table. Its tests hold the one
property that matters: the line carries the two numbers that decide when the
run ends -- episodes used against the budget, and the worst start's mean ESR
against the bar -- because neither was in the table it replaced.

    python3 tests/test_stopping_rule.py
"""

import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from realm_tools.rl_lib.callbacks import (ExtraStepStopper, extra_step_ratio,
                                          human_count, human_time)

# A fixture, not a claim about any arena: the episode step counts below are
# tuned against these four, so changing them re-scales every extra-step ratio
# in the file and breaks tests that assert on specific ones. They were once
# circ_lm10_r10_o20's measured optima; that arena is gone and these stay as
# the four numbers the cases were written around.
OPTIMAL = {0: 16, 1: 10, 2: 18, 3: 10}
CAP = 200


class Harness(ExtraStepStopper):
    """The callback without SB3: feed it episodes, see when it stops."""

    num_timesteps = 0

    def feed(self, start, length, success=True):
        self.locals = {'infos': [{'episode': {'l': length, 'r': -0.03 * length},
                                  'start_index': start,
                                  'is_success': success}]}
        return self._on_step()

    def run(self, lengths, episodes=600):
        for i in range(episodes):
            s = i % len(lengths)
            if not self.feed(s, lengths[s]):
                return self.stop_reason
        return None


def make(**kw):
    kw.setdefault('threshold', 1.0)
    kw.setdefault('window', 100)
    kw.setdefault('min_per_start', 10)
    kw.setdefault('max_episodes', 1000)
    return Harness(OPTIMAL, verbose=0, **kw)


def test_the_ratio_is_relative_to_each_start():
    """20 steps is excellent from a start needing 18 and poor from one
    needing 10. A rule on raw step counts cannot say that."""
    assert extra_step_ratio(18, 18) == 0.0
    assert extra_step_ratio(20, 18) < 0.2
    assert extra_step_ratio(20, 10) == 1.0
    assert extra_step_ratio(9, 10) < 0                # better than A*
    assert extra_step_ratio(50, None) is None         # unscorable start
    return 'ESR is per-start, and negative when the policy beats A*'


def test_one_bad_start_blocks_convergence():
    """The actual run: starts 0, 2, 3 near optimal and start 1 at 148."""
    st = make()
    assert st.run({0: 20, 1: 148, 2: 20, 3: 12}) is None, (
        f'converged anyway, at episode {st.stop_episode}')
    means = {s: round(m, 2) for s, (_n, m) in st.per_start().items()}
    assert means[1] > 10, means
    return f'three good starts cannot carry one at ESR {means[1]}'


def test_it_converges_when_every_start_is_good():
    st = make()
    assert st.run({0: 20, 1: 14, 2: 20, 3: 12}) == 'converged'
    assert st.worst < 1.0
    return f'converged at episode {st.stop_episode}, worst {st.worst:.2f}'


def test_a_timeout_is_charged_at_the_cap():
    """No separate success threshold: a window of failures scores ~19 and
    can never pass, because a failed episode IS a full-length episode."""
    st = make(max_episodes=250)
    assert st.run({s: CAP for s in OPTIMAL}) == 'episode_budget_exhausted'
    assert st.worst > 10, st.worst
    return f'a window of timeouts averages ESR {st.worst:.1f}'


def test_a_start_too_rarely_seen_is_not_judged():
    """A start seen twice cannot pass on two lucky episodes."""
    st = make(min_per_start=10)
    for i in range(400):
        # start 1 appears once every fifty episodes
        s = 1 if i % 50 == 0 else (i % 3)
        if not st.feed(s, {0: 20, 1: 11, 2: 20, 3: 12}[s]):
            break
    assert st.stop_reason is None, 'judged a start it had barely seen'
    return 'a start under min_per_start holds the decision open'


def test_it_can_be_resumed_after_a_failed_greedy_check():
    """The caller raises the bar so the next stretch cannot stop on the
    same window. Without it, a policy whose greedy routes are worse than
    its sampled ones would stop again immediately, every time."""
    st = make()
    assert st.run({0: 20, 1: 14, 2: 20, 3: 12}) == 'converged'
    first = st.stop_episode
    st.stop_reason = None
    st.min_episodes_next = st.episodes + st.window
    assert st.run({0: 20, 1: 14, 2: 20, 3: 12}, episodes=50) is None, (
        'stopped again inside the window it was told to train through')
    assert st.run({0: 20, 1: 14, 2: 20, 3: 12}, episodes=200) == 'converged'
    assert st.stop_episode >= first + st.window
    return f'resumed at {first}, could not stop again before {first + st.window}'


def test_the_episode_cap_is_the_budget():
    st = make(max_episodes=120)
    assert st.run({s: CAP for s in OPTIMAL}, episodes=600) == \
        'episode_budget_exhausted'
    assert st.episodes == 120, st.episodes
    return 'the run ends on episodes, not steps'


# ----------------------------------------------------------- the progress log

def lines_from(st, lengths, episodes):
    """Run it with reporting on and hand back what it printed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        st.run(lengths, episodes=episodes)
    return [ln for ln in buf.getvalue().splitlines() if ln.startswith('ep ')]


def test_the_progress_line_carries_what_ends_the_run():
    """SB3's table had neither of these. That is why it was replaced: it
    showed total_timesteps against a backstop that never binds, and no
    extra-step ratio at all."""
    st = make(max_episodes=200)
    st.verbose = 1
    st.report_every = 10
    got = lines_from(st, {0: 20, 1: 148, 2: 20, 3: 12}, 120)
    assert got, 'nothing was reported'
    assert 'ep  120/200' in got[-1], got[-1]
    assert 'worst' in got[-1] and 'ESR' in got[-1], got[-1]
    # The bar is constant for the whole run, so it is in the key and not on
    # every line -- the same objection that retired SB3's clip_range row.
    assert '1.00' not in got[-1], f'the bar is repeated per line: {got[-1]}'
    assert max(len(ln) for ln in got) <= 120, (
        f'{max(len(ln) for ln in got)} chars wraps in a terminal')
    assert len(got) == 12, f'{len(got)} lines for 120 episodes at every 10'
    return f'{len(got)} lines, the last: {got[-1][:48].strip()}...'


def test_the_worst_start_is_flagged_while_it_is_provisional():
    """A * means not every scorable start has min_per_start episodes in the
    window yet, so the figure beside it cannot stop the run.

    Starts have to arrive UNEVENLY for this to arise, which is the real
    case -- the training environment draws them at random. Fed round robin
    every start becomes judgeable on the same episode and the mark never
    shows, which is correct and is also why this test does not use run().
    """
    st = make(max_episodes=500)
    st.verbose = 1
    st.report_every = 10
    lengths = {0: 20, 1: 14, 2: 20, 3: 12}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for i in range(160):
            # start 1 comes up once every eight episodes, so starts 0, 2
            # and 3 are judgeable around episode 40 and start 1 near 80.
            s = 1 if i % 8 == 0 else (1 + (i % 3)) % 4 or 0
            s = 1 if i % 8 == 0 else [0, 2, 3][i % 3]
            if not st.feed(s, lengths[s]):
                break
    got = [ln for ln in buf.getvalue().splitlines() if ln.startswith('ep ')]
    starred = [ln for ln in got if '*' in ln]
    assert starred, 'never flagged, though start 1 is judgeable last'
    assert '*' not in got[-1], f'still flagged once settled: {got[-1]}'
    assert 'n/a' in got[0], f'judged a start before it had any: {got[0]}'
    return f'n/a, then {len(starred)} provisional lines, then settled'


def test_reporting_is_silent_at_verbose_zero():
    """The whole test suite relies on this, and so does an eval-only run."""
    st = make(max_episodes=200)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        st.run({0: 20, 1: 14, 2: 20, 3: 12}, episodes=150)
    assert buf.getvalue() == '', buf.getvalue()[:120]
    return 'verbose=0 prints nothing at all'


def test_report_every_zero_silences_the_ticks():
    st = make(max_episodes=200)
    st.verbose = 1
    st.report_every = 0
    assert lines_from(st, {0: 20, 1: 14, 2: 20, 3: 12}, 150) == []
    return 'report_every=0 is a real off switch'


def test_the_eta_is_episodes_remaining_not_steps():
    """It must not be read off total_timesteps: the step ceiling is a
    backstop that normally never binds, so an eta against it is a number
    about nothing."""
    st = make(max_episodes=1000)
    st.episodes = 400
    st.ends.extend([100.0, 110.0, 120.0])        # 5 s per episode
    assert abs(st.seconds_per_episode() - 10.0) < 1e-9, st.seconds_per_episode()
    assert abs(st.eta_seconds() - 6000.0) < 1e-6, st.eta_seconds()
    st.episodes = 1000
    assert st.eta_seconds() == 0.0, 'negative time left'
    return '600 episodes at 10 s each reads as 1h40m, and never negative'


def test_durations_and_counts_stay_the_same_width():
    """The line is only scannable if successive lines align."""
    assert human_time(None) == '--' and human_time(float('nan')) == '--'
    assert human_time(48) == '48s'
    assert human_time(842) == '14m02s'
    assert human_time(9960) == '2h46m'
    assert human_count(1160) == '1160'
    assert human_count(27_500) == '27.5k'
    assert human_count(1_250_000) == '1.25M'
    return 'durations and step counts read at a glance'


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
