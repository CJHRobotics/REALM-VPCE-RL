"""Stopping training when the routes are good enough, not merely finished.

THE RULE, in full:

    An episode scores an EXTRA-STEP RATIO

        ESR = (steps taken - optimal steps) / optimal steps

    where the optimum is A* over the agent's own action set from that
    episode's own start (realm_tools/rl_lib/optimal_paths.py). 0 means the
    agent matched the best route available to it. Negative is possible --
    A* respects a body buffer the policy does not know about. Positive is
    how much further it went than it had to.

    Training stops as CONVERGED when, over the trailing `window` episodes:

      * every start has at least `min_per_start` episodes in the window, and
      * every start's MEAN ESR is below `threshold`.

    Training stops as EPISODE BUDGET EXHAUSTED at `max_episodes`.

    The caller then verifies greedily -- one deterministic rollout per
    start -- and only accepts convergence if every start's ESR clears the
    same threshold there too. Otherwise the bar is raised and training
    resumes.

WHY PER START AND NOT POOLED. A pooled mean over randomly drawn starts is
exactly the statistic that hides the failure this rule exists to catch. The
run that prompted it reached all four starts and was declared converged,
while one of them took 148 actions against an optimum of 10 -- ESR 13.8,
against 0.6, 0.1 and 0.3 for the others. Pooled, that is a mean of 3.7 and
a quarter of the window; one bad start can be carried by three good ones
and, as episodes are drawn at random, by luck in how often it comes up.
Per start, it cannot.

WHY THERE IS NO SUCCESS THRESHOLD ANY MORE. There used to be one -- 80% of
the last 100 episodes reaching the goal -- and it is now redundant and
worse than redundant. A timeout runs the full episode cap, so its length IS
the cap and its ESR is (max_steps - optimal)/optimal: at a 200-step cap and
a 10-step optimum, 19.0. Failure is already inside the metric, charged at a
rate no window of failures can average away. Keeping a separate success
threshold would mean two knobs that fight: a policy could satisfy one and
not the other, and which stopped the run would depend on their relative
settings rather than on the agent.

WHAT WENT WITH IT. The old give-up rule abandoned a run whose success rate
stayed under a floor past half the step budget. It was a success-rate
device and it goes with the success rate. The episode cap now bounds the
cost instead: a run that never learns spends `max_episodes` episodes of at
most `max_steps` each and stops, with its reason recorded. That is a
blunter bound and a far more predictable one.

WHAT IT PRINTS WHILE IT RUNS. A line every `report_every` episodes saying
how far along the run is, and a per-start block every `detail_every`. This
replaced SB3's own table, which printed twenty-two rows per iteration of
which most were hyperparameters -- they are chosen in agents.py and
recorded in each run's config.json, so repeating them a hundred times says
nothing a reader does not already know, while the two numbers that decide
when the run ends (episodes used, and the worst start's mean extra-step
ratio) were not in it at all. The table could not have them: the stopping
rule lives here, so this is the only place that knows them.

The progress line is deliberately one line, fixed-width and aligned, so
`tail` shows a trend and not a wall.

NOT VERIFYING HERE, deliberately. An earlier version took a `verify`
callable and ran deterministic rollouts from inside the callback. That
raised "Tried to step environment that needs reset", because a callback
runs in the middle of SB3's rollout collection and resetting the training
environment there destroys the episode state the VecEnv and Monitor hold.
Had it not raised it would have been worse: training would have resumed
from an observation SB3 never took. Verification belongs between calls to
learn(), where the environment is idle. See the loop in the rl_agent
controller.
"""

import time
from collections import defaultdict, deque

try:
    from stable_baselines3.common.callbacks import BaseCallback
except ImportError:                                         # pragma: no cover
    BaseCallback = object


# The training diagnostics worth keeping from SB3's table, with the key each
# is recorded under and how to print it. Only those present are shown, so the
# same tuple serves PPO (kl, clip, ev, ent, the losses) and DQN (loss, eps).
#
# Everything left out is either a hyperparameter -- clip_range,
# learning_rate, gamma, n_steps -- which agents.py sets and config.json
# records, or a restatement of something already on the progress line:
# ep_len_mean, ep_rew_mean, success_rate, total_timesteps, time_elapsed, fps.
TRAIN_DIAGNOSTICS = (
    ('kl', 'train/approx_kl', '{:.4f}'),
    ('clip', 'train/clip_fraction', '{:.3f}'),
    ('ev', 'train/explained_variance', '{:+.2f}'),
    ('ent', 'train/entropy_loss', '{:+.2f}'),
    ('vloss', 'train/value_loss', '{:.3f}'),
    ('loss', 'train/loss', '{:+.3f}'),
    ('eps', 'rollout/exploration_rate', '{:.3f}'),
    ('upd', 'train/n_updates', '{:.0f}'),
)


def human_time(seconds):
    """A duration read at a glance: '2h46m', '14m02s', '48s', '--'."""
    if seconds is None:
        return '--'
    if seconds != seconds or seconds < 0:               # NaN, or nonsense
        return '--'
    s = int(round(seconds))
    if s >= 3600:
        return f'{s // 3600}h{(s % 3600) // 60:02d}m'
    if s >= 60:
        return f'{s // 60}m{s % 60:02d}s'
    return f'{s}s'


def human_count(n):
    """27500 -> '27.5k'. Step counts run to six digits and the width shows."""
    n = float(n)
    if abs(n) >= 1e6:
        return f'{n / 1e6:.2f}M'
    if abs(n) >= 1e4:
        return f'{n / 1e3:.1f}k'
    return f'{n:.0f}'


def extra_step_ratio(steps, optimal):
    """(steps - optimal) / optimal, or None when the start has no optimum."""
    if not optimal:
        return None
    return (float(steps) - float(optimal)) / float(optimal)


class ExtraStepStopper(BaseCallback):
    """Stop when every start's trailing mean ESR is under `threshold`.

    Parameters
    ----------
    optimal : dict
        {start index: fewest actions}, from optimal_paths.optimal_steps. A
        start mapped to None or missing is skipped: it cannot be scored, and
        scoring it against a guess would be worse than not scoring it.
    threshold : float
        Mean extra-step ratio a start must be under. 1.0 means routes
        averaging twice the optimum: one extra action for every action
        the task needs.
    window : int
        Trailing episodes the means are taken over, across all starts.
    min_per_start : int
        Episodes a start needs inside that window before it can be judged.
        Without it a start seen twice could pass on two lucky episodes.
    max_episodes : int
        Hard cap. Episodes, not steps: it is the number of ATTEMPTS the
        agent gets, which is the quantity a learning-speed comparison is
        about, and it does not shrink as the agent improves the way a step
        budget effectively does.
    report_every : int
        Episodes between progress lines. 0 silences them.
    detail_every : int
        Episodes between per-start breakdowns, and between the training
        diagnostics. Defaults to `window`, because a mean over a trailing
        window of that length cannot say anything new more often than that.
    """

    def __init__(self, optimal, threshold=1.0, window=100, min_per_start=10,
                 max_episodes=1000, verbose=1, report_every=10,
                 detail_every=None):
        super().__init__(verbose)
        self.optimal = {int(k): v for k, v in (optimal or {}).items()}
        self.threshold = float(threshold)
        self.window = int(window)
        self.min_per_start = int(min_per_start)
        self.max_episodes = int(max_episodes)

        self.recent = deque(maxlen=self.window)     # (start_index, esr)
        self.episodes = 0
        self.scored = 0
        self.unscored = 0
        # Raised by the caller after a failed greedy check, so the next
        # stretch cannot stop again on the same window.
        self.min_episodes_next = 0
        self.verifications = []
        self.stop_reason = None
        self.stop_episode = None

        # --- progress reporting ------------------------------------------
        self.report_every = max(int(report_every), 0)
        self.detail_every = max(int(self.window if detail_every is None
                                    else detail_every), 0)
        # EVERY episode, where self.recent holds only the scorable ones.
        # These describe the run; self.recent describes the stopping rule,
        # and conflating them would quietly drop the unscorable starts out
        # of the success rate.
        self.rewards = deque(maxlen=self.window)
        self.lengths = deque(maxlen=self.window)
        self.wins = deque(maxlen=self.window)
        # When each recent episode ended, so the rate is taken over the
        # recent past rather than the whole run. Episodes shorten as the
        # policy improves -- a 200-step timeout costs three times a 63-step
        # success -- so a whole-run average reads hours pessimistic for the
        # entire second half of a run that is going well.
        self.ends = deque(maxlen=self.window)
        self.t_start = time.time()
        # Last values SB3 recorded. Read rather than printed by SB3 itself:
        # the model is built with verbose=0 so the table never reaches the
        # log, but the logger still records, and an on-policy algorithm
        # records train/* at the END of an iteration and dumps at the start
        # of the next -- so these are readable throughout the rollout in
        # between. Kept in a dict of last-seen values rather than read live
        # so that a dump landing between two steps cannot blank the line.
        self.train_last = {}
        self._announced = False

    # ------------------------------------------------------------- state

    def per_start(self):
        """{start index: (n in window, mean ESR)}."""
        acc = defaultdict(list)
        for start, esr in self.recent:
            acc[start].append(esr)
        return {s: (len(v), sum(v) / len(v)) for s, v in acc.items()}

    @property
    def worst(self):
        """The mean ESR of the start doing worst, or None if unjudgeable."""
        stats = self.per_start()
        judged = [m for _s, (n, m) in stats.items() if n >= self.min_per_start]
        return max(judged) if judged else None

    def ready(self):
        """Is there enough in the window to judge every scorable start?"""
        wanted = {s for s, o in self.optimal.items() if o}
        if not wanted:
            return False
        stats = self.per_start()
        return all(stats.get(s, (0, 0))[0] >= self.min_per_start
                   for s in wanted)

    # -------------------------------------------------------------- hook

    def _on_step(self):
        self.snapshot_training()
        for info in self.locals.get('infos', []) or []:
            ep = info.get('episode')
            if ep is None:
                continue
            self.episodes += 1
            self.rewards.append(float(ep.get('r', 0.0)))
            self.lengths.append(int(ep.get('l', 0)))
            # WebotsEnv sets is_success to terminated, so a truncation at
            # the step cap is a failure and not a missing value. Absent
            # only if the env is ever swapped for one that does not set it.
            if 'is_success' in info:
                self.wins.append(bool(info['is_success']))
            self.ends.append(time.time())

            start = info.get('start_index')
            opt = self.optimal.get(int(start)) if start is not None else None
            # A timeout has already run the full cap, so ep['l'] IS the cap
            # and no special case is needed to charge it: the penalty is
            # built into the length of a failed episode.
            esr = extra_step_ratio(ep.get('l', 0), opt)
            if esr is None:
                self.unscored += 1
            else:
                self.scored += 1
                self.recent.append((int(start), esr))

            if (len(self.recent) == self.window
                    and self.episodes >= self.min_episodes_next
                    and self.ready()
                    and self.worst is not None
                    and self.worst < self.threshold):
                self.stop_reason = 'converged'
                self.stop_episode = self.episodes
                if self.verbose:
                    print(f'\n[stop] every start under {self.threshold:+.2f} '
                          f'extra steps per optimal step, worst '
                          f'{self.worst:.2f}, after {self.episodes} episodes '
                          f'/ {self.num_timesteps} steps', flush=True)
                    self.report()
                return False

            if self.episodes >= self.max_episodes:
                self.stop_reason = 'episode_budget_exhausted'
                self.stop_episode = self.episodes
                if self.verbose:
                    w = self.worst
                    print(f'\n[stop] {self.episodes} episodes used. Worst '
                          f'start averages '
                          f'{"n/a" if w is None else f"{w:.2f}"} extra steps '
                          f'per optimal step, against a {self.threshold:g} '
                          f'bar.', flush=True)
                    self.report()
                return False

            self.tick()
        return True

    # --------------------------------------------------------- the log line

    def snapshot_training(self):
        """Keep whatever SB3 has recorded most recently.

        Defensive on every access: there is no logger under the test
        harness, and none before init_callback either.
        """
        logger = getattr(self, 'logger', None)
        values = getattr(logger, 'name_to_value', None)
        if not values:
            return
        for _label, key, _fmt in TRAIN_DIAGNOSTICS:
            if key in values:
                try:
                    self.train_last[key] = float(values[key])
                except (TypeError, ValueError):              # pragma: no cover
                    pass

    def seconds_per_episode(self):
        """The recent rate, or None before there are two episodes to time."""
        if len(self.ends) < 2:
            return None
        span = self.ends[-1] - self.ends[0]
        return span / (len(self.ends) - 1) if span > 0 else None

    def eta_seconds(self):
        """Time to EXHAUST THE EPISODE BUDGET at the recent rate.

        An upper bound in intent and not a promise: convergence ends the run
        sooner, the step backstop could, and the rate itself drifts as
        episodes shorten. It is here because the alternative -- reading
        total_timesteps against a 250,000-step backstop that normally never
        binds -- gave a number with no relation to when the run would end.
        """
        rate = self.seconds_per_episode()
        if rate is None:
            return None
        return max(self.max_episodes - self.episodes, 0) * rate

    def window_mean_esr(self):
        """Mean ESR over the window, pooled. For the TREND only.

        Pooled is the statistic the per-start rule exists to distrust (see
        the module docstring), so it never decides anything. It is on the
        line because it moves every episode and the per-start worst moves
        only when the worst start is drawn, which makes it the readable half
        of the pair.
        """
        if not self.recent:
            return None
        return sum(esr for _s, esr in self.recent) / len(self.recent)

    def worst_field(self):
        """The worst start's mean, fixed width, marked when provisional."""
        w = self.worst
        if w is None:
            return '   n/a '
        # A trailing * means not every scorable start has min_per_start
        # episodes in the window yet, so this is the worst of those that
        # can be judged and the run cannot stop on it.
        return f'{w:>+6.2f}' + ('*' if not self.ready() else ' ')

    def announce(self):
        """The key to the columns, printed once."""
        print(f'\nprogress every {self.report_every} episodes'
              + (f', per start every {self.detail_every}'
                 if self.detail_every else '') + ':', flush=True)
        print('  ep    episodes used / the budget that ends the run', flush=True)
        print(f'  ESR   extra steps per optimal step: the pooled window '
              f'mean, then the worst', flush=True)
        print(f'        start, which is the one that has to come under '
              f'{self.threshold:+.2f} to stop the run.', flush=True)
        print('        * = not every start has enough episodes in the window '
              'to be judged yet', flush=True)
        print('  succ  share of the last episodes that reached the goal; '
              'len and rew are their means', flush=True)
        print('  eta   to exhaust the episode budget at the recent rate; '
              'converging ends it sooner', flush=True)

    def tick(self):
        """One progress line, and a detail block on the slower cadence."""
        if not self.verbose or not self.report_every:
            return
        if self.detail_every and self.episodes % self.detail_every == 0:
            self.progress()
            self.report()
            self.training_line()
        elif self.episodes % self.report_every == 0:
            self.progress()

    def progress(self):
        """One fixed-width line: how far along, how good, how much longer."""
        if not self._announced:
            self._announced = True
            self.announce()

        avg = self.window_mean_esr()
        succ = (sum(self.wins) / len(self.wins)) if self.wins else None
        mlen = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0
        mrew = (sum(self.rewards) / len(self.rewards)) if self.rewards else 0
        rate = self.seconds_per_episode()
        pct = 100.0 * self.episodes / self.max_episodes if self.max_episodes \
            else 0.0
        print(
            f'ep {self.episodes:>4d}/{self.max_episodes:<4d} {pct:>3.0f}%'
            f' | ESR {"   n/a " if avg is None else f"{avg:>+6.2f} "}'
            f'worst {self.worst_field()}'
            f' | succ {"   -" if succ is None else f"{succ:>4.0%}"}'
            f' len {mlen:>3.0f} rew {mrew:>+6.2f}'
            f' | {human_count(self.num_timesteps):>6s} steps'
            f' {"    - " if rate is None else f"{rate:>5.1f}s"}/ep'
            f' {human_time(time.time() - self.t_start):>6s}'
            f' eta {human_time(self.eta_seconds()):>6s}',
            flush=True)

    def training_line(self):
        """The few SB3 diagnostics that are not hyperparameters."""
        parts = [f'{label} ' + fmt.format(self.train_last[key])
                 for label, key, fmt in TRAIN_DIAGNOSTICS
                 if key in self.train_last]
        if parts:
            print('    optimiser  ' + '  '.join(parts), flush=True)

    def report(self):
        """Per start: its mean ESR, that ratio back in steps, the verdict.

        The ratio is the rule and the step count is what it means. A start
        at ESR +1.80 from an optimum of 10 is taking 28 actions, and the
        second form is the one that says whether the policy is wandering or
        taking a slightly long way round.
        """
        for s, (n, mean) in sorted(self.per_start().items()):
            opt = self.optimal.get(s)
            steps = (f'{opt * (1 + mean):>5.0f} steps vs {opt:>3d} optimal'
                     if opt else 'no optimum')
            if n < self.min_per_start:
                verdict = f'only {n}/{self.min_per_start} in the window'
            elif mean < self.threshold:
                verdict = f'under the {self.threshold:+.2f} bar'
            else:
                verdict = f'OVER the {self.threshold:+.2f} bar'
            print(f'    start {s}: ESR {mean:>+6.2f}   {steps:<28}'
                  f'n={n:<4d}{verdict}', flush=True)

    def summary(self):
        stats = {str(s): dict(episodes=n, mean_esr=round(m, 4))
                 for s, (n, m) in sorted(self.per_start().items())}
        return dict(
            stop_reason=self.stop_reason or 'step_ceiling_reached',
            episodes=self.episodes,
            scored_episodes=self.scored,
            unscored_episodes=self.unscored,
            window=self.window,
            threshold=self.threshold,
            min_per_start=self.min_per_start,
            max_episodes=self.max_episodes,
            worst_mean_esr=self.worst,
            per_start=stats,
            optimal_steps={str(k): v for k, v in self.optimal.items()},
            # Every time training looked converged and the caller checked
            # the greedy policy. A long list means the policy kept
            # oscillating, which is worth knowing when reading the curve.
            verifications=self.verifications,
        )
