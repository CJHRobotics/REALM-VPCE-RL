"""Turn a run's Monitor CSV into the figure that answers "did it learn?".

SB3's Monitor writes one row per episode: reward, length, elapsed time, and
whatever info keys were requested -- here `is_success`. That file is the
measurement this whole pipeline exists to produce, so this module is
deliberately independent of it being complete: a run killed by the walltime
leaves a truncated CSV, and plotting it should work anyway.

What to read off the figure:

  reward rising and flattening       learning, then converged
  success rate rising to near 1      the task is actually being solved,
                                     which reward alone can hide when a
                                     step penalty dominates
  episode length falling             paths getting shorter, the clearest
                                     sign of a policy rather than luck
  flat everything                    with sparse reward, usually means the
                                     goal was never found -- look at whether
                                     exploration ran long enough before
                                     concluding the representation is at fault

Steps-to-threshold is printed rather than only drawn, because it is the
quantity the experiment compares across representations and eyeballing a
curve is not a measurement.
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_monitor(path):
    """Read an SB3 Monitor CSV, tolerating a run that was cut short."""
    import pandas as pd
    # Monitor's first line is a '#' JSON header; the last line of a killed
    # run can be half-written, which skipping bad lines handles.
    df = pd.read_csv(path, skiprows=1, on_bad_lines='skip')
    if 'r' not in df.columns:
        raise ValueError(f'{path} has no reward column; is it a Monitor CSV?')
    df = df.dropna(subset=['r', 'l']).reset_index(drop=True)
    df['episode'] = np.arange(len(df))
    df['cum_steps'] = df['l'].cumsum()
    return df


def _roll(x, window):
    s = max(1, min(int(window), max(1, len(x) // 5)))
    return np.convolve(np.asarray(x, dtype=float), np.ones(s) / s, mode='valid'), s


def episodes_to_threshold(df, threshold=0.8, window=100, sustained=True):
    """Episodes before the rolling success rate reaches `threshold`.

    The companion to steps_to_threshold, and now the one that gets plotted.
    That function's docstring argues for steps, on the grounds that episodes
    vary in length so a run that solves the task has shorter ones. True, and
    it is why both are kept in the summary -- but the run is BUDGETED in
    episodes and STOPPED on a rule counted in episodes, so an x axis in
    steps measures the curve against a unit nothing else in the experiment
    uses. "Converged after 420 episodes" is also the sentence a paper wants
    to be able to write.
    """
    idx = _threshold_index(df, threshold, window, sustained)
    return None if idx is None else int(min(idx + min(window, len(df)) - 1,
                                            len(df) - 1))


def _threshold_index(df, threshold, window, sustained):
    """Rolling index where the success rate first reaches `threshold`."""
    if 'is_success' not in df.columns or not len(df):
        return None
    roll, w = _roll(df['is_success'].astype(float), window)
    if not len(roll):
        return None
    hits = np.flatnonzero(roll >= threshold)
    if not len(hits):
        return None
    if not sustained:
        return int(hits[0])
    for i in hits:
        if (roll[i:] >= threshold).all():
            return int(i)
    return None


def steps_to_threshold(df, threshold=0.8, window=100, sustained=True):
    """Environment steps before the rolling success rate reaches `threshold`.

    Reported in STEPS rather than episodes, because episodes vary in length
    and a run that solves the task has shorter ones -- counting episodes
    would flatter the very runs that learned.

    `sustained` is the important argument, and it defaults on. With it, the
    answer is the first point after which success NEVER AGAIN drops below
    the threshold. Without it, the answer is the first crossing, and that
    number is not a measure of learning.

    The reason is epsilon. Early in training epsilon is near 1, and in an
    arena where a random walk stumbles into the goal reasonably often, the
    rolling success rate can cross a high threshold on luck alone -- then
    collapse as epsilon anneals and the half-trained policy takes over, and
    recover only once the policy is genuinely good. A first-crossing measure
    reads the luck and ignores the learning. It is also biased
    inconsistently across conditions, because how often a random walk
    succeeds depends on the arena, not on the representation being tested,
    so it would corrupt the comparison this experiment exists to make.

    Observed directly on a proof-of-concept run: first crossing at 2,805
    steps, collapse to 17% success at 9,000, sustained 80% only at ~12,500.

    Returns None when the threshold is never reached, or never held.
    """
    if 'is_success' not in df.columns or not len(df):
        return None
    roll, w = _roll(df['is_success'].astype(float), window)
    if not len(roll):
        return None

    def at(i):
        """Cumulative steps at the episode that completed rolling index i."""
        return int(df['cum_steps'].iloc[min(i + w - 1, len(df) - 1)])

    if not sustained:
        hit = np.flatnonzero(roll >= threshold)
        return at(hit[0]) if len(hit) else None

    # The first index from which every later window also clears the bar.
    # Walking backwards finds it in one pass: the answer is one past the
    # last point that failed.
    below = np.flatnonzero(roll < threshold)
    if not len(below):
        return at(0)                       # cleared from the very first window
    first_ok = below[-1] + 1
    if first_ok >= len(roll):
        return None                        # never held to the end of the run
    return at(first_ok)


def extra_step_ratios(df, optimal):
    """Per-episode (length - optimal) / optimal, using each episode's start.

    Needs `start_index`, which Monitor carries only for runs recorded after
    the stopping rule changed. Older monitor files have no way to say which
    start an episode began from, and an episode that cannot say that cannot
    be scored -- those return None rather than a guess.
    """
    if not optimal or 'start_index' not in df.columns:
        return None
    opt = df['start_index'].map(lambda k: optimal.get(str(int(k)),
                                                      optimal.get(int(k))))
    opt = opt.astype(float)
    if opt.isna().all():
        return None
    return (df['l'].astype(float) - opt) / opt


def _optimal_beside(monitor_csv):
    """The run's own optimal_steps, from the config.json next to it."""
    cfg = os.path.join(os.path.dirname(monitor_csv), 'config.json')
    try:
        with open(cfg) as f:
            return json.load(f).get('optimal_steps') or None
    except Exception:                                       # noqa: BLE001
        return None


def plot(monitor_csv, out_path, title='', window=100, threshold=0.8,
         optimal=None, esr_threshold=None):
    """Three panels against EPISODES. Returns (path, summary dict).

    Episodes, not environment steps. The run is budgeted in episodes and
    stopped by a rule counted in episodes, so a curve drawn against steps is
    measured in a unit nothing else in the experiment uses. Both numbers
    stay in the summary.

    The third panel is the extra-step ratio when the run's optima are known
    -- read from the config.json beside the monitor file if not passed --
    because that is what the run was actually stopped on. It falls back to
    the success rate for older runs, which is all they can support.
    """
    df = load_monitor(monitor_csv)
    if not len(df):
        return None, {'episodes': 0}

    optimal = optimal or _optimal_beside(monitor_csv)
    esr = extra_step_ratios(df, optimal)
    has_success = 'is_success' in df.columns
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

    series = [('r', 'episode reward', '#1f77b4'),
              ('l', 'episode length (steps)', '#ff7f0e')]
    third = None
    if esr is not None:
        third = ('extra steps per optimal step', '#2ca02c', esr)
    elif has_success:
        third = ('success rate', '#2ca02c', df['is_success'].astype(float))

    for ax, item in zip(axes, series):
        col, label, colour = item
        y = df[col].astype(float)
        ax.plot(df['episode'], y, lw=0.6, alpha=0.25, color=colour)
        roll, w = _roll(y, window)
        ax.plot(df['episode'].iloc[w - 1:], roll, lw=1.8, color=colour,
                label=f'rolling mean ({w})')
        ax.set_xlabel('episodes')
        ax.set_ylabel(label)
        ax.legend(fontsize=8, loc='best')
        ax.grid(alpha=0.25)

    summary = {
        'episodes': int(len(df)),
        'total_steps': int(df['cum_steps'].iloc[-1]),
        'reward_first_10pct': float(df['r'].iloc[:max(1, len(df) // 10)].mean()),
        'reward_last_10pct': float(df['r'].iloc[-max(1, len(df) // 10):].mean()),
        'length_last_10pct': float(df['l'].iloc[-max(1, len(df) // 10):].mean()),
    }

    if third is not None:
        label, colour, y = third
        ax = axes[2]
        ax.plot(df['episode'], y, lw=0.6, alpha=0.25, color=colour)
        roll, w = _roll(y, window)
        ax.plot(df['episode'].iloc[w - 1:], roll, lw=1.8, color=colour,
                label=f'rolling mean ({w})')
        ax.set_xlabel('episodes')
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc='best')

    if esr is not None:
        tail = esr.iloc[-max(1, len(df) // 10):]
        summary['esr_last_10pct'] = float(tail.mean())
        bar = esr_threshold if esr_threshold is not None else 1.0
        summary['esr_threshold'] = float(bar)
        axes[2].axhline(bar, ls=':', lw=1, color='grey')
        roll, w = _roll(esr, window)
        under = np.flatnonzero(roll < bar)
        if len(under):
            ep = int(min(under[0] + w - 1, len(df) - 1))
            summary['episodes_to_esr'] = ep
            axes[2].axvline(ep, ls='--', lw=1.4, color='black')
            axes[2].set_title(f'under {bar:g} extra steps per optimal step '
                              f'at episode {ep:,}', fontsize=9)
        else:
            summary['episodes_to_esr'] = None
            axes[2].set_title(f'never held under {bar:g} extra steps per '
                              f'optimal step', fontsize=10)
    elif has_success:
        tail = df['is_success'].astype(float).iloc[-max(1, len(df) // 10):]
        summary['success_last_10pct'] = float(tail.mean())
        ept = episodes_to_threshold(df, threshold=threshold, window=window)
        first = episodes_to_threshold(df, threshold=threshold, window=window,
                                      sustained=False)
        summary['episodes_to_threshold'] = ept
        summary['steps_to_threshold'] = steps_to_threshold(
            df, threshold=threshold, window=window)
        summary['threshold'] = threshold
        axes[2].axhline(threshold, ls=':', lw=1, color='grey')
        if first is not None:
            axes[2].axvline(first, ls=':', lw=1, color='tab:red')
        if ept is not None:
            axes[2].axvline(ept, ls='--', lw=1.4, color='black')
            axes[2].set_title(f'{threshold:.0%} sustained at episode {ept:,}'
                              + (f' (first touched {first:,})'
                                 if first is not None and first < ept else ''),
                              fontsize=9)
        else:
            axes[2].set_title(f'never held {threshold:.0%} to the end',
                              fontsize=10)

    if title:
        fig.suptitle(title, y=1.04, fontsize=12)
    fig.tight_layout()
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return out_path, summary


def summarise(summary):
    """The summary as lines for a log or an email body."""
    if not summary.get('episodes'):
        return ['no episodes recorded -- the run produced nothing to plot']
    lines = [f'  episodes      : {summary["episodes"]}',
             f'  total steps   : {summary["total_steps"]:,}',
             f'  reward        : {summary["reward_first_10pct"]:+.3f} '
             f'-> {summary["reward_last_10pct"]:+.3f}  (first/last 10%)',
             f'  episode length: {summary["length_last_10pct"]:.1f} '
             f'steps at the end']
    if 'success_last_10pct' in summary:
        lines.append(f'  success rate  : {summary["success_last_10pct"]:.0%} '
                     f'over the last 10% of episodes')
        sct = summary.get('steps_to_threshold')
        first = summary.get('steps_first_crossing')
        lines.append(f'  steps to {summary["threshold"]:.0%}  : '
                     + (f'{sct:,} (sustained)' if sct is not None
                        else 'never held to the end'))
        if first is not None and sct is not None and first < sct:
            lines.append(f'  first touched : {first:,} -- the gap is '
                         f'exploration luck, not learning')
    return lines
