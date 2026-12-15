"""How the place-cell population answers, against how much open floor there is.

Five panels over the states of one mask-probe run, all against the same x
axis: clearance, the distance from the robot to the nearest obstacle
surface or to the perimeter, whichever is closer. That is
`barrier_distance` in mask_run_figure.py.

    python analysis/active_vs_clearance.py --run circ_lm10_r10_o10_tex_ppo_s0_vgl

Two observations, each on its own row.

ROW ONE: AS THE FLOOR OPENS UP, MORE CELLS ARE ACTIVE. A cell counts as
active when its response is at or above --threshold of the largest response
in that state, half by default. The count rises with clearance, Spearman
+0.75 and +0.73 on the two circ_lm10_r10_o10 runs.

What changes is the shape of the population, not the number of cells that
have something to say. Panel B carries the peak the count is measured
against, and it falls as the count rises: -0.77 and -0.78 against
clearance, and -0.89 and -0.94 against the count itself. Near an obstacle
one cell answers strongly and the rest do not; out in the open no cell
answers strongly and many answer moderately. The median peak is 0.0206 and
0.0324 within 1 m of something against 0.0075 and 0.0073 beyond 2 m, a fall
of 2.7 and 4.4 times, where a flat code would give 1/1793 = 5.6e-4.

C IS A CONFOUND, drawn because it is there. This arena pair is open to the
south and cluttered to the north by design, so clearance is partly a
restatement of position: it ranks -0.69 and -0.63 against northing, and
every high-clearance state is in the southern half. Regressing position out
of both ranks leaves +0.58 and +0.57, and the relationship holds inside
each half alone: +0.61 and +0.92 in the south, +0.49 and +0.43 in the
north, where clearance never exceeds 2.6 m. Clearance predicts the count
beyond what position alone predicts. It cannot be separated from clutter in
an arena built to put the two together.

ROW TWO: THE CELLS DOING THE ANSWERING ARE LARGER WHERE THE FLOOR IS OPEN.
Size is area_env_m2, the floor area a cell answers over above half its own
peak. Radius was the first choice and is the worse one, since the quantity
spans two orders of magnitude and a square root flattens it.

D measures it over the active set and over the single strongest cell, which
is an argmax and so has no threshold in it. The set median roughly doubles,
0.72 to 1.41 m^2 and 0.87 to 1.59 m^2 across clearance quintiles, ranking
+0.74 and +0.69, +0.61 and +0.51 with position regressed out.

E ASKS THE SAME QUESTION OF THE PERTURBATION DATA and is the weaker result
of the two. Of the cells the minimal mask selected at a state, it takes the
one whose deletion alone costs the policy the most probability on its own
chosen action, and plots that cell's area. The relationship is positive,
+0.45 and +0.50, +0.27 and +0.35 with position regressed out, but the
binned medians are not monotone: both runs peak in the fourth quintile and
fall back in the fifth. Treat it as a direction, not a rate.

SOLO IMPORTANCE, NOT THE OPTIMISER'S RANK. mask_cells.csv carries a rank
from the deletion weights, and Report 02 shows those weights come out
saturated, so the order within the selected group is numerical noise. E
therefore recomputes the drop in P(chosen action) for each selected cell
deleted on its own, which is the same quantity panel C of a state figure
shades by, and takes the argmax of that. This costs one forward pass per
selected cell per state, a few thousand in all, and needs the trained
policy.
"""

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))

import matplotlib                                            # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                              # noqa: E402
import pandas as pd                                          # noqa: E402

from mask_run_figure import barrier_distance, START_COLOURS  # noqa: E402
from mask_state_figure import solo_importance                # noqa: E402
from realm_tools.place_cell_lib.field_bank import per_cell    # noqa: E402
from realm_tools.place_cell_lib.field_plots import draw_env   # noqa: E402
from realm_tools.rl_lib.mask_saliency import reference_vector  # noqa: E402
from realm_tools.rl_lib.path_plots import (                  # noqa: E402
    env_from_xml, goal_from_xml)
from realm_tools.simulation_lib.arena_paths import arena_xml  # noqa: E402

SIZE_COL = 'area_env_m2'
SIZE_LABEL = 'field area  (m$^2$)'


def load(run):
    """Positions, responses, the bank and the arena, for one probe run."""
    probe = f'{REPO}/data/vpce/mask_probe/{run}'
    with open(f'{probe}/config.json') as fh:
        cfg = json.load(fh)
    z = np.load(f'{probe}/observations.npz')
    path = arena_xml(cfg['arena'], REPO)
    root = ET.parse(path if os.path.isabs(path)
                    else os.path.join(REPO, path)).getroot()
    # One row per cell and indexed by cell_index, not by row position: the
    # bank carries a row per lobe, and a positional join silently pairs
    # every multifield cell's second lobe with the wrong cell. Same fix as
    # commit 8918a04 in the probe.
    bank = per_cell(pd.read_csv(os.path.join(REPO, cfg['bank'])))
    bank = bank.set_index('cell_index').sort_index()
    if len(bank) != z['observations'].shape[1]:
        raise SystemExit(
            f'bank has {len(bank)} cells but the observations are '
            f'{z["observations"].shape[1]} wide.\n'
            f'  bank: {cfg["bank"]}\n'
            f'  The two come from different fits; pull the matching bank.')
    return cfg, z, root, bank, probe


def top_impact(run, probe, cfg, z, size):
    """Per state, the area and scale of the cell that matters most.

    Most impactful means the largest drop in the probability of the action
    the policy actually took, when that cell alone is deleted and the code
    renormalized. Not the optimizer's rank: those weights saturate, so
    their order inside the selected group carries no information.

    Returns (state indices kept, area, importance, set sizes). States with
    no selected cells are dropped rather than filled.

    The cell's scale is deliberately NOT returned. Scale and field area are
    the same quantity at two granularities, ranking +0.74 and +0.75 against
    each other in these banks, so coloring an area axis by scale draws the
    y value twice and leaves the importance itself nowhere on the panel.
    """
    import torch
    from stable_baselines3 import DQN, PPO

    model_path = f'{REPO}/data/vpce/rl_runs/{run}/model.zip'
    if not os.path.exists(model_path):
        raise SystemExit(
            f'no policy at {model_path}\n'
            f'  Panel E recomputes per-cell importance and needs it. '
            f'Pull the run directory, or pass --no-impact.')
    cells = pd.read_csv(f'{probe}/mask_cells.csv')
    steps = pd.read_csv(f'{probe}/mask_steps.csv')
    model = {'DQN': DQN, 'PPO': PPO}[cfg['algo']].load(
        model_path, device='cpu',
        custom_objects={'lr_schedule': lambda _: 0.0,
                        'clip_range': lambda _: 0.0})

    chosen = {(int(r.start), int(r.step)): int(r.action)
              for r in steps.itertuples()}
    selected = {k: g['cell_index'].to_numpy(dtype=int)
                for k, g in cells.groupby(['start', 'step'])}

    obs, st, sp = z['observations'], z['start'], z['step']
    keep, area, importance, n_sel = [], [], [], []
    for i in range(len(obs)):
        key = (int(st[i]), int(sp[i]))
        idx = selected.get(key)
        if idx is None or not len(idx):
            continue
        x = torch.as_tensor(obs[i:i + 1], dtype=torch.float32)
        ref = reference_vector(x, cfg.get('mask_reference', 'uniform'))
        solo = solo_importance(model, x, ref, idx, chosen[key])
        j = int(np.argmax(solo))
        keep.append(i)
        area.append(float(size[int(idx[j])]))
        importance.append(float(solo[j]))
        n_sel.append(len(idx))
    return (np.asarray(keep, dtype=int), np.asarray(area),
            np.asarray(importance), np.asarray(n_sel))


def _rank(a):
    return np.argsort(np.argsort(a)).astype(float)


def partial_rho(a, b, ctrl):
    """Spearman of a and b with `ctrl` regressed out of both, on ranks.

    Clearance is not independent of where the robot is: this arena is open
    to the south and cluttered to the north, so a raw correlation cannot
    tell the two apart. Taking position out of both sides says how much of
    the relationship is left once that is accounted for.
    """
    A, B = _rank(a), _rank(b)
    C = np.column_stack([_rank(c) for c in ctrl] + [np.ones(len(a))])
    ra = A - C @ np.linalg.lstsq(C, A, rcond=None)[0]
    rb = B - C @ np.linalg.lstsq(C, B, rcond=None)[0]
    return float(np.corrcoef(ra, rb)[0, 1])


def rho(a, b):
    try:
        from scipy.stats import spearmanr
        return float(spearmanr(a, b)[0])
    except ImportError:                      # rank by hand, same number
        return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


def binned(x, y, nbins):
    """Median of y over nbins equal-count bins of x, and the bin centers.

    Equal-count rather than equal-width: clearance is right-skewed here,
    with most states inside 1.5 m and a thin tail to 4.7 m, so equal-width
    bins put three quarters of the data in the first two and leave the last
    ones carrying one state each.
    """
    e = np.quantile(x, np.linspace(0, 1, nbins + 1))
    e[-1] += 1e-9
    mid, med = [], []
    for lo, hi in zip(e[:-1], e[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum():
            mid.append(float(np.median(x[m])))
            med.append(float(np.median(y[m])))
    return mid, med


def by_start(ax, d, v, start, nbins, label_median=True):
    for s in np.unique(start):
        m = start == s
        ax.scatter(d[m], v[m], s=20, alpha=0.6, edgecolors='none',
                   color=START_COLOURS[int(s) % len(START_COLOURS)],
                   label=f'start {int(s)} ({int(m.sum())})')
    ax.plot(*binned(d, v, nbins), '-o', color='black', lw=1.8, ms=5,
            zorder=6,
            label=f'median, {nbins} equal-count bins' if label_median else None)


def frame(ax, ylabel):
    ax.set_xlabel('clearance to nearest obstacle or wall  (m)', fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25, lw=0.6)


def log_area_ticks(ax, lo, hi):
    """Plain numbers on a log area axis; 10^0 is a poor label for m^2."""
    ticks = [t for t in (0.2, 0.5, 1, 2, 5, 10, 20)
             if lo / 1.6 <= t <= hi * 1.6]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f'{t:g}' for t in ticks])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='mask_probe run tag')
    ap.add_argument('--threshold', type=float, default=0.50,
                    help='a cell is active at or above this fraction of the '
                         "state's peak response (default 0.50)")
    ap.add_argument('--nbins', type=int, default=5)
    ap.add_argument('--no-impact', action='store_true',
                    help='skip panel E, which needs the trained policy')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    cfg, z, root, bank, probe = load(args.run)
    obs, x, y = z['observations'], z['robot_x'], z['robot_y']
    start = z['start']

    d = barrier_distance(x, y, root)
    active = [np.where(o >= args.threshold * o.max())[0] for o in obs]
    n = np.array([len(a) for a in active], float)
    peak = obs.max(axis=1)
    winner = obs.argmax(axis=1)

    size = bank[SIZE_COL].to_numpy(dtype=float)
    scale_of = bank['scale'].to_numpy(dtype=int)
    med_size = np.array([np.median(size[a]) for a in active])
    win_size = size[winner]

    rho_n, rho_p = rho(d, n), rho(d, peak)
    rho_np, rho_dy = rho(peak, n), rho(d, y)
    rho_s, rho_w = rho(d, med_size), rho(d, win_size)
    rho_part = partial_rho(d, n, [x, y])
    rho_spart = partial_rho(d, med_size, [x, y])

    imp = None
    if not args.no_impact:
        keep, imp_area, imp_drop, n_sel = top_impact(
            args.run, probe, cfg, z, size)
        imp = dict(keep=keep, area=imp_area, drop=imp_drop, n_sel=n_sel,
                   rho=rho(d[keep], imp_area),
                   rho_drop=rho(d[keep], imp_drop),
                   part=partial_rho(d[keep], imp_area, [x[keep], y[keep]]))

    # Three over two. The top row is the count and what it is counted
    # against, the bottom row is size, and the two rows are different
    # observations rather than one argument in six parts.
    fig = plt.figure(figsize=(14.2, 8.8))
    gs = fig.add_gridspec(2, 6, hspace=0.34, wspace=0.62)
    axA = fig.add_subplot(gs[0, 0:2])
    axB = fig.add_subplot(gs[0, 2:4])
    axC = fig.add_subplot(gs[0, 4:6])
    axD = fig.add_subplot(gs[1, 0:3])
    axE = fig.add_subplot(gs[1, 3:6])

    # ------------------------------------------------------------- A
    by_start(axA, d, n, start, args.nbins)
    frame(axA, f'cells at or above {args.threshold:.0%} of the peak')
    axA.set_title(f'A   more open floor, more active cells   '
                  f'(Spearman {rho_n:+.2f})', fontsize=10)
    axA.legend(fontsize=7, frameon=False, loc='upper left')

    # ------------------------------------------------------------- B
    by_start(axB, d, peak, start, args.nbins)
    frame(axB, 'largest response in the state')
    axB.set_title(f'B   one cell answering strongly becomes many\n'
                  f'answering moderately   (Spearman {rho_p:+.2f})',
                  fontsize=10)

    # ------------------------------------------------------------- C
    env = env_from_xml(root, fallback_xy=np.stack([x, y], axis=1))
    draw_env(axC, env, root)
    axC.add_patch(plt.Circle(goal_from_xml(root), 0.8, facecolor='gold',
                             edgecolor='black', lw=1.0, alpha=0.7, zorder=5))
    sc = axC.scatter(x, y, c=n, s=26, cmap='viridis', zorder=8,
                     edgecolors='0.25', linewidths=0.3)
    cb = fig.colorbar(sc, ax=axC, fraction=0.044, pad=0.03)
    cb.set_label('active cells', fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    axC.set_title(f'C   the open floor is all in the south\n'
                  f'(clearance vs northing {rho_dy:+.2f})', fontsize=10)
    axC.set_xticks([]); axC.set_yticks([])

    # ------------------------------------------------------------- D
    by_start(axD, d, med_size, start, args.nbins)
    axD.scatter(d, win_size, s=14, alpha=0.5, color='0.35', marker='^',
                edgecolors='none', zorder=4, label='the strongest cell')
    axD.plot(*binned(d, win_size, args.nbins), '--^', color='0.25', lw=1.4,
             ms=4, zorder=5)
    frame(axD, SIZE_LABEL)
    axD.set_yscale('log')
    log_area_ticks(axD, min(med_size.min(), win_size.min()),
                   max(med_size.max(), win_size.max()))
    axD.set_title(f'D   and the active cells are larger   '
                  f'(Spearman {rho_s:+.2f}, strongest {rho_w:+.2f})',
                  fontsize=10)
    axD.legend(fontsize=7, frameon=False, loc='upper left', ncol=2)

    # ------------------------------------------------------------- E
    if imp is None:
        axE.axis('off')
        axE.text(0.5, 0.5, 'panel E skipped (--no-impact)', ha='center',
                 va='center', fontsize=10, color='0.45')
    else:
        dk = d[imp['keep']]
        # Color is the importance itself, which is the only quantity on
        # this panel that appears nowhere else. Log, because it spans a
        # factor of 100 across states and a linear ramp puts four fifths
        # of them in the bottom color.
        pts = axE.scatter(dk, imp['area'], c=imp['drop'], s=30,
                          cmap='plasma_r',
                          norm=matplotlib.colors.LogNorm(
                              vmin=max(imp['drop'].min(), 1e-5),
                              vmax=imp['drop'].max()),
                          edgecolors='0.3', linewidths=0.3, zorder=4)
        axE.plot(*binned(dk, imp['area'], args.nbins), '-o', color='black',
                 lw=1.8, ms=5, zorder=6,
                 label=f'median, {args.nbins} equal-count bins')
        cb = fig.colorbar(pts, ax=axE, fraction=0.044, pad=0.03)
        cb.set_label('drop in P(action) if that cell alone is removed',
                     fontsize=8)
        cb.ax.tick_params(labelsize=7.5)
        frame(axE, SIZE_LABEL)
        axE.set_yscale('log')
        log_area_ticks(axE, imp['area'].min(), imp['area'].max())
        axE.set_title(f'E   the cell the policy leans on most: larger in '
                      f'the open,\nand it matters less there   '
                      f'(area {imp["rho"]:+.2f}, '
                      f'drop {imp["rho_drop"]:+.2f})', fontsize=10)
        axE.legend(fontsize=7, frameon=False, loc='upper left')

    head = (f'{args.run}  —  {len(n)} states   ·   clearance '
            f'{d.min():.2f}–{d.max():.2f} m   ·   active '
            f'{int(n.min())}–{int(n.max())} cells\n'
            f'peak vs active {rho_np:+.2f}   ·   with position regressed '
            f'out: count {rho_part:+.2f}, active area {rho_spart:+.2f}')
    if imp is not None:
        head += f', most impactful area {imp["part"]:+.2f}'
    fig.suptitle(head, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.935))

    out = args.out or (f'{probe}/active_vs_clearance.png')
    fig.savefig(out, dpi=150)

    print(f'{args.run}: {len(n)} states, {cfg["arena"]}')
    print(f'  clearance  {d.min():.2f} / {np.median(d):.2f} / {d.max():.2f} m'
          f'   (min / median / max)')
    print(f'  active     {int(n.min())} / {int(np.median(n))} / {int(n.max())}'
          f'     cells at {args.threshold:.0%}')
    print(f'  count      vs clearance {rho_n:+.3f} ({rho_part:+.3f} partial)'
          f'; vs peak {rho_np:+.3f}')
    print(f'  peak       vs clearance {rho_p:+.3f}; median '
          f'{np.median(peak[d < 1]):.4f} within 1 m, '
          f'{np.median(peak[d > 2]):.4f} beyond 2 m, uniform '
          f'{1 / obs.shape[1]:.2e}')
    print(f'  confound   clearance vs northing {rho_dy:+.3f}')
    print(f'  area       active set vs clearance {rho_s:+.3f} '
          f'({rho_spart:+.3f} partial); strongest cell {rho_w:+.3f}')
    if imp is not None:
        print(f'  impact     most impactful cell, median selected set '
              f'{int(np.median(imp["n_sel"]))}')
        print(f'             area vs clearance {imp["rho"]:+.3f} '
              f'({imp["part"]:+.3f} partial)')
        print(f'             its importance {imp["drop"].min():.5f} / '
              f'{np.median(imp["drop"]):.5f} / {imp["drop"].max():.5f}, '
              f'vs clearance {imp["rho_drop"]:+.3f}')
        e = np.quantile(d[imp['keep']], np.linspace(0, 1, args.nbins + 1))
        e[-1] += 1e-9
        dk = d[imp['keep']]
        for lo, hi in zip(e[:-1], e[1:]):
            m = (dk >= lo) & (dk < hi)
            print(f'               {lo:4.2f}-{hi:4.2f} m  n={int(m.sum()):3d}'
                  f'  area {np.median(imp["area"][m]):6.3f} m2'
                  f'  drop {np.median(imp["drop"][m]):.5f}')
    print(f'  -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
