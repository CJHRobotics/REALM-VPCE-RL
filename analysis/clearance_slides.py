"""Slide-sized assets from the clearance analysis: one plot per metric.

active_vs_clearance.py draws five panels on one canvas, which is right for
a report and wrong for a projector. This writes the same measurements one
to a file, at a font size that survives being shown across a room, plus
the LaTeX table that replaces the fifth panel and two example frames from
the rendered videos.

    python analysis/clearance_slides.py --run circ_lm10_r10_o10_tex_ppo_s0_vgl

It imports the measurement code from active_vs_clearance rather than
repeating it, so the deck and the report cannot drift apart. Outputs land
in analysis/figures/slides/<run>_*.png and _impact_table.tex.

THE FIFTH PANEL BECOMES A TABLE. As a scatter it carries two quantities
against clearance, the field area of the most impactful cell and the drop
that cell accounts for, with the second encoded as color. That reads as
one cloud. The same numbers as five rows of medians say the thing the
panel was for: going outward, the field the policy leans on gets larger
and is worth less.
"""

import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))

import matplotlib                                            # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                              # noqa: E402

from active_vs_clearance import (                            # noqa: E402
    SIZE_COL, binned, load, log_area_ticks, rho, top_impact)
from mask_run_figure import barrier_distance, START_COLOURS  # noqa: E402
from realm_tools.place_cell_lib.field_plots import draw_env   # noqa: E402
from realm_tools.rl_lib.path_plots import (                  # noqa: E402
    env_from_xml, goal_from_xml)

# Bigger than the report's. A slide is read at 3 m, a report at 40 cm.
plt.rcParams.update({'font.size': 13, 'axes.titlesize': 15,
                     'axes.labelsize': 13, 'xtick.labelsize': 12,
                     'ytick.labelsize': 12, 'legend.fontsize': 11})

XLABEL = 'clearance to nearest obstacle or wall  (m)'
COUNT_LABEL = 'active cell count'


def panel(out, draw, figsize=(9.2, 4.0)):
    fig, ax = plt.subplots(figsize=figsize)
    draw(fig, ax)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f'  -> {out}')


def by_start(ax, d, v, start, nbins):
    for s in np.unique(start):
        m = start == s
        ax.scatter(d[m], v[m], s=34, alpha=0.65, edgecolors='none',
                   color=START_COLOURS[int(s) % len(START_COLOURS)],
                   label=f'start {int(s)}')
    ax.plot(*binned(d, v, nbins), '-o', color='black', lw=2.2, ms=7,
            zorder=6, label='median, 5 bins')
    ax.set_xlabel(XLABEL)
    ax.grid(alpha=0.25, lw=0.6)


def frame_for(probe, steps, start, step):
    """The rendered frame file for one (start, step), or None.

    mask_state_figure writes frames/s<start>/<k>.png with k counting from
    one WITHIN that start, not the step number, so the index has to be
    looked up rather than formatted from `step`.
    """
    sub = steps[steps['start'] == start].reset_index(drop=True)
    hit = sub.index[sub['step'] == step]
    if not len(hit):
        return None
    path = f'{probe}/frames/s{int(start)}/{int(hit[0]) + 1:04d}.png'
    return path if os.path.exists(path) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.
                                 RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True)
    ap.add_argument('--threshold', type=float, default=0.50)
    ap.add_argument('--nbins', type=int, default=5)
    ap.add_argument('--out-dir',
                    default=os.path.join(REPO, 'analysis/figures/slides'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, args.run)

    cfg, z, root, bank, probe = load(args.run)
    obs, x, y, start = (z['observations'], z['robot_x'], z['robot_y'],
                        z['start'])
    st, sp = z['start'], z['step']
    d = barrier_distance(x, y, root)
    active = [np.where(o >= args.threshold * o.max())[0] for o in obs]
    n = np.array([len(a) for a in active], float)
    peak = obs.max(axis=1)
    winner = obs.argmax(axis=1)
    size = bank[SIZE_COL].to_numpy(dtype=float)
    med_size = np.array([np.median(size[a]) for a in active])
    win_size = size[winner]

    keep, imp_area, imp_drop, n_sel = top_impact(args.run, probe, cfg, z,
                                                 size)
    dk = d[keep]

    print(f'{args.run}: {len(n)} states')

    # ----------------------------------------------------- A, the count
    r = rho(d, n)
    panel(f'{stem}_count.png', lambda f, ax: (
        by_start(ax, d, n, start, args.nbins),
        ax.set_ylabel(COUNT_LABEL),
        ax.set_title(f'More open floor, more active cells  '
                     f'(Spearman {r:+.2f})'),
        ax.legend(frameon=False, loc='upper left', ncol=2)))

    # ------------------------------------------------------ B, the peak
    rp = rho(d, peak)
    panel(f'{stem}_peak.png', lambda f, ax: (
        by_start(ax, d, peak, start, args.nbins),
        ax.set_ylabel('largest response in the state'),
        ax.set_title(f'One strong answer becomes many moderate ones  '
                     f'({rp:+.2f})')))

    # ------------------------------------------------------- C, the map
    env = env_from_xml(root, fallback_xy=np.stack([x, y], axis=1))

    def draw_map(fig, ax):
        draw_env(ax, env, root)
        ax.add_patch(plt.Circle(goal_from_xml(root), 0.8, facecolor='gold',
                                edgecolor='black', lw=1.0, alpha=0.7,
                                zorder=5))
        sc = ax.scatter(x, y, c=n, s=40, cmap='viridis', zorder=8,
                        edgecolors='0.25', linewidths=0.3)
        cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
        cb.set_label(COUNT_LABEL)
        ax.set_title(f'{len(n)} states over four rollouts, '
                     f'by active cell count')
        ax.set_xticks([]); ax.set_yticks([])

    panel(f'{stem}_map.png', draw_map, figsize=(8.0, 5.2))

    # ------------------------------------------------ D, the field size
    rs, rw = rho(d, med_size), rho(d, win_size)

    def draw_size(fig, ax):
        by_start(ax, d, med_size, start, args.nbins)
        ax.scatter(d, win_size, s=24, alpha=0.5, color='0.35', marker='^',
                   edgecolors='none', zorder=4, label='strongest cell')
        ax.plot(*binned(d, win_size, args.nbins), '--^', color='0.25',
                lw=1.8, ms=5, zorder=5)
        ax.set_yscale('log')
        log_area_ticks(ax, min(med_size.min(), win_size.min()),
                       max(med_size.max(), win_size.max()))
        ax.set_ylabel('field area  (m$^2$)')
        ax.set_title(f'The active cells are larger in the open  '
                     f'({rs:+.2f})')
        ax.legend(frameon=False, loc='upper left', ncol=2)

    panel(f'{stem}_area.png', draw_size)

    # ----------------------------- E, the most impactful cell, as a table
    ri, rd = rho(dk, imp_area), rho(dk, imp_drop)
    e = np.quantile(dk, np.linspace(0, 1, args.nbins + 1))
    e[-1] += 1e-9
    rows = []
    for lo, hi in zip(e[:-1], e[1:]):
        m = (dk >= lo) & (dk < hi)
        k = np.isin(np.arange(len(d)), keep[m])
        rows.append((lo, hi, int(m.sum()), float(np.median(n[k])),
                     float(np.median(med_size[k])),
                     float(np.median(imp_area[m])),
                     float(np.median(imp_drop[m]))))

    tex = [r'\begin{tabular}{lrrrrr}', r'\toprule',
           r'clearance & states & active & active & most & its \\',
           r' & & cells & area & impactful & drop \\',
           r'(m) & & & (m$^2$) & (m$^2$) & \\', r'\midrule']
    for lo, hi, cnt, nc, ar, ia, dr in rows:
        tex.append(f'{lo:.2f}--{hi:.2f} & {cnt} & {nc:.0f} & {ar:.2f} & '
                   f'{ia:.2f} & {dr:.4f} \\\\')
    tex += [r'\midrule',
            f'Spearman vs clearance & & {rho(d, n):+.2f} & {rs:+.2f} & '
            f'{ri:+.2f} & {rd:+.2f} \\\\', r'\bottomrule',
            r'\end{tabular}']
    tex_path = f'{stem}_impact_table.tex'
    with open(tex_path, 'w') as fh:
        fh.write('\n'.join(tex) + '\n')
    print(f'  -> {tex_path}')

    # --------------------------------- two example frames from the video
    # NOT simply the tightest and the most open state. Those are extremes
    # of x and need not be typical of what the slide is claiming: on this
    # run the tightest state happens to carry 26 active cells of median
    # 1.36 m^2, which illustrates nothing. Take instead, from the
    # cluttered third, the state whose active cells are smallest, and from
    # the open third the state whose active cells are largest. Both are
    # real recorded states; the choice is of a clear example, and the slide
    # says so.
    steps = pd.read_csv(f'{probe}/mask_steps.csv')
    lo_cut, hi_cut = np.quantile(d, [1 / 3, 2 / 3])
    bands = (('near', np.where(d <= lo_cut)[0], +1),
             ('open', np.where(d >= hi_cut)[0], -1))
    for tag, pool, sign in bands:
        for i in pool[np.argsort(sign * med_size[pool])]:
            f = frame_for(probe, steps, int(st[i]), int(sp[i]))
            if f:
                dst = f'{stem}_frame_{tag}.png'
                shutil.copyfile(f, dst)
                print(f'  -> {dst}   start {int(st[i])} step {int(sp[i])}, '
                      f'clearance {d[i]:.2f} m, {int(n[i])} active, '
                      f'median area {med_size[i]:.2f} m2, '
                      f'strongest {win_size[i]:.2f} m2')
                break

    print(f'\n  numbers for the deck')
    print(f'    count   rho {rho(d, n):+.3f}')
    print(f'    peak    rho {rp:+.3f};  median {np.median(peak[d < 1]):.4f} '
          f'within 1 m, {np.median(peak[d > 2]):.4f} beyond 2 m')
    print(f'    area    rho {rs:+.3f}')
    print(f'    impact  area {ri:+.3f}; drop {rd:+.3f}')
    print(f'    median selected set {int(np.median(n_sel))}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
