#!/usr/bin/env python3
"""Where the arena goes quiet: how many cells answer for each place.

One panel per alpha. The colour of a bin is HOW MANY CELLS ARE ABOVE THEIR
OWN CLIP there, which is the question "is this place represented at all, and
by how much of the population".

WHY A COUNT AND NOT A SUM OF ACTIVATIONS. The encoder row-normalises: every
observation is divided by its own sum, so a sum over cells is exactly 1
wherever anything fires and 0 where nothing does. A heat map of it would be
the dead mask with no gradient anywhere. The count is the thing that varies,
it is in units anyone can hold ("eleven cells answer here, two cells
answer there"), and summed over the floor it is the same quantity
`cover_med` reports as a single number in the alpha sweep.

THREE KINDS OF BIN, and the figure must not confuse them:

  sequential blue   one or more cells are above threshold here
  red               SAMPLED, and no cell is above threshold: a real dead
                    spot, a place the policy cannot tell from any other
                    such place
  blank             never sampled. The collection keeps out of a margin at
                    the wall and out of the obstacles, so this is mostly
                    geometry rather than a property of the encoder. On the
                    r = 10 arenas it is about 4.9% of the disc, which is
                    larger than the genuine dead floor at most alphas --
                    counting it as dead, as a plain `in_env` mask does,
                    roughly doubles the number.

Unsampled is drawn as nothing rather than as a third colour, and that is
deliberate. A grey light enough to read as "no data" lands on top of the
bottom of the blue ramp -- measured, a mid grey against the ramp's light
end separates by only 3.6 of OKLab Delta E, where 15 is the floor at which
a full-colour reader can tell two fills apart. The two things most in need
of distinguishing would have been the two hardest to tell apart. Absence
is not a value, so it is drawn as absence; the arena outline says which
blank is inside the wall and the obstacle lines say why it is blank.

Every panel shares one colour scale, so the panels can be read against each
other; that is the whole point of a sweep. The scale is linear, and the
consequence is worth knowing: the count spans more than an order of
magnitude across alpha, a median around 230 cells at alpha 0.05 against 7
at 0.50, so the high-alpha panels sit near the bottom of the ramp and
their internal structure is compressed. That is the honest picture of the
magnitudes -- the collapse is the result -- and `--alphas` draws a subset
when the structure within one of them is the question instead.

    python analysis/coverage_maps.py \\
        --npz analysis/figures/alpha_sweep/<name>_alpha_coverage.npz

The npz comes from analysis/alpha_sweep.py, which writes it beside its
sprites. Nothing here needs the dataset or the ensemble, so it runs on a
laptop.
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import matplotlib                                              # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.lines import Line2D                            # noqa: E402
from matplotlib.patches import Patch                           # noqa: E402

from realm_tools.place_cell_lib.field_plots import draw_env    # noqa: E402
from realm_tools.rl_lib.path_plots import env_from_xml         # noqa: E402
from realm_tools.simulation_lib.arena_paths import arena_xml   # noqa: E402

# A SEQUENTIAL RAMP FOR THE COUNT, two reserved colours for the two states
# that are not a count. The ramp starts at 0.25 rather than 0.0 because the
# bottom of Blues is white and would be invisible against the panel, so a
# bin holding one cell would read as no bin at all.
# 0.45, not lower: at the ramp's light end the colour has to clear the
# white page, and 0.45 is where Blues reaches 2.13:1 against it. Below
# that a bin holding one cell reads as an empty bin. The four checks for an
# ordinal ramp -- monotone lightness, step gaps, light end against the
# surface, one hue -- all pass from here, and the dead red separates from
# both ends of it by Delta E 18 under protanopia and 34 with normal colour
# vision.
RAMP = 'Blues'
RAMP_FLOOR = 0.45
DEAD_COLOR = '#c1272d'      # sampled, nothing above threshold


def rgba_panel(cover, in_env, occupied, cmap, norm):
    """The three-category image for one alpha.

    Returns (gx, gy, 4) RGBA. Order matters: the ramp is laid down first and
    the two reserved colours are written over it, because a dead bin has a
    count of zero and would otherwise take the bottom of the ramp -- which
    is the one value the ramp must not be allowed to mean.
    """
    img = cmap(norm(np.where(cover > 0, cover, 1)))
    img[..., 3] = 1.0
    img[in_env & occupied & (cover == 0)] = matplotlib.colors.to_rgba(
        DEAD_COLOR)
    # Transparent twice over: outside the arena, where a fill would draw a
    # square frame around a circular floor, and on the bins nobody sampled,
    # which are an absence rather than a value. See the module docstring.
    img[~(in_env & occupied), 3] = 0.0
    return img


def panel_facts(cover, in_env, occupied):
    """(median cells, dead share, n sampled) over the SAMPLED floor.

    Dead is reported against what was sampled, not against `in_env`. A bin
    inside an obstacle is not a place the encoder failed to represent, and
    folding it in makes every alpha look worse by a constant that has
    nothing to do with alpha.
    """
    sampled = in_env & occupied
    n = int(sampled.sum())
    if not n:
        return 0.0, 0.0, 0
    vals = cover[sampled]
    return float(np.median(vals)), float((vals == 0).mean()), n


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--npz', required=True,
                    help='<name>_alpha_coverage.npz from alpha_sweep.py')
    ap.add_argument('--out', default=None,
                    help='PNG path; default is beside the npz')
    ap.add_argument('--cols', type=int, default=5,
                    help='panels per row (default 5)')
    ap.add_argument('--alphas', default=None,
                    help='comma list to draw a subset, e.g. 0.1,0.3,0.5')
    ap.add_argument('--vmax', type=float, default=None,
                    help='top of the colour scale, in cells. Default is the '
                         'largest count in any panel drawn, which one hot '
                         'region can pin high enough to flatten the rest on '
                         'a linear ramp; bins above --vmax take the darkest '
                         'colour and the bar says so')
    ap.add_argument('--dpi', type=int, default=140)
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=False)
    alphas = d['alphas']
    cover_all = d['cover']
    in_env, occupied = d['in_env'], d['occupied']
    xc, yc = d['xc'], d['yc']
    arena = str(d['arena'])
    name = str(d['name'])
    n_cells = int(d['n_cells'])

    if args.alphas:
        want = [float(v) for v in args.alphas.split(',')]
        keep = [i for i, a in enumerate(alphas)
                if any(abs(a - w) < 1e-6 for w in want)]
        if not keep:
            raise SystemExit(f'none of {want} in {sorted(set(alphas.tolist()))}')
        alphas, cover_all = alphas[keep], cover_all[keep]

    # The arena outline and the obstacles, so a grey patch can be read as the
    # obstacle it is rather than as a hole in the data.
    xml_path = arena_xml(arena, REPO)
    if not os.path.isabs(xml_path):
        xml_path = os.path.join(REPO, xml_path)
    xml_root = ET.parse(xml_path).getroot() if os.path.exists(xml_path) else None
    env = env_from_xml(xml_root) if xml_root is not None else None

    # ONE SCALE FOR EVERY PANEL. Small multiples whose panels each carry
    # their own scale are five pictures, not one sweep: the eye reads them
    # as comparable and they are not.
    hard_top = int(max(1, cover_all.max()))
    top = int(args.vmax) if args.vmax else hard_top
    top = max(top, 1)
    clipped = top < hard_top
    cmap = matplotlib.colors.ListedColormap(
        plt.get_cmap(RAMP)(np.linspace(RAMP_FLOOR, 1.0, 256)))
    # vmin is 1, not 0: zero is never drawn through the ramp (it is a dead
    # bin or an unsampled one), so the ramp's light end should mean the
    # smallest count that IS drawn.
    norm = matplotlib.colors.Normalize(vmin=1, vmax=top)
    if clipped:
        print(f'  colour scale capped at {top} of a real maximum of '
              f'{hard_top}')

    n = len(alphas)
    cols = min(args.cols, n)
    rows = int(np.ceil(n / cols))
    # MARGINS IN INCHES, converted to fractions at the end. The caption
    # under a panel, the legend and the colour bar caption need a fixed
    # amount of room; expressed as fractions they shrink with the figure and
    # a one-row sweep -- three alphas for a slide -- put the legend through
    # the captions.
    PAD_T, PAD_B, PAD_R = 0.78, 0.92, 1.45
    fig_w = 2.65 * cols + PAD_R
    fig_h = 2.95 * rows + PAD_T + PAD_B
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             figsize=(fig_w, fig_h))
    ext = (xc[0], xc[-1], yc[0], yc[-1])

    print(f'{name}: {n_cells} cells, {n} alphas, grid '
          f'{in_env.shape[0]}x{in_env.shape[1]}')
    print('  alpha   median cells   dead (of sampled)   max')
    for k, a in enumerate(alphas):
        ax = axes[k // cols][k % cols]
        cover = cover_all[k].astype(np.int32)
        med, dead, n_samp = panel_facts(cover, in_env, occupied)
        ax.imshow(np.transpose(rgba_panel(cover, in_env, occupied, cmap, norm),
                               (1, 0, 2)),
                  origin='lower', interpolation='nearest', extent=ext,
                  zorder=1)
        if env is not None:
            draw_env(ax, env, xml_root)
        ax.set_title(f'alpha {a:.2f}', fontsize=10, pad=3)
        # The two numbers that say what the panel shows, under it, because a
        # colour bar gives the scale and not the summary.
        ax.text(0.5, -0.045,
                f'median {med:.0f} cell{"" if med == 1 else "s"}'
                f'   ·   {dead:.1%} dead',
                transform=ax.transAxes, fontsize=8, color='0.25',
                ha='center', va='top')
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect('equal')
        for s in ax.spines.values():
            s.set_visible(False)
        print(f'  {a:5.2f}   {med:12.0f}   {dead:17.2%}   {cover.max():5d}')

    for k in range(n, rows * cols):
        axes[k // cols][k % cols].axis('off')

    # The colour bar gets its own axes and the panels get an explicit right
    # margin. Letting colorbar() steal space from `axes` and then saving with
    # bbox_inches='tight' is two layout passes fighting: the bar landed on
    # top of the last column and clipped its caption.
    right = 1.0 - PAD_R / fig_w
    bottom = PAD_B / fig_h
    fig.subplots_adjust(left=0.015, right=right, top=1.0 - PAD_T / fig_h,
                        bottom=bottom, wspace=0.04, hspace=0.26)
    cax = fig.add_axes([right + 0.022, bottom + 0.08, 0.16 / fig_w,
                        (1.0 - PAD_T / fig_h - bottom) * 0.72])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                      cax=cax)
    cb.set_label(f'cells above their own clip  (of {n_cells})'
                 + (f'\ndarkest is {top}+, up to {hard_top}' if clipped
                    else ''), fontsize=9)
    cb.ax.tick_params(labelsize=8)

    fig.legend(handles=[
        Patch(facecolor=DEAD_COLOR, edgecolor='none',
              label='no cell above threshold (sampled)'),
        Patch(facecolor='white', edgecolor='0.75', linewidth=0.8,
              label='blank: never sampled (wall margin and obstacles)'),
        Line2D([0], [0], color='0.35', lw=1.4, label='obstacle'),
    ], loc='lower center', ncol=3, fontsize=8.5, frameon=False,
        bbox_to_anchor=(right / 2, 0.1 / fig_h))

    unsampled = float((in_env & ~occupied).sum() / max(in_env.sum(), 1))
    fig.suptitle(f'{arena} — how much of the population answers for each '
                 f'place\n{n_cells} cells; {unsampled:.1%} of the arena was '
                 f'never sampled and is excluded from every number',
                 fontsize=11.5)

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.npz)),
                                   f'{name}_coverage.png')
    # No bbox_inches: the margins above are the layout.
    fig.savefig(out, dpi=args.dpi, facecolor='white')
    plt.close(fig)
    print(f'  -> {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
