#!/usr/bin/env python3
"""One cell's response map under a sweep of the clip level alpha.

A place cell in the RBF form everyone else uses is silent outside a radius
r_i and Gaussian inside it, with alpha the response at the radius as a
fraction of the response at the centre (Bugmann 1998; Sutton and Barto
2018). Our fit already works that way without the silence: `prepare_candidates`
solves

    sigma = sqrt((q2 - d_min2) / (2 ln(1/ACT_THRESH)))

so the field boundary is the distance at which the response falls to
ACT_THRESH of the response at the nearest sample, and that boundary sits at

    r_i^2 = d_min_i^2 + 2 sigma_i^2 ln(1/alpha)      with alpha = ACT_THRESH

It is computed at fit time as `q2` and thrown away. Clipping is the decision
to keep it.

WHY NO REFIT IS NEEDED TO SEE THE ANSWER. The clip is a cut in feature
space, d <= r_i, and the response falls monotonically with d, so

    d <= r_i   <=>   raw >= alpha * raw(d_min)   <=>   map >= alpha * peak

Every alpha is therefore a threshold on the SAME response map, and the whole
sweep costs one readout. Nothing here changes the library; it shows what each
alpha would do to it.

WHY NOT THE PUBLISHED 0.001. Those cells live in 2D position space, where a
view can sit on the centre and distances do not concentrate. Ours live in
~60,000 dimensions, where they do: the median scale-4 cell answers at 11% of
its own peak averaged over the whole arena, so a boundary at 0.1% of peak
sits two orders of magnitude below the pedestal and clips nothing where the
problem is. The form transfers, the constant does not, which is what this
sweep is for.

Outputs, into analysis/figures/alpha_sweep/:

    <name>_alpha<NNN>_sprite.png   one per alpha, identical tile layout
    <name>_alpha_facts.json        per cell per alpha, plus the arena summary

The sprites are what gets copied; `alpha_viewer.py` builds the page locally.

Needs the collected dataset, so it runs on the cluster. The fit job runs it
for the library it has just built, so a normal run needs nothing here:

    sbatch slurm/fit_place_fields.sh circ_lm10_r10_o10_tex   # fit + sweep

Standalone, for an existing library or a second sweep over one:

    sbatch slurm/alpha_sweep.sh circ_lm10_r10_o10_tex \\
        --ensemble data/vpce/place_fields/<name>.h5
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))

import matplotlib                                              # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.patches import Ellipse                         # noqa: E402
from scipy import ndimage                                      # noqa: E402

from cell_field_maps import (ELLIPSE_COLOR, demo_maps,         # noqa: E402
                             response_maps)
from realm_tools.place_cell_lib.field_bank import per_cell     # noqa: E402
from realm_tools.place_cell_lib.rules import LN2, field_shape   # noqa: E402
from realm_tools.place_cell_lib.scale_balance import (          # noqa: E402
    BETA_NONE, alpha_effective, parse_betas, reference_area, tag)

# The clipped-away response, still drawn but faint. Blanking it would make
# every alpha look like a clean field and hide the thing being measured:
# what is being thrown away is the whole point of the picture.
GHOST_ALPHA = 0.28
CONTOUR_COLOR = '#ffffff'


# ------------------------------------------------------------ measurement

def clip_facts(m2d, in_env, bin_area, alpha):
    """What a clip at `alpha` of this cell's peak does to this cell.

    area      floor the cell still answers over, m^2
    keep      share of its total response that survives the cut
    cc        largest connected region / the whole mask, so a mask that
              grows as speckle is told apart from one that grows as a blob
    nc        how many regions
    """
    m = np.where(in_env, m2d, 0.0)
    peak = float(m.max())
    if peak <= 0:
        return dict(area=0.0, keep=0.0, cc=0.0, nc=0)
    # AND in_env, which only matters at alpha 0 and matters a lot there.
    # Off the floor m is 0, and `0 >= 0` is true, so an unmasked cut at
    # alpha 0 takes the whole rectangular grid: on the r = 10 arenas that
    # reported a field twice the area of the arena it sits in.
    mask = (m >= alpha * peak) & in_env
    n = int(mask.sum())
    if not n:
        return dict(area=0.0, keep=0.0, cc=0.0, nc=0)
    lab, nc = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    big = np.bincount(lab.ravel())[1:].max() if nc else 0
    total = float(m.sum())
    return dict(area=round(n * bin_area, 3),
                keep=round(float(m[mask].sum()) / total, 4) if total else 0.0,
                cc=round(float(big) / n, 3), nc=int(nc))


def active_mask(maps, in_env, alpha):
    """(n_cells, n_in_env) bool: which cells are above their own clip where.

    THE ONE DEFINITION OF "ON" in this module. The arena summary and the
    coverage map are the same count asked at two resolutions -- one number
    for the floor, one number per bin -- and a second copy of these four
    lines is a second definition that would drift from this one.

    The clip is per cell, against that cell's own peak over the arena,
    because that is what the encoder does: `alpha * peak_response` is an
    absolute level for one cell and is not comparable between cells.

    `alpha` is a scalar, or one value per cell when the scale-balanced
    rule is in force -- see place_cell_lib/scale_balance.py. Everything
    below is per cell either way, so the vector case needs no second
    definition of "on", only a column instead of a number.
    """
    inside = maps[:, in_env]                       # (n_cells, n_in_env)
    peaks = inside.max(axis=1)[:, None]
    a = np.asarray(alpha, dtype=np.float64)
    if a.ndim:
        if a.shape != (len(maps),):
            raise ValueError(f'alpha has shape {a.shape}, expected a scalar '
                             f'or one value per cell {(len(maps),)}')
        a = a[:, None]
    # A cell with no response anywhere is on nowhere rather than on
    # everywhere, which is what 0 >= 0 would give. An infinite threshold
    # said that too, until alpha reached 0 and `0 * inf` became nan: the
    # comparison still answered False, but by accident and with a warning
    # on every frame. A mask says it on purpose.
    live = peaks > 0
    return live & (inside >= a * np.where(live, peaks, 1.0))


def coverage_map(maps, in_env, alpha):
    """HOW MANY CELLS ARE ON at each bin, as a grid shaped like `in_env`.

    The quantity the dead-spot figure draws. Note what it is NOT: the sum
    of the activations. The encoder row-normalises, so a sum over cells is
    1 wherever anything fires and 0 where nothing does -- the same binary
    picture as `dead` and no gradient at all. A COUNT says how much of the
    population answers for a place, which is the thing that varies.

    Outside `in_env` the count is 0, which is also what a dead bin holds;
    the figure separates them by drawing `in_env` and the sampled mask.
    """
    cover = np.zeros(in_env.shape, dtype=np.int32)
    cover[in_env] = active_mask(maps, in_env, alpha).sum(axis=0)
    return cover


def arena_facts(maps, in_env, bin_area, alpha, nominal=None):
    """What a clip at `alpha` does to the library as a whole.

    Counted over EVERY cell, not the handful the sprite shows, and over the
    floor rather than over a path, so `dead` is the share of the arena at
    which the observation would be all zeros. That is the constraint on how
    high alpha can go: a position with no cell above threshold is one the
    policy cannot tell from any other such position.

    `nominal` is the population alpha this frame was asked for, recorded
    when `alpha` is the per-cell vector the scale-balanced rule produces.
    Without it the frame would report the alpha of whichever cell happened
    to be first, and the sweep would be unreadable.
    """
    on = active_mask(maps, in_env, alpha)
    cover = on.sum(axis=0)
    a = float(nominal if nominal is not None else np.mean(alpha))
    return dict(alpha=round(a, 4),
                cover_med=float(np.median(cover)),
                cover_mean=round(float(cover.mean()), 2),
                dead=round(float((cover == 0).mean()), 4),
                floor_m2=round(float(in_env.sum() * bin_area), 1),
                area_med=round(float(np.median(on.sum(axis=1) * bin_area)), 3))


# ---------------------------------------------------------------- picking

def pick_cells(bank, per_scale, want=None):
    """Cells to draw. Every one of them unless asked for fewer.

    `per_scale` 0 is the default and means the whole library, in index
    order, because the question alpha has to answer is asked of every cell
    and a sample cannot show which ones die first.

    `per_scale` N takes N from each scale band, evenly spaced through that
    band's own size order. Taking the extremes would show two cells and call
    it a band; taking consecutive indices would show one corner of the
    arena.
    """
    if want:
        return [int(c) for c in want]
    per = per_cell(bank)
    if not per_scale:
        return [int(c) for c in sorted(per['cell_index'])]
    size = ('area_eff_m2' if 'area_eff_m2' in per.columns else 'area_env_m2')
    out = []
    for sc in sorted(per['scale'].unique()):
        g = per[(per['scale'] == sc) & (per.get('n_lobes', 1) == 1)]
        if not len(g):
            g = per[per['scale'] == sc]
        g = g.sort_values(size)
        take = min(per_scale, len(g))
        idx = np.linspace(0, len(g) - 1, take).round().astype(int)
        out += [int(c) for c in g.iloc[idx]['cell_index']]
    return sorted(dict.fromkeys(out))


def demo_stack(arena, bank, cells):
    """(maps, G, n_loc) with every number fabricated, for reviewing layout.

    `demo_maps` builds one cell's response from its real ellipse plus a
    second region and a pedestal, which is the shape under investigation.
    Stacking it over several cells exercises the sprites, the facts and the
    page without the 7 GB feature matrix. NOTHING in demo mode is measured,
    the arena summary included: it is taken over the drawn cells alone.
    """
    out, G = [], None
    for c in cells:
        m, G, _ = demo_maps(arena, bank, int(c))
        out.append(m)
    return np.stack(out), G, 0


# --------------------------------------------------------------- one tile

# Below three bins a second moment is not defined -- field_shape itself
# falls back to a circle -- so a component that small gets no ellipse. It is
# the discretisation limit of the fit, not a tuning choice: at a high alpha a
# fragmenting field genuinely has nothing left to describe, and drawing a
# round blob over two bins would assert a shape that was never measured.
MIN_ELLIPSE_BINS = 3


def ellipses_from_mask(keep, G):
    """One ellipse per region the clip leaves, fitted to that region.

    The same second-moment fit the rules apply (`field_shape`) and the same
    8-connectivity `split_subfields` uses, so an ellipse here is built the
    way the bank's was -- only from the mask the clip at THIS alpha leaves,
    rather than from the one the fit measured at ACT_THRESH.

    At alpha = ACT_THRESH the two therefore agree, which is the check that
    this is the same estimator. Away from it they must not: the bank's
    ellipse describes a field the frame is not showing.

    Returns [(cx, cy, a, b, theta)], largest region first.
    """
    out = []
    if not keep.any():
        return out
    lab, n = ndimage.label(keep, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return out
    sizes = np.bincount(lab.ravel())[1:]
    for i in np.argsort(sizes)[::-1]:
        if sizes[i] < MIN_ELLIPSE_BINS:
            break                       # sorted, so the rest are smaller
        sh = field_shape(lab == (i + 1), G)
        if sh['a'] > 0 and sh['b'] > 0 and np.isfinite(sh['cx']):
            out.append((sh['cx'], sh['cy'], sh['a'], sh['b'], sh['theta']))
    return out


def draw_clipped(ax, m2d, G, lobes, alpha, gamma=0.5, fit_ellipse=False):
    """The map, the part of it a clip at `alpha` keeps, and its boundary.

    Three layers, because the question is what the cut removes and a picture
    of the survivor alone cannot answer it. The faint layer is the whole
    measured response; the solid layer is what survives; the line is r_i
    where it lands on the floor.

    THE ELLIPSE IS REFITTED TO WHAT THE CLIP LEAVES, per frame. It used to
    be the bank's, which is measured once at ACT_THRESH and does not move
    with alpha, so every frame away from that one drew the field's 50%
    description over a region of some other size -- the ellipse and the
    contour under it were answering different questions. `fit_ellipse`
    restores the bank's for a direct comparison of the two.
    """
    vals = np.where(G['in_env'], m2d, 0.0)
    peak = float(vals.max())
    ext = (G['x_edges'][0], G['x_edges'][-1],
           G['y_edges'][0], G['y_edges'][-1])
    thr = alpha * peak
    # ONE imshow, not two. A faint whole map under a solid clipped one is
    # the same picture as a single RGBA whose alpha is GHOST_ALPHA below the
    # cut and 1 above it, and at 1793 cells x 10 alphas the second draw per
    # panel was 18,000 of them.
    norm = matplotlib.colors.PowerNorm(gamma, vmin=0.0,
                                       vmax=peak if peak > 0 else 1.0)
    rgba = matplotlib.colormaps['magma'](norm(vals))
    # & in_env for the reason clip_facts gives: at alpha 0 the threshold is
    # 0 and the padding around the arena clears it.
    keep = ((vals >= thr) & G['in_env'] if peak > 0
            else np.zeros_like(vals, dtype=bool))
    rgba[..., 3] = np.where(G['in_env'],
                            np.where(keep, 1.0, GHOST_ALPHA), 0.0)
    ax.imshow(np.transpose(rgba, (1, 0, 2)), origin='lower',
              interpolation='nearest', extent=ext)
    # AT ALPHA 0 THERE IS NO BOUNDARY TO DRAW. Nothing is clipped, so the
    # region the clip leaves is the whole arena, and an ellipse fitted to
    # it is a circle the size of the floor drawn over every cell -- a shape
    # that was never measured, asserted on all 994 tiles. The frame is the
    # unclipped reference: the map, and nothing claiming to bound it.
    if peak > 0 and alpha > 0:
        ax.contour(G['xc'], G['yc'], keep.T.astype(float),
                   levels=[0.5], colors=CONTOUR_COLOR, linewidths=0.7)
    if alpha <= 0:
        ells = []
    elif fit_ellipse:
        ells = [(r['centroid_x'], r['centroid_y'], r['semi_major_m'],
                 r['semi_minor_m'], r['orientation_rad'])
                for _, r in lobes.iterrows()]
    else:
        ells = ellipses_from_mask(keep, G)
    for cx, cy, a_ax, b_ax, th in ells:
        ax.add_patch(Ellipse((cx, cy), width=2 * a_ax, height=2 * b_ax,
                             angle=np.degrees(th), facecolor='none',
                             edgecolor=ELLIPSE_COLOR, lw=0.9, zorder=3))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    for s in ax.spines.values():
        s.set_visible(False)
    # Handed back so the lobe export is the SAME geometry the sprite shows.
    # Recomputing it beside this function would be four lines that silently
    # stop matching the picture the first time either side is touched.
    return ells


def render_sprite(maps, G, bank, cells, out, alpha, tile_px, cols, gamma=0.5,
                  fit_ellipse=False):
    """One PNG of uniform, gap-free tiles, sliced by the page's CSS.

    Every alpha gets the same cells in the same slots, so the viewer swaps
    one image URL and the tile a cell sits in never moves. A sweep whose
    tiles shifted between frames would be unreadable as a sweep.

    `alpha` is a scalar, or one value per DRAWN cell (`cells`, not the
    whole library) under the scale-balanced rule.
    """
    rows = int(math.ceil(len(cells) / cols))
    dpi = 100.0
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             figsize=(cols * tile_px / dpi,
                                      rows * tile_px / dpi))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)
    by_cell = {c: g for c, g in bank.groupby('cell_index')}
    empty = bank.iloc[[]]
    a = np.asarray(alpha, dtype=np.float64)
    if a.ndim and a.shape != (len(cells),):
        raise ValueError(f'alpha has shape {a.shape}, expected a scalar or '
                         f'one value per drawn cell {(len(cells),)}')
    for ax in axes.ravel():
        ax.axis('off')
    drawn = {}
    for n, c in enumerate(cells):
        ax = axes[n // cols][n % cols]
        ax.axis('on')
        drawn[int(c)] = draw_clipped(
            ax, maps[n], G, by_cell.get(int(c), empty),
            float(a[n] if a.ndim else a),
            gamma=gamma, fit_ellipse=fit_ellipse)
    fig.savefig(out, dpi=dpi, transparent=True)
    plt.close(fig)
    return rows, drawn


# -------------------------------------------------------------------- cli

def parse_alphas(text):
    if ':' in text:
        lo, hi, step = (float(v) for v in text.split(':'))
        n = int(round((hi - lo) / step)) + 1
        return [round(lo + i * step, 6) for i in range(n)]
    return [float(v) for v in text.split(',')]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arena', required=True)
    ap.add_argument('--ensemble', default=None)
    ap.add_argument('--bank', default=None)
    ap.add_argument('--alphas', default='0.05:0.50:0.05',
                    help='lo:hi:step or a comma list (default 0.05:0.50:0.05)')
    ap.add_argument('--betas', default='0',
                    help='comma list of scale-balance exponents (default 0, '
                         'the rule the library has always used). Each one '
                         'is a full pass over the alphas, so the output is '
                         'an alpha x beta grid. See '
                         'place_cell_lib/scale_balance.py; about 0.15 is '
                         'where the scale bands flatten. The alpha grid '
                         'does not need widening to match -- alpha_eff is '
                         'computed per cell and masked against directly, '
                         'never interpolated between frames')
    ap.add_argument('--save-maps', action='store_true',
                    help='also write <name>_response_maps.npz: every '
                         'cell\u2019s response over the floor, float16. It '
                         'is what the sweep is computed FROM, so with it '
                         'any other clip rule can be tried without the '
                         'dataset, the ensemble or a GPU')
    ap.add_argument('--per-scale', type=int, default=0,
                    help='cells drawn per scale band; 0, the default, draws '
                         'every cell in the library')
    ap.add_argument('--cells', default=None,
                    help='explicit comma list, overrides --per-scale')
    ap.add_argument('--tile-px', type=int, default=120,
                    help='sprite tile, square (default 120). At 1793 cells\n'
                         'that is a 5160 px sheet and about 13 MB an alpha')
    ap.add_argument('--cols', type=int, default=0, help='0 = square-ish')
    ap.add_argument('--gamma', type=float, default=0.5)
    ap.add_argument('--fit-ellipse', action='store_true',
                    help="draw the bank's ellipse, measured once at "
                         'ACT_THRESH, instead of refitting it to what the '
                         'clip leaves at each alpha. The old behaviour, kept '
                         'for comparing the fit against the cut')
    ap.add_argument('--dataset', default=None,
                    help='read the locations from this dataset instead of '
                         'the arena\u2019s own collection, for sweeping a '
                         'library over positions it was not fitted at')
    ap.add_argument('--subsample', type=int, default=None)
    ap.add_argument('--no-gpu', action='store_true')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--demo', action='store_true',
                    help='FABRICATED maps from real ellipses, for reviewing '
                         'the sweep and the page without the dataset')
    args = ap.parse_args()

    # The bank follows the ENSEMBLE, not the arena, for the reason
    # cell_field_maps.py gives: two libraries for one arena would otherwise
    # read one fit's geometry against the other fit's cells.
    stem = f'{REPO}/data/vpce/place_fields/{args.arena}_visual'
    ens_path = args.ensemble or f'{stem}.h5'
    bank_path = args.bank or ens_path.replace('.h5', '_bank.csv')
    bank = pd.read_csv(bank_path)
    name = os.path.splitext(os.path.basename(ens_path))[0]
    # A sweep over another grid is a different measurement of the same
    # library and must not land on the first one's filenames.
    if args.dataset:
        name += '_' + os.path.splitext(os.path.basename(args.dataset))[0] \
            .replace(args.arena, '').strip('_')
    out_dir = args.out_dir or f'{REPO}/analysis/figures/alpha_sweep'
    os.makedirs(out_dir, exist_ok=True)

    alphas = parse_alphas(args.alphas)
    betas = parse_betas(args.betas)
    cells = pick_cells(bank, args.per_scale,
                       want=(args.cells.split(',') if args.cells else None))

    if args.demo:
        # shown IS every map there is here, so the arena summary covers the
        # drawn cells and nothing else. Labelled as fabricated on every line
        # that prints it.
        shown, G, n_loc = demo_stack(args.arena, bank, cells)
        allmaps, area_eff = shown, None
    else:
        maps, G, n_loc, area_eff, _ = response_maps(
            args.arena, ens_path, use_gpu=not args.no_gpu,
            subsample=args.subsample, dataset=args.dataset)
        if max(cells) >= len(maps):
            raise SystemExit(
                f'the bank names cell {max(cells)} and the ensemble has '
                f'{len(maps)}.\n  bank: {bank_path}\n  ensemble: {ens_path}\n'
                f'  They are not from the same fit.')
        shown, allmaps = maps[cells], maps

    bin_area = float(G['bin_m']) ** 2
    in_env = G['in_env']
    cols = args.cols or int(math.ceil(math.sqrt(len(cells))))
    print(f'{len(cells)} cells, {len(alphas)} alphas x {len(betas)} betas, '
          f'{cols} x {int(math.ceil(len(cells)/cols))} tiles of '
          f'{args.tile_px} px' + ('   (DEMO, numbers fabricated)'
                                  if args.demo else ''), flush=True)

    per = per_cell(bank).set_index('cell_index').sort_index()
    static = []
    for c in cells:
        r = per.loc[int(c)]
        a_env = float(r['area_env_m2'])
        a_eff = (float(area_eff[int(c)]) if area_eff is not None
                 else float(r.get('area_eff_m2', float('nan'))))
        static.append(dict(cell=int(c), scale=int(r['scale']),
                           lobes=int(r.get('n_lobes', 1)),
                           r_env=round(float(r['radius_env_m']), 2),
                           a_env=round(a_env, 2), a_eff=round(a_eff, 1),
                           spread=round(a_eff * LN2 / max(a_env, 1e-9), 1)))

    # THE PIVOT, measured ONCE over the whole library and reused for every
    # frame. Recomputing the median area_eff per frame would make the pivot
    # move with beta, and a sweep whose origin slides is not a sweep of one
    # variable. See place_cell_lib/scale_balance.py.
    #
    # TWO VECTORS, built explicitly rather than inferred from a length.
    # `allmaps` is the whole library indexed by cell id, and `shown` is the
    # drawn subset indexed by position in `cells` -- except under --demo,
    # where allmaps IS shown and there is no library behind it. A single
    # vector plus a length test got that wrong in exactly the demo case,
    # where the two happen to be the same size and the indices are not.
    if area_eff is not None:
        a_eff_all = np.asarray(area_eff, dtype=np.float64)
        a_eff_shown = a_eff_all[cells]
    else:
        a_eff_shown = np.array([s['a_eff'] for s in static], dtype=np.float64)
        a_eff_all = a_eff_shown
    ref = None
    if betas != [BETA_NONE]:
        # Under --demo the pivot is the median over the DRAWN cells' bank
        # areas rather than over the library, because there is no library
        # here. Everything demo mode prints is already labelled fabricated;
        # this is one more of those numbers, not a new caveat.
        ref = reference_area(a_eff_all)
        print(f'scale balance: pivot area_eff = {ref:.2f} m2, betas '
              f'{", ".join(f"{b:g}" for b in betas)}', flush=True)

    frames, rows, lobes_csv, covers = [], 0, [], []
    for b in betas:
        for a in alphas:
            # Per cell for the WHOLE library and again for the drawn subset:
            # the coverage and the arena summary count every cell, the sprite
            # draws `cells`, and handing either the other one's vector would
            # silently clip the wrong cells at the wrong level.
            ae_all = alpha_effective(a, a_eff_all, b, ref)
            ae_shown = alpha_effective(a, a_eff_shown, b, ref)
            stem = f'{name}_alpha{tag(a)}' + ('' if b == BETA_NONE
                                              else f'_b{tag(b)}')
            sprite = f'{out_dir}/{stem}_sprite.png'
            rows, drawn = render_sprite(shown, G, bank, cells, sprite,
                                        ae_shown, args.tile_px, cols,
                                        gamma=args.gamma,
                                        fit_ellipse=args.fit_ellipse)
            for c in cells:
                for j, (cx, cy, a_ax, b_ax, th) in enumerate(drawn[int(c)]):
                    lobes_csv.append((round(a, 4), round(b, 4), int(c), j,
                                      round(cx, 4), round(cy, 4),
                                      round(a_ax, 4), round(b_ax, 4),
                                      round(th, 5)))
            covers.append(coverage_map(allmaps, in_env, ae_all))
            env = arena_facts(allmaps, in_env, bin_area, ae_all, nominal=a)
            cf = [clip_facts(shown[n], in_env, bin_area, float(ae_shown[n]))
                  for n in range(len(cells))]
            frames.append(dict(alpha=round(a, 4), beta=round(b, 4),
                               sprite=os.path.basename(sprite),
                               env=env, cells=cf,
                               # What the clip actually was, per drawn cell.
                               # At beta 0 it is alpha repeated; above it the
                               # page has no other way to draw the bar each
                               # cell had to clear.
                               alpha_eff=[round(float(v), 5)
                                          for v in ae_shown]))
            print(f'  alpha {a:.2f} beta {b:.2f}: '
                  f'{os.path.getsize(sprite)/1e6:5.1f} MB   '
                  f'median {env["cover_med"]:.0f} cells cover a point, '
                  f'{env["dead"]:.1%} of the floor has none, '
                  f'median field {env["area_med"]:.2f} m2', flush=True)

    facts = dict(arena=args.arena + (' (DEMO)' if args.demo else ''),
                 name=name, n_loc=n_loc, demo=bool(args.demo),
                 # Which ellipse the sprites carry, so a page cannot be read
                 # as the other kind of sweep.
                 ellipse=('fit' if args.fit_ellipse else 'clipped'),
                 n_cells=int(len(allmaps)), tile_px=args.tile_px,
                 cols=cols, rows=rows, cells=static, frames=frames,
                 alphas=[round(float(v), 4) for v in alphas],
                 betas=[round(float(v), 4) for v in betas],
                 area_ref=(round(float(ref), 4) if ref is not None else None))
    out = f'{out_dir}/{name}_alpha_facts.json'
    with open(out, 'w') as fh:
        json.dump(facts, fh, separators=(',', ':'))

    # THE LOBES, as a bank any other figure can read. The sprites show one
    # ellipse per region the clip leaves; the facts JSON records only how
    # many there were (`nc`) and how lopsided (`cc`), not where. Anything
    # else that wants to draw a cell's field at a given alpha -- the mask
    # probe figure is the one that does -- then has nothing to draw from but
    # the bank's single ellipse, which is fitted once at ACT_THRESH to the
    # UNION of a cell's lobes. For the 5% of cells whose field is in pieces
    # that ellipse spans the gaps, and for a run at any other alpha it is
    # the wrong cut entirely.
    #
    # Columns are exactly what an ellipse needs plus the cell it belongs to,
    # which is the shape field_bank.lobes_of/spread already expect, so a
    # reader joins on cell_index and needs no other translation.
    lobes_path = f'{out_dir}/{name}_alpha_lobes.csv'
    pd.DataFrame(lobes_csv, columns=[
        'alpha', 'beta', 'cell_index', 'lobe_id', 'centroid_x', 'centroid_y',
        'semi_major_m', 'semi_minor_m', 'orientation_rad',
    ]).to_csv(lobes_path, index=False)
    _nl = len(lobes_csv) / max(len(alphas) * len(betas), 1)
    print(f'  lobes -> {lobes_path}  ({len(lobes_csv)} rows, '
          f'{_nl:.0f} ellipses per alpha over {len(cells)} cells)', flush=True)
    # THE COVERAGE MAPS, one grid per alpha. Everything else this job
    # writes is per CELL; this is the only per-PLACE output, and it is the
    # one that answers where the arena goes quiet. It travels as an npz
    # rather than inside the facts JSON because it is an array, and as
    # int16 because the count cannot exceed the library size.
    #
    # `occupied` rides along and is not decoration. `in_env` is the disc
    # minus the wall margin and says nothing about the obstacles, so a bin
    # the robot could never stand in reads as a dead bin. Shipping the
    # sampled mask lets the figure separate "no cell answers here" from
    # "nobody ever stood here", which is most of the floor that looks dead
    # at a low alpha.
    cov_path = f'{out_dir}/{name}_alpha_coverage.npz'
    occupied = G.get('occupied')
    np.savez_compressed(
        cov_path,
        # One row per FRAME, in the order the grid was swept (beta outer,
        # alpha inner), with the pair spelled out so a reader never has to
        # reconstruct it from the shape.
        alphas=np.asarray([fr['alpha'] for fr in frames], dtype=np.float32),
        betas=np.asarray([fr['beta'] for fr in frames], dtype=np.float32),
        alpha_grid=np.asarray(alphas, dtype=np.float32),
        beta_grid=np.asarray(betas, dtype=np.float32),
        cover=np.stack(covers).astype(np.int16),
        in_env=in_env,
        occupied=(occupied if occupied is not None
                  else np.ones_like(in_env, dtype=bool)),
        xc=np.asarray(G['xc'], dtype=np.float32),
        yc=np.asarray(G['yc'], dtype=np.float32),
        bin_m=np.float32(G['bin_m']),
        n_cells=np.int32(len(allmaps)),
        arena=np.str_(args.arena),
        name=np.str_(name))
    print(f'  coverage -> {cov_path}  '
          f'({len(frames)} x {in_env.shape[0]}x{in_env.shape[1]} grid, '
          f'{os.path.getsize(cov_path)/1e6:.1f} MB)', flush=True)

    # THE RESPONSE MAPS THEMSELVES, which is the thing this job is
    # expensive to produce and cheap to re-read. Everything the sweep
    # writes -- the sprites, the coverage, the facts -- is one clip rule
    # applied to these; the maps do not depend on alpha or on beta. Saving
    # them means the next threshold rule is an afternoon on a laptop
    # instead of a render, a readout and a cluster queue.
    #
    # Only the bins inside the arena, which is 34,357 of 46,225 on the
    # r = 10 grid, and float16, whose three decimal digits are well past
    # what a response measured off a 33,000-sample lattice resolves. That
    # is 994 x 34,357 x 2 bytes = 68 MB before compression.
    if args.save_maps:
        maps_path = f'{out_dir}/{name}_response_maps.npz'
        np.savez_compressed(
            maps_path,
            maps=allmaps[:, in_env].astype(np.float16),
            peaks=allmaps[:, in_env].max(axis=1).astype(np.float32),
            area_eff=np.asarray(a_eff_all, dtype=np.float32),
            cell_index=np.arange(len(allmaps), dtype=np.int32),
            in_env=in_env, occupied=(occupied if occupied is not None
                                     else np.ones_like(in_env, dtype=bool)),
            xc=np.asarray(G['xc'], dtype=np.float32),
            yc=np.asarray(G['yc'], dtype=np.float32),
            bin_m=np.float32(G['bin_m']),
            n_loc=np.int32(n_loc),
            arena=np.str_(args.arena), name=np.str_(name))
        print(f'  maps -> {maps_path}  ({len(allmaps)} cells x '
              f'{int(in_env.sum())} floor bins, '
              f'{os.path.getsize(maps_path)/1e6:.0f} MB)', flush=True)
    total = sum(os.path.getsize(f'{out_dir}/{fr["sprite"]}') for fr in frames)
    print(f'  facts -> {out}', flush=True)
    print(f'  {len(frames)} sprites, {total/1e6:.0f} MB to copy', flush=True)
    print(f'\ncopy {len(frames)} sprites + the json, then build the page:\n'
          f'  python analysis/alpha_viewer.py --facts '
          f'<dir>/{name}_alpha_facts.json', flush=True)
    # The lobes travel separately: analysis/mask_state_figure.py looks for
    # them beside the sprites and silently draws the bank's union ellipse
    # when they are not there, so saying where they go belongs here.
    print(f'\nand copy {name}_alpha_lobes.csv into '
          f'analysis/figures/alpha_sweep/ so mask_state_figure.py draws one '
          f'ellipse per lobe at the run\u2019s alpha', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
