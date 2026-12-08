#!/usr/bin/env python3
"""Every cell's measured response over the arena, with its fitted ellipse.

One panel per cell: the cell's RBF response at every collected location,
binned to the floor exactly as the fit binned it, with the ellipse the fit
drew on top. The question it answers is the one the bank cannot: a cell
whose ellipse sits in the south-west turns up among the loudest cells while
the robot is in the north-east, and only the cell's whole response map says
whether that is a second region the 50% threshold cut away, a broad pedestal
under the whole arena, or an error in the projection.

THE RESPONSE IS RAW, NOT ROW-NORMALISED, and that is deliberate. The
observer divides by the sum over all K cells before the policy sees it, but
that divisor is one number per LOCATION: it rescales a whole population
vector and cannot create a response where the cell has none. The question
here is whether the cell itself answers over there, so the normalisation
would only add a confound. It is also what the mask was thresholded on, so
the ellipse drawn on top belongs to the quantity underneath it.

Each panel is scaled to its OWN peak. The panels are about the shape of a
cell's map, not about which cell is loudest, and a common scale would flatten
every tight cell into one dark square.

Needs the collected dataset, so it runs on the cluster. The sheet is
written to analysis/figures/cell_field_maps/ and left there to be copied:

    sbatch slurm/cell_field_maps.sh circ_lm10_r10_o10
    sbatch slurm/cell_field_maps.sh circ_lm10_r10_o10_tex
    scp gaivi:<repo>/analysis/figures/cell_field_maps/'*.png' .

Locally, --demo draws one panel from the arena's real geometry and a real
cell's real ellipse over a FABRICATED response, so the layout can be
reviewed without the 7 GB feature matrix. Nothing in demo mode is measured.

    python analysis/cell_field_maps.py --demo --arena circ_lm10_r10_o10
"""

import argparse
import math
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import matplotlib                                              # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.patches import Ellipse                         # noqa: E402

from realm_tools.place_cell_lib import rules as R              # noqa: E402
from realm_tools.simulation_lib.arena_paths import arena_xml    # noqa: E402

# The one overlay: the ellipse the fit drew, exactly as the rest of the
# analysis uses it. Cyan because it reads against both ends of magma, where
# white disappears into the peak and black into the floor.
ELLIPSE_COLOUR = '#00e5ff'


# --------------------------------------------------------------- one panel

def draw_cell(ax, m2d, G, lobes, cell_index, cmap='magma', gamma=0.5):
    """One cell: its response map, the fitted ellipse, its number.

    `m2d` is (gx, gy) of per-bin peak response. Bins outside the arena are
    blanked rather than drawn as zero, so the panel's dark floor means "the
    cell is silent here" and not "there is no floor here", and the blank
    surround is the arena outline.

    GAMMA 0.5, NOT A LINEAR SCALE. The thing this figure is looking for is
    response BELOW the mask threshold: a region at 15% of the cell's peak is
    invisible on a linear magma ramp and is exactly what would explain a
    cell answering from the far side of the arena. The square root puts 15%
    at 39% of the colour range. The peak stays saturated either way.
    """
    img = np.where(G['in_env'], m2d, np.nan)
    peak = float(np.nanmax(img)) if np.isfinite(img).any() else 0.0
    ax.imshow(img.T, origin='lower', cmap=cmap, interpolation='nearest',
              norm=matplotlib.colors.PowerNorm(
                  gamma, vmin=0.0, vmax=peak if peak > 0 else 1.0),
              extent=(G['x_edges'][0], G['x_edges'][-1],
                      G['y_edges'][0], G['y_edges'][-1]))

    # Every lobe, not one per cell. A split cell's rows share a cell_index
    # and each carries its own ellipse; drawing one of them would hide the
    # very thing this figure is for.
    for _, r in lobes.iterrows():
        ax.add_patch(Ellipse((r['centroid_x'], r['centroid_y']),
                             width=2 * r['semi_major_m'],
                             height=2 * r['semi_minor_m'],
                             angle=np.degrees(r['orientation_rad']),
                             facecolor='none', edgecolor=ELLIPSE_COLOUR,
                             lw=0.9, zorder=3))

    ax.set_title(str(int(cell_index)), fontsize=7, pad=2.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    ax.set_xlim(G['x_edges'][0], G['x_edges'][-1])
    ax.set_ylim(G['y_edges'][0], G['y_edges'][-1])
    for s in ax.spines.values():
        s.set_visible(False)


# ------------------------------------------------------------- the measure

def response_maps(arena, ensemble_path, use_gpu=True, subsample=None,
                  seed=0):
    """(maps, G, n_locations): per-bin peak response, one row per cell.

    Binning goes through the same `_grid_setup` / `environment_readout` the
    fit used, rather than a second implementation of it, so a panel here and
    the ellipse on top of it are measurements of the same array.
    """
    from realm_tools.place_cell_lib import channels as ch
    from realm_tools.place_cell_lib.place_cells import VisualPlaceCellEnsemble

    data_path = f'{REPO}/data/vpce/collect_data/{arena}.h5'
    if not os.path.exists(data_path):
        raise SystemExit(f'ERROR: no dataset at {data_path}\n'
                         f'  Collect it first:  sbatch slurm/collect_data.sh '
                         f'{arena}')

    ens = VisualPlaceCellEnsemble.load(ensemble_path)
    print(f'ensemble : {ens.n_cells} cells, {ens.feature_dim} features, '
          f'channels {",".join(ens.channels)}', flush=True)

    t0 = time.time()
    blocks, xy = ch.load_channel_blocks(
        data_path, lidar_max_range=8.0, lidar_sentinel=-1.0,
        lidar_mask_channel=True)

    if subsample and subsample < len(xy):
        sel = np.random.default_rng(seed).choice(len(xy), subsample,
                                                 replace=False)
        sel.sort()
        blocks = {k: v[sel] for k, v in blocks.items()}
        xy = xy[sel]
        print(f'  subsampled to {len(xy)} locations', flush=True)

    # The ensemble's OWN divisors, never re-measured here. assemble's scales
    # are a property of the dataset they were fitted on; measuring them again
    # would put these features at a different radius from the origin than the
    # centres sit at, and every response would be wrong with nothing to show
    # for it.
    if ens.scales is None:
        raise SystemExit(f'ERROR: {ensemble_path} carries no channel scales, '
                         f'so its features cannot be reproduced. Refit it.')
    X, _ = ch.assemble(blocks, list(ens.channels), normalize=True,
                       scales=list(ens.scales), return_scales=True)
    if X.shape[1] != ens.feature_dim:
        raise SystemExit(f'ERROR: assembled {X.shape[1]} features against an '
                         f'ensemble of {ens.feature_dim}. The dataset and the '
                         f'ensemble are not from the same collection.')

    # arena_xml can return a path relative to the repo, so resolve it before
    # testing. Without this, running from anywhere but the repo root silently
    # falls through to build_env inferring the arena from the sampled points,
    # which understates the floor by the collection keep-out and shifts every
    # bin edge under the maps.
    xml_path = arena_xml(arena, REPO)
    if not os.path.isabs(xml_path):
        xml_path = os.path.join(REPO, xml_path)
    xml_root = ET.parse(xml_path).getroot() if os.path.exists(xml_path) else None
    if xml_root is None:
        print(f'  WARNING: {xml_path} not found, arena geometry inferred '
              f'from the sampled positions', flush=True)
    env = R.build_env(xy, xml_root)
    C = R.resolve_grid_cfg(None, xy, env)
    G = R._grid_setup(env, C)
    print(f'  {len(xy)} locations, {X.nbytes/1e9:.2f} GB of features, '
          f'grid {G["gx"]}x{G["gy"]} at {G["bin_m"]:.3f} m   '
          f'{time.time()-t0:.1f}s', flush=True)

    device = R.pick_device(use_gpu=use_gpu)
    # half_id is only read for the two split-half maps, which this figure
    # does not use; a constant keeps the work it does on them trivial.
    half_id = np.zeros(len(xy), dtype=np.int64)
    resp, _, _, samp_mean, samp_peak = R.environment_readout(
        X, xy, np.ascontiguousarray(ens.centers, dtype=np.float32),
        np.asarray(ens.radii, dtype=np.float32), G, C, device, half_id)

    # The same quantity Rule 9 compares against under SIZE_MEASURE
    # 'effective', printed here so the sheet arrives with the list of cells
    # that are spread over the arena rather than placed in it.
    area_eff = np.where(samp_peak > 0, samp_mean / np.maximum(samp_peak, 1e-300),
                        0.0) * env['env_area']
    ceiling = R.resolve_cfg(None)['RULE9_AREA_FRAC'] * env['env_area'] / R.LN2
    over = np.flatnonzero(area_eff > ceiling)
    print(f'  effective area: median {np.median(area_eff):.2f} m^2, '
          f'max {area_eff.max():.1f}, arena {env["env_area"]:.0f}', flush=True)
    print(f'  over the Rule 9 effective ceiling ({ceiling:.1f} m^2): '
          f'{len(over)} of {len(area_eff)} cells', flush=True)
    for c in over[np.argsort(-area_eff[over])][:15]:
        print(f'      cell {c:5d}  area_eff {area_eff[c]:7.1f} m^2', flush=True)

    # The same hole-filling the mask saw, so a bin that happens to hold no
    # sample does not punch a dark speck through a field.
    occupied = np.zeros(G['gx'] * G['gy'], dtype=bool)
    occupied[R._bin_indices(xy, G)] = True
    occupied = occupied.reshape(G['gx'], G['gy'])
    maps = np.stack([R._fill_empty_bins(resp[k].reshape(G['gx'], G['gy']),
                                        occupied, G['in_env'])
                     for k in range(len(resp))])
    return maps, G, len(xy)


# -------------------------------------------------------------------- demo

def demo_maps(arena, bank, cell):
    """(map, G, lobes): a fabricated response for one real cell.

    Real arena, real ellipse, invented numbers: a main lobe matching the
    drawn ellipse, a second region on the far side, and a shallow pedestal
    under the whole floor. That is the shape under investigation, so a panel
    that renders it legibly will render the measured ones legibly too.
    """
    xml_root = ET.parse(arena_xml(arena, REPO)).getroot()
    cw = xml_root.find('circular_wall')
    radius = float(cw.get('radius')) if cw is not None else 10.0
    bin_m = 0.1
    edges = np.arange(-radius, radius + bin_m, bin_m)
    xc = yc = 0.5 * (edges[:-1] + edges[1:])
    GX, GY = np.meshgrid(xc, yc, indexing='ij')
    G = dict(gx=len(xc), gy=len(yc), xc=xc, yc=yc, x_edges=edges,
             y_edges=edges, bin_m=bin_m,
             in_env=(GX ** 2 + GY ** 2) <= radius ** 2, GX=GX, GY=GY)
    lobes = bank[bank['cell_index'] == cell]
    r = lobes.iloc[0]
    t = float(r['orientation_rad'])
    a, b = float(r['semi_major_m']), float(r['semi_minor_m'])
    dx, dy = GX - float(r['centroid_x']), GY - float(r['centroid_y'])
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    # Width chosen so the response falls to half its peak exactly on the
    # drawn ellipse, which is how the mask the ellipse was fitted to was
    # defined.
    q = (u / a) ** 2 + (v / b) ** 2
    main = np.exp(-math.log(2.0) * q)

    # Above the 50% threshold, so the demo shows the case being hunted: a
    # second region the fit measured, with no ellipse of its own.
    far = 0.62 * np.exp(-(((GX + float(r['centroid_x'])) ** 2
                           + (GY + float(r['centroid_y'])) ** 2)
                          / (2 * 1.6 ** 2)))
    pedestal = 0.14 * np.exp(-((GX - 2.0) ** 2 + (GY + 1.0) ** 2) / (2 * 7.0 ** 2))
    return np.clip(main + far + pedestal, 0, None), G, lobes


# -------------------------------------------------------------------- main

def parse_cells(spec, n):
    if not spec:
        return np.arange(n)
    out = []
    for part in spec.split(','):
        if '-' in part:
            lo, hi = part.split('-')
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    bad = [c for c in out if not 0 <= c < n]
    if bad:
        raise SystemExit(f'ERROR: cell(s) {bad} outside 0..{n-1}')
    return np.asarray(sorted(set(out)))


def render(maps, G, bank, cells, out, cols, panel, dpi, title, gamma=0.5):
    rows = int(math.ceil(len(cells) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * panel, rows * panel),
                             squeeze=False)
    by_cell = {c: g for c, g in bank.groupby('cell_index')}
    empty = bank.iloc[[]]
    for ax in axes.ravel():
        ax.axis('off')
    for n, c in enumerate(cells):
        ax = axes[n // cols][n % cols]
        ax.axis('on')
        draw_cell(ax, maps[n], G, by_cell.get(int(c), empty), c,
                  gamma=gamma)
    # Margins in INCHES, converted, not as a fixed fraction: the same
    # fraction that clears the suptitle on a 37 inch page crashes into the
    # first row of cell numbers on a 6 inch one, and --cells makes both
    # sizes ordinary.
    h = rows * panel
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.004,
                        top=1.0 - (0.42 / h) if title else 0.998,
                        wspace=0.06, hspace=0.22)
    if title:
        # Sized to the page rather than fixed, so --cells 0-24 and the full
        # 32-column sheet both get a title that fits across the top.
        width_pt = cols * panel * 72.0
        fig.suptitle(title, va='top', y=1.0 - 0.14 / h,
                     fontsize=float(np.clip(width_pt / (0.62 * len(title)),
                                            7.0, 22.0)))
    fig.savefig(out, dpi=dpi, facecolor='white')
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arena', default='circ_lm10_r10_o10')
    ap.add_argument('--ensemble', default=None,
                    help='default: data/vpce/place_fields/<arena>_visual.h5')
    ap.add_argument('--bank', default=None,
                    help='default: the ensemble path with _bank.csv')
    ap.add_argument('--cells', default=None,
                    help='subset, e.g. 0-99 or 3,17,240-260. Default: all')
    ap.add_argument('--per-page', type=int, default=0,
                    help='split into pages of this many cells. Default 0, '
                         'one figure for every cell, which at ~1000 cells is '
                         'a ~37 inch PNG; 256 gives four smaller pages')
    ap.add_argument('--cols', type=int, default=None,
                    help='columns per page. Default: about square')
    ap.add_argument('--panel', type=float, default=1.15,
                    help='inches per panel (default 1.15)')
    ap.add_argument('--dpi', type=int, default=140)
    ap.add_argument('--gamma', type=float, default=0.5,
                    help='colour ramp exponent (default 0.5). 1.0 is linear '
                         'and hides everything below the mask threshold')
    ap.add_argument('--subsample', type=int, default=None,
                    help='use this many collected locations instead of all')
    ap.add_argument('--no-gpu', action='store_true')
    ap.add_argument('--out-dir', default=None,
                    help='default: analysis/figures/cell_field_maps')
    ap.add_argument('--demo', action='store_true',
                    help='one FABRICATED panel from a real ellipse, for '
                         'reviewing the layout without the dataset')
    ap.add_argument('--demo-cell', type=int, default=None)
    args = ap.parse_args()

    stem = f'{REPO}/data/vpce/place_fields/{args.arena}_visual'
    ens_path = args.ensemble or f'{stem}.h5'
    bank_path = args.bank or f'{stem}_bank.csv'
    bank = pd.read_csv(bank_path)
    out_dir = args.out_dir or f'{REPO}/analysis/figures/cell_field_maps'
    os.makedirs(out_dir, exist_ok=True)

    if args.demo:
        cell = (args.demo_cell if args.demo_cell is not None
                else int(bank['cell_index'].iloc[len(bank) // 2]))
        m2d, G, lobes = demo_maps(args.arena, bank, cell)
        fig, ax = plt.subplots(figsize=(args.panel * 3, args.panel * 3))
        draw_cell(ax, m2d, G, lobes, cell, gamma=args.gamma)
        ax.set_title(str(cell), fontsize=7 * 3, pad=6)
        out = f'{out_dir}/{args.arena}_demo_cell{cell}.png'
        fig.savefig(out, dpi=args.dpi * 2, facecolor='white',
                    bbox_inches='tight')
        plt.close(fig)
        print(f'DEMO, numbers fabricated. cell {cell}, '
              f'{len(lobes)} lobe(s)\n  -> {out}')
        return 0

    maps, G, n_loc = response_maps(
        args.arena, ens_path, use_gpu=not args.no_gpu,
        subsample=args.subsample)
    cells = parse_cells(args.cells, len(maps))
    pages = ([cells] if args.per_page <= 0 else
             [cells[i:i + args.per_page]
              for i in range(0, len(cells), args.per_page)])

    print(f'{len(cells)} cells over {len(pages)} page(s)', flush=True)
    for p, page in enumerate(pages):
        cols = args.cols or int(math.ceil(math.sqrt(len(page))))
        suffix = '' if len(pages) == 1 else f'_p{p+1}of{len(pages)}'
        out = f'{out_dir}/{args.arena}_cell_field_maps{suffix}.png'
        title = (f'{args.arena}: measured response per cell over '
                 f'{n_loc} collected locations, with the fitted ellipse'
                 + (f'   (cells {page[0]}-{page[-1]})' if len(pages) > 1
                    else ''))
        render(maps[page], G, bank, page, out, cols, args.panel,
               args.dpi, title, gamma=args.gamma)
        print(f'  page {p+1}: {len(page)} cells, {cols} cols  '
              f'({os.path.getsize(out)/1e6:.1f} MB)  -> {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
