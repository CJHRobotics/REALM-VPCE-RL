#!/usr/bin/env python3
"""Every cell's response at every waypoint of the planned routes.

The path view of the alpha study. One row per waypoint, giving each cell's
raw RBF response and the share of its own peak that represents.

THE SHARE IS WHAT MAKES THE SWEEP FREE. A cell survives the clip when
`raw >= alpha * its own peak`, so on an axis of raw/peak the clip is a
horizontal line AT ALPHA: the bars do not move as alpha changes, only the
line does. One encode per waypoint therefore serves every alpha in the
sweep, which is why the render behind this is a single pass.

    python analysis/path_activations.py \\
        --arena circ_lm10_r10_o10_tex \\
        --dataset data/vpce/collect_data/circ_lm10_r10_o10_tex_paths.h5 \\
        --ensemble data/vpce/place_fields/circ_lm10_r10_o10_tex_visual_eff15.h5
"""

import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

TOP_N = 60


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arena', default='circ_lm10_r10_o10_tex')
    ap.add_argument('--dataset', required=True,
                    help='the rendered waypoints, from collect_data')
    ap.add_argument('--ensemble', required=True)
    ap.add_argument('--routes', default=None,
                    help='<arena>_paths.json from study_positions.py; '
                         'default is beside it in data/vpce/alpha_study')
    ap.add_argument('--top', type=int, default=TOP_N,
                    help=f'cells kept per waypoint, best first '
                         f'(default {TOP_N}). The ranking is by share of '
                         f'own peak, which is the same at every alpha, so '
                         f'this is the same set across the sweep')
    ap.add_argument('--no-gpu', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    from realm_tools.place_cell_lib import channels as ch
    from realm_tools.place_cell_lib.place_cells import VisualPlaceCellEnsemble

    data = os.path.join(REPO, args.dataset)
    ens_path = os.path.join(REPO, args.ensemble)
    for p in (data, ens_path):
        if not os.path.exists(p):
            raise SystemExit(f'missing {p}')
    routes_path = args.routes or (f'{REPO}/data/vpce/alpha_study/'
                                  f'{args.arena}_paths.json')
    if not os.path.exists(routes_path):
        raise SystemExit(f'no routes at {routes_path}\n'
                         f'  Make them first:  python analysis/'
                         f'study_positions.py --arena {args.arena}')
    with open(routes_path) as fh:
        routes = json.load(fh)['routes']

    ens = VisualPlaceCellEnsemble.load(ens_path)
    # No clip. The clip is a line on the chart, not a filter on the data:
    # applying it here would throw away exactly the part of the response
    # the study is about.
    ens.set_clip(0.0)
    if ens.peaks is None:
        raise SystemExit('this ensemble carries no per-cell peaks')
    if ens.scales is None:
        raise SystemExit(f'{ens_path} carries no channel scales, so its '
                         f'feature space cannot be reproduced. Refit it.')

    blocks, xy = ch.load_channel_blocks(data, lidar_max_range=8.0,
                                        lidar_sentinel=-1.0,
                                        lidar_mask_channel=True)
    # The ENSEMBLE's own divisors, never re-measured here, for the reason
    # cell_field_maps gives: scales measured on this handful of waypoints
    # would put them at a different radius from the origin than the
    # centroids sit at, and every response would be wrong.
    X, _ = ch.assemble(blocks, list(ens.channels), normalize=True,
                       scales=list(ens.scales), return_scales=True)
    if X.shape[1] != ens.feature_dim:
        raise SystemExit(f'assembled {X.shape[1]} features against an '
                         f'ensemble of {ens.feature_dim}; the dataset and '
                         f'the ensemble are not from the same collection')
    print(f'{len(xy)} waypoints, {ens.n_cells} cells, '
          f'{ens.feature_dim} features')

    raw = ens.activate(X, normalize=None)
    peaks = np.asarray(ens.peaks, dtype=np.float64)
    share = raw.astype(np.float64) / peaks[None, :]

    # Match each planned waypoint to the row rendered for it. Rendering
    # rounds nothing, but the CSV did, so nearest wins rather than exact.
    tree_xy = np.asarray(xy, dtype=np.float64)
    states, out_routes = [], []
    for r in routes:
        ids = []
        for px, py in r['points']:
            k = int(np.argmin((tree_xy[:, 0] - px) ** 2
                              + (tree_xy[:, 1] - py) ** 2))
            d = float(np.hypot(tree_xy[k, 0] - px, tree_xy[k, 1] - py))
            if d > 0.05:
                print(f'  WARNING: waypoint ({px:.2f}, {py:.2f}) has no '
                      f'rendered row nearer than {d:.3f} m; skipped')
                continue
            ids.append(len(states))
            o = np.argsort(-share[k])[:args.top]
            states.append(dict(
                x=round(float(tree_xy[k, 0]), 3),
                y=round(float(tree_xy[k, 1]), 3),
                cells=[int(c) for c in o],
                share=[round(float(share[k, c]), 4) for c in o],
                raw=[round(float(raw[k, c]), 5) for c in o],
                peak=[round(float(peaks[c]), 5) for c in o]))
        out_routes.append(dict(
            name=f'route {r["route"]}: ({r["start"][0]:.1f}, '
                 f'{r["start"][1]:.1f}) to ({r["goal"][0]:.1f}, '
                 f'{r["goal"][1]:.1f})', states=ids))
        n_on = [sum(1 for v in states[i]['share'] if v >= 0.5) for i in ids]
        print(f'  route {r["route"]}: {len(ids):3d} waypoints, '
              f'median {int(np.median(n_on))} cells over the clip at '
              f'alpha 0.5, {sum(1 for v in n_on if v == 0)} with none')

    # Named after the LIBRARY, not the arena. Two populations are measured
    # over the same waypoints -- place cells from the camera, boundary
    # cells from the lidar -- and an arena-named file would mean whichever
    # ran second silently became both.
    lib = os.path.splitext(os.path.basename(ens_path))[0]
    out = args.out or (f'{REPO}/data/vpce/alpha_study/'
                       f'{lib}_path_activations.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as fh:
        json.dump(dict(arena=args.arena, lib=lib, n_cells=int(ens.n_cells),
                       channels=list(ens.channels or ()),
                       states=states, routes=out_routes),
                  fh, separators=(',', ':'))
    print(f'  -> {out}  ({os.path.getsize(out)/1e6:.2f} MB)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
