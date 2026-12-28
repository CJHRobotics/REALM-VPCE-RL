#!/usr/bin/env python3
"""The eight boundary cells over the held-out grid and the planned routes.

The boundary-cell half of the alpha study. It is the counterpart of
`alpha_sweep.py` + `path_activations.py`, and it is a separate script rather
than a flag on those because the population it measures is not a fitted
library and has none of the machinery those two exist to drive.

WHAT IS DIFFERENT ABOUT THIS POPULATION, and why it needs almost nothing.

  * No fit. A boundary cell is eight lines of arithmetic on the range image
    (`place_cell_lib/boundary_cells.py`), so there is no ensemble to load,
    no centroid, no feature matrix, no GPU, and no training positions for
    the held-out grid to be held out FROM. Every location is out of sample
    because there was never a sample.
  * No clustering. This is what replaced the lidar-channel library, which
    ran the camera channels' agglomeration over a 360-beam scan. That fit is
    gone from this study: see the note at the end of this docstring.
  * Eight cells, not a thousand, so the whole output is a few megabytes and
    the page can be rebuilt from it on a laptop. That is the point of
    writing arrays here and drawing them in `alpha_study.py` rather than
    shipping sprites: the expensive half of the study is the Webots render
    and the place-cell readout, and nothing about the boundary cells should
    make you re-run either to change a colour.

WHAT ALPHA MEANS HERE. The same thing it means everywhere else in the study:
a cell is on where `response >= alpha * that cell's own peak over the
arena`. For a proximity cell the peak is reached where the robot gets
closest to a surface in that direction, so the clip is a distance threshold
and the active region is a BAND along the boundary. The maps written here
are therefore alpha-free -- one readout serves the whole sweep, exactly as
the share-of-own-peak trick does for the place cells -- and `alpha_study.py`
applies the clip when it draws.

THREE REDUCERS, swept together. A wedge holds 45 beams and there is more
than one defensible way to turn them into one number (`REDUCERS`); all three
are computed because the marginal cost is one pass over an array of floats,
and the page offers them as a toggle. 'min' is the default and the one tied
to the action mask.

    # on the cluster, where the renders are
    python analysis/boundary_cell_sweep.py --arena circ_lm10_r10_o10_tex \\
        --dataset data/vpce/collect_data/circ_lm10_r10_o10_tex_heldout.h5 \\
        --paths   data/vpce/collect_data/circ_lm10_r10_o10_tex_paths.h5

    # anywhere, from the arena geometry alone
    python analysis/boundary_cell_sweep.py --arena circ_lm10_r10_o10_tex \\
        --geometry

--geometry casts the scans analytically off the world XML instead of reading
a render (`simulation_lib/arena_geometry.py`). It is not a demo mode and
nothing in it is fabricated -- the arena is the real one and the ray cast
returns the distance to the real surfaces -- but it is not the sensor
either: no noise, no quantisation, and the 0.1 m thick internal barriers are
cast as centre lines, so a reading onto a barrier's face is up to 0.05 m
long. Everything downstream of the scan is the same imported code in both
modes. The output records which it was and the page says so on every view.

THE OLD VECTOR BOUNDARY CELLS. Until now this study carried a second fitted
library, agglomerated over the lidar channel and called the vector boundary
cells. It is not swept any more. The name was always aspirational -- a cell
tuned to the whole 360-beam signature at once is not tuned to a distance in
a direction, which is what makes a boundary cell a VECTOR cell -- and the
population here is the thing that name was reaching for. The lidar channel
itself is untouched and `CHANNEL_SETS['lidar']` still fits, so the old
library can be rebuilt for a comparison; it is just not what the study
draws.
"""

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from realm_tools.place_cell_lib import rules as R                # noqa: E402
from realm_tools.place_cell_lib.boundary_cells import (          # noqa: E402
    BoundaryVectorCells, REDUCERS, REDUCER_NOTES, wedge_min)
from realm_tools.robot_lib.navigation_tools import (              # noqa: E402
    ACTION_LABELS, ACTION_LABELS_LONG, N_ACTIONS)
from realm_tools.simulation_lib.arena_geometry import (           # noqa: E402
    cast_scan, surfaces_from_xml)
from realm_tools.simulation_lib.arena_paths import arena_xml      # noqa: E402


def arena_root(arena):
    """The world XML root, or None. Resolved against the repo, not the cwd.

    cell_field_maps makes the same point: a relative path tested from
    anywhere but the repo root falls through to inferring the arena from the
    sampled positions, which understates the floor by the collection
    keep-out and shifts every bin edge.
    """
    p = arena_xml(arena, REPO)
    if not os.path.isabs(p):
        p = os.path.join(REPO, p)
    return ET.parse(p).getroot() if os.path.exists(p) else None


def positions_from_csv(path):
    """(n, 2) positions from a study_positions.py CSV."""
    import pandas as pd
    df = pd.read_csv(path)
    return np.stack([df['x'].to_numpy(dtype=np.float64),
                     df['y'].to_numpy(dtype=np.float64)], axis=1)


def scans_for(arena, dataset, csv_fallback, label):
    """(lidar, xy, source): the range images, from a render or from geometry.

    `dataset` wins when it is given. Otherwise the positions come from the
    study CSV and the scans from the analytic cast, which is what makes the
    page buildable without a cluster render -- see the module docstring for
    exactly what that costs.
    """
    if dataset:
        from realm_tools.place_cell_lib.channels import load_lidar
        path = dataset if os.path.isabs(dataset) else os.path.join(REPO, dataset)
        if not os.path.exists(path):
            raise SystemExit(f'no dataset at {path}')
        lidar, xy = load_lidar(path)
        print(f'  {label}: {len(xy)} rendered locations, '
              f'{lidar.shape[1]} beams   [{os.path.basename(path)}]')
        return lidar, xy.astype(np.float64), 'lidar'

    root = arena_root(arena)
    if root is None:
        raise SystemExit(f'--geometry needs {arena}\u2019s world XML and it '
                         f'is not on disk')
    if not os.path.exists(csv_fallback):
        raise SystemExit(
            f'no positions at {csv_fallback}\n  Make them first:  python '
            f'analysis/study_positions.py --arena {arena}')
    radius, barriers = surfaces_from_xml(root)
    xy = positions_from_csv(csv_fallback)
    print(f'  {label}: {len(xy)} positions, cast against r = {radius:g} m '
          f'and {len(barriers)} barriers   [GEOMETRY, not a render]')
    return cast_scan(xy, radius, barriers), xy, 'geometry'


def grid_for(arena, xy):
    """The same floor grid the place-cell sweep bins into.

    Through `build_env` / `resolve_grid_cfg` / `_grid_setup`, not a second
    implementation, because the floor view puts a boundary-cell count and a
    place-cell count in the same bin and adds them. A grid that differed by
    one bin edge would make that sum a lie that looked entirely normal.
    """
    env = R.build_env(xy.astype(np.float32), arena_root(arena))
    C = R.resolve_grid_cfg(None, xy.astype(np.float32), env)
    G = R._grid_setup(env, C)
    occupied = np.zeros(G['gx'] * G['gy'], dtype=bool)
    occupied[R._bin_indices(xy, G)] = True
    G['occupied'] = occupied.reshape(G['gx'], G['gy'])
    return G


def bin_maps(act, xy, G):
    """(n_cells, gx, gy): each cell's PEAK response in each bin.

    Peak, not mean, because that is what `environment_readout` does for the
    place cells and the two are counted against each other bin for bin. The
    empty-bin fill is the same one too, so a bin that happens to hold no
    sample does not punch a dark speck through a band.
    """
    flat = R._bin_indices(xy, G)
    n_bins = G['gx'] * G['gy']
    out = np.zeros((act.shape[1], n_bins), dtype=np.float32)
    for j in range(act.shape[1]):
        np.maximum.at(out[j], flat, act[:, j].astype(np.float32))
    return np.stack([R._fill_empty_bins(out[j].reshape(G['gx'], G['gy']),
                                        G['occupied'], G['in_env'])
                     for j in range(act.shape[1])])


def sweep_maps(lidar, xy, G, action_length, rings, chunk=8192):
    """{reducer: (8, gx, gy)} over the floor, plus the cells that made them.

    Chunked over locations for the same reason the ray cast is: 'subtend'
    expands the scan to (n, 8, 45, rings) in float64, which at 33,000
    locations is a gigabyte for an answer that is 8 columns wide.
    """
    maps, cells = {}, {}
    for red in REDUCERS:
        c = BoundaryVectorCells(preferred_distances=rings,
                                action_length=action_length, reduce=red)
        act = np.empty((len(xy), c.n_cells), dtype=np.float32)
        for s in range(0, len(xy), chunk):
            act[s:s + chunk] = c.activate(lidar[s:s + chunk], heading_index=0)
        m = bin_maps(act, xy, G)
        inside = m[:, G['in_env']]
        maps[red], cells[red] = m, c
        print(f'    {red:8s} peaks ' + ' '.join(
            f'{ACTION_LABELS[k]}={inside[k].max():.2f}'
            for k in range(min(c.n_cells, N_ACTIONS))))
    return maps, cells


def route_states(lidar, xy, routes, action_length, rings, tol=0.05):
    """Per-waypoint activations for every reducer, matched to the routes.

    Nearest rendered row wins rather than an exact coordinate match: the
    render rounds nothing but the CSV did. Same rule, same tolerance, as
    `path_activations.py`, so the place-cell bars and the boundary-cell bars
    under them are the same waypoint.
    """
    acts = {}
    for red in REDUCERS:
        c = BoundaryVectorCells(preferred_distances=rings,
                                action_length=action_length, reduce=red)
        acts[red] = c.activate(lidar, heading_index=0)
    cells = c                                      # the last one; same geometry
    rng = wedge_min(lidar)                                      # (n, 8) wedges
    # Wedge -> action, the one map, taken from the population rather than
    # rewritten: at heading 0 the two frames are MIRRORED, not equal.
    rng_act = cells._to_action_frame(rng[:, :, None], 0)[:, :, 0]
    clear = cells.blocked_mask(lidar, heading_index=0)

    states, out = [], []
    for r in routes:
        ids = []
        for px, py in r['points']:
            k = int(np.argmin((xy[:, 0] - px) ** 2 + (xy[:, 1] - py) ** 2))
            d = float(np.hypot(xy[k, 0] - px, xy[k, 1] - py))
            if d > tol:
                print(f'  WARNING: waypoint ({px:.2f}, {py:.2f}) has no row '
                      f'nearer than {d:.3f} m; skipped')
                continue
            ids.append(len(states))
            states.append(dict(
                x=round(float(xy[k, 0]), 3), y=round(float(xy[k, 1]), 3),
                act={red: [round(float(v), 4) for v in acts[red][k]]
                     for red in REDUCERS},
                # The nearest range in each wedge, for the label over each
                # bar. It belongs to 'min'; 'subtend' reports no single
                # distance at all, which is why the page names the reducer
                # beside it.
                rng=[None if not np.isfinite(v) else round(float(v), 3)
                     for v in rng_act[k]],
                blocked=[int(v == 0) for v in clear[k]]))
        out.append(dict(name=f'route {r["route"]}: ({r["start"][0]:.1f}, '
                             f'{r["start"][1]:.1f}) to ({r["goal"][0]:.1f}, '
                             f'{r["goal"][1]:.1f})', states=ids))
        n_blocked = [sum(states[i]['blocked']) for i in ids]
        print(f'  route {r["route"]}: {len(ids):3d} waypoints, median '
              f'{int(np.median(n_blocked)) if ids else 0} of 8 actions '
              f'blocked')
    return states, out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arena', default='circ_lm10_r10_o10_tex')
    ap.add_argument('--dataset', default=None,
                    help='the rendered held-out grid, from collect_data. '
                         'Without it, --geometry')
    ap.add_argument('--paths', default=None,
                    help='the rendered route waypoints. Without it, '
                         '--geometry')
    ap.add_argument('--geometry', action='store_true',
                    help='cast the scans off the arena XML instead of '
                         'reading a render; see the module docstring for '
                         'what that is and is not')
    ap.add_argument('--routes', default=None,
                    help='<arena>_paths.json from study_positions.py')
    ap.add_argument('--action-length', type=float, default=None,
                    help='the robot\u2019s action length, which sets the '
                         'clearance the tuning is anchored to. Default is '
                         'channels.BVC_ACTION_LENGTH, the collection\u2019s')
    ap.add_argument('--rings', default=None,
                    help='comma list of preferred distances in metres; '
                         'default is channels.BVC_RINGS, the single '
                         'proximity ring of 8')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--study-dir', default=None)
    args = ap.parse_args()

    from realm_tools.place_cell_lib.channels import (BVC_ACTION_LENGTH,
                                                     BVC_RINGS)
    action_length = (args.action_length if args.action_length is not None
                     else BVC_ACTION_LENGTH)
    rings = ([float(v) for v in args.rings.split(',')] if args.rings
             else list(BVC_RINGS))
    if args.geometry and (args.dataset or args.paths):
        raise SystemExit('--geometry and --dataset/--paths are alternatives: '
                         'pass one or the other, so the output cannot be '
                         'half measured and half cast')
    if not (args.geometry or args.dataset or args.paths):
        raise SystemExit('pass --dataset (and --paths), or --geometry to '
                         'cast the scans off the arena XML')

    out_dir = args.out_dir or f'{REPO}/analysis/figures/alpha_sweep'
    study = args.study_dir or f'{REPO}/data/vpce/alpha_study'
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(study, exist_ok=True)

    probe = BoundaryVectorCells(preferred_distances=rings,
                                action_length=action_length)
    print(f'{probe!r}')
    for red in REDUCERS:
        print(f'  {red:8s} {REDUCER_NOTES[red]}')

    # --- the floor ---------------------------------------------------------
    print('\n--- the held-out grid ---')
    lidar, xy, source = scans_for(
        args.arena, args.dataset,
        f'{study}/{args.arena}_heldout_positions.csv', 'held-out grid')
    G = grid_for(args.arena, xy)
    print(f'  grid {G["gx"]}x{G["gy"]} at {G["bin_m"]:.4f} m, '
          f'{int(G["in_env"].sum())} bins on the floor')
    maps, cells = sweep_maps(lidar, xy, G, action_length, rings)

    stack = np.stack([maps[r] for r in REDUCERS])        # (n_red, 8, gx, gy)
    peaks = np.stack([maps[r][:, G['in_env']].max(axis=1) for r in REDUCERS])
    npz = f'{out_dir}/{args.arena}_bvc_maps.npz'
    np.savez_compressed(
        npz,
        maps=stack.astype(np.float32),
        peaks=peaks.astype(np.float32),
        reducers=np.array(REDUCERS),
        labels=np.array(ACTION_LABELS),
        labels_long=np.array(ACTION_LABELS_LONG),
        rings=np.asarray(rings, dtype=np.float32),
        in_env=G['in_env'], occupied=G['occupied'],
        xc=np.asarray(G['xc'], dtype=np.float32),
        yc=np.asarray(G['yc'], dtype=np.float32),
        bin_m=np.float32(G['bin_m']),
        n_loc=np.int32(len(xy)),
        n_cells=np.int32(probe.n_cells),
        clearance=np.float32(probe.clearance),
        sigma_0=np.float32(probe.sigma_0),
        action_length=np.float32(action_length),
        arena=np.str_(args.arena),
        source=np.str_(source))
    print(f'  -> {npz}  ({os.path.getsize(npz)/1e6:.2f} MB)')

    # --- the routes --------------------------------------------------------
    routes_path = args.routes or f'{study}/{args.arena}_paths.json'
    if not os.path.exists(routes_path):
        print(f'\nno routes at {routes_path}, so no path view. Make them: '
              f'python analysis/study_positions.py --arena {args.arena}')
        return 0
    with open(routes_path) as fh:
        routes = json.load(fh)['routes']

    print('\n--- the planned routes ---')
    plidar, pxy, psource = scans_for(
        args.arena, args.paths,
        f'{study}/{args.arena}_path_positions.csv', 'route waypoints')
    if psource != source:
        raise SystemExit(f'the floor came from the {source} and the routes '
                         f'from the {psource}; one page cannot carry both')
    states, out_routes = route_states(plidar, pxy, routes, action_length,
                                      rings)
    pj = f'{study}/{args.arena}_bvc_path_activations.json'
    with open(pj, 'w') as fh:
        json.dump(dict(arena=args.arena, source=source,
                       reducers=list(REDUCERS),
                       reducer_notes=REDUCER_NOTES,
                       labels=list(ACTION_LABELS),
                       labels_long=list(ACTION_LABELS_LONG),
                       rings=rings, n_cells=int(probe.n_cells),
                       clearance=round(probe.clearance, 4),
                       sigma_0=round(probe.sigma_0, 5),
                       states=states, routes=out_routes),
                  fh, separators=(',', ':'))
    print(f'  -> {pj}  ({os.path.getsize(pj)/1e6:.2f} MB)')
    print(f'\nnow build the page:\n  python analysis/alpha_study.py '
          f'--arena {args.arena}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
