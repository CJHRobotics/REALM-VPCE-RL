#!/usr/bin/env python3
"""The alpha study as one page: the cells, the floor, and a walked path.

Three views under one alpha slider, because they are three readings of the
same cut and the question is how they move together.

  cells      every cell's map, as the sweep already draws it, with a
             second mode: the BINARY region a clip at this alpha leaves.
             The graded map says how strongly a cell answers; the binary
             one says where it is on at all, which is the only thing the
             encoder passes downstream.
  floor      how many cells answer at each place, for each population and
             for the two TOGETHER, and how much floor none of them reach.
  path       a route the agent could walk, and at every step along it the
             response of all 994 place cells against the bar each has to
             clear, with the eight boundary cells underneath.

TWO POPULATIONS, and they are not the same KIND of thing. That is the point
of putting them on one page.

  place cells      994 cells agglomerated over hog + colour histogram, each
                   an RBF on a centroid in a 34,336-dimensional feature
                   space, clipped at alpha times its own peak. A cell is a
                   remembered view, and its field is wherever the arena
                   looks enough like that view.

  boundary cells   8 cells, no fit at all: a Gaussian on the distance to
                   the nearest surface in one 45-degree wedge of the lidar,
                   one wedge per action. A cell is a DIRECTION, and its
                   field is a band along whatever boundary lies that way.
                   See place_cell_lib/boundary_cells.py.

So the comparison is not "which library is better". A place cell tells the
agent WHERE it is and goes quiet where the arena is featureless; a boundary
cell tells it WHAT IS NEARBY and goes quiet in the middle of the floor. The
floor view is where that shows: the two dead regions are in different
places, and the combined panel is how much of each the other covers.

WHAT HAPPENED TO THE OLD VECTOR BOUNDARY CELLS. This page used to carry a
second FITTED library, the same agglomeration run over the 360-beam lidar
channel instead of the camera channels, under the name 'vector boundary
cells'. It is gone. The name was aspirational -- a cell tuned to the whole
range signature at once is not tuned to a distance in a direction, and that
conjunction is what makes a boundary cell a vector cell -- and the eight
cells here are the thing it was reaching for, with a published model behind
them rather than a k-means. The lidar channel is untouched and that library
can still be fitted; it is simply not what the study draws.
`boundary_cell_sweep.py` says the same thing from the other side.

WHAT THE BAR CHART IS PLOTTED IN, and why it makes the sweep free. A cell
survives when `raw >= alpha * its own peak`, so dividing its response by
its own peak puts every cell on one axis where the clip is a horizontal
line AT ALPHA. The bars never move as alpha changes; only the line does.
One encode per location therefore serves every alpha, which is also why
the render job behind this page is one pass and not eleven. The boundary
cells' maps are alpha-free for exactly the same reason.

    python analysis/alpha_study.py --arena circ_lm10_r10_o10_tex

INPUTS, and where each comes from:

    <lib>_alpha_facts.json      alpha_sweep.py        place-cell sprites
    <lib>_alpha_coverage.npz    alpha_sweep.py        place-cell floor
    <lib>_path_activations.json path_activations.py   place-cell path
    <arena>_bvc_maps.npz        boundary_cell_sweep.py
    <arena>_bvc_path_activations.json   boundary_cell_sweep.py

The boundary-cell pair is small and can be rebuilt anywhere -- with
--geometry it needs no Webots render at all -- so the page keeps building
if they are missing and says on every view that they are.

DEMO DATA. Run with --demo and it builds from what is already on this
machine: the existing sweep's sprites (collection lattice, alphas 0.05 to
0.50), the binary mode derived from those sprites' own alpha channel, and
the path view from the mask probe's greedy trajectories rather than the A*
routes. Every number in it is real; none of it is the held-out sampling the
study needs, and the page says so on every view.
"""

import argparse
import base64
import io
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))

import cv2                                                     # noqa: E402
import matplotlib                                              # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402

from alpha_sweep import GHOST_ALPHA, clip_facts, coverage_map  # noqa: E402
from cell_field_maps import ELLIPSE_COLOR                      # noqa: E402
from coverage_maps import RAMP, RAMP_FLOOR, panel_facts, rgba_panel  # noqa: E402
from realm_tools.place_cell_lib.field_plots import draw_env     # noqa: E402
from realm_tools.robot_lib.navigation_tools import (            # noqa: E402
    ACTION_LABELS, ACTION_LABELS_LONG, COMPASS_GRID_3X3, COMPASS_ORDER,
    N_ACTIONS)
from realm_tools.place_cell_lib.scale_balance import tag as btag  # noqa: E402
from realm_tools.rl_lib.path_plots import env_from_xml          # noqa: E402
from realm_tools.simulation_lib.arena_paths import arena_xml    # noqa: E402

TOP_N = 60

# The two populations' colours, used wherever both appear at once. Cyan
# reads as the camera population throughout the rest of the project (it is
# the ellipse colour), so the boundary cells take the amber the binary view
# already uses for 'on'. Far enough apart to survive deuter- and
# protanopia; `dim` is the same hue for a bar below the clip.
PC_TINT, PC_DIM = '#00e5ff', '#4a6b7a'
BVC_TINT, BVC_DIM = '#ffb445', '#6d5a38'

# Solid where the clip keeps the cell, a whisper where it does not. The
# whisper is not decoration: a binary panel with nothing outside the region
# gives no sense of how much of the arena the region is a part of.
# Amber, not blue: the ellipse is drawn over this region in #00e5ff and a
# blue region under a cyan line is one shape at tile size.
ON_BGR = (59, 176, 255)
OFF_BGR = (58, 50, 44)
ON_RGB = '#ffb03b'
OFF_RGB = '#2c323a'

# Montage tile, in pixels. Eight cells, so this can afford to be three
# times the place-cell sprite's 120 px and still write a smaller file.
BVC_TILE_PX = 200


# ------------------------------------------------------------ place cells

def binary_sprite(src, dst):
    """The clip mask of an existing sprite, as its own sheet.

    The sweep draws the graded map with the kept region at full opacity and
    the rest at GHOST_ALPHA, so the sprite's ALPHA CHANNEL already is the
    binary answer -- 255 kept, 71 clipped away, 0 off the floor. Rebuilding
    from it needs no response map and cannot disagree with the graded view,
    because it is the same pixels.

    The ellipse is lifted out first and put back last. It is drawn opaque,
    so by alpha alone it is indistinguishable from the kept region, and at
    a high alpha it runs outside that region -- folding it in would widen
    the mask by a line's width exactly where the mask is being measured.
    """
    im = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if im is None or im.shape[2] != 4:
        raise SystemExit(f'{src} is not an RGBA sprite')
    a = im[:, :, 3]
    want = np.array([int(ELLIPSE_COLOR[5:7], 16),     # B
                     int(ELLIPSE_COLOR[3:5], 16),     # G
                     int(ELLIPSE_COLOR[1:3], 16)])    # R
    ell = (np.abs(im[:, :, :3].astype(np.int16) - want).sum(axis=2) < 40) \
        & (a > 250)
    keep = (a > 250) & ~ell
    ghost = (a > 0) & (a <= 250) & ~ell
    out = np.zeros_like(im)
    out[keep] = (*ON_BGR, 255)
    out[ghost] = (*OFF_BGR, 255)
    out[ell] = (*want.tolist(), 255)
    cv2.imwrite(dst, out, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return os.path.getsize(dst)


# ----------------------------------------------------------------- floor

def arena_env(arena):
    """(env, xml_root) for drawing, or (None, None). Resolved against REPO."""
    p = arena_xml(arena, REPO)
    if not os.path.isabs(p):
        p = os.path.join(REPO, p)
    if not os.path.exists(p):
        return None, None
    root = ET.parse(p).getroot()
    return env_from_xml(root), root


def cover_payload(cover, in_env, occupied, xc, yc, bin_m, frames, arena,
                  out_dir, stem, n_cells):
    """Panels and per-alpha statistics for one count stack.

    `cover` is (n_alpha, gx, gy) of HOW MANY CELLS ARE ON in each bin. The
    stack is all this needs -- it is deliberately ignorant of which
    population produced it, so the place cells, the boundary cells and the
    two added together go through one function and cannot be drawn to
    different conventions.

    Panels are written as PNG files beside the sprites rather than inlined.
    With three populations and three reducers the floor view is 77 panels; at
    80 kB of base64 each that would have been six megabytes of data URL in a
    page whose sprites are already alongside it.
    """
    env, root = arena_env(arena)
    bin_area = float(bin_m) ** 2
    top = int(max(1, cover.max()))
    cmap = matplotlib.colors.ListedColormap(
        plt.get_cmap(RAMP)(np.linspace(RAMP_FLOOR, 1.0, 256)))
    norm = matplotlib.colors.Normalize(vmin=1, vmax=top)

    panels, stats = [], []
    for k, (al, be) in enumerate(frames):
        cov = cover[k].astype(np.int32)
        med, dead, _ = panel_facts(cov, in_env, occupied)
        vals = cov[in_env & occupied]
        n_dead = int((vals == 0).sum())
        name = (f'{stem}_alpha{btag(al)}'
                + ('' if be == 0 else f'_b{btag(be)}') + '_floor.png')
        out = f'{out_dir}/{name}'
        fig = plt.figure(figsize=(4.4, 4.4), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(np.transpose(rgba_panel(cov, in_env, occupied, cmap, norm),
                               (1, 0, 2)), origin='lower',
                  interpolation='nearest',
                  extent=(xc[0], xc[-1], yc[0], yc[-1]), zorder=1)
        if env is not None:
            draw_env(ax, env, root)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
        ax.axis('off')
        fig.savefig(out, dpi=100, facecolor='white')
        plt.close(fig)
        panels.append(name)
        stats.append(dict(alpha=round(float(al), 4),
                          beta=round(float(be), 4), med=int(med),
                          mean=round(float(vals.mean()), 1),
                          mx=int(vals.max()), dead_bins=n_dead,
                          dead_m2=round(n_dead * bin_area, 2),
                          dead_pct=round(100.0 * dead, 2)))
    return dict(panels=panels, stats=stats, top=top, n_cells=int(n_cells),
                sampled_m2=round(float((in_env & occupied).sum() * bin_area), 1),
                unsampled_m2=round(float((in_env & ~occupied).sum() * bin_area), 1))


# --------------------------------------------------------- boundary cells

def compass_montage(maps, in_env, xc, yc, alpha, mode, arena, out, label,
                    gamma=0.5):
    """The eight boundary cells laid out as a compass, as one PNG.

    THE LAYOUT IS THE ARGUMENT. A row of eight panels says nothing about
    what the eight are; the same eight placed north-up, east-right say it
    without a caption, because each cell's band then sits on the side of
    its own panel that the panel sits on in the montage. The permutation
    comes from `COMPASS_GRID_3X3` in navigation_tools, where the action
    frame is defined, rather than from a literal here.

    One image rather than a sprite sheet the page slices: eight tiles in a
    fixed arrangement is a picture, and a picture the browser can draw with
    one <img> needs no CSS background arithmetic to go wrong.
    """
    env, root = arena_env(arena)
    ext = (xc[0], xc[-1], yc[0], yc[-1])
    dpi = 100.0
    fig, axes = plt.subplots(3, 3, squeeze=False,
                             figsize=(3 * BVC_TILE_PX / dpi,
                                      3 * BVC_TILE_PX / dpi))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.01,
                        hspace=0.01)
    for ax in axes.ravel():
        ax.axis('off')
        ax.set_aspect('equal')

    for slot, cell in enumerate(COMPASS_GRID_3X3):
        ax = axes[slot // 3][slot % 3]
        if cell is None:
            compass_key(ax, alpha, mode, label)
            continue
        vals = np.where(in_env, maps[cell], 0.0)
        peak = float(vals.max())
        keep = ((vals >= alpha * peak) & in_env if peak > 0
                else np.zeros_like(vals, dtype=bool))
        if mode == 'binary':
            rgba = np.zeros(vals.shape + (4,))
            rgba[..., :3] = matplotlib.colors.to_rgb(OFF_RGB)
            rgba[keep, :3] = matplotlib.colors.to_rgb(ON_RGB)
            rgba[..., 3] = in_env.astype(float)
        else:
            norm = matplotlib.colors.PowerNorm(
                gamma, vmin=0.0, vmax=peak if peak > 0 else 1.0)
            rgba = matplotlib.colormaps['magma'](norm(vals))
            rgba[..., 3] = np.where(in_env,
                                    np.where(keep, 1.0, GHOST_ALPHA), 0.0)
        ax.imshow(np.transpose(rgba, (1, 0, 2)), origin='lower',
                  interpolation='nearest', extent=ext, zorder=1)
        if env is not None:
            draw_env(ax, env, root)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.text(0.05, 0.95, ACTION_LABELS[cell], transform=ax.transAxes,
                ha='left', va='top', color='#ffffff', fontsize=14,
                fontweight='bold')
        ax.text(0.95, 0.95, f'cell {cell}', transform=ax.transAxes,
                ha='right', va='top', color='#8a8a8a', fontsize=8.5)
        # The arrow the panel's own letter names, drawn in the panel. The
        # letter alone makes the reader hold the compass in their head; the
        # arrow puts the direction next to the band it produced, and the
        # two sit on the same side of the tile.
        th = np.deg2rad(45.0 * cell)
        ax.annotate('', xycoords='axes fraction', textcoords='axes fraction',
                    xy=(0.13 + 0.055 * np.cos(th), 0.10 + 0.055 * np.sin(th)),
                    xytext=(0.13 - 0.055 * np.cos(th),
                            0.10 - 0.055 * np.sin(th)),
                    arrowprops=dict(arrowstyle='-|>', color='#ffffff',
                                    lw=1.3, shrinkA=0, shrinkB=0))
    fig.savefig(out, dpi=dpi, transparent=True)
    plt.close(fig)
    return os.path.getsize(out)


def compass_key(ax, alpha, mode, label):
    """The middle tile: what the arrangement means, and which frame it is in.

    The eight panels are an allocentric readout -- the collection reads its
    scan facing world east and `frame='action'` rotates the wedges into the
    action set, so cell k is "a surface at world bearing 45k", not "a
    surface to my left". Nothing else on the page says that, and a reader
    who assumes egocentric would read every panel backwards.
    """
    ax.set_xlim(-1.0, 1.0); ax.set_ylim(-1.0, 1.0)
    # Everything is clipped to the tile: this axes is one cell of a 3x3
    # montage with no padding, so a string a little too wide for it does
    # not overflow quietly -- it lands on top of the panel next door.
    ax.text(0, 0.95, 'north up, east right', ha='center', va='top',
            color='#cfcfcf', fontsize=8, clip_on=True)
    for cell in range(N_ACTIONS):
        th = np.deg2rad(45.0 * cell)
        ax.annotate('', xy=(0.42 * np.cos(th), 0.42 * np.sin(th)),
                    xytext=(0.08 * np.cos(th), 0.08 * np.sin(th)),
                    arrowprops=dict(arrowstyle='-|>', color='#7a7a7a', lw=1.0,
                                    shrinkA=0, shrinkB=0))
        ax.text(0.58 * np.cos(th), 0.58 * np.sin(th), ACTION_LABELS[cell],
                ha='center', va='center', color='#cfcfcf', fontsize=8.5,
                clip_on=True)
    for dy, txt, col in ((-0.66, 'the world frame', '#7a7a7a'),
                         (-0.79, label, '#9a9a9a'),
                         (-0.92, f'\u03b1 = {alpha:.2f}  \u00b7  {mode}',
                          '#9a9a9a')):
        ax.text(0, dy, txt, ha='center', va='top', color=col, fontsize=7.5,
                clip_on=True)


def build_boundary_cells(args, swept, alphas, pc_cover, pairs=None):
    """The boundary-cell payload: montages, floor panels, and the path rows.

    None when the sweep has not been run. That is not an error -- the page
    has to keep building from the place cells alone, and the view it would
    have filled says how to produce it.
    """
    npz_path = f'{swept}/{args.arena}_bvc_maps.npz'
    if not os.path.exists(npz_path):
        print(f'boundary cells: not swept, skipping (no {npz_path})')
        return None
    d = np.load(npz_path, allow_pickle=False)
    reducers = [str(r) for r in d['reducers']]
    in_env, occupied = d['in_env'], d['occupied']
    xc, yc, bin_m = d['xc'], d['yc'], float(d['bin_m'])
    source = str(d['source'])
    n_cells = int(d['n_cells'])
    print(f'boundary cells \u2014 {n_cells} cells, reducers '
          f'{", ".join(reducers)}, from the {source}')

    # THE GRIDS MUST BE THE SAME GRID. The floor view adds a place-cell
    # count and a boundary-cell count in the same bin, which is only a
    # number if the bins are the same bins. Both come from the same
    # held-out positions, so they agree -- but a mismatch here would be
    # invisible in the picture and wrong in every statistic.
    if pc_cover is not None:
        for k, mine in (('in_env', in_env), ('occupied', occupied),
                        ('xc', xc), ('yc', yc)):
            theirs = pc_cover[k]
            if mine.shape != theirs.shape or not np.allclose(mine, theirs):
                raise SystemExit(
                    f'the place-cell sweep and the boundary-cell sweep '
                    f'disagree about {k}: {np.shape(theirs)} against '
                    f'{np.shape(mine)}.\n  They were run over different '
                    f'positions, so the combined floor count would be '
                    f'meaningless. Re-run boundary_cell_sweep.py over the '
                    f'same --dataset alpha_sweep.py was given.')

    # Without an explicit grid this is a single beta column, which is what
    # a place-cell sweep from before the knob is.
    if pairs is None:
        pairs = [(float(a), 0.0) for a in alphas]

    reds, mtime = {}, os.path.getmtime(npz_path)
    for ri, red in enumerate(reducers):
        maps = d['maps'][ri]
        print(f'  {red}: montages')
        sheets = {}
        for mode in ('activity', 'binary'):
            names = []
            for al in alphas:
                name = (f'{args.arena}_bvc_{red}'
                        f'_alpha{int(round(float(al) * 1000)):03d}_{mode}.png')
                out = f'{swept}/{name}'
                if (not os.path.exists(out)
                        or os.path.getmtime(out) < mtime):
                    compass_montage(maps, in_env, xc, yc, float(al), mode,
                                    args.arena, out,
                                    f'{red} over the wedge')
                names.append(name)
            sheets[mode] = names

        print(f'  {red}: floor panels')
        cov = np.stack([coverage_map(maps, in_env, float(al))
                        for al in alphas])
        own = cover_payload(cov, in_env, occupied, xc, yc, bin_m,
                            [(a, 0.0) for a in alphas],
                            args.arena, swept, f'{args.arena}_bvc_{red}',
                            n_cells)
        comb = None
        if pc_cover is not None:
            # BETA IS A PLACE-CELL KNOB AND DOES NOT TOUCH THESE CELLS.
            # A boundary cell has no scale to balance -- all eight are one
            # size -- so its own count is the same in every beta column,
            # and the combined panel pairs each place-cell frame with the
            # boundary-cell frame at the SAME alpha. Indexing it by the
            # flat frame number instead would pair alpha 0.5 beta 0.15
            # with whatever the eleventh boundary frame happened to be.
            by_alpha = {round(float(a), 6): k for k, a in enumerate(alphas)}
            rows = [cov[by_alpha[round(float(a), 6)]] for a, _ in pairs]
            comb = cover_payload(
                np.stack(rows).astype(np.int32)
                + pc_cover['cover'].astype(np.int32),
                in_env, occupied, xc, yc, bin_m, pairs, args.arena, swept,
                f'{args.arena}_both_{red}',
                n_cells + int(pc_cover['n_cells']))

        # Per cell per alpha, the same four numbers alpha_sweep records for
        # a place cell, so the cells view can say what the clip did to a
        # band in the units it says it for a field.
        facts = [[clip_facts(maps[c], in_env, bin_m ** 2, float(al))
                  for c in range(n_cells)] for al in alphas]
        reds[red] = dict(sheets=sheets, cover=own, both=comb, facts=facts,
                         peaks=[round(float(v), 4) for v in d['peaks'][ri]])

    return dict(source=source, n_cells=n_cells, reducers=reducers,
                labels=[str(s) for s in d['labels']],
                labels_long=[str(s) for s in d['labels_long']],
                rings=[round(float(v), 3) for v in d['rings']],
                clearance=round(float(d['clearance']), 3),
                sigma_0=round(float(d['sigma_0']), 4),
                n_loc=int(d['n_loc']), reds=reds,
                paths=boundary_paths(args))


def boundary_paths(args):
    """Per-waypoint boundary-cell rows, or None."""
    pj = (args.bvc_paths_json
          or f'{REPO}/data/vpce/alpha_study/'
             f'{args.arena}_bvc_path_activations.json')
    if not os.path.exists(pj):
        print('  no boundary-cell path activations; the path view will '
              'carry the place cells alone')
        return None
    with open(pj) as fh:
        pay = json.load(fh)
    print(f'  path rows from {os.path.basename(pj)} '
          f'({len(pay["states"])} waypoints)')
    return dict(states=pay['states'], routes=pay['routes'],
                notes=pay.get('reducer_notes', {}))


# ------------------------------------------------------- place-cell build

def path_payload(probe, ens, top_n):
    """Raw response of every cell at every state, best first.

    Stored as the share of each cell's own peak, which is alpha-free: the
    clip is a line at alpha on that axis, so one pass here serves the whole
    sweep. The ranking is alpha-free for the same reason, so a fixed
    top-`n` is the same `n` cells at every alpha.
    """
    from replay_observation import blocks_from_strip
    keys = tuple(c for c in ens.channels if c != 'lidar')
    flags = dict(use_hog='hog' in ens.channels,
                 use_color_hist='color_hist' in ens.channels,
                 use_spatial='spatial' in ens.channels)
    peaks = np.asarray(ens.peaks, dtype=np.float64)
    z = np.load(f'{probe}/observations.npz')
    st, sp = z['start'], z['step']
    xs, ys = z['robot_x'], z['robot_y']
    states, routes = [], {}
    for n in range(len(st)):
        strip = f'{probe}/pano/{int(st[n])}_{int(sp[n]):04d}.jpg'
        raw = ens.encode(blocks_from_strip(strip, keys, flags),
                         normalize=None)[0].astype(np.float64)
        share = raw / peaks
        order = np.argsort(-share)[:top_n]
        states.append(dict(x=round(float(xs[n]), 3), y=round(float(ys[n]), 3),
                           cells=[int(c) for c in order],
                           share=[round(float(share[c]), 4) for c in order],
                           raw=[round(float(raw[c]), 5) for c in order],
                           peak=[round(float(peaks[c]), 5) for c in order]))
        routes.setdefault(int(st[n]), []).append(n)
        if n % 20 == 0:
            print(f'    {n}/{len(st)}', flush=True)
    return dict(states=states,
                routes=[dict(name=f'greedy path from start {k}', states=v)
                        for k, v in sorted(routes.items())])


def place_cell_paths(args, lib):
    """The route responses for the place cells, or None if there are none.

    Named after the LIBRARY rather than the arena, because an arena-named
    file dates from when one population was measured over these waypoints.
    It is still read, since that is what earlier runs wrote.
    """
    bank = lib[:-len('_heldout')] if lib.endswith('_heldout') else lib
    study = f'{REPO}/data/vpce/alpha_study'
    cands = [args.paths_json] if args.paths_json else []
    cands += [f'{study}/{bank}_path_activations.json',
              f'{study}/{args.arena}_path_activations.json']
    pj = next((c for c in cands if c and os.path.exists(c)), None)
    if pj is not None:
        print(f'  path responses from {os.path.basename(pj)}')
        with open(pj) as fh:
            pay = json.load(fh)
        return dict(states=pay['states'], routes=pay['routes'])

    print('  path responses by replaying the probe\u2019s panoramas')
    from realm_tools.place_cell_lib.place_cells import VisualPlaceCellEnsemble
    ens_path = f'{REPO}/data/vpce/place_fields/{bank}.h5'
    if not os.path.exists(ens_path):
        raise SystemExit(
            f'no path activations at {cands[-1]} and no ensemble at '
            f'{ens_path} to fall back with.\n  Copy one down:\n'
            f"    scp 'gaivi:REALM-VPCE-RL/data/vpce/place_fields/"
            f"{bank}.h5' data/vpce/place_fields/")
    ens = VisualPlaceCellEnsemble.load(ens_path)
    ens.set_clip(0.0)
    return path_payload(f'{REPO}/data/vpce/mask_probe/{args.probe}',
                        ens, args.top)


def build_place_cells(args, swept):
    """The place-cell population's sprites, floor panels and path rows.

    Most specific candidate first: the held-out sweep of the eff15 library
    is what this study is for. The last two are fit_place_fields' OWN
    default name, so a library fitted without --out is still found rather
    than silently reported as absent.
    """
    cands = ([args.lib] if args.lib
             else [f'{args.arena}_visual_eff15_heldout',
                   f'{args.arena}_visual_eff15',
                   f'{args.arena}_visual_heldout',
                   f'{args.arena}_visual'])
    lib = next((c for c in cands
                if os.path.exists(f'{swept}/{c}_alpha_facts.json')), None)
    if lib is None:
        raise SystemExit(
            'no place-cell sweep facts. Run alpha_sweep.py first; looked '
            f'under {swept} for\n  '
            + '\n  '.join(f'{c}_alpha_facts.json' for c in cands))

    with open(f'{swept}/{lib}_alpha_facts.json') as fh:
        facts = json.load(fh)
    # FRAMES ARE A GRID NOW, swept beta-outer alpha-inner, and flattened.
    # A sweep from before the beta knob has neither key and no 'beta' on
    # its frames, so both default to the single column it actually is --
    # the page has to keep building from an older run.
    pairs = [(fr['alpha'], fr.get('beta', 0.0)) for fr in facts['frames']]
    alphas = facts.get('alphas') or sorted({a for a, _ in pairs})
    betas = facts.get('betas') or sorted({b for _, b in pairs})
    if len(pairs) != len(alphas) * len(betas):
        raise SystemExit(
            f'{lib} has {len(pairs)} frames for {len(alphas)} alphas x '
            f'{len(betas)} betas. The sweep was interrupted, or two runs '
            f'wrote into one facts file; re-run alpha_sweep.py.')
    print(f'place cells \u2014 {lib}: {facts["n_cells"]} cells, '
          f'alphas {alphas[0]:g}..{alphas[-1]:g}, betas '
          + ', '.join(f'{b:g}' for b in betas))

    print('  binary sheets from the sprites\u2019 own clip mask')
    binaries = []
    for fr in facts['frames']:
        src = f'{swept}/{fr["sprite"]}'
        dst = src.replace('_sprite.png', '_binary.png')
        if not os.path.exists(dst) or (os.path.getmtime(dst)
                                       < os.path.getmtime(src)):
            n = binary_sprite(src, dst)
            print(f'    alpha {fr["alpha"]:.2f}  {n/1e6:5.2f} MB', flush=True)
        binaries.append(os.path.basename(dst))

    print('  floor panels')
    cov = np.load(f'{swept}/{lib}_alpha_coverage.npz', allow_pickle=False)
    if len(cov['cover']) != len(pairs):
        raise SystemExit(
            f'{lib} has {len(cov["cover"])} coverage frames against '
            f'{len(pairs)} in the facts. They are from different runs; the '
            f'floor view would be labelled with the wrong alpha.')
    pay = cover_payload(cov['cover'], cov['in_env'], cov['occupied'],
                        cov['xc'], cov['yc'], float(cov['bin_m']), pairs,
                        args.arena, swept, f'{lib}_pc',
                        int(cov['n_cells']))
    return dict(
        alphas=alphas, betas=betas, lib=lib, n_cells=facts['n_cells'],
        # The pivot the sweep balanced about. The path view recomputes
        # alpha_eff in the browser from it and each cell's own a_eff, so
        # it must be the sweep's number and never a fresh median.
        area_ref=facts.get('area_ref'),
        grid=dict(cols=facts['cols'], rows=facts['rows'],
                  tile=facts['tile_px'],
                  cells=[c['cell'] for c in facts['cells']],
                  static=facts['cells'],
                  activity=[fr['sprite'] for fr in facts['frames']],
                  binary=binaries),
        cover=pay, paths=place_cell_paths(args, lib)), cov, pairs


# -------------------------------------------------------------------- cli

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arena', default='circ_lm10_r10_o10_tex')
    ap.add_argument('--lib', default=None,
                    help='place-cell library stem; default is whichever of '
                         '<arena>_visual_eff15_heldout and '
                         '<arena>_visual_eff15 has been swept')
    ap.add_argument('--demo', action='store_true',
                    help='build from the data already on this machine')
    ap.add_argument('--probe', default='circ_lm10_r10_o10_tex_ppo_s0_a50_vgl',
                    help='mask probe run the demo path view is built from')
    ap.add_argument('--paths-json', default=None,
                    help='<lib>_path_activations.json from '
                         'analysis/path_activations.py. Without it, and '
                         'without one in data/vpce/alpha_study, the path '
                         'view falls back to replaying the probe run\u2019s '
                         'saved panoramas, which is what --demo does')
    ap.add_argument('--bvc-paths-json', default=None,
                    help='<arena>_bvc_path_activations.json from '
                         'analysis/boundary_cell_sweep.py')
    ap.add_argument('--top', type=int, default=TOP_N)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    swept = f'{REPO}/analysis/figures/alpha_sweep'
    pc, pc_cov, pairs = build_place_cells(args, swept)
    alphas, betas = pc['alphas'], pc['betas']
    bvc = build_boundary_cells(args, swept, alphas, pc_cov, pairs)

    xml_path = arena_xml(args.arena, REPO)
    if not os.path.isabs(xml_path):
        xml_path = os.path.join(REPO, xml_path)
    root = ET.parse(xml_path).getroot()
    cw = root.find('circular_wall')
    env = dict(R=float(cw.get('radius')) if cw is not None else 10.0,
               segs=[[float(w.get('x1')), float(w.get('y1')),
                      float(w.get('x2')), float(w.get('y2'))]
                     for w in root.findall('wall')])
    planned = f'{REPO}/data/vpce/alpha_study/{args.arena}_paths.json'
    if os.path.exists(planned):
        with open(planned) as fh:
            env['planned'] = json.load(fh)['routes']

    out = args.out or f'{swept}/alpha_study.html'
    data = dict(arena=args.arena, alphas=alphas, betas=betas,
                demo=bool(args.demo), pc=pc, bvc=bvc, env=env,
                tints=dict(pc=PC_TINT, pc_dim=PC_DIM,
                           bvc=BVC_TINT, bvc_dim=BVC_DIM),
                compass=list(COMPASS_ORDER))
    with open(out, 'w') as fh:
        fh.write(TEMPLATE
                 .replace('__TITLE__', f'{args.arena} — alpha study')
                 .replace('__DATA__', json.dumps(data, separators=(',', ':'))))
    print(f'\n  -> {out}  ({os.path.getsize(out)/1e6:.1f} MB, sprites and '
          f'panels alongside)')
    print(f'     place cells    {pc["n_cells"]:4d} cells  {pc["lib"]}'
          + f'  {len(alphas)}\u00d7{len(betas)} frames'
          + ('' if pc['paths'] else '   (no path view)'))
    if bvc is None:
        print('     boundary cells   -- not swept. Produce them with\n'
              '       python analysis/boundary_cell_sweep.py --arena '
              f'{args.arena} --geometry')
    else:
        print(f'     boundary cells {bvc["n_cells"]:4d} cells  '
              f'{"/".join(bvc["reducers"])}, from the {bvc["source"]}'
              + ('' if bvc['paths'] else '   (no path view)'))
    return 0


TEMPLATE = r"""<!DOCTYPE html>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
 :root { --tile:120px; --sheet:none; --sheetsize:auto; }
 body { margin:0; background:#111; color:#ddd;
        font:13px/1.45 ui-sans-serif,system-ui,sans-serif; }
 header { position:sticky; top:0; z-index:6; background:#191919;
          border-bottom:1px solid #333; padding:9px 14px;
          display:flex; gap:15px; align-items:center; flex-wrap:wrap; }
 header b { color:#fff; }
 label { color:#9a9a9a; }
 select,input,button { background:#222; color:#ddd; border:1px solid #3a3a3a;
          border-radius:4px; padding:3px 7px; font:inherit; }
 button { cursor:pointer; } button:hover { border-color:#00e5ff; }
 .tab.on { background:#00e5ff22; border-color:#00e5ff; color:#fff; }
 #a { width:230px; padding:0; }
 #av, #bv { color:#00e5ff; font-weight:600;
       font-variant-numeric:tabular-nums; min-width:3em;
       display:inline-block; }
 #bv { color:#9ad67a; }
 #b { accent-color:#9ad67a; }
 #demo { color:#ffb86b; font-size:12px; }
 .view { display:none; } .view.on { display:block; }
 #grid { display:grid; gap:5px; padding:12px;
         grid-template-columns:repeat(auto-fill,minmax(var(--tile),1fr)); }
 .t { background:#000; border:1px solid #2a2a2a; border-radius:3px;
      overflow:hidden; cursor:pointer; }
 .t:hover { border-color:#00e5ff; }
 .t .im { width:100%; aspect-ratio:1; background-repeat:no-repeat;
          background-image:var(--sheet); background-size:var(--sheetsize); }
 .t .n { text-align:center; font-size:10px; color:#8a8a8a; padding:1px 0 2px; }
 #bgrid { padding:14px; display:flex; gap:20px; align-items:flex-start;
          flex-wrap:wrap; }
 #bgrid img { background:#000; border:1px solid #2a2a2a; border-radius:4px; }
 /* The three floor panels sit in ONE row wherever the window allows it.
    They are a before / alone / together comparison at a fixed alpha, and
    a panel that has wrapped onto the next line is compared from memory.
    That is why the statistics go UNDER each panel rather than beside it:
    beside, one block is 600 px and three of them need a 1900 px window. */
 #cov { display:flex; gap:18px; padding:14px; align-items:flex-start;
        flex-wrap:wrap; }
 .covpop { width:min(340px,27vw); }
 .covpop img { width:100%; background:#fff; border-radius:6px;
               margin-bottom:6px; }
 .covpop table { width:100%; }
 .ph { font-weight:600; margin-bottom:5px; display:flex; gap:7px;
       align-items:baseline; }
 .ph .sw { width:9px; height:9px; border-radius:2px; flex:0 0 auto; }
 .ph .sub { font-weight:400; color:#8a8a8a; font-size:11.5px; }
 .nodata { color:#8a7a5a; background:#2a2416; border:1px solid #4a3f22;
           border-radius:5px; padding:9px 11px; max-width:520px; }
 .src { color:#8a7a5a; font-size:12px; }
 table { border-collapse:collapse; font-variant-numeric:tabular-nums; }
 td { padding:3px 13px 3px 0; border-bottom:1px solid #262626; }
 td.k { color:#9a9a9a; } td.v { text-align:right; color:#eee; font-weight:600; }
 #pwrap { display:flex; gap:16px; padding:14px; align-items:flex-start;
          flex-wrap:wrap; }
 #pmap { flex:0 0 300px; }
 #pbars { flex:1 1 560px; min-width:440px; }
 .ax { fill:#7a7a7a; font-size:10px; }
 .gl { stroke:#2a2a2a; } .thr { stroke:#ff6b5a; stroke-width:1.5;
       stroke-dasharray:5 3; }
 #tip { position:fixed; pointer-events:none; background:#0b0b0bf2; color:#eee;
        border:1px solid #444; border-radius:5px; padding:7px 9px;
        font-size:12px; display:none; z-index:30; }
 /* The sheet is set INLINE here, not from --sheet: the path view shows two
    populations at once and the tooltip has to show whichever bar is under
    the cursor, which the one shared variable cannot say. */
 #tip .hm { width:150px; height:150px; background-repeat:no-repeat;
            border-radius:3px; background-color:#000; margin-bottom:5px; }
 #tip pre { margin:0; font:12px ui-monospace,monospace; color:#cfcfcf; }
 footer { color:#6a6a6a; padding:4px 14px 20px; font-size:12px; }
</style>
<header>
  <b id="hd"></b>
  <span><button class="tab on" data-v="g">cells</button>
        <button class="tab" data-v="c">floor</button>
        <button class="tab" data-v="p">path</button></span>
  <span><label>&alpha;</label> <input id="a" type="range" min="0" max="0"
        step="1"> <span id="av"></span></span>
  <span id="bwrap"><label title="scale balance: each cell is clipped at
        alpha times (its own area_eff / the library median) to the power
        beta. 0 is one alpha for every cell.">&beta;</label>
        <input id="b" type="range" min="0" max="0" step="1"
        style="width:110px"> <span id="bv"></span></span>
  <span id="gonly"><label>population</label>
    <select id="pop">
      <option value="pc">place cells</option>
      <option value="bvc">boundary cells</option>
    </select>
    <label>show</label>
    <select id="mode">
      <option value="activity">activity level</option>
      <option value="binary">active region (activity &ge; &alpha;&middot;peak)</option>
    </select>
    <label>size</label><input id="zoom" type="range" min="70" max="300"
      value="120" style="width:90px"></span>
  <span id="redwrap"><label>wedge</label><select id="red"></select></span>
  <span id="ponly" style="display:none"><label>route</label>
    <select id="route"></select>
    <label>step</label><input id="w" type="range" min="0" max="0" step="1"
      style="width:150px"> <span id="wv"></span></span>
  <span id="demo"></span>
</header>

<div id="g" class="view on"><div id="grid"></div><div id="bgrid"></div></div>

<div id="c" class="view"><div id="cov"></div></div>

<div id="p" class="view"><div id="pwrap">
  <div id="pmap"></div><div id="pbars"></div>
</div></div>

<footer id="ft"></footer>
<div id="tip"><div class="hm"></div><pre></pre></div>
<script>
const D = __DATA__;
const PC = D.pc, BVC = D.bvc, EN = D.env, TINT = D.tints, CMP = D.compass;
let ai = D.alphas.length - 1, bi = 0, mode = 'activity', view = 'g',
    pop = 'pc', red = BVC ? BVC.reducers[0] : null, ri = 0, wi = 0;

// The place-cell sweep is a GRID, flattened beta-outer alpha-inner, and
// everything it wrote -- sprites, binary sheets, floor panels, per-cell
// facts -- is indexed by that one number. The boundary cells have no beta
// to sweep (all eight cells are one size), so they stay on `ai`.
const NA = D.alphas.length, NB = D.betas.length;
const fi = () => bi * NA + ai;
const beta = () => D.betas[bi];

// alpha_eff for one cell, from the pivot the SWEEP balanced about. A fresh
// median taken in the browser would drift from the thresholds the sprites
// were actually drawn with, and the two views would disagree silently.
function alphaEff(aEff) {
  const b = beta(), ref = PC.area_ref;
  if (!b || !ref || !(aEff > 0)) return D.alphas[ai];
  return Math.min(0.999999, D.alphas[ai] * Math.pow(aEff / ref, b));
}

// cell id -> slot in the place-cell sheet.
PC.tileOf = {};
PC.grid.cells.forEach((c, i) => { PC.tileOf[c] = i; });
const R = () => BVC.reds[red];           // the selected wedge reduction

function sheetUrl() {
  return 'url("'
       + (mode === 'binary' ? PC.grid.binary : PC.grid.activity)[fi()] + '")';
}
function sheetSize() {
  return (PC.grid.cols * 100) + '% ' + (PC.grid.rows * 100) + '%';
}
function pos(i) {                        // background-position for slot i
  const cx = i % PC.grid.cols, cy = Math.floor(i / PC.grid.cols);
  return (PC.grid.cols > 1 ? cx * 100 / (PC.grid.cols - 1) : 0) + '% '
       + (PC.grid.rows > 1 ? cy * 100 / (PC.grid.rows - 1) : 0) + '%';
}
function buildGrid() {
  document.documentElement.style.setProperty('--tile',
    document.getElementById('zoom').value + 'px');
  document.getElementById('grid').innerHTML = PC.grid.static.map((s, i) =>
    '<div class="t"><div class="im" style="background-position:' + pos(i)
    + '"></div><div class="n">' + s.cell + ' &middot; S' + s.scale
    + '</div></div>').join('');
}
function head(tint, label, n, note, sub) {
  return '<div class="ph"><span class="sw" style="background:' + tint
    + '"></span>' + label + '<span class="sub">' + n + ' cells &middot; '
    + note + (sub ? ' &middot; ' + sub : '') + '</span></div>';
}
const PC_NOTE = 'hog + colour histogram, agglomerated';
function bvcNote() {
  return 'one Gaussian per 45&deg; wedge, ' + red + ' over the wedge';
}
function srcLine() {
  return BVC.source === 'lidar' ? ''
    : '<div class="src">Boundary cells cast analytically off the arena '
      + 'XML, not read from a Webots render: no sensor noise, and the 0.1 m '
      + 'barriers are cast as centre lines. The place cells beside them '
      + 'are measured.</div>';
}

// ------------------------------------------------------------ cells view

function drawCells() {
  const gw = document.getElementById('grid'), bw = document.getElementById('bgrid');
  gw.style.display = pop === 'pc' ? '' : 'none';
  bw.style.display = pop === 'pc' ? 'none' : '';
  if (pop === 'pc') { bw.innerHTML = ''; return; }
  const al = D.alphas[ai], f = R().facts[ai],
        w = +document.getElementById('zoom').value;
  const rows = CMP.map(c => {
    const g = f[c];
    return '<tr><td class="k">' + BVC.labels[c] + '<span style="color:#6a6a6a">'
      + ' &middot; cell ' + c + '</span></td><td class="v">'
      + g.area.toFixed(1) + ' m&sup2;</td><td class="v" style="color:#9a9a9a">'
      + (100 * g.keep).toFixed(0) + '%</td><td class="v" style="color:#9a9a9a">'
      + g.nc + '</td></tr>';
  }).join('');
  bw.innerHTML =
    '<div><' + 'div>' + head(TINT.bvc, 'boundary cells', BVC.n_cells,
      bvcNote(), 'north up, east right') + '</div>'
    + '<img src="' + R().sheets[mode][ai] + '" alt="" style="width:'
    + Math.round(3.6 * w) + 'px">' + srcLine() + '</div>'
    + '<div style="min-width:300px"><div class="ph">what the clip at &alpha; = '
    + al.toFixed(2) + ' leaves</div><table><tr><td class="k">direction</td>'
    + '<td class="v" style="color:#9a9a9a">area</td>'
    + '<td class="v" style="color:#9a9a9a">response kept</td>'
    + '<td class="v" style="color:#9a9a9a">bands</td></tr>' + rows + '</table>'
    + '<div style="color:#7a7a7a;margin-top:9px;max-width:330px">A band, not '
    + 'a spot: one boundary cell answers everywhere a surface lies in its '
    + 'direction, so its field runs along the wall. Where it breaks into '
    + 'more than one band, an internal obstacle is the second boundary.'
    + '</div></div>';
}

// ------------------------------------------------------------ arena / map

function arenaSVG(w, pts, here) {
  const Rr = EN.R, S = w / (2.2 * Rr), cx = w / 2, cy = w / 2;
  const X = x => cx + x * S, Y = y => cy - y * S;
  let g = '<circle cx="' + cx + '" cy="' + cy + '" r="' + (Rr * S)
    + '" fill="#161616" stroke="#555" stroke-width="1.4"/>';
  for (const s of EN.segs)
    g += '<line x1="' + X(s[0]) + '" y1="' + Y(s[1]) + '" x2="' + X(s[2])
      + '" y2="' + Y(s[3]) + '" stroke="#888" stroke-width="2.2"/>';
  if (pts && pts.length) {
    g += '<polyline points="' + pts.map(p => X(p[0]) + ',' + Y(p[1])).join(' ')
      + '" fill="none" stroke="#3c7fb1" stroke-width="1.6"/>';
    for (const p of pts)
      g += '<circle cx="' + X(p[0]) + '" cy="' + Y(p[1])
        + '" r="2" fill="#3c7fb1"/>';
  }
  if (here)
    g += '<circle cx="' + X(here[0]) + '" cy="' + Y(here[1])
      + '" r="6.5" fill="none" stroke="#00e5ff" stroke-width="2.4"/>';
  return '<svg width="' + w + '" height="' + w + '">' + g + '</svg>';
}

// ------------------------------------------------------------ floor view

function covBlock(tint, label, note, sub, cov, extra, k) {
  const j = (k === undefined ? ai : k), s = cov.stats[j];
  const rows = [
    ['median cells', s.med], ['mean cells', s.mean],
    ['most at a point', s.mx],
    ['dead area', s.dead_m2.toFixed(2) + ' m&sup2;'],
    ['dead bins', s.dead_bins],
    ['dead, share of sampled', s.dead_pct.toFixed(2) + ' %'],
  ].concat(extra || []).map(r =>
    '<tr><td class="k">' + r[0] + '</td><td class="v">' + r[1]
    + '</td></tr>').join('');
  return '<div class="covpop">' + head(tint, label, cov.n_cells, note, sub)
    + '<img src="' + cov.panels[j] + '" alt=""><table>' + rows
    + '</table></div>';
}

function drawCover() {
  // All three at once, not one at a time: the whole question is how much
  // floor each reaches at the SAME alpha, and a switch would make that a
  // memory test. Each keeps its own colour scale -- the counts are not
  // commensurate between a library of 994 and a population of 8.
  const al = D.alphas[ai];
  let h = covBlock(TINT.pc, 'place cells', PC_NOTE,
                   'up to ' + PC.cover.top + ' at a point', PC.cover,
                   [['sampled floor', PC.cover.sampled_m2 + ' m&sup2;'],
                    ['never sampled', PC.cover.unsampled_m2 + ' m&sup2;']],
                   fi());
  if (BVC) {
    h += covBlock(TINT.bvc, 'boundary cells', bvcNote(),
                  'up to ' + R().cover.top + ' of 8', R().cover);
    if (R().both) {
      const pcs = PC.cover.stats[fi()], bs = R().cover.stats[ai],
            cs = R().both.stats[fi()];
      const rescued = pcs.dead_m2 - cs.dead_m2;
      h += covBlock('#9ad67a', 'both populations',
                    'place cells + boundary cells, counted together',
                    'the floor the agent can tell apart at all', R().both,
                    [['dead for the place cells alone',
                      pcs.dead_m2.toFixed(2) + ' m&sup2;'],
                     ['dead for the boundary cells alone',
                      bs.dead_m2.toFixed(2) + ' m&sup2;'],
                     ['<span style="color:#9ad67a">rescued by the boundary '
                      + 'cells</span>',
                      '<span style="color:#9ad67a">' + rescued.toFixed(2)
                      + ' m&sup2;</span>']], fi());
    }
  } else {
    h += '<div class="nodata">No boundary cells swept, so no combined '
      + 'floor. Produce them with<br><code>python '
      + 'analysis/boundary_cell_sweep.py --arena ' + D.arena
      + ' --geometry</code></div>';
  }
  document.getElementById('cov').innerHTML = h
    + '<div style="flex-basis:100%"></div>'
    + (BVC ? srcLine() : '');
}

// ------------------------------------------------------------- path view

function stateAt(P, r, w) {              // this payload's row here, or null
  if (!P) return null;
  const rt = P.routes[r];
  if (!rt || !rt.states.length) return null;
  return P.states[rt.states[Math.min(w, rt.states.length - 1)]] || null;
}

// WHAT IS PLOTTED, and why it changes with beta. At beta 0 the bar is the
// cell's response as a share of its own peak and the clip is one line at
// alpha -- that is what makes the alpha sweep free. Under the scale
// balance each cell has its OWN bar to clear, alpha_eff_i, and sixty
// separate ticks would be unreadable. So the bar is divided by the same
// factor the threshold is multiplied by,
//
//     margin_i = share_i / (area_eff_i / pivot) ** beta
//
// which puts every cell back on one axis with the clip at alpha again.
// Equivalent, readable, and it reorders the bars -- which is the point:
// the small cells that were buried move up.
function barsSVG(s, al, W, H) {
  const L = 46, Rm = 10, T = 10, B = 26;
  const b = beta(), ref = PC.area_ref;
  let idx = s.cells.map((c, i) => i);
  let val = s.share.slice();
  if (b && ref) {
    val = s.cells.map((c, i) => {
      const slot = PC.tileOf[c];
      const ae = slot === undefined ? ref : PC.grid.static[slot].a_eff;
      return s.share[i] / Math.pow((ae > 0 ? ae : ref) / ref, b);
    });
    idx.sort((p, q) => val[q] - val[p]);
  }
  const n = idx.length;
  const bw = (W - L - Rm) / n, hi = Math.max(1.02, val[idx[0]] * 1.08);
  const y = v => T + (H - T - B) * (1 - v / hi);
  let g = '';
  for (let t = 0; t <= 4; t++) {
    const v = hi * t / 4;
    g += '<line class="gl" x1="' + L + '" x2="' + (W - Rm) + '" y1="' + y(v)
      + '" y2="' + y(v) + '"/><text class="ax" x="' + (L - 5) + '" y="'
      + (y(v) + 3) + '" text-anchor="end">' + v.toFixed(2) + '</text>';
  }
  for (let k = 0; k < n; k++) {
    const i = idx[k], v = val[i];
    g += '<rect x="' + (L + k * bw) + '" y="' + y(v) + '" width="'
      + Math.max(1, bw - 1) + '" height="' + Math.max(0, y(0) - y(v))
      + '" fill="' + (v >= al ? TINT.pc : TINT.pc_dim)
      + '" data-i="' + i + '"/>';
  }
  g += '<line class="thr" x1="' + L + '" x2="' + (W - Rm) + '" y1="' + y(al)
    + '" y2="' + y(al) + '"/><text x="' + (W - Rm - 3) + '" y="' + (y(al) - 5)
    + '" text-anchor="end" fill="#ff8a76" font-size="11" font-weight="600">'
    + 'the clip, &alpha; = ' + al.toFixed(2) + '</text>';
  g += '<text class="ax" x="' + L + '" y="' + (H - 8) + '">strongest cell'
    + (b ? ' (by the \u03b2-adjusted margin)' : '')
    + '</text><text class="ax" x="' + (W - Rm) + '" y="'
    + (H - 8) + '" text-anchor="end">' + n + 'th</text>';
  return '<svg width="' + W + '" height="' + H + '">' + g + '</svg>';
}

// The eight boundary cells, IN COMPASS ORDER and never in index order. The
// place-cell chart above is sorted by response, which is the only sensible
// order for 994 anonymous cells; these eight are named directions and
// re-sorting them would throw away the one thing they are. North first,
// then clockwise, so the bars read like a compass laid flat and the robot's
// surroundings can be read straight off them.
function bvcBarsSVG(s, W, H) {
  const T = 26, B = 36, L = 46, n = CMP.length;
  // The rose is square and lives in the right margin, so the margin is
  // sized from what is actually free rather than guessed: a fixed one
  // overflowed the SVG on a tall chart and cropped the rose, and on a
  // narrow window it squeezed the eight bars into a third of the width.
  const side = Math.max(90, Math.min(H - T - B, 150, 0.22 * W)),
        Rm = side + 24;
  const bw = (W - L - Rm) / n;
  const y = v => T + (H - T - B) * (1 - v);
  const act = s.act[red], x1 = W - Rm;
  let g = '';
  for (let t = 0; t <= 4; t++) {
    const v = t / 4;
    g += '<line class="gl" x1="' + L + '" x2="' + x1 + '" y1="' + y(v)
      + '" y2="' + y(v) + '"/><text class="ax" x="' + (L - 5) + '" y="'
      + (y(v) + 3) + '" text-anchor="end">' + v.toFixed(2) + '</text>';
  }
  CMP.forEach((c, i) => {
    const v = act[c], x = L + i * bw;
    g += '<rect x="' + (x + 2) + '" y="' + y(v) + '" width="'
      + Math.max(1, bw - 4) + '" height="' + Math.max(0, y(0) - y(v))
      + '" fill="' + (s.blocked[c] ? TINT.bvc : TINT.bvc_dim)
      + '" data-b="' + c + '"/>';
    // A row of "0.00" over eight silent cells is noise; the bar itself
    // already says nothing is there.
    if (v >= 0.005)
      g += '<text class="ax" x="' + (x + bw / 2) + '" y="' + (y(v) - 5)
        + '" text-anchor="middle" fill="#eee" font-weight="600">'
        + v.toFixed(2) + '</text>';
    g += '<text x="' + (x + bw / 2) + '" y="' + (H - B + 15)
      + '" text-anchor="middle" fill="#eee" font-size="12" '
      + 'font-weight="600">' + BVC.labels[c] + '</text>';
    g += '<text class="ax" x="' + (x + bw / 2) + '" y="' + (H - B + 28)
      + '" text-anchor="middle">'
      + (s.rng[c] == null ? '\u2014' : s.rng[c].toFixed(2) + ' m')
      + '</text>';
  });
  // The clearance line, which is the same number twice: a cell reads 0.5
  // exactly when the nearest surface in its wedge sits at the action
  // clearance, which is where the mask stops calling that action available.
  // So a bar above this line is an action the robot may not take. The
  // sentence saying so goes above the plot, where it has the width for it;
  // inside, at the line, it ran back over the bars.
  // No label on the line. The sentence above the chart already names the
  // clearance, and at a waypoint where the strong bars are the leading
  // ones -- which is most of them, since the compass order puts north
  // first -- a label at either end of the line lands on a bar.
  g += '<line class="thr" x1="' + L + '" x2="' + x1 + '" y1="' + y(0.5)
    + '" y2="' + y(0.5) + '"/>';
  g += '<text class="ax" x="' + L + '" y="12">activation, with the nearest '
    + 'range in that wedge under each bar</text>';
  return '<svg width="' + W + '" height="' + H + '">' + g
       + roseSVG(act, s.blocked, x1 + 16, T, side) + '</svg>';
}

// The same eight numbers as a rose, because the bars say how much and the
// rose says which way, and the second question is the one a direction code
// is for. Drawn inside the same SVG so it cannot fall out of step.
function roseSVG(act, blocked, x0, y0, side) {
  const r = side / 2, cx = x0 + r, cy = y0 + r;
  let g = '<circle cx="' + cx + '" cy="' + cy + '" r="' + r
    + '" fill="#161616" stroke="#333"/>'
    + '<circle cx="' + cx + '" cy="' + cy + '" r="' + (r / 2)
    + '" fill="none" stroke="#2a2a2a" stroke-dasharray="3 3"/>';
  for (let c = 0; c < act.length; c++) {
    // Cell c points at world bearing 45c, anticlockwise from east, and the
    // SVG y axis points down -- hence the minus.
    const th = -Math.PI / 4 * c, L = r * Math.min(1, act[c]);
    g += '<line x1="' + cx + '" y1="' + cy + '" x2="' + (cx + L * Math.cos(th))
      + '" y2="' + (cy + L * Math.sin(th)) + '" stroke="'
      + (blocked[c] ? TINT.bvc : TINT.bvc_dim) + '" stroke-width="5"'
      + ' stroke-linecap="round"/>';
  }
  g += '<text x="' + cx + '" y="' + (cy - r + 11) + '" text-anchor="middle" '
    + 'class="ax">N</text>';
  return g;
}

function drawPath() {
  const al = D.alphas[ai];
  const spine = PC.paths || (BVC && BVC.paths) || null;
  if (!spine) {
    document.getElementById('pmap').innerHTML = '';
    document.getElementById('pbars').innerHTML =
      '<div class="nodata">No path activations for either population. Run '
      + 'analysis/path_activations.py and analysis/boundary_cell_sweep.py '
      + 'over the rendered waypoints.</div>';
    return;
  }
  const rt = spine.routes[ri], ids = rt.states;
  wi = Math.min(wi, ids.length - 1);
  document.getElementById('w').max = String(ids.length - 1);
  document.getElementById('w').value = String(wi);
  document.getElementById('wv').textContent = (wi + 1) + ' / ' + ids.length;

  const pts = ids.map(i => [spine.states[i].x, spine.states[i].y]);
  const hs = stateAt(spine, ri, wi);
  const ps = stateAt(PC.paths, ri, wi), bs = stateAt(BVC && BVC.paths, ri, wi);
  let tally = '';
  if (ps) {
    const over = ps.cells.filter((c, i) => {
      const slot = PC.tileOf[c], ref = PC.area_ref;
      const ae = (slot === undefined || !ref) ? null
                 : PC.grid.static[slot].a_eff;
      return ps.raw[i] >= alphaEff(ae) * ps.peak[i];
    }).length;
    tally += '<div style="margin-top:7px"><span style="color:'
      + (over ? TINT.pc : '#ff8a76') + ';font-size:19px;font-weight:600">'
      + over + '</span> of ' + PC.n_cells + ' place cells clear the clip'
      + '<br><span style="color:#7a7a7a">best reaches '
      + ps.share[0].toFixed(3) + ' of its own peak</span></div>';
  }
  if (bs) {
    const nb = bs.blocked.reduce((a, b) => a + b, 0);
    const dirs = CMP.filter(c => bs.blocked[c]).map(c => BVC.labels[c]);
    tally += '<div style="margin-top:7px"><span style="color:'
      + (nb ? TINT.bvc : '#7a7a7a') + ';font-size:19px;font-weight:600">'
      + nb + '</span> of 8 actions blocked'
      + '<br><span style="color:#7a7a7a">'
      + (nb ? dirs.join(', ') : 'open floor in every direction')
      + '</span></div>';
  }
  document.getElementById('pmap').innerHTML =
    arenaSVG(300, pts, hs ? [hs.x, hs.y] : null)
    + '<div style="color:#9a9a9a;margin-top:6px">at ('
    + (hs ? hs.x + ', ' + hs.y : '?') + ')' + tally + '</div>';

  const W = Math.max(440, Math.min(1100, window.innerWidth - 380));
  let h = '<div style="color:#9a9a9a;margin-bottom:8px">'
    + (beta()
       ? 'Place-cell response as a share of its own peak, divided by '
         + '(its area_eff / ' + PC.area_ref.toFixed(1) + ' m\u00b2)'
         + '<sup>' + beta().toFixed(2) + '</sup> &mdash; so every cell is '
         + 'back on one axis and the clip is still the single line at '
         + '&alpha;. Re-sorted by that margin, which is what &beta; is for: '
         + 'the small-scale cells buried at &beta; = 0 move up. Sorted '
         + 'inside the stored top ' + (ps ? ps.cells.length : 60)
         + ', which was chosen at &beta; = 0, so cells &beta; would lift in '
         + 'from outside are not here.'
       : 'Place-cell response as a share of each cell\u2019s own peak '
         + '&mdash; the clip is the line at &alpha;. The bars do not move '
         + 'with &alpha;; only the line does.')
    + '</div>'
    + head(TINT.pc, 'place cells', PC.n_cells, PC_NOTE, 'strongest first')
    + (ps ? barsSVG(ps, al, W, 232)
          : '<div class="nodata">No waypoint responses for the place '
            + 'cells.</div>');
  h += '<div style="height:18px"></div>'
    + head(TINT.bvc, 'boundary cells', BVC ? BVC.n_cells : 8,
           BVC ? bvcNote() : 'not swept', 'by direction, north first')
    + (bs ? '<div style="color:#9a9a9a;margin-bottom:4px">Not sorted and '
            + 'never sorted: these eight are named directions, so they sit '
            + 'in compass order. Over the dashed line a surface is inside '
            + 'the ' + BVC.clearance.toFixed(2) + ' m clearance and the '
            + 'action mask refuses that action &mdash; <span style="color:'
            + TINT.bvc + '">amber</span> bars are blocked directions.</div>'
          : '')
    + (bs ? bvcBarsSVG(bs, W, 226)
          : '<div class="nodata">No waypoint readings for the boundary '
            + 'cells. Run <code>analysis/boundary_cell_sweep.py</code> with '
            + '<code>--paths</code>, or <code>--geometry</code>.</div>')
    + (BVC ? srcLine() : '');
  document.getElementById('pbars').innerHTML = h;

  const tip = document.getElementById('tip');
  document.querySelectorAll('#pbars rect[data-i]').forEach(r => {
    r.onmousemove = e => {
      const s = stateAt(PC.paths, ri, wi);
      const i = +r.dataset.i, c = s.cells[i], slot = PC.tileOf[c];
      const ae = slot === undefined ? null : PC.grid.static[slot].a_eff;
      const aeff = alphaEff(ae);
      place(tip, e);
      // The hover map is a tile of the SAME sheet the cells view draws, at
      // this alpha and in this mode: no second copy of the picture, and it
      // cannot fall out of step with the slider.
      const hm = tip.querySelector('.hm');
      hm.style.display = '';
      hm.style.backgroundImage = slot === undefined ? 'none' : sheetUrl();
      hm.style.backgroundSize = sheetSize();
      hm.style.backgroundPosition = slot === undefined ? '' : pos(slot);
      tip.querySelector('pre').textContent =
        'place cell ' + c + (slot === undefined ? '  (not drawn)' : '')
        + '\nresponse   ' + s.raw[i].toFixed(5)
        + '\nits peak   ' + s.peak[i].toFixed(5)
        + '\nshare      ' + s.share[i].toFixed(3)
        + (beta() ? '\narea_eff   ' + (ae == null ? '?' : ae.toFixed(1))
                    + ' m2  (pivot ' + PC.area_ref.toFixed(1) + ')'
                  + '\nits alpha  ' + aeff.toFixed(3) + '   (\u03b2 = '
                    + beta().toFixed(2) + ')'
                  : '')
        + '\nclip here  ' + (aeff * s.peak[i]).toFixed(5)
        + '\n           ' + (s.share[i] >= aeff ? 'ON' : 'off');
    };
    r.onmouseleave = () => { tip.style.display = 'none'; };
  });
  document.querySelectorAll('#pbars rect[data-b]').forEach(r => {
    r.onmousemove = e => {
      const s = stateAt(BVC.paths, ri, wi), c = +r.dataset.b;
      place(tip, e);
      tip.querySelector('.hm').style.display = 'none';
      tip.querySelector('pre').textContent =
        'boundary cell ' + c + '  \u2014  ' + BVC.labels_long[c]
        + '\nactivation ' + s.act[red][c].toFixed(4) + '   (' + red + ')'
        + '\nnearest    ' + (s.rng[c] == null ? 'no return'
                             : s.rng[c].toFixed(3) + ' m')
        + '\nclearance  ' + BVC.clearance.toFixed(2) + ' m'
        + '\naction ' + c + '   ' + (s.blocked[c] ? 'BLOCKED' : 'available');
    };
    r.onmouseleave = () => { tip.style.display = 'none'; };
  });
}

function place(tip, e) {
  tip.style.display = 'block';
  tip.style.left = Math.min(e.clientX + 16, window.innerWidth - 185) + 'px';
  tip.style.top = Math.min(e.clientY + 16, window.innerHeight - 270) + 'px';
}

// ----------------------------------------------------------------- shell

function draw() {
  document.getElementById('av').textContent = D.alphas[ai].toFixed(2);
  document.getElementById('bv').textContent = beta().toFixed(2);
  // One beta is not a sweep; hide the control rather than show a slider
  // that cannot move.
  document.getElementById('bwrap').style.display = NB > 1 ? '' : 'none';
  document.getElementById('hd').textContent = D.arena + '  \u00b7  '
    + PC.n_cells + ' PC' + (BVC ? ' + ' + BVC.n_cells + ' BVC' : '');
  document.documentElement.style.setProperty('--sheet', sheetUrl());
  document.documentElement.style.setProperty('--sheetsize', sheetSize());
  // The wedge reduction is a property of the boundary cells, so the
  // control is hidden on the one view that never shows them.
  document.getElementById('redwrap').style.display =
    (BVC && !(view === 'g' && pop === 'pc')) ? '' : 'none';
  if (view === 'g') drawCells();
  if (view === 'c') drawCover();
  if (view === 'p') drawPath();
  const bnote = NB > 1 && beta()
    ? '  \u03b2 = ' + beta().toFixed(2) + ': each cell is clipped at '
      + '\u03b1 \u00d7 (its own area_eff / ' + PC.area_ref.toFixed(1)
      + ' m\u00b2)^\u03b2, so a small-scale cell gets a lower bar and a '
      + 'large one a higher bar. A cell at the pivot never moves.'
    : (NB > 1 ? '  \u03b2 = 0: one \u03b1 for every cell, the rule the '
                + 'library has always used.' : '');
  document.getElementById('ft').textContent = (
    view === 'g' ? (pop === 'pc'
      ? 'Each tile is one place cell. The ellipse is refitted to what the '
        + 'clip at this alpha leaves, in both modes.'
      : 'Eight cells laid out as the compass they are: north up, east '
        + 'right, world frame. Each panel\u2019s band runs along the '
        + 'boundary that lies in that cell\u2019s direction, so a panel\u2019s '
        + 'band sits on the side of the arena the panel sits on in the grid.')
    : view === 'c' ? 'Counted over the sampled floor; the wall margin and '
      + 'the obstacles are excluded rather than counted as dead. Each '
      + 'population has its own colour scale \u2014 994 fitted cells and 8 '
      + 'analytic ones are not commensurate counts.'
    : 'Both populations at the same waypoint. Hover a bar for the cell '
      + 'behind it; place-cell bars also show that cell\u2019s own map at '
      + 'this alpha.') + bnote;
}

document.querySelectorAll('.tab').forEach(b => {
  b.onclick = () => {
    view = b.dataset.v;
    document.querySelectorAll('.tab').forEach(x =>
      x.className = 'tab' + (x === b ? ' on' : ''));
    document.querySelectorAll('.view').forEach(v =>
      v.className = 'view' + (v.id === view ? ' on' : ''));
    document.getElementById('gonly').style.display =
      view === 'g' ? '' : 'none';
    document.getElementById('ponly').style.display =
      view === 'p' ? '' : 'none';
    draw();
  };
});
const sl = document.getElementById('a');
sl.max = String(NA - 1); sl.value = String(ai);
sl.oninput = e => { ai = +e.target.value; draw(); };
const bsl = document.getElementById('b');
bsl.max = String(NB - 1); bsl.value = String(bi);
bsl.oninput = e => { bi = +e.target.value; draw(); };
document.getElementById('mode').onchange = e => { mode = e.target.value; draw(); };
document.getElementById('zoom').oninput = e => {
  document.documentElement.style.setProperty('--tile', e.target.value + 'px');
  if (view === 'g' && pop === 'bvc') drawCells();
};
const ps = document.getElementById('pop');
ps.onchange = e => { pop = e.target.value; draw(); };
if (!BVC) ps.querySelector('option[value="bvc"]').disabled = true;
const rsel = document.getElementById('red');
rsel.innerHTML = (BVC ? BVC.reducers : []).map(r =>
  '<option value="' + r + '">' + r + '</option>').join('');
rsel.onchange = e => { red = e.target.value; draw(); };
const rs = document.getElementById('route');
const spine0 = PC.paths || (BVC && BVC.paths) || null;
rs.innerHTML = (spine0 ? spine0.routes : []).map((r, i) =>
  '<option value="' + i + '">' + r.name + '</option>').join('');
rs.onchange = e => { ri = +e.target.value; wi = 0; draw(); };
document.getElementById('w').oninput = e => { wi = +e.target.value; draw(); };
document.getElementById('demo').textContent = D.demo
  ? 'DEMO \u2014 collection lattice, not the held-out sampling; path view is '
    + 'the probe\u2019s greedy trajectories'
  : '';
function deckNav(d) {
  if (window.parent !== window) window.parent.postMessage({deck:'nav',dir:d}, '*');
}
document.onkeydown = e => {
  if (e.key === 'PageDown') { deckNav(1); e.preventDefault(); return; }
  if (e.key === 'PageUp') { deckNav(-1); e.preventDefault(); return; }
  if (e.target && e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowRight' && ai < NA - 1) { ai++; sl.value = ai; draw(); }
  else if (e.key === 'ArrowLeft' && ai > 0) { ai--; sl.value = ai; draw(); }
  else if (e.key === 'ArrowUp' && bi < NB - 1) { bi++; bsl.value = bi; draw(); }
  else if (e.key === 'ArrowDown' && bi > 0) { bi--; bsl.value = bi; draw(); }
};
window.onresize = () => { if (view === 'p') draw(); };
buildGrid(); draw();
</script>
"""


if __name__ == '__main__':
    raise SystemExit(main())
