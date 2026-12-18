#!/usr/bin/env python3
"""Every cell's measured response over the arena, with its fitted ellipse.

One panel per cell: the cell's RBF response at every collected location,
binned to the floor exactly as the fit binned it, with the ellipse the fit
drew on top. The question it answers is the one the bank cannot: a cell
whose ellipse sits in the south-west turns up among the loudest cells while
the robot is in the north-east, and only the cell's whole response map says
whether that is a second region the 50% threshold cut away, a broad pedestal
under the whole arena, or an error in the projection.

THE RESPONSE IS RAW, NOT ROW-NORMALIZED, and that is deliberate. The
observer divides by the sum over all K cells before the policy sees it, but
that divisor is one number per LOCATION: it rescales a whole population
vector and cannot create a response where the cell has none. The question
here is whether the cell itself answers over there, so the normalization
would only add a confound. It is also what the mask was thresholded on, so
the ellipse drawn on top belongs to the quantity underneath it.

Each panel is scaled to its OWN peak. The panels are about the shape of a
cell's map, not about which cell is loudest, and a common scale would flatten
every tight cell into one dark square.

Two outputs. A sheet 10 panels wide and as many rows as that needs, for
reading straight through, and an HTML viewer: every panel at once, fitted
to the window, click one to expand it with previous and next, sorted by
cell number or by how far the response spreads, and filtered to the
multifield cells. The viewer is a page plus one sprite PNG that it slices,
so it is two files to copy; --html-embed makes it one.

THE ALPHA SWEEP SUPERSEDES THIS for most purposes: its frame at
alpha = ACT_THRESH is this sheet plus the clip contour, and its ellipse is
refitted to each cut rather than held at the fit's. The fit job runs the
sweep and no longer runs this. What is still only here is the 10-wide sheet
for reading straight through, which the sweep has no equivalent of, and
`response_maps`, which the sweep imports.

Needs the collected dataset, so it runs on the cluster. Everything is
written to analysis/figures/cell_field_maps/ and left there to be copied:

    sbatch slurm/cell_field_maps.sh circ_lm10_r10_o10
    sbatch slurm/cell_field_maps.sh circ_lm10_r10_o10_tex
    scp gaivi:<repo>/analysis/figures/cell_field_maps/'circ*' .

Locally, --demo draws one panel from the arena's real geometry and a real
cell's real ellipse over a FABRICATED response, so the layout can be
reviewed without the 7 GB feature matrix. Nothing in demo mode is measured.

    python analysis/cell_field_maps.py --demo --arena circ_lm10_r10_o10
"""

import argparse
import base64
import json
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
from realm_tools.place_cell_lib.field_bank import per_cell     # noqa: E402
from realm_tools.place_cell_lib.rules import LN2               # noqa: E402
from realm_tools.simulation_lib.arena_paths import arena_xml    # noqa: E402

# The one overlay: the ellipse the fit drew, exactly as the rest of the
# analysis uses it. Cyan because it reads against both ends of magma, where
# white disappears into the peak and black into the floor.
ELLIPSE_COLOR = '#00e5ff'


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
    at 39% of the color range. The peak stays saturated either way.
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
                             facecolor='none', edgecolor=ELLIPSE_COLOR,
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
                  seed=0, dataset=None):
    """(maps, G, n_locations, area_eff_full, ceiling_full): one per cell.

    Binning goes through the same `_grid_setup` / `environment_readout` the
    fit used, rather than a second implementation of it, so a panel here and
    the ellipse on top of it are measurements of the same array.

    The area returned is the UNTRUNCATED integral, not the clipped one the
    size rule reads. The viewer's `spread` is area_eff * ln2 / area_env,
    defined to be 1 for a clean Gaussian, and that only holds untruncated:
    the clipped integral cannot exceed the half-max footprint, so every cell
    would land between 0 and ln 2 and the sort would say nothing. Both are
    measured and both are printed; see AREA_EFF_NOTE in rules.py.
    """
    import h5py

    from realm_tools.place_cell_lib import channels as ch
    from realm_tools.place_cell_lib.place_cells import VisualPlaceCellEnsemble

    # REFUSE AN ENSEMBLE FITTED ON ANOTHER ARENA, before anything slow. save() records the arena
    # in the h5; load() drops it, so read it here. Without this the only
    # check is the feature width, which two arenas of the same channel set
    # pass identically: the job then computes one arena's cells against
    # another arena's dataset and draws a sheet that looks entirely normal.
    # That happened, from a `find -newer | head -1` picking the wrong .h5
    # out of two fits running at once.
    with h5py.File(ensemble_path, 'r') as _h5:
        fitted_on = _h5.attrs.get('maze')
    if fitted_on is not None and str(fitted_on) != arena:
        raise SystemExit(
            f'ERROR: {ensemble_path} was fitted on {fitted_on!s}, not on '
            f'{arena}.\n  Its cells and this arena\'s dataset do not belong '
            f'together, and nothing downstream would notice.\n'
            f'  Pass --ensemble for {arena}, or --arena {fitted_on!s}.')

    # `dataset` is for measuring one arena's library on locations it was
    # not fitted at: same world, same geometry, a different grid. The
    # arena still names the XML and still has to match the ensemble.
    data_path = (os.path.join(REPO, dataset) if dataset
                 else f'{REPO}/data/vpce/collect_data/{arena}.h5')
    if not os.path.exists(data_path):
        raise SystemExit(f'ERROR: no dataset at {data_path}\n'
                         f'  Collect it first:  sbatch slurm/collect_data.sh '
                         f'{arena}')

    ens = VisualPlaceCellEnsemble.load(ensemble_path)
    print(f'ensemble : {ens.n_cells} cells, {ens.feature_dim} features, '
          f'channels {",".join(ens.channels)}'
          + (f', fitted on {fitted_on!s}' if fitted_on is not None else ''),
          flush=True)

    t0 = time.time()
    # Cap and sentinel from channels.py, the one place they are set --
    # they must match what the ensemble was fitted under.
    blocks, xy = ch.load_channel_blocks(data_path,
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
    # centers sit at, and every response would be wrong with nothing to show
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
    resp, _, _, samp_mean, samp_peak, samp_mean_clip = R.environment_readout(
        X, xy, np.ascontiguousarray(ens.centers, dtype=np.float32),
        np.asarray(ens.radii, dtype=np.float32), G, C, device, half_id)

    # Both spread measures, scaled by the SAMPLED FLOOR and not by the arena.
    # The collection keeps out of a margin at the wall and out of the
    # obstacles, so the arena reads about 9% high (32,732 samples at 0.09372 m
    # tile 287 m^2 of a 314 m^2 arena) and a ceiling in m^2 would be compared
    # against an inflated number. Same quantity, same scaling, as
    # prepare_candidates.
    samp_area = float(len(xy)) * R.lattice_spacing(xy) ** 2
    denom = np.maximum(samp_peak, 1e-300)
    area_eff_full = np.where(samp_peak > 0, samp_mean / denom, 0.0) * samp_area
    area_eff_clip = np.where(samp_peak > 0, samp_mean_clip / denom,
                             0.0) * samp_area

    # Two ceilings, because the rule and the spread question stopped being the
    # same comparison when the integral started being clipped. eff_scale and
    # AREA_EFF_ALPHA come from the same C the readout above was given, so the
    # threshold cannot drift from the measurement.
    frac = C['RULE9_AREA_FRAC']
    ceil_clip = frac * env['env_area'] * R.eff_scale(C)
    ceil_full = frac * env['env_area'] / R.LN2
    over = np.flatnonzero(area_eff_clip > ceil_clip)
    # Cells the size rule admitted that the untruncated integral would have
    # rejected: the response sprawling below the clip, which is exactly what
    # clipping gives up. Printed because the sheet is where you go to look at
    # them, and nothing else names them per cell.
    hidden = np.flatnonzero((area_eff_clip <= ceil_clip)
                            & (area_eff_full > ceil_full))
    print(f'  effective area: clipped median {np.median(area_eff_clip):.2f} '
          f'm^2 max {area_eff_clip.max():.1f}; untruncated median '
          f'{np.median(area_eff_full):.2f} max {area_eff_full.max():.1f}  '
          f'(sampled floor {samp_area:.0f} of {env["env_area"]:.0f} m^2)',
          flush=True)
    print(f'  over the Rule 9 ceiling ({ceil_clip:.1f} m^2 on the clipped '
          f'integral): {len(over)} of {len(area_eff_clip)} cells', flush=True)
    print(f'  admitted but sprawling: {len(hidden)} cells clear the clipped '
          f'ceiling and fail the untruncated one ({ceil_full:.1f} m^2)',
          flush=True)
    for c in hidden[np.argsort(-area_eff_full[hidden])][:15]:
        print(f'      cell {c:5d}  untruncated {area_eff_full[c]:7.1f} m^2, '
              f'clipped {area_eff_clip[c]:6.2f}', flush=True)

    # The same hole-filling the mask saw, so a bin that happens to hold no
    # sample does not punch a dark speck through a field.
    occupied = np.zeros(G['gx'] * G['gy'], dtype=bool)
    occupied[R._bin_indices(xy, G)] = True
    occupied = occupied.reshape(G['gx'], G['gy'])
    # ON G, not in the return: three callers unpack this function's tuple and
    # widening it has broken them before. A grid dict is where a property of
    # the grid belongs anyway, and which bins hold a sample is one -- it is
    # what tells "no cell answers here" apart from "nobody ever stood here".
    G['occupied'] = occupied
    maps = np.stack([R._fill_empty_bins(resp[k].reshape(G['gx'], G['gy']),
                                        occupied, G['in_env'])
                     for k in range(len(resp))])
    return maps, G, len(xy), area_eff_full, ceil_full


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
    # bin_area as well as bin_m, so this grid satisfies the same contract
    # as _grid_setup's: field_shape and anything else that measures an area
    # reads bin_area, and a demo grid missing it fails only on the paths
    # that happen to call them.
    G = dict(gx=len(xc), gy=len(yc), xc=xc, yc=yc, x_edges=edges,
             y_edges=edges, bin_m=bin_m, bin_area=bin_m ** 2,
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


# ------------------------------------------------------------- the viewer

def render_sprite(maps, G, bank, cells, out, tile_px, cols, gamma=0.5):
    """One PNG of uniform, gap-free tiles, for the HTML to slice.

    Separate from `render` because the two have incompatible jobs. The sheet
    is for reading on paper and puts the cell number in a matplotlib title,
    which means padding, which means the tile pitch is not the tile. The
    sprite must be sliceable by CSS, so every tile is exactly tile_px square
    with no margin and no text, and the number is drawn by the page.
    """
    rows = int(math.ceil(len(cells) / cols))
    dpi = 100.0
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             figsize=(cols * tile_px / dpi,
                                      rows * tile_px / dpi))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)
    by_cell = {c: g for c, g in bank.groupby('cell_index')}
    empty = bank.iloc[[]]
    for ax in axes.ravel():
        ax.axis('off')
        ax.set_facecolor('white')
    for n, c in enumerate(cells):
        ax = axes[n // cols][n % cols]
        ax.axis('on')
        draw_cell(ax, maps[n], G, by_cell.get(int(c), empty), c, gamma=gamma)
        ax.set_title('')
    # Transparent, not white. The tile is square and the arena is a disc, so
    # a white tile puts white corners around every panel, which against the
    # viewer's dark background reads as part of the figure.
    fig.savefig(out, dpi=dpi, transparent=True)
    plt.close(fig)
    return out, rows


def cell_facts(bank, cells, area_eff=None, env_area=None):
    """Per cell, what the viewer shows under the expanded panel."""
    per = per_cell(bank)
    out = []
    for c in cells:
        r = per.iloc[int(c)]
        d = dict(cell=int(c), scale=int(r['scale']),
                 lobes=int(r.get('n_lobes', 1)),
                 r_env=round(float(r['radius_env_m']), 2),
                 a_env=round(float(r['area_env_m2']), 2))
        # area_eff_m2 is in banks written after the effective size measure
        # landed; computed fresh here for the ones written before it.
        a_eff = (float(area_eff[int(c)]) if area_eff is not None
                 else float(r['area_eff_m2']) if 'area_eff_m2' in per.columns
                 else None)
        if a_eff is not None:
            d['a_eff'] = round(a_eff, 1)
            d['spread'] = round(a_eff * LN2 / max(d['a_env'], 1e-9), 1)
        out.append(d)
    return out


def write_html(out, sprite_name, facts, tile_px, cols, arena, n_loc,
               embed=None):
    """A self-contained page: the grid, click to expand, prev and next.

    The sprite is sliced by CSS rather than cut into 1000 files, so this is
    two files to copy, or one with --html-embed.

    area_eff is the untruncated integral: `spread` is defined to be 1 for a
    clean Gaussian, which the clipped integral cannot express. It is shown
    and can be sorted on, but nothing here marks a cell as over the Rule 9
    ceiling. Where that line falls is the fit's
    decision and it is reported in the fit's log; a viewer that drew it
    would be asserting a threshold in a picture meant for looking at what
    is there.
    """
    rows = int(math.ceil(len(facts) / cols))
    img = (f'data:image/png;base64,{embed}' if embed else sprite_name)
    head = (f'{arena}: {len(facts)} cells, response over {n_loc} collected '
            f'locations, with the fitted ellipse')
    body = json.dumps(facts, separators=(',', ':'))
    html = f"""<!DOCTYPE html>
<meta charset="utf-8">
<title>{arena} cell field maps</title>
<style>
 :root {{ --tile: 110px; }}
 body {{ margin:0; background:#111; color:#ddd;
        font:13px/1.45 ui-sans-serif,system-ui,sans-serif; }}
 header {{ position:sticky; top:0; z-index:5; background:#191919;
          border-bottom:1px solid #333; padding:10px 14px;
          display:flex; gap:14px; align-items:center; flex-wrap:wrap; }}
 header b {{ font-weight:600; color:#fff; }}
 label {{ color:#9a9a9a; }}
 select,input {{ background:#222; color:#ddd; border:1px solid #3a3a3a;
                border-radius:4px; padding:3px 6px; font:inherit; }}
 #grid {{ display:grid; gap:6px; padding:12px;
         grid-template-columns:repeat(auto-fill,minmax(var(--tile),1fr)); }}
 .t {{ cursor:pointer; border-radius:3px; overflow:hidden; background:#000;
      border:1px solid #2a2a2a; }}
 .t:hover {{ border-color:#00e5ff; }}
 .t .im {{ width:100%; aspect-ratio:1; background-image:url("{img}");
          background-repeat:no-repeat;
          background-size:{cols * 100}% {rows * 100}%; }}
 .t .n {{ text-align:center; font-size:11px; padding:1px 0 2px;
         color:#9a9a9a; }}
 #over {{ position:fixed; inset:0; background:rgba(0,0,0,.93); display:none;
         flex-direction:column; align-items:center; justify-content:center;
         z-index:10; }}
 #over.on {{ display:flex; }}
 /* Capped, not just a share of the window. The sprite tile is tile_px
    square, so on a large screen an uncapped panel is a 5x upscale and the
    ellipse turns to a smudge. 760 px holds it to about 4x at the default
    190; --tile-px 280 is the knob if that is not sharp enough. */
 #big {{ width:min(74vh,74vw,760px); aspect-ratio:1; background-repeat:no-repeat;
        background-image:url("{img}");
        background-size:{cols * 100}% {rows * 100}%; }}
 #cap {{ margin-top:10px; text-align:center; }}
 #cap .h {{ font-size:19px; color:#fff; }}
 #cap .s {{ color:#9a9a9a; margin-top:3px; }}
 .btn {{ background:#242424; color:#ddd; border:1px solid #3a3a3a;
        border-radius:5px; padding:6px 13px; cursor:pointer; font:inherit; }}
 .btn:hover {{ border-color:#00e5ff; }}
 #nav {{ margin-top:12px; display:flex; gap:10px; }}
</style>
<header>
  <b>{head}</b>
  <span><label>sort</label>
    <select id="sort">
      <option value="cell">cell number</option>
      <option value="a_eff">effective area, largest first</option>
      <option value="spread">spread vs its ellipse</option>
      <option value="a_env">ellipse area, largest first</option>
    </select></span>
  <span><label>only</label>
    <select id="filt">
      <option value="all">every cell</option>
      <option value="multi">multifield</option>
    </select></span>
  <span><label>size</label>
    <input id="zoom" type="range" min="60" max="300" value="110"></span>
  <span id="count"></span>
</header>
<div id="grid"></div>
<div id="over">
  <div id="big"></div>
  <div id="cap"><div class="h"></div><div class="s"></div></div>
  <div id="nav">
    <button class="btn" id="prev">&#8592; previous</button>
    <button class="btn" id="close">close</button>
    <button class="btn" id="next">next &#8594;</button>
  </div>
</div>
<script>
const F = {body};
const COLS = {cols}, ROWS = {rows};
const POS = new Map(F.map((f,i)=>[f.cell,i]));   // sprite slot, fixed
// One tile in a COLS x ROWS sheet: percentage positioning puts slot k at
// k/(n-1) of the travel, not at k/n, which is the classic sprite mistake.
function at(el, slot){{
  const r = Math.floor(slot/COLS), c = slot%COLS;
  el.style.backgroundPosition =
    (COLS>1 ? (c*100/(COLS-1)) : 0)+'% '+(ROWS>1 ? (r*100/(ROWS-1)) : 0)+'%';
}}
function stats(f){{
  const b = ['scale '+f.scale, f.lobes>1 ? f.lobes+' lobes' : '1 lobe',
             'ellipse '+f.a_env+' m2 (r '+f.r_env+' m)'];
  if (f.a_eff!==undefined) b.push('effective '+f.a_eff+' m2',
                                  'spread x'+f.spread);
  return b.join('  ·  ');
}}
let view = F.slice(), cur = 0;
const grid = document.getElementById('grid');
function draw(){{
  const k = document.getElementById('sort').value;
  const only = document.getElementById('filt').value;
  view = F.filter(f => only==='all' || f.lobes>1);
  view.sort(k==='cell' ? (a,b)=>a.cell-b.cell
                       : (a,b)=>(b[k]??-1)-(a[k]??-1));
  grid.replaceChildren(...view.map((f,i)=>{{
    const d = document.createElement('div');
    d.className = 't';
    d.innerHTML = '<div class="im"></div><div class="n">'+f.cell+'</div>';
    at(d.firstChild, POS.get(f.cell));
    d.onclick = () => open_(i);
    return d;
  }}));
  document.getElementById('count').textContent =
    view.length + ' of ' + F.length + ' shown';
}}
const over = document.getElementById('over');
function open_(i){{
  if (!view.length) return;
  cur = (i + view.length) % view.length;
  const f = view[cur];
  at(document.getElementById('big'), POS.get(f.cell));
  document.querySelector('#cap .h').textContent =
    'cell ' + f.cell + '   (' + (cur+1) + ' of ' + view.length + ')';
  document.querySelector('#cap .s').textContent = stats(f);
  over.classList.add('on');
}}
const shut = () => over.classList.remove('on');
document.getElementById('next').onclick  = e => {{e.stopPropagation(); open_(cur+1);}};
document.getElementById('prev').onclick  = e => {{e.stopPropagation(); open_(cur-1);}};
document.getElementById('close').onclick = e => {{e.stopPropagation(); shut();}};
over.onclick = e => {{ if (e.target === over) shut(); }};

// SLIDE KEYS WHEN THIS PAGE IS EMBEDDED. An iframe holds keyboard focus,
// so a deck around it never sees the keypress and cannot advance. Forward
// the keys this view is not itself using. PageUp/PageDown always, because
// that is what a presenter remote sends; the arrows only when nothing
// inside is listening for them.
function deckNav(d) {{
  if (window.parent !== window) {{
    window.parent.postMessage({{deck: 'nav', dir: d}}, '*');
  }}
}}

document.onkeydown = e => {{
  if (e.key==='PageDown') {{ deckNav(1); e.preventDefault(); return; }}
  if (e.key==='PageUp') {{ deckNav(-1); e.preventDefault(); return; }}
  if (!over.classList.contains('on')) {{
    // On the grid nothing here wants the arrows.
    if (e.key==='ArrowRight' || e.key===' ') {{
      deckNav(1); e.preventDefault();
    }} else if (e.key==='ArrowLeft') {{
      deckNav(-1); e.preventDefault();
    }}
    return;
  }}
  if (e.key==='ArrowRight') open_(cur+1);
  else if (e.key==='ArrowLeft') open_(cur-1);
  else if (e.key==='Escape') shut();
}};
document.getElementById('sort').onchange = draw;
document.getElementById('filt').onchange = draw;
document.getElementById('zoom').oninput = e =>
  document.documentElement.style.setProperty('--tile', e.target.value+'px');
draw();
</script>
"""
    with open(out, 'w') as f:
        f.write(html)
    return out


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
    # Hard cap on the long side. At 10 columns, 1014 cells is 102 rows and
    # 117 inches, which at dpi 140 is 16,422 px -- just past the 16,384 px
    # limit several viewers and GPUs stop at, and the failure is the image
    # refusing to open rather than anything legible in the log.
    dpi_eff = min(dpi, int(16000 / max(cols * panel, h)))
    if dpi_eff < dpi:
        print(f'  dpi {dpi} -> {dpi_eff}: {cols * panel:.0f} x {h:.0f} in '
              f'would exceed 16,000 px on the long side', flush=True)
    fig.savefig(out, dpi=dpi_eff, facecolor='white')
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
    ap.add_argument('--cols', type=int, default=10,
                    help='columns per page (default 10, as many rows as that '
                         'needs). The long side is capped at 16,000 px, '
                         'which lowers --dpi if it has to')
    ap.add_argument('--no-html', action='store_true',
                    help='skip the viewer and write only the sheet')
    ap.add_argument('--html-embed', action='store_true',
                    help='inline the sprite in the page, so the viewer is a '
                         'single file to copy instead of two. About a third '
                         'larger')
    ap.add_argument('--tile-px', type=int, default=190,
                    help='sprite tile size (default 190). Larger is a '
                         'sharper expanded view and a bigger PNG')
    ap.add_argument('--panel', type=float, default=1.15,
                    help='inches per panel (default 1.15)')
    ap.add_argument('--dpi', type=int, default=140)
    ap.add_argument('--gamma', type=float, default=0.5,
                    help='color ramp exponent (default 0.5). 1.0 is linear '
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

    # The bank follows the ENSEMBLE, not the arena. fit_place_fields.py
    # derives it the same way, and --out puts a second library beside the
    # default one for the same arena: defaulting the bank off the arena
    # would then read one fit's geometry against another fit's cells, in
    # the right dtypes and a plausible range, with nothing to notice it.
    stem = f'{REPO}/data/vpce/place_fields/{args.arena}_visual'
    ens_path = args.ensemble or f'{stem}.h5'
    bank_path = args.bank or ens_path.replace('.h5', '_bank.csv')
    bank = pd.read_csv(bank_path)
    # Output names follow the ensemble too, so two libraries for one arena
    # do not overwrite each other's sheets.
    name = os.path.splitext(os.path.basename(ens_path))[0]
    out_dir = args.out_dir or f'{REPO}/analysis/figures/cell_field_maps'
    os.makedirs(out_dir, exist_ok=True)

    if args.demo:
        cell = (args.demo_cell if args.demo_cell is not None
                else int(bank['cell_index'].iloc[len(bank) // 2]))
        m2d, G, lobes = demo_maps(args.arena, bank, cell)
        fig, ax = plt.subplots(figsize=(args.panel * 3, args.panel * 3))
        draw_cell(ax, m2d, G, lobes, cell, gamma=args.gamma)
        ax.set_title(str(cell), fontsize=7 * 3, pad=6)
        out = f'{out_dir}/{name}_demo_cell{cell}.png'
        fig.savefig(out, dpi=args.dpi * 2, facecolor='white',
                    bbox_inches='tight')
        plt.close(fig)
        print(f'DEMO, numbers fabricated. cell {cell}, '
              f'{len(lobes)} lobe(s)\n  -> {out}')
        return 0

    maps, G, n_loc, area_eff, ceiling = response_maps(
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
        out = f'{out_dir}/{name}_cell_field_maps{suffix}.png'
        title = (f'{args.arena}: measured response per cell over '
                 f'{n_loc} collected locations, with the fitted ellipse'
                 + (f'   (cells {page[0]}-{page[-1]})' if len(pages) > 1
                    else ''))
        render(maps[page], G, bank, page, out, cols, args.panel,
               args.dpi, title, gamma=args.gamma)
        print(f'  page {p+1}: {len(page)} cells, {cols} cols  '
              f'({os.path.getsize(out)/1e6:.1f} MB)  -> {out}', flush=True)

    if not args.no_html:
        # Square-ish sprite rather than the sheet's 10 columns: the sheet is
        # 102 rows tall at 1014 cells, and a 190 px tile would make it
        # 19,000 px, past what a browser will decode.
        scols = int(math.ceil(math.sqrt(len(cells))))
        sprite = f'{out_dir}/{name}_cell_field_maps_sprite.png'
        render_sprite(maps[cells], G, bank, cells, sprite, args.tile_px,
                      scols, gamma=args.gamma)
        embed = None
        if args.html_embed:
            with open(sprite, 'rb') as f:
                embed = base64.b64encode(f.read()).decode('ascii')
        html = write_html(
            f'{out_dir}/{name}_cell_field_maps.html',
            os.path.basename(sprite),
            cell_facts(bank, cells, area_eff=area_eff), args.tile_px, scols,
            args.arena, n_loc, embed=embed)
        print(f'  sprite: {scols} x {int(math.ceil(len(cells)/scols))} tiles '
              f'of {args.tile_px} px  ({os.path.getsize(sprite)/1e6:.1f} MB)'
              f'  -> {sprite}', flush=True)
        print(f'  viewer: {os.path.getsize(html)/1e6:.1f} MB  -> {html}',
              flush=True)
        if args.html_embed:
            print('    one file, the sprite is inside it', flush=True)
        else:
            print('    copy BOTH files, side by side', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
