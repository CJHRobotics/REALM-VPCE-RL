"""One state, read top to bottom: what the robot saw, where it was, which
cells were active, and which of them the decision actually rested on.

    panoramic observation (8 views, world-aligned, 45 deg each)
    ----------------------------------------------------------
      A  where it is            B  the cells it used,     C  what the
         and what it did           shaded by ACTIVATION      decision
                                                             rested on

B AND C ARE DIFFERENT SETS OF CELLS, and that is the point of the pair.

B is WHAT THE POPULATION SAID: every cell at or above --active-threshold
of the largest activation in the state, 0.50 by default. C is what the
POLICY rested on: the minimal-mask set, each field weighted by how far the
probability of the chosen action falls when that cell alone is deleted.

READ B AS A CUT ON THE POPULATION, NOT AS A STATEMENT OF WHERE THE ROBOT IS,
because the two are not the same set. Raw responses are not comparable
between cells, because a wide cell answers strongly over most of the arena
while a tight one never reaches the same value anywhere: sigma_feature
correlates +0.71 with a cell's mean activation across states, and the ten
loudest cells at a state have median radius_env_m of 1.20 m against the
bank's 0.50 m. So the cut ranked cells by width, nearly independently of
where the robot was, and the fields actually holding its position sat at
median rank 12 of 1014, and the cut misses most of them at any setting
that keeps the panel readable: reaching all of them takes 320 of 1014
fields. `contains` in field_bank.py carries the measurement, which is why
panel B is labeled by its criterion rather than by position.

WHERE 0.50 COMES FROM. Measured over the 95 and 92 states of the two
circ_lm10_r10_o10 runs, uniform arena first:

    cut     median     mean      max    frames left with one cell
    0.80      2, 2   2.9,  3.4   14, 13      28 of 95, 21 of 92
    0.70      3, 4   4.9,  5.8   24, 24      10 of 95, 14 of 92
    0.60      5, 5   9.1,  9.7   41, 41       2 of 95,  6 of 92
    0.50     10, 7  16.4, 17.3   68, 68       0 of 95,  3 of 92
    0.40     20, 14 31.4, 30.1  125, 104      0 of 95,  1 of 92

Two quantities move against each other. A panel holding one ellipse states
nothing, and at 0.80 roughly a quarter of the frames were that, which
across a video reads as the selection flickering in and out; 0.50 leaves
none on the uniform arena and 3 on the textured one. Against that, the mean
roughly doubles at each step down and the worst case reaches 68.

THE 68-CELL PANEL WAS CHECKED, not assumed: start 2 step 8 on the uniform
run. It is dense and it still reads, because field_panel draws largest
first and scales fill opacity down with field size, so the ellipses
separate by outline rather than stacking into a wash. 0.40 is where that
stops being true, at 125 cells.

THE CROWDED FRAMES ARE THE FLAT ONES. Cells clearing the cut correlate
-0.62 and -0.61 with the state's peak activation, and the top decile by
count has a median peak of 0.0065 against 0.0163 for the rest. A frame
reaches 68 because no cell is answering strongly, not because many are, so
the crowding is a property of the state and drawing it is the honest
reading of that state rather than a rendering failure.

--active-mode field selects by containment instead, and in that mode the
cells that clear this cut without holding the robot are drawn as dashed
rings, so the gap between the two criteria stays visible in the figure.

WHAT "ACTIVATION" MEANS HERE, because it is not a firing rate. The observer
runs with normalize='row' (`rbf_activations` in place_cells.py), so the raw
Gaussian response exp(-d²/2r²) is divided by the sum over all K cells:
every observation is a population code summing to 1, and a cell's value is
its SHARE of that total. On the 1793-cell libraries uniform is 1/1793 =
5.6e-4 and the median peak is 1.5e-2 on the uniform arena and 1.7e-2 on the
textured one, so 28x and 31x uniform. The row sums measure 1.0000 either
way, as they must.

Two consequences. Within one state the row sum is a constant, so the
ranking and the --active-threshold cut are exactly what they would be on
the raw response. Changing the normalization therefore does nothing to what
B selects: the cut is a comparison ACROSS CELLS at a fixed location, while
the comparison that defines a field is WITHIN a cell across locations, and
no row-wise scaling turns one into the other. --active-mode field makes the
second comparison, through the fitted mask. Across states the shares are not
comparable either: the same share can mean very different raw responses
depending on how many other cells matched, so these numbers must not be
compared from one step to the next without undoing it, and the row sums are
not recorded.

'minmax' in that module is a different thing again -- per cell down a
column, over a batch of observations -- and is not what the RL path uses.

THE PANORAMA IS WORLD-ALIGNED, NOT EGOCENTRIC. `VpceObserver` captures at
THETAS = 0, 45, ... 315 degrees of absolute world rotation, so tile i is
always the view toward bearing i and the observation does not turn with the
robot. The tile matching the chosen action is outlined, which is the whole
connection between the strip and panel A.

    python analysis/mask_state_figure.py --run circ_lm10_r10_o10_ppo_s0 --step 10

DRAFT STATUS: the probe does not yet save camera frames, so unless
<probe>/panoramas.npz exists the strip is SYNTHESISED here by ray-casting
the arena XML -- correct geometry, landmark colors and obstacle placement,
flat shading, no textures. It is marked as such on the figure. Everything
below the strip is real throughout.
"""

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import matplotlib                                            # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.gridspec import GridSpec                     # noqa: E402
from matplotlib.patches import Ellipse, Rectangle            # noqa: E402

from realm_tools.place_cell_lib.field_plots import draw_env   # noqa: E402
from realm_tools.rl_lib.mask_saliency import (                # noqa: E402
    action_logits, perturb, reference_vector)
from realm_tools.place_cell_lib.field_bank import (            # noqa: E402
    contains, lobes_of, per_cell, spread)
from realm_tools.place_cell_lib.rules import DEFAULT_CFG       # noqa: E402
from realm_tools.rl_lib.path_plots import (                  # noqa: E402
    env_from_xml, goal_from_xml)
from realm_tools.simulation_lib.arena_paths import arena_xml  # noqa: E402

BEARING = ['E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE']
THETAS = np.radians([0, 45, 90, 135, 180, 225, 270, 315])
FOV = np.pi / 4                      # hambot.proto: fieldOfView 0.7854
CAM_W = CAM_H = 224                  # hambot.proto: width 224, height 224
CAM_Z = 0.15                         # camera height above the floor, m


# --------------------------------------------------------------------------
# the synthetic stand-in for the camera strip
# --------------------------------------------------------------------------
def _segments(xml_root):
    """Obstacle segments as (a, b, height) in world meters."""
    out = []
    for w in xml_root.findall('wall'):
        a = np.array([float(w.get('x1')), float(w.get('y1'))])
        b = np.array([float(w.get('x2')), float(w.get('y2'))])
        out.append((a, b, float(w.get('height', 0.5))))
    return out


def _landmarks(xml_root):
    """Wall panels as (center, rgb, width, height)."""
    out = []
    for lm in xml_root.findall('landmark'):
        out.append((np.array([float(lm.get('x')), float(lm.get('y'))]),
                    (float(lm.get('red', 0)), float(lm.get('green', 0)),
                     float(lm.get('blue', 0))),
                    float(lm.get('width', 0.75)),
                    float(lm.get('height', 0.75))))
    return out


def synth_panorama(x, y, xml_root, w=CAM_W, h=CAM_H):
    """Ray-cast one 8-view panorama from (x, y). Flat shading, no textures.

    Per column: cast a ray, take the nearest hit among the obstacle
    segments and the perimeter, and project that surface's top and the
    floor line through a pinhole of the camera's own focal length. Good
    enough to judge a layout by; not a render.
    """
    segs = _segments(xml_root)
    lms = _landmarks(xml_root)
    cw = xml_root.find('circular_wall')
    R = float(cw.get('radius')) if cw is not None else 10.0
    wall_h = float(cw.get('height', 0.5)) if cw is not None else 0.5

    o = np.array([float(x), float(y)])
    tiles = []
    for theta in THETAS:
        img = np.zeros((h, w, 3), dtype=np.float32)
        # Columns span the field of view; +0.5 samples pixel centers.
        ang = theta + (np.arange(w) + 0.5) / w * FOV - FOV / 2
        dirs = np.stack([np.cos(ang), np.sin(ang)], axis=1)

        dist = np.full(w, np.inf)
        top_h = np.zeros(w)                       # height of the hit surface
        col = np.zeros((w, 3))

        # perimeter: |o + t d| = R, d unit, so one positive root
        od = dirs @ o
        t_wall = -od + np.sqrt(np.maximum(od ** 2 - (o @ o - R ** 2), 0.0))
        hit = o + t_wall[:, None] * dirs
        dist = t_wall
        top_h = np.full(w, wall_h)
        col = np.tile(np.array([0.62, 0.60, 0.58]), (w, 1))   # bare wall
        for center, rgb, lw, lh in lms:
            # within half a panel width of the panel center, along the wall
            near = np.linalg.norm(hit - center, axis=1) <= lw / 2
            col[near] = rgb
            top_h[near] = lh

        # obstacles: nearest segment hit in front of the perimeter
        for a, b, oh in segs:
            ab = b - a
            denom = dirs[:, 0] * ab[1] - dirs[:, 1] * ab[0]
            ok = np.abs(denom) > 1e-12
            ao = a - o
            t = np.where(ok, (ao[0] * ab[1] - ao[1] * ab[0]) / np.where(ok, denom, 1), -1)
            s = np.where(ok, (ao[0] * dirs[:, 1] - ao[1] * dirs[:, 0]) / np.where(ok, denom, 1), -1)
            take = ok & (t > 1e-6) & (s >= 0) & (s <= 1) & (t < dist)
            dist[take] = t[take]
            top_h[take] = oh
            # caution-tape obstacles: a warmer, darker face than the wall
            col[take] = np.array([0.42, 0.36, 0.30])

        # pinhole projection. f is in pixels; the vertical FOV equals the
        # horizontal one because the sensor is square.
        f = (h / 2) / np.tan(FOV / 2)
        d = np.maximum(dist, 1e-3)
        row_top = h / 2 - f * (top_h - CAM_Z) / d
        row_floor = h / 2 + f * CAM_Z / d

        rows = np.arange(h)[:, None]
        sky = rows < row_top[None, :]
        face = (~sky) & (rows < row_floor[None, :])
        floor = ~(sky | face)

        img[sky[..., None].repeat(3, 2)] = np.tile(
            np.array([0.88, 0.91, 0.95]), (h, w, 1))[sky[..., None].repeat(3, 2)]
        # distance shading, so the strip reads as depth rather than flat ink
        shade = np.clip(1.15 - d / (2.2 * R), 0.45, 1.0)[None, :, None]
        faces = col[None, :, :] * shade
        img = np.where(face[..., None], faces, img)
        # Darken the silhouette edge, so two slabs at different depths do
        # not merge into one brown mass.
        edge = np.abs(np.diff(row_top, prepend=row_top[0])) > 1.5
        img[:, edge] *= 0.55
        carpet = np.array([0.74, 0.66, 0.56])[None, None, :]
        floor_sh = np.clip(0.55 + 0.45 * (rows - h / 2) / (h / 2), 0.55, 1.0)[..., None]
        img = np.where(floor[..., None], carpet * floor_sh, img)
        tiles.append(np.clip(img, 0, 1))
    return tiles


# --------------------------------------------------------------------------
def solo_importance(model, x, ref, idx, action):
    """Drop in P(chosen action) when each chosen cell alone is deleted."""
    import torch
    with torch.no_grad():
        p0 = float(torch.softmax(action_logits(model.policy, x), -1)[0, action])
    out = []
    for cell in idx:
        d = torch.zeros_like(x)
        d[0, int(cell)] = 1.0
        with torch.no_grad():
            out.append(p0 - float(torch.softmax(
                action_logits(model.policy, perturb(x, d, ref)), -1)[0, action]))
    return np.asarray(out)


def robot_marker(ax, x, y, ms=12.0, zorder=12):
    """Where the robot is, drawn so that it hides nothing underneath it.

    This was a filled dot, and the fill was the problem. Both panels that
    carry it put the information that matters directly under the robot: B
    draws the fields holding its position, which at the fine scales are
    0.2-0.5 m across and sat entirely inside a 10 pt marker, and C's
    importance mass peaks on the cells it is standing in, so the dot
    covered the maximum of its own heat map.

    An open ring instead. The interior is empty, so a 0.21 m field and the
    peak of the heat map both read through it, and the ring still states
    the position exactly. Black outside, green inside: the pair survives
    both the light viridis fills of B and the dark end of C's magma_r,
    neither of which a single color does. The center dot is 1.8 pt, small
    enough to sit inside the smallest field in the bank without filling it.

    It stays at a high zorder. Letting the fields cover it was the other
    way to stop the occlusion, and it trades the problem for its mirror:
    the panel then asserts where the robot is with the marker buried under
    the thing it is supposed to locate.
    """
    ax.plot(x, y, 'o', ms=ms, mfc='none', mec='black', mew=2.0,
            zorder=zorder)
    ax.plot(x, y, 'o', ms=ms, mfc='none', mec='limegreen', mew=1.0,
            zorder=zorder + 0.1)
    ax.plot(x, y, '.', ms=1.8, color='limegreen', zorder=zorder + 0.1)


def resolve_lobes(cfg, explicit, bank_rows):
    """The ellipses panel B should draw, and where they came from.

    TWO THINGS CAN BE WRONG WITH THE BANK'S ELLIPSE HERE, and both are
    silent, which is why this returns its provenance along with the shapes.

    THE CUT. A bank row's ellipse is fitted to `mask_from_grid`: the bins at
    or above ACT_THRESH of that cell's own peak. The encoder clips at
    `alpha * peak_response` -- the same peak, so when alpha equals
    ACT_THRESH the two are the same cut and the bank's ellipse is exactly
    the boundary of what the policy was handed. They are both 0.50 today,
    so for an alpha-0.5 run the bank is right. For any other run it is not,
    and nothing about the picture says so.

    THE UNION. The `effective` preset fits with FIELD_UNIT 'cluster', one
    row per cell, so a cell whose field lands on the floor in two pieces
    gets ONE ellipse fitted to both at once. field_shape scales it so pi*a*b
    equals the mask area, so the area is right and the shape is not: it
    spans the gap and covers floor the cell is silent over.

    The alpha sweep already measures the right thing, once per alpha, and
    now writes it beside its sprites. Prefer it; fall back to the bank and
    say which.
    """
    alpha = float(cfg.get('alpha', 0.0) or 0.0)
    act = float(DEFAULT_CFG['ACT_THRESH'])
    # The sweep names its output after the ENSEMBLE, not the bank, so look
    # under that stem first and fall back to the bank's. Both resolve to the
    # same thing when the pair was fitted together, which is the only way
    # they are made -- but a run config that names only one must still work.
    stems = []
    for key, tail in (('ensemble', ''), ('bank', '_bank')):
        if not cfg.get(key):
            continue
        st = os.path.splitext(os.path.basename(cfg[key]))[0]
        if tail and st.endswith(tail):
            st = st[:-len(tail)]
        if st not in stems:
            stems.append(st)
    here = os.path.join(REPO, 'analysis', 'figures', 'alpha_sweep')
    tried = ([explicit] if explicit
             else [os.path.join(here, f'{st}_alpha_lobes.csv') for st in stems])
    path = next((c for c in tried if os.path.exists(c)), None)

    n_multi = int((bank_rows['n_components'] > 1).sum()) \
        if 'n_components' in bank_rows else 0
    why = (f'{n_multi} of {len(bank_rows)} cells have a field in pieces'
           if n_multi else 'no cell has a field in pieces')
    fell = (f'bank: one ellipse per cell at ACT_THRESH {act:g}, over the '
            f'union of its lobes ({why})')

    if path is None:
        return bank_rows, fell, 'no lobe bank at ' + ' or '.join(tried)
    lob = pd.read_csv(path)
    hit = lob[np.isclose(lob['alpha'].to_numpy(dtype=float), alpha,
                         atol=1e-6)].copy()
    if hit.empty:
        have = ', '.join(f'{a:g}' for a in sorted(lob['alpha'].unique()))
        return bank_rows, fell, (f'lobe bank holds alphas {have}, and this '
                                 f'run is alpha {alpha:g}')
    return hit, (f'sweep: one ellipse per lobe, refitted to what the clip at '
                 f'alpha {alpha:g} leaves'), None


def field_panel(ax, env, xml_root, sub, values, st, cmap, label,
                vmin=0.0, vmax=None):
    """Fitted ellipses shaded by `values`, over the robot's position.

    Largest field first so a 6 m blob cannot bury the small ones it sits on
    -- the failure that took panel D off the methods figure.

    The position marker sits on top and is an open ring, so it states
    where the robot is without covering the fields it is standing in. See
    robot_marker: a filled dot swallowed every fine-scale field whole.
    """
    draw_env(ax, env, xml_root)
    robot_marker(ax, st['robot_x'], st['robot_y'])
    norm = matplotlib.colors.Normalize(vmin, vmax if vmax is not None
                                       else max(float(np.max(values)), 1e-12))
    order = np.argsort(-(sub['semi_major_m'] * sub['semi_minor_m']).to_numpy())
    for j in order:
        r = sub.iloc[j]
        c = cmap(norm(values[j]))
        # OUTLINE-HEAVY, FILL-LIGHT. A 6 m field drawn as a solid disc
        # covers the arena and everything under it, including the position
        # dot -- and when only a handful of cells clear the threshold, one
        # of them being huge is not unusual. Drawn as a ring it states its
        # extent without taking the panel. Fill opacity still tracks the
        # value, so the loudest cell is still the heaviest mark.
        v = float(norm(values[j]))
        ax.add_patch(Ellipse((r['centroid_x'], r['centroid_y']),
                             width=2 * r['semi_major_m'],
                             height=2 * r['semi_minor_m'],
                             angle=np.degrees(r['orientation_rad']),
                             facecolor=c, edgecolor=c, lw=1.6,
                             alpha=None, zorder=3,
                             # face and edge set separately below
                             ))
        # Fill opacity also falls with field size. Two 6 m fields over the
        # same arena stack their fills into a flat gray wash whatever the
        # per-patch alpha is, and at the thresholds this panel uses two
        # of them clearing it together is ordinary. The ring carries the extent; the fill is
        # only there to rank the small ones against each other.
        shrink = float(np.clip(1.5 / max(float(r['semi_major_m']), 0.15),
                               0.15, 1.0))
        patch = ax.patches[-1]
        patch.set_facecolor((*c[:3], (0.10 + 0.26 * v) * shrink))
        patch.set_edgecolor((*c[:3], 0.95))
    ax.scatter(sub['centroid_x'].to_numpy()[order],
               sub['centroid_y'].to_numpy()[order],
               s=13, c=[cmap(norm(v)) for v in values[order]],
               edgecolors='0.25', linewidths=0.4, zorder=9)
    ax.add_patch(plt.Circle(goal_from_xml(xml_root), 0.8,
                         facecolor='gold', edgecolor='black',
                            lw=1.0, alpha=0.7, zorder=5))
    cb = ax.figure.colorbar(
        matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
        fraction=0.040, pad=0.03)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    ax.set_xticks([]); ax.set_yticks([])
    return norm




def load_panorama(probe, start, step, st, xml_root):
    """The recorded strip for this state, or a ray-cast stand-in.

    Returns (tiles, is_real). The recorded file is one stitched image, so
    it is cut back into per-heading tiles -- the figure outlines one of
    them, and that needs tile boundaries rather than a single picture.
    """
    path = f'{probe}/pano/{int(start)}_{int(step):04d}.jpg'
    if os.path.exists(path):
        import matplotlib.image as mpimg
        strip = mpimg.imread(path)
        if strip.dtype == np.uint8:
            strip = strip.astype(np.float32) / 255.0
        w = strip.shape[1] // len(THETAS)
        return [strip[:, k * w:(k + 1) * w] for k in range(len(THETAS))], True
    return synth_panorama(st['robot_x'], st['robot_y'], xml_root), False


def heat_map(sub, solo, R, n=260):
    """Importance over space: each field a Gaussian, weighted by its drop."""
    gx = np.linspace(-R, R, n)
    GX, GY = np.meshgrid(gx, gx)
    heat = np.zeros_like(GX)
    for (_, r), wi in zip(sub.iterrows(), solo):
        if wi <= 0:
            continue                      # deleting it HELPED; not support
        t = float(r['orientation_rad'])
        dx, dy = GX - r['centroid_x'], GY - r['centroid_y']
        u = dx * np.cos(t) + dy * np.sin(t)
        v = -dx * np.sin(t) + dy * np.cos(t)
        a = max(float(r['semi_major_m']), 0.15)
        b = max(float(r['semi_minor_m']), 0.15)
        heat += wi * np.exp(-0.5 * ((u / a) ** 2 + (v / b) ** 2))
    heat[GX ** 2 + GY ** 2 > R ** 2] = np.nan
    return heat


def render_state(i, ctx, out, tight=True, heat_vmax=None):
    """Draw one state's figure to `out`.

    `tight` off is for frames that will become video: bbox_inches='tight'
    sizes the canvas to the ink, the ink includes text whose width changes
    with the heading label and the panel counts, and an encoder handed
    frames of three different sizes either refuses them or rescales them.
    """
    (probe, cfg, steps, cells, bank, bank_lobes, lobe_src, obs_all, env,
     xml_root, model, args) = ctx
    st = steps.iloc[i]
    obs = obs_all[i]
    chosen = cells[(cells['start'] == st['start']) &
                   (cells['step'] == st['step'])].sort_values('rank')
    idx = chosen['cell_index'].to_numpy()
    a0 = int(st['action'])

    import torch
    x = torch.as_tensor(np.array(obs, dtype=np.float32)).unsqueeze(0)
    ref = reference_vector(x, cfg['mask_reference'])
    solo = solo_importance(model, x, ref, idx, a0)

    tiles, real_pano = load_panorama(probe, st['start'], st['step'], st,
                                     xml_root)

    fig = plt.figure(figsize=(16.5, 7.6))
    gs = GridSpec(2, 3, height_ratios=[1.0, 3.0], hspace=0.16, wspace=0.26,
                  figure=fig, left=0.025, right=0.955, top=0.86, bottom=0.04)
    axP = fig.add_subplot(gs[0, :])
    axA = fig.add_subplot(gs[1, 0])
    axB = fig.add_subplot(gs[1, 1])
    axC = fig.add_subplot(gs[1, 2])

    # ----------------------------------------------------------- strip
    strip = np.concatenate(
        [np.pad(t, ((0, 0), (2, 2), (0, 0)), constant_values=1.0)
         for t in tiles], axis=1)
    axP.imshow(strip, aspect='equal', interpolation='bilinear')
    tw = tiles[0].shape[1] + 4
    for k, b in enumerate(BEARING):
        axP.text((k + 0.5) * tw, -10, f'{b}  ({int(np.degrees(THETAS[k]))}°)',
                 ha='center', va='bottom', fontsize=8.5,
                 color='crimson' if k == a0 else '0.3',
                 fontweight='bold' if k == a0 else 'normal')
        if k == a0:
            axP.add_patch(Rectangle((k * tw + 1, 1), tw - 4,
                                    tiles[0].shape[0] - 3, fill=False,
                                    edgecolor='crimson', lw=2.2, zorder=5))
    axP.set_xticks([]); axP.set_yticks([])
    for s in axP.spines.values():
        s.set_visible(False)
    axP.set_title('current observation', fontsize=10, pad=22)
    if not real_pano:
        # Small and off to the side, but never removed: an unlabeled
        # ray-cast stand-in in a figure that is otherwise all measurement
        # is the one thing here that could mislead.
        fig.text(0.995, 0.006, 'panorama synthetic — geometry only',
                 ha='right', va='bottom', fontsize=7.5, color='0.55')

    # --------------------------------------------------------------- A
    draw_env(axA, env, xml_root)
    walked = steps[(steps['start'] == st['start']) &
                   (steps['step'] <= st['step'])]
    axA.plot(walked['robot_x'], walked['robot_y'], '-', color='0.35', lw=1.6,
             zorder=8)
    axA.scatter(walked['robot_x'], walked['robot_y'], s=10, color='0.35',
                zorder=8)
    axA.add_patch(plt.Circle(goal_from_xml(xml_root), 0.8,
                         facecolor='gold', edgecolor='black',
                             lw=1.0, alpha=0.7, zorder=5))
    axA.plot(st['robot_x'], st['robot_y'], 'o', ms=11, color='darkgreen',
             mec='black', mew=1.0, zorder=11)
    th = np.radians(45 * a0)
    axA.annotate('', xytext=(st['robot_x'], st['robot_y']),
                 xy=(st['robot_x'] + 1.6 * np.cos(th),
                     st['robot_y'] + 1.6 * np.sin(th)), zorder=12,
                 arrowprops=dict(arrowstyle='-|>', color='crimson', lw=2.2))
    axA.set_title('A   current location', fontsize=10)
    axA.set_xticks([]); axA.set_yticks([])

    # --------------------------------------------------------------- B
    # THE CELLS AT OR ABOVE --active-threshold OF THIS STATE'S PEAK, 0.50
    # by default. The cut is a comparison ACROSS cells at one location, so
    # it ranks partly by field width rather than by position: the cells
    # holding the robot's own position sit at median rank 12 of 1014, and
    # the panel draws the loudest handful rather than all of the local
    # ones. That is a property of the cut and it is the cut the
    # figure uses; `contains` in field_bank.py carries the measurement and
    # --active-mode field selects by containment instead.
    #
    # Colored by SHARE OF THIS STATE'S PEAK, not by the raw activation.
    # The observation is row-normalized, so an activation is a share of a
    # population total that changes from state to state; holding the bar at
    # [0, 1] makes the color mean the same thing in every frame, which an
    # absolute scale could not do across a trajectory.
    #
    # A STATE CAN BE ENTIRELY SILENT, and under a clip it regularly is: at
    # alpha 0.5 eight of this run's ninety-two states leave no cell above
    # its own threshold. Then peak is 0, and both lines below degenerate.
    # `obs >= active_threshold * peak` becomes `obs >= 0`, true for every
    # cell in the library, and `obs / peak` is 0/0, so every value is NaN
    # and matplotlib draws it in the colormap's transparent `bad` colour:
    # the panel filled with all 994 fields as unfilled black outlines, which
    # reads as a rendering failure rather than as an empty observation.
    #
    # A cell with no response is active NOWHERE rather than everywhere.
    # alpha_sweep.arena_facts guards the identical `0 >= 0` for the identical
    # reason; this is the same guard, arrived at from the same picture.
    peak = float(obs.max())
    silent = not (peak > 0.0)
    loud = (np.empty(0, dtype=int) if silent
            else np.where(obs >= args.active_threshold * peak)[0])
    if args.active_mode == 'field':
        hot = contains(bank_lobes, st['robot_x'], st['robot_y'],
                       args.field_inflate)
        lo = 0.0
    else:
        hot = loud
        lo = args.active_threshold
    # Both branches hand field_panel an explicit vmax, which is what keeps an
    # empty `hot` safe -- its fallback is np.max(values), and that raises on
    # an empty array. On a silent state the scale is arbitrary, so it is 1.
    if args.absolute_activation:
        vals, vmin, vmax = obs[hot], lo * peak, 1.0 if silent else peak
        blabel = 'activation'
    else:
        # Divide by 1, not 0. In 'peak' mode `hot` is empty here so the
        # division never runs, but 'field' mode picks its cells by position
        # and would colour a real, genuinely-zero set entirely NaN.
        vals, vmin, vmax = obs[hot] / (1.0 if silent else peak), lo, 1.0
        blabel = 'activation  (share of this state’s peak)'
    field_panel(axB, env, xml_root, *spread(bank_lobes, hot, vals), st,
                plt.get_cmap('viridis'), blabel, vmin=vmin, vmax=vmax)

    if silent:
        axB.text(0.5, 0.5, 'every cell is silent here\n'
                 '(no response above the clip at this state)',
                 transform=axB.transAxes, fontsize=9, color='0.35',
                 ha='center', va='center', zorder=6,
                 # Over a plate: the arena's obstacles are drawn across the
                 # middle of this panel and a bare label lands on top of one.
                 bbox=dict(boxstyle='round,pad=0.45', facecolor='white',
                           edgecolor='0.80', linewidth=0.8, alpha=0.92))

    # The loud cells this panel no longer selects, outlined so the gap
    # between the two criteria stays visible in the figure rather than
    # living only in the text.
    far_loud = np.setdiff1d(loud, hot)
    if args.active_mode == 'field' and len(far_loud):
        for _, r in lobes_of(bank_lobes, far_loud).iterrows():
            axB.add_patch(Ellipse((r['centroid_x'], r['centroid_y']),
                                  width=2 * r['semi_major_m'],
                                  height=2 * r['semi_minor_m'],
                                  angle=np.degrees(r['orientation_rad']),
                                  facecolor='none', edgecolor='0.30',
                                  lw=1.1, ls=(0, (3, 2)), zorder=4))
        axB.text(0.5, -0.060,
                 f'dashed: {len(far_loud)} cell(s) above '
                 f'{args.active_threshold:.0%} of the state’s peak '
                 f'that do not hold the robot',
                 transform=axB.transAxes, fontsize=7, color='0.25',
                 ha='center', va='top')
    axB.set_title('B   active fields  (the robot is inside these)'
                  if args.active_mode == 'field'
                  else f'B   active fields  (above '
                       f'{args.active_threshold:.0%} of the state’s peak)',
                  fontsize=10)
    # WHICH ELLIPSE, on the panel that draws it. A reader cannot tell a
    # per-lobe fit at this run's alpha from the bank's union ellipse by
    # looking, and the two answer different questions.
    axB.text(0.0, -0.012, lobe_src, transform=axB.transAxes, fontsize=6.5,
             color='0.45', ha='left', va='top')

    # --------------------------------------------------------------- C
    # RELATIVE BY DEFAULT, for the same reason as B. The strongest field's
    # contribution varies about 100x along a single trajectory -- 0.0005 at
    # start 0 step 11 against 0.0509 at step 9 -- so one linear scale over
    # the run leaves almost every frame blank. Each frame is therefore
    # scaled to its own peak and the absolute figure goes in the title,
    # where it is still readable and no longer costs the map its contrast.
    # --heat-fixed-pct takes the other trade: comparable ink, flat frames.
    R = env['env_R']
    heat = heat_map(*spread(bank_lobes, idx, solo), R)
    hmax = float(np.nanmax(heat)) if np.isfinite(heat).any() else 0.0
    if heat_vmax is None:
        shown, vtop = (heat / hmax if hmax > 0 else heat), 1.0
        clabel = 'importance  (share of this state’s strongest field)'
    else:
        shown, vtop = heat, heat_vmax
        clabel = 'drop in P(action) if that cell alone is removed'
    im = axC.imshow(shown, origin='lower', extent=[-R, R, -R, R],
                    cmap='magma_r', interpolation='bilinear', zorder=1,
                    vmin=0.0, vmax=vtop)
    draw_env(axC, env, xml_root)
    axC.add_patch(plt.Circle(goal_from_xml(xml_root), 0.8,
                         facecolor='none', edgecolor='gold',
                             lw=2.0, zorder=6))
    # Open ring, not a dot: the importance mass peaks on the cells the
    # robot is standing in, so a filled marker covers the maximum of the
    # map it is drawn on. robot_marker carries the reasoning.
    robot_marker(axC, st['robot_x'], st['robot_y'], zorder=11)
    cb = fig.colorbar(im, ax=axC, fraction=0.040, pad=0.03)
    cb.set_label(clabel, fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    axC.set_title('C   most important fields', fontsize=10)
    axC.set_xticks([]); axC.set_yticks([])

    fig.suptitle(f'{cfg["run"]} — start {int(st["start"])}, '
                 f'step {int(st["step"])} of '
                 f'{int(steps[steps["start"] == st["start"]]["step"].max())}'
                 f'   ·   {st["dist_to_goal"]:.2f} m from the goal   ·   '
                 f'{len(idx)} cells hold the choice   ·   '
                 f'strongest field {hmax:.4f}', fontsize=12.5, y=0.97)
    fig.savefig(out, dpi=110, facecolor='white',
                **({'bbox_inches': 'tight'} if tight else {}))
    plt.close(fig)
    return dict(start=int(st['start']), step=int(st['step']),
                n_hot=len(hot), n_mask=len(idx), n_loud=len(loud),
                n_loud_elsewhere=len(far_loud),
                overlap=len(set(hot.tolist()) & set(idx.tolist())),
                solo_max=float(solo.max()) if len(solo) else 0.0)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='mask_probe run tag')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--step', type=int, default=None,
                    help='default: the median set size on that start')
    ap.add_argument('--active-mode', choices=('field', 'population'),
                    default='population',
                    help="what panel B counts as active. 'population' "
                         '(default): every cell at or above '
                         '--active-threshold of the largest activation in '
                         "the state, a median of 7-10 cells at the 0.50 "
                         "default and up to 68. 'field': the cells "
                         'whose fitted field contains the robot, 2-18 cells '
                         'on the states measured so far, which selects by '
                         'position rather than by response')
    ap.add_argument('--field-inflate', type=float, default=1.0,
                    help='scale both semi-axes before testing whether a '
                         'field contains the robot, for a sensitivity check '
                         '(1.0/1.5/2.0 give a median of 8/18/28 cells on '
                         'circ_lm10_r10_o10). Only with --active-mode field')
    ap.add_argument('--active-threshold', type=float, default=0.50,
                    help='the population cut: the fraction of the state\'s '
                         'peak activation a cell must reach (default 0.50, '
                         'a median of 7-10 cells and a worst case of 68; '
                         '0.60 gives 5, 0.70 gives 3-4, 0.80 gives 2 and '
                         'leaves a quarter of the frames holding a single '
                         'cell; the docstring has the table). '
                         'Selects panel B under --active-mode population, '
                         'and under field mode still picks the cells drawn '
                         'as dashed rings')
    ap.add_argument('--lobes', default=None, metavar='CSV',
                    help='per-lobe ellipses from analysis/alpha_sweep.py '
                         '(alpha, cell_index, lobe_id and the five ellipse '
                         'columns). Default: looked up beside the sweep\u2019s '
                         'sprites from the bank\u2019s name, and the rows at '
                         'this run\u2019s own alpha are used. Without it the '
                         'bank\u2019s single ellipse per cell is drawn, which '
                         'is measured at ACT_THRESH over the union of a '
                         'cell\u2019s lobes')
    ap.add_argument('--absolute-activation', action='store_true',
                    help="color B by the raw share rather than by the "
                         "fraction of the state's peak; not frame-stable")
    ap.add_argument('--all', action='store_true',
                    help='render every state of every start, as video frames '
                         'under <probe>/frames/s<start>/<step>.png')
    ap.add_argument('--starts', default=None,
                    help='with --all: comma-separated subset, e.g. 0,2')
    ap.add_argument('--heat-fixed-pct', type=float, default=None,
                    help='share one absolute importance scale across frames, '
                         'set at this percentile of the per-state peaks '
                         '(e.g. 85). Default: each frame scaled to its own '
                         'peak, with the absolute value in the title')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    probe = f'{REPO}/data/vpce/mask_probe/{args.run}'
    with open(f'{probe}/config.json') as f:
        cfg = json.load(f)
    steps = pd.read_csv(f'{probe}/mask_steps.csv')
    cells = pd.read_csv(f'{probe}/mask_cells.csv')
    bank_rows = pd.read_csv(os.path.join(REPO, cfg['bank']))
    bank = per_cell(bank_rows)
    bank_lobes, lobe_src, why_not = resolve_lobes(cfg, args.lobes, bank_rows)
    print(f'  ellipses: {lobe_src}')
    if why_not:
        # Loud, because the figure still draws and still looks finished.
        print(f'  !! falling back to the bank -- {why_not}.\n'
              f'     Rerun analysis/alpha_sweep.py for this library to get '
              f'per-lobe ellipses at this run\u2019s alpha.')
    obs_all = np.load(f'{probe}/observations.npz')['observations']

    path = arena_xml(cfg['arena'], REPO)
    xml_root = ET.parse(path if os.path.isabs(path)
                        else os.path.join(REPO, path)).getroot()
    env = env_from_xml(xml_root)

    from stable_baselines3 import DQN, PPO
    model = {'DQN': DQN, 'PPO': PPO}[cfg['algo']].load(
        f"{REPO}/data/vpce/rl_runs/{cfg['run']}/model.zip", device='cpu',
        custom_objects={'lr_schedule': lambda _: 0.0,
                        'clip_range': lambda _: 0.0})
    ctx = (probe, cfg, steps, cells, bank, bank_lobes, lobe_src, obs_all,
           env, xml_root, model, args)

    if not args.all:
        on_start = steps[steps['start'] == args.start]
        if on_start.empty:
            raise SystemExit(f'no states for start {args.start}')
        if args.step is None:
            i = int((on_start['set_size'] - on_start['set_size'].median())
                    .abs().idxmin())
        else:
            hit = on_start[on_start['step'] == args.step]
            if hit.empty:
                raise SystemExit(
                    f'no state at start {args.start} step {args.step}')
            i = int(hit.index[0])
        out = args.out or (f'{probe}/mask_state_s{int(steps.iloc[i]["start"])}'
                           f'_t{int(steps.iloc[i]["step"]):04d}.png')
        info = render_state(i, ctx, out)
        print(f'start {info["start"]} step {info["step"]}: '
              f'B {info["n_hot"]} cells, C {info["n_mask"]} cells, '
              f'{info["overlap"]} in both; {info["n_loud"]} cells clear the '
              f'population cut, {info["n_loud_elsewhere"]} of them elsewhere')
        print(f'  -> {out}')
        return

    # ---------------------------------------------------------- --all
    want = ([int(s) for s in args.starts.split(',')] if args.starts
            else sorted(steps['start'].unique().tolist()))
    rows = steps[steps['start'].isin(want)]

    # A SHARED ABSOLUTE SCALE IS OPT-IN, and costs a whole extra pass over
    # the policy to find it. See the note in render_state for why it is not
    # the default: the peak varies ~100x along one trajectory, so a scale
    # that keeps the top frame honest leaves the rest of them empty.
    heat_vmax = None
    if args.heat_fixed_pct is not None:
        import torch
        print(f'pass 1/2: importance scale over {len(rows)} states',
              flush=True)
        peaks = []
        for i in rows.index:
            st = steps.iloc[i]
            idx = cells[(cells['start'] == st['start']) &
                        (cells['step'] == st['step'])]['cell_index'].to_numpy()
            x = torch.as_tensor(
                np.array(obs_all[i], dtype=np.float32)).unsqueeze(0)
            ref = reference_vector(x, cfg['mask_reference'])
            solo = solo_importance(model, x, ref, idx, int(st['action']))
            peaks.append(float(np.nanmax(heat_map(
                *spread(bank_lobes, idx, solo), env['env_R'], n=120))))
        heat_vmax = float(np.percentile(peaks, args.heat_fixed_pct))
        print(f'  importance vmax = {heat_vmax:.4f} '
              f'(p{args.heat_fixed_pct:g}; max was {max(peaks):.4f}; '
              f'{sum(p > heat_vmax for p in peaks)} frames will clip)',
              flush=True)

    print(f'rendering {len(rows)} frames', flush=True)
    made = 0
    for start in want:
        d = f'{probe}/frames/s{start}'
        os.makedirs(d, exist_ok=True)
        for i in steps[steps['start'] == start].index:
            st = steps.iloc[i]
            out = f'{d}/{int(st["step"]):04d}.png'
            render_state(i, ctx, out, tight=False, heat_vmax=heat_vmax)
            made += 1
            if made % 10 == 0:
                print(f'  {made}/{len(rows)}', flush=True)
    print(f'{made} frames -> {probe}/frames/')
    print(f'  viewer: python analysis/mask_frames_viewer.py --run {args.run}')


if __name__ == '__main__':
    main()
