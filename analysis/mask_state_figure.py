"""One state, read top to bottom: what the robot saw, where it was, which
cells were active, and which of them the decision actually rested on.

    panoramic observation (8 views, world-aligned, 45 deg each)
    ----------------------------------------------------------
      A  where it is            B  the cells it used,     C  what the
         and what it did           shaded by ACTIVATION      decision
                                                             rested on

B AND C ARE DIFFERENT SETS OF CELLS, and that is the point of the pair.

B is WHERE THE ROBOT IS in the encoder's terms: the cells whose fitted
field contains its position, whether the policy used them or not. C is what
the POLICY rested on: the minimal-mask set, each field weighted by how far
the probability of the chosen action falls when that cell alone is deleted.

B used to be the cells above --active-threshold of the largest activation
in the state, and that was the wrong cut. Raw responses are not comparable
between cells, because a wide cell answers strongly over most of the arena
while a tight one never reaches the same value anywhere: sigma_feature
correlates +0.71 with a cell's mean activation across states, and the ten
loudest cells at a state have median radius_env_m of 1.20 m against the
bank's 0.50 m. So the cut ranked cells by width, nearly independently of
where the robot was, and the fields actually holding its position sat at
median rank 12 of 1014. At the old 0.80 default the panel drew 3 cells and
missed two thirds of them; reaching all of them by lowering the cut takes
320 of 1014 fields. `contains` in field_bank.py carries the measurement.

The cells that clear the old cut without holding the robot are still drawn,
as dashed rings, so the gap between the two criteria is in the figure.
--active-mode population restores the old selection outright.

WHAT "ACTIVATION" MEANS HERE, because it is not a firing rate. The observer
runs with normalize='row' (`rbf_activations` in place_cells.py), so the raw
Gaussian response exp(-d²/2r²) is divided by the sum over all 1228 cells:
every observation is a population code summing to 1, and a cell's value is
its SHARE of that total. Uniform would be 1/1228 = 8.1e-4; the peak cell at
a typical state here is about 1.0e-2, so roughly 13x uniform.

Two consequences. Within one state the row sum is a constant, so the
ranking and the --active-threshold cut are exactly what they would be on
the raw response. That is why the old cut cannot be rescued by changing the
normalisation: the problem is not the row sum, it is that the comparison is
ACROSS CELLS at a fixed location, when the only comparison that defines a
field is WITHIN a cell across locations. Panel B now makes that comparison
through the fitted mask instead. Across states the shares are not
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
the arena XML -- correct geometry, landmark colours and obstacle placement,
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
    """Obstacle segments as (a, b, height) in world metres."""
    out = []
    for w in xml_root.findall('wall'):
        a = np.array([float(w.get('x1')), float(w.get('y1'))])
        b = np.array([float(w.get('x2')), float(w.get('y2'))])
        out.append((a, b, float(w.get('height', 0.5))))
    return out


def _landmarks(xml_root):
    """Wall panels as (centre, rgb, width, height)."""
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
        # Columns span the field of view; +0.5 samples pixel centres.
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
        for centre, rgb, lw, lh in lms:
            # within half a panel width of the panel centre, along the wall
            near = np.linalg.norm(hit - centre, axis=1) <= lw / 2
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


def field_panel(ax, env, xml_root, sub, values, st, cmap, label,
                vmin=0.0, vmax=None):
    """Fitted ellipses shaded by `values`, over the robot's position.

    Largest field first so a 6 m blob cannot bury the small ones it sits on
    -- the failure that took panel D off the methods figure.

    The position dot sits ON TOP. It used to go down first and let the
    fields cover it, so the panel read as the fields over the place rather
    than a marker on them, which was fine while the panel drew two or three
    loud fields from anywhere in the arena. Panel B now draws the fields
    that CONTAIN the robot, a median of 8 and as many as 18, and a claim
    about where the robot is cannot be made in a panel that has buried it.
    """
    draw_env(ax, env, xml_root)
    ax.plot(st['robot_x'], st['robot_y'], 'o', ms=10, color='limegreen',
            mec='black', mew=1.2, zorder=12)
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
        # same arena stack their fills into a flat grey wash whatever the
        # per-patch alpha is, and at a 70% threshold two of them clearing
        # it together is ordinary. The ring carries the extent; the fill is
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
    (probe, cfg, steps, cells, bank, bank_lobes, obs_all, env, xml_root,
     model, args) = ctx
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
        # Small and off to the side, but never removed: an unlabelled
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
    # THE CELLS WHOSE FIELD HOLDS THE ROBOT, not the loudest cells in the
    # vector. `contains` explains the difference and carries the measured
    # numbers; the short version is that a cut at a fraction of the state's
    # largest activation compares one cell's response against another's,
    # and that comparison ranks cells by width rather than by position. It
    # put the cells over the robot's own position at median rank 12 of
    # 1014, so at the old default of 0.80 the panel drew 3 cells and 2 of
    # every 3 fields holding the robot were missing from it.
    #
    # --active-mode population restores the old cut, for the comparison.
    #
    # Coloured by SHARE OF THIS STATE'S PEAK, not by the raw activation.
    # The observation is row-normalised, so an activation is a share of a
    # population total that changes from state to state; holding the bar at
    # [0, 1] makes the colour mean the same thing in every frame, which an
    # absolute scale could not do across a trajectory.
    peak = float(obs.max())
    loud = np.where(obs >= args.active_threshold * peak)[0]
    if args.active_mode == 'field':
        hot = contains(bank_lobes, st['robot_x'], st['robot_y'],
                       args.field_inflate)
        lo = 0.0
    else:
        hot = loud
        lo = args.active_threshold
    if args.absolute_activation:
        vals, vmin, vmax = obs[hot], lo * peak, peak
        blabel = 'activation'
    else:
        vals, vmin, vmax = obs[hot] / peak, lo, 1.0
        blabel = 'activation  (share of this state’s peak)'
    field_panel(axB, env, xml_root, *spread(bank_lobes, hot, vals), st,
                plt.get_cmap('viridis'), blabel, vmin=vmin, vmax=vmax)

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
        axB.text(0.5, -0.012,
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
    axC.plot(st['robot_x'], st['robot_y'], 'o', ms=10, color='limegreen',
             mec='black', mew=1.2, zorder=11)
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
                    default='field',
                    help="what panel B counts as active. 'field' (default): "
                         'the cells whose fitted field contains the robot, '
                         'which is 2-18 cells on the states measured so far. '
                         "'population': every cell at or above "
                         '--active-threshold of the largest activation in '
                         'the state, the old behaviour, 1-15 cells at 0.80 '
                         'and biased toward wide fields wherever the robot is')
    ap.add_argument('--field-inflate', type=float, default=1.0,
                    help='scale both semi-axes before testing whether a '
                         'field contains the robot, for a sensitivity check '
                         '(1.0/1.5/2.0 give a median of 8/18/28 cells on '
                         'circ_lm10_r10_o10). Only with --active-mode field')
    ap.add_argument('--active-threshold', type=float, default=0.80,
                    help='the population cut: the fraction of the state\'s '
                         'peak activation a cell must reach. Selects panel B '
                         'under --active-mode population, and under field '
                         'mode still picks the cells drawn as dashed rings')
    ap.add_argument('--absolute-activation', action='store_true',
                    help="colour B by the raw share rather than by the "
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
    bank_lobes = pd.read_csv(os.path.join(REPO, cfg['bank']))
    bank = per_cell(bank_lobes)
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
    ctx = (probe, cfg, steps, cells, bank, bank_lobes, obs_all, env, xml_root,
           model, args)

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
    print(f'  video:  python analysis/mask_video.py --run {args.run}')


if __name__ == '__main__':
    main()
