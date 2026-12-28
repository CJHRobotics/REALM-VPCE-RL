"""The boundary-cell figures: what the eight cells do, on two situations.

THE MAIN FIGURE (bvc_model.png) is two rows by three columns, and it is
meant to be read across, not down. Each row is one situation, and the three
columns are the same thing at three stages:

    situation          ->   lidar            ->   cell activity
    where the robot is      what it reads         what the model makes of it

  top row     the robot near the south wall of an empty arena
  bottom row  the same position, same heading, with a wall inserted to its
              east -- the only thing that changes between the rows

Reading the bottom row against the top is the whole argument. One boundary
appears, and two cells that were silent come on; nothing else moves. The
code is not a summary of "how enclosed am I", it says WHICH directions have
a surface in them and how near.

The colour of a cell is carried through all three columns: the fan on the
robot in column 1, the beams in column 2, the bar in column 3 are the same
eight colours, so no legend is needed and the correspondence beam -> wedge
-> cell can be followed by eye.

Column 3 draws a line at 0.5, which is not a round number chosen to look
tidy: it is the activation of a cell with a surface at the action
clearance, so a bar above the line is an action the mask refuses. The
graded code and the binary gate are the same quantity, and that is where
you can see it.

THE SECOND FIGURE (bvc_fields.png) is the reference one: a single cell's
receptive field, and its rate map over the whole arena with and without a
barrier. The rate map is a BAND along the wall rather than a spot, and
inserting a barrier DUPLICATES the band -- the signature result for
subicular boundary vector cells (Lever et al. 2009), and the reason barrier
insertion doubles place fields.

NOTHING HERE IS MEASURED. The scans are an analytic ray-cast against a
synthetic arena, not a Webots collection, because every claim being made is
a property of the encoder and holds before any data exists. The ray-caster
agrees with Webots' range image by construction: both return the distance
to the nearest surface along a beam. Everything downstream of the scan --
the wedges, the tuning, the frame rotation -- is the SAME code the
collection and the robot run, imported, not reimplemented here.

    python analysis/bvc_model_figure.py
    python analysis/bvc_model_figure.py --radius 3 --wall-gap 0.6
    python analysis/bvc_model_figure.py --cell 2 --outdir analysis/figures
"""

import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import matplotlib                                              # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.patches import Circle, Wedge                   # noqa: E402

from realm_tools.robot_lib.navigation_tools import (            # noqa: E402
    ACTION_LABELS, N_ACTIONS, WEDGE_LABELS)
from realm_tools.place_cell_lib.boundary_cells import (         # noqa: E402
    BoundaryVectorCells, wedge_bounds)
from realm_tools.simulation_lib.arena_geometry import (          # noqa: E402
    N_BEAMS, beam_directions, cast_scan)

# Action k heads at 45k degrees in the world, and the robot reads its scan
# facing action 0, so these are both the cell names and the compass. From
# navigation_tools, where the action frame is defined, not restated here.
ACTION_NAMES = ACTION_LABELS

# One colour per cell, stepping round the compass. Used identically in all
# three columns; it is the figure's only legend.
CELL_COLOURS = ('#d1495b', '#e8743b', '#c9a227', '#3f9b4f',
                '#2a9d8f', '#3d6fb8', '#7b4bab', '#c44fa5')


# ----------------------------------------------------------- the ray-cast
#
# Both live in realm_tools/simulation_lib/arena_geometry.py: the study page
# casts the same scans over the held-out grid when it is built without a
# Webots render, and two casters that agreed today would not stay agreed.


def beam_cell(heading_index=0, n_beams=N_BEAMS):
    """Which CELL each beam feeds, in the action frame.

    Beam -> wedge is the tiling `wedge_bounds` defines. Wedge -> cell is the
    map `get_possible_actions` uses, cell = (heading - wedge) % 8, which is
    a reflection as well as a rotation because the beam index runs clockwise
    and the action index anticlockwise. Taken from the library rather than
    rebuilt, so the colours in this figure cannot drift from the code.
    """
    start, per_wedge = wedge_bounds(n_beams)
    wedge = ((np.arange(n_beams) - start) % n_beams) // per_wedge
    return (int(heading_index) - wedge) % N_ACTIONS


def arena_grid(radius, step=0.05):
    """Positions on a square grid, keeping those inside the wall."""
    g = np.arange(-radius, radius + step / 2, step)
    gx, gy = np.meshgrid(g, g)
    inside = (gx ** 2 + gy ** 2) <= (radius - 1e-9) ** 2
    return g, gx, gy, inside


def rate_map(cells, radius, barriers, cell_index, step=0.05):
    """One cell's activation at every location, as an image with NaN outside.

    heading_index is 0 everywhere, which is both the collection's convention
    and what makes this an ALLOCENTRIC map: facing east, action-frame cell k
    reads the boundary at world bearing 45k, so the map is "how close is a
    surface to my north", not "to my left".
    """
    g, gx, gy, inside = arena_grid(radius, step)
    pts = np.stack([gx[inside], gy[inside]], axis=1)
    scans = cast_scan(pts, radius, barriers)
    act = cells.activate(scans, heading_index=0)[:, cell_index]
    img = np.full(gx.shape, np.nan)
    img[inside] = act
    return g, img


# ------------------------------------------------- column 1: the situation

def draw_cell_fan(ax, origin, length, heading_index=0, lw=5.0, alpha=0.9):
    """The eight cell directions, in cell colour, drawn on the robot.

    This is what makes the rest of the figure legible without a legend: the
    same eight colours reappear on the beams and on the bars.
    """
    ox, oy = origin
    for k in range(N_ACTIONS):
        th = np.deg2rad(45.0 * k)
        ax.plot([ox, ox + length * np.cos(th)], [oy, oy + length * np.sin(th)],
                color=CELL_COLOURS[k], lw=lw, alpha=alpha, zorder=4,
                solid_capstyle='round')


def panel_situation(ax, radius, barriers, robot, cells, title, label):
    ax.add_patch(Circle((0, 0), radius, facecolor='#f4f1ec',
                        edgecolor='#4a4a4a', lw=1.6, zorder=0))
    for (x0, y0), (x1, y1) in barriers:
        ax.plot([x0, x1], [y0, y1], color='#1b3a5c', lw=5.0,
                solid_capstyle='butt', zorder=3)
        ax.text(0.5 * (x0 + x1) + 0.28, 0.5 * (y0 + y1), 'inserted\nwall',
                fontsize=7, color='#1b3a5c', ha='left', va='center', zorder=5)

    ax.add_patch(Circle(robot, cells.clearance, fill=False, color='#8d99ae',
                        lw=1.1, ls='--', zorder=2))
    draw_cell_fan(ax, robot, 0.80)
    ax.plot(*robot, marker=(3, 0, -90), ms=11, color='white',
            markeredgecolor='black', markeredgewidth=0.8, zorder=6)

    m = radius * 1.08
    ax.set_xlim(-m, m)
    ax.set_ylim(-m, m)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc='left', fontsize=9)
    ax.text(-0.11, 0.5, label, transform=ax.transAxes, rotation=90,
            ha='center', va='center', fontsize=10, fontweight='bold',
            color='#1b3a5c')


# ------------------------------------------------------ column 2: the scan

def panel_scan(ax, scan, cells, heading_index, title, view=2.1):
    """The range image as a point cloud, coloured by the cell it feeds.

    Centred on the robot and drawn in world axes, because the robot is
    facing east: the wedges then line up with the compass and column 1.
    Each wedge's NEAREST beam -- the single number the cell actually sees,
    since reduce='min' -- is ringed.
    """
    scan = np.asarray(scan, dtype=np.float64).ravel()
    d = beam_directions(scan.size)
    owner = beam_cell(heading_index, scan.size)
    finite = np.isfinite(scan)
    pts = d * scan[:, None]

    for k in range(N_ACTIONS):
        th = np.deg2rad(45.0 * k - 22.5)
        ax.plot([0, view * 1.5 * np.cos(th)], [0, view * 1.5 * np.sin(th)],
                color='0.85', lw=0.7, zorder=1)

    for ring in (1.0, 2.0):
        if ring < view:
            ax.add_patch(Circle((0, 0), ring, fill=False, color='0.88',
                                lw=0.7, zorder=1))
            ax.text(-ring * 0.70, ring * 0.70, f'{ring:g} m', fontsize=5.5,
                    color='0.62', ha='center', va='center', zorder=2)
    ax.add_patch(Circle((0, 0), cells.clearance, fill=False, color='#8d99ae',
                        lw=1.1, ls='--', zorder=2))

    for k in range(N_ACTIONS):
        sel = finite & (owner == k)
        if not sel.any():
            continue
        ax.scatter(pts[sel, 0], pts[sel, 1], s=4.5, color=CELL_COLOURS[k],
                   linewidths=0, zorder=3)
        j = np.flatnonzero(sel)[np.argmin(scan[sel])]
        ax.scatter(pts[j, 0], pts[j, 1], s=55, facecolor=CELL_COLOURS[k],
                   edgecolor='black', linewidths=0.9, zorder=5)

    ax.plot(0, 0, marker=(3, 0, -90), ms=11, color='white',
            markeredgecolor='black', markeredgewidth=0.8, zorder=6)
    ax.set_xlim(-view, view)
    ax.set_ylim(-view, view)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('0.85')
    ax.set_title(title, loc='left', fontsize=9)


# -------------------------------------------------- column 3: the activity

def panel_activity(ax, scan, cells, heading_index, title, ranges,
                   xlabel=True):
    """The eight activations, with the range each one came from."""
    a = cells.activate(scan, heading_index=heading_index).ravel()[:N_ACTIONS]
    x = np.arange(N_ACTIONS)
    ax.bar(x, a, 0.72, color=CELL_COLOURS, zorder=3)

    ax.axhline(cells.response_at_clearance, color='#1b3a5c', ls='--', lw=1.1,
               zorder=4)
    ax.text(N_ACTIONS - 0.45, cells.response_at_clearance + 0.025,
            f'surface at the {cells.clearance:.2f} m clearance:\n'
            f'above this line the action is blocked',
            fontsize=6.5, color='#1b3a5c', ha='right', va='bottom')

    for k in range(N_ACTIONS):
        r = ranges[k]
        txt = f'{r:.2f}' if np.isfinite(r) and r < 9.95 else '--'
        ax.text(k, a[k] + 0.03, txt, ha='center', va='bottom', fontsize=6.5,
                color='0.3')

    ax.set_xticks(x)
    ax.set_xticklabels([f'{k}\n{ACTION_NAMES[k]}' for k in x], fontsize=7)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('activation', fontsize=8)
    if xlabel:
        ax.set_xlabel('cell   (nearest surface in that wedge, in m, '
                      'printed above each bar)', fontsize=7.5)
    ax.tick_params(labelsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc='left', fontsize=9)
    return a


# ----------------------------------------------------------- the reference

def panel_receptive_field(ax, cells, highlight=0, extent=1.7):
    """One cell's receptive field, with the other seven wedges outlined."""
    sigma, d0 = cells.sigmas[0], cells.preferred_distances[0]
    edges = np.linspace(0.0, extent, 81)
    cmap = plt.get_cmap('magma')

    theta_mid = -45.0 * highlight
    for r0, r1 in zip(edges[:-1], edges[1:]):
        v = float(np.exp(-((0.5 * (r0 + r1) - d0) ** 2) / (2 * sigma ** 2)))
        ax.add_patch(Wedge((0, 0), r1, theta_mid - 22.5, theta_mid + 22.5,
                           width=r1 - r0, facecolor=cmap(0.12 + 0.85 * v),
                           edgecolor='none', zorder=1))

    for b in range(N_ACTIONS):
        if b == highlight:
            continue
        ax.add_patch(Wedge((0, 0), extent, -45.0 * b - 22.5, -45.0 * b + 22.5,
                           width=extent, facecolor='none', edgecolor='0.78',
                           lw=0.7, zorder=2))
        th = np.deg2rad(-45.0 * b)
        ax.text(extent * 0.80 * np.cos(th), extent * 0.80 * np.sin(th),
                WEDGE_LABELS[b], ha='center', va='center', fontsize=6.0,
                color='0.45', zorder=4)

    ax.add_patch(Circle((0, 0), cells.clearance, fill=False, color='#39d0ff',
                        lw=1.5, ls='--', zorder=3))
    ax.annotate(f'clearance {cells.clearance:.2f} m:\nresponse '
                f'{cells.response_at_clearance:g}, action blocked',
                xy=(cells.clearance * np.cos(np.deg2rad(208)),
                    cells.clearance * np.sin(np.deg2rad(208))),
                xytext=(-1.62, -1.52), fontsize=6.5, color='#0a7ea4',
                arrowprops=dict(arrowstyle='->', color='#0a7ea4', lw=0.8))
    ax.text(extent * 0.66, 0.0,
            f'cell {highlight}\n{WEDGE_LABELS[highlight].lower()}',
            fontsize=7.5, color='white', ha='center', va='center',
            fontweight='bold', zorder=6)
    ax.plot(0, 0, marker=(3, 0, -90), ms=10, color='white',
            markeredgecolor='black', markeredgewidth=0.6, zorder=5)

    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title('A  one cell = one wedge x one Gaussian in range',
                 loc='left', fontsize=9)


def panel_map(ax, cells, radius, barriers, cell_index, step, title):
    g, img = rate_map(cells, radius, barriers, cell_index, step)
    im = ax.imshow(img, origin='lower', extent=[g[0], g[-1], g[0], g[-1]],
                   cmap='magma', vmin=0.0, vmax=1.0, interpolation='nearest')
    ax.add_patch(Circle((0, 0), radius, fill=False, color='0.3', lw=1.0))
    for (x0, y0), (x1, y1) in barriers:
        ax.plot([x0, x1], [y0, y1], color='#39d0ff', lw=2.5,
                solid_capstyle='butt')
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, loc='left', fontsize=9)
    return im


# ---------------------------------------------------------------- assembly

def main_figure(cells, radius, robot, wall, out):
    """Two situations x three stages."""
    heading = 0                       # the collection reads its scan facing E
    rows = [
        ((), 'empty arena', 'what the lidar reads (360 beams)',
         'the eight cells: only the south wall is near'),
        ((wall,), 'a wall inserted to the east', 'what the lidar reads now',
         'the same, and two eastward cells switch on'),
    ]

    fig = plt.figure(figsize=(11.6, 7.0))
    gs = fig.add_gridspec(2, 3, hspace=0.22, wspace=0.20,
                          left=0.055, right=0.975, top=0.875, bottom=0.075,
                          width_ratios=(1.0, 1.0, 1.25))

    tags = 'ABCDEF'
    for r, (barriers, what, scan_title, act_title) in enumerate(rows):
        scan = cast_scan(np.array([robot]), radius, barriers)
        ranges = np.asarray(
            [np.min(scan.ravel()[beam_cell(heading) == k])
             for k in range(N_ACTIONS)])

        panel_situation(
            fig.add_subplot(gs[r, 0]), radius, barriers, robot, cells,
            f'{tags[3 * r]}  the situation: {what}',
            ['NO WALL', 'WALL'][r])
        panel_scan(
            fig.add_subplot(gs[r, 1]), scan, cells, heading,
            f'{tags[3 * r + 1]}  {scan_title}')
        panel_activity(
            fig.add_subplot(gs[r, 2]), scan, cells, heading,
            f'{tags[3 * r + 2]}  {act_title}', ranges,
            xlabel=(r == len(rows) - 1))

    fig.suptitle(
        'Boundary vector cells: one situation per row, read left to right.  '
        'Robot facing east, same place in both rows.',
        fontsize=11, x=0.055, ha='left')
    fig.text(0.055, 0.925,
             'Colour identifies the cell and is the same in all three '
             'columns: the fan on the robot, the beams it owns, its bar.',
             fontsize=8, color='0.35', ha='left')

    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f'wrote {out}')


def fields_figure(cells, radius, cell_index, barrier, step, out):
    """The reference figure: receptive field, and the rate maps."""
    fig = plt.figure(figsize=(11.0, 3.9))
    gs = fig.add_gridspec(1, 3, wspace=0.20, left=0.03, right=0.90,
                          top=0.86, bottom=0.04)

    panel_receptive_field(fig.add_subplot(gs[0, 0]), cells)
    ax_b = fig.add_subplot(gs[0, 1])
    panel_map(ax_b, cells, radius, (), cell_index, step,
              f'B  cell {cell_index} ({ACTION_NAMES[cell_index]}) everywhere: '
              f'a band, not a spot')
    ax_c = fig.add_subplot(gs[0, 2])
    im = panel_map(ax_c, cells, radius, (barrier,), cell_index, step,
                   'C  barrier inserted: it doubles')

    cb = fig.colorbar(im, ax=[ax_b, ax_c], fraction=0.030, pad=0.02)
    cb.set_label('activation', fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f'wrote {out}')


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--radius', type=float, default=3.0,
                    help='circular arena radius, m (default 3, = circ_*_r3)')
    ap.add_argument('--action-length', type=float, default=0.5,
                    help="the robot's action length, m (default 0.5)")
    ap.add_argument('--wall-gap', type=float, default=0.6,
                    help='how far east of the robot the inserted wall sits')
    ap.add_argument('--cell', type=int, default=2,
                    help='which cell the rate maps show (default 2 = north)')
    ap.add_argument('--step', type=float, default=0.04,
                    help='rate-map grid spacing, m')
    ap.add_argument('--outdir', default='analysis/figures')
    args = ap.parse_args()

    radius = float(args.radius)
    cells = BoundaryVectorCells(action_length=args.action_length)
    print(cells)

    # Near the south wall, so one cell is already firing before anything is
    # inserted: a row where every cell starts silent would make the contrast
    # look stronger than it is, and would not show that the code says WHICH
    # wall rather than only how enclosed the robot is.
    robot = (0.0, -(radius - 0.55))
    gap = float(args.wall_gap)
    wall = ((gap, robot[1] - 0.45), (gap, robot[1] + 1.15))

    os.makedirs(args.outdir, exist_ok=True)
    main_figure(cells, radius, robot, wall,
                os.path.join(args.outdir, 'bvc_model.png'))

    # The barrier for the rate maps is a different one: perpendicular to the
    # mapped cell's preferred direction, which is the orientation Lever et
    # al. (2009) used because it is the one that makes the field double
    # rather than merely dent.
    fields_figure(cells, radius, args.cell, ((-1.6, 0.0), (1.6, 0.0)),
                  args.step, os.path.join(args.outdir, 'bvc_fields.png'))


if __name__ == '__main__':
    main()
