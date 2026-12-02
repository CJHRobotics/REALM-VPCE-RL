"""Generate the four r = 15 arenas: open south, cluttered north.

    circ_lm10_r15_o10        disc, r = 15, 10 landmarks, 10 obstacles,
                             every obstacle in caution tape
    circ_lm10_r15_o10_tex    the SAME layout, one distinct texture per
                             obstacle
    circ_lm10_r15_o20        20 obstacles reaching further out, caution
                             tape again
    circ_lm10_r15_o20_tex    the SAME layout, twenty distinct textures

Two pairs, crossed: obstacle count (10 or 20) against whether the
obstacles are distinguishable from each other. Within a pair the geometry
is identical to the fourth decimal and the collection grid is identical to
the row, so the texture comparison is clean. Across pairs the radius,
goal, starts, landmarks, sampling density and every acceptance test are
the same, so the count comparison is clean too. See VARIANTS below for
what the count costs in reach, and why.

This is a second design in `vpce-rl/`, not a replacement for
`circ_lm10_r10_o20`. That arena is a uniform scatter of twenty obstacles
over a 10 m disc with the goal at its centre: difficulty is the same
everywhere and the task is the same from every bearing. This one is
deliberately not uniform.

WHAT IS DIFFERENT AND WHY.

OPEN SOUTH, CLUTTERED NORTH. The goal sits at (0, 7.5) -- due north, half
way from the centre to the wall -- and no obstacle crosses y = 0, so the
entire southern half of the disc is empty floor. Obstacle density then
RISES toward the goal: full weight within 3 m of it, fading linearly to
nothing at 9 m. An episode therefore has two regimes. The long approach is
open, where a policy needs only a coarse sense of which way is north and
the camera sees mostly wall panels. The endgame is cluttered, where the
straight line is usually blocked and the policy has to know where it is to
pick a side. A representation that only encodes a bearing can do the first
half and will fail the second, and the two halves are separable in the
logs, which the uniform arena cannot offer.

That split is also the reason for an arena this big. At r = 10 with the
goal at the centre there is no room for a long open run and a dense field
both; at r = 15 the approach is 10-15 m of open floor and the obstacle
field is still a 9 m cap around the goal.

HOW MANY OBSTACLES. Ten in roughly 155 m^2 of admissible area is about the
density twenty had over the whole r = 10 disc, concentrated where it does
work. Twenty do not fit in that same area at a 1.6 m separation, so the
o20 variant reaches out to 13 m instead of 9 and spreads its plateau to
5 m; VARIANTS has the arithmetic. The consequence worth knowing is that
o20 is not o10 with ten more obstacles dropped in -- it is a wider field
as well as a denser one, because at this separation it cannot be anything
else.

THE TEXTURE PAIR IS THE MANIPULATION. Both arenas are written from ONE
accepted layout -- same segments, same landmarks, same starts, same goal,
same collection grid, byte for byte -- and differ only in the `texture`
attribute on the ten obstacle walls. In `circ_lm10_r15_o10` all ten are
caution tape, so an obstacle is identifiable only by where it sits relative
to the wall panels. In `_tex` each wears its own texture
(make_wall_textures.py), so an obstacle is a landmark in its own right and
there are ten more cues inside the arena. Any difference between the two
runs is attributable to that and to nothing else.

START BEARINGS ARE OFF THE ACTION RAYS, for the reason recorded in
`vpce/circ_lm8_r10.xml` and carried over from make_rl_env.py: the action
set is allocentric, so a start whose bearing to the goal is a multiple of
45 degrees is solvable by repeating one action with no policy at all, and
that puts a success floor under every condition.

Keeping that property while ALSO putting the starts east, west, southeast
and southwest of an OFF-CENTRE goal does not work by picking compass
points and hoping. It is arranged the other way round: the four starts are
placed along rays leaving the GOAL at -22.5, -67.5, -112.5 and -157.5
degrees, so each start-to-goal bearing is exactly 22.5 degrees off every
action ray -- the furthest from one a start can be. Those four rays happen
to leave a goal at (0, 7.5) heading east-southeast, south-southeast,
south-southwest and west-southwest, which lands the starts in exactly the
four quadrants wanted. The distances along them (12, 14, 17 and 19.5 m)
differ so the four also differ in difficulty.

WHAT IS CHECKED BEFORE EITHER FILE IS WRITTEN.

Same proof as make_rl_env.py, plus one more. Obstacles are sampled under a
minimum separation; the arena is flood-filled at 5 cm with every obstacle
and the wall inflated by CLEAR = 0.8 m; the goal and all four starts must
be in one connected component; and A* over the agent's own action set must
find a route from each start. A layout that fails is discarded whole and
resampled, never patched.

The extra check is on the goal itself. A gradient that concentrates
obstacles around the goal can ring it, leaving one usable approach -- a
layout that passes every test above and is still a trick rather than a
task. So the goal's approach ring is sampled at 36 bearings and at least
60% of them must be open, which is what GOAL_KEEP was for in the uniform
arena and has to be stated explicitly once the density is no longer flat.

    python simulation/worlds/environments/vpce-rl/make_rl_env_r15.py
    REALM_ARENA_SEED=12 python .../make_rl_env_r15.py        # another layout
    REALM_ARENA_VARIANT=circ_lm10_r15_o20 python .../make_rl_env_r15.py
"""

import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 '..', '..', '..', '..')))
from realm_tools.rl_lib import optimal_paths as OP          # noqa: E402

# One copy of the segment-distance maths, the one the A* and the stopping
# rule already share. Every clearance claim in this file is measured with
# the same function the agent is later judged against; a private copy here
# would be free to drift from it and nothing would notice.
point_seg_dist = OP.point_seg_dist

HERE = os.path.dirname(os.path.abspath(__file__))

RADIUS      = 15.0
N_LANDMARKS = 10
SEED        = int(os.environ.get('REALM_ARENA_SEED', 7))

# --------------------------------------------------------------- variants
#
# FOUR arenas, two pairs. Everything outside this table is shared, so the
# two pairs differ only in how much furniture is in the room and how far
# out it reaches -- same radius, same goal, same starts, same landmarks,
# same collection density, same acceptance tests.
#
#   o10   10 obstacles, fading out at  9 m from the goal
#   o20   20 obstacles, fading out at 13 m
#
# WHY o20 HAS TO REACH FURTHER. Obstacles keep GAP = 1.6 m from each other,
# so each one needs a disjoint capsule of about 5.6 m^2 around it. Twenty
# of those is 112 m^2, and the o10 region -- the part of the disc that is
# north of y = 0, between 2 and 9 m from the goal, and a metre clear of the
# wall -- is only about 155 m^2 of admissible area. Random sequential
# packing saturates well under 40% for shapes this elongated, so twenty
# would never place there; the sampler would exhaust its budget and the
# script would exit. At 13 m the admissible area is about 290 m^2 and
# twenty fit with room to spare.
#
# OBS_FULL_D rises with it, from 3 to 5 m. Holding it at 3 would have put
# the extra ten obstacles in the same tight shell as the first ten and
# ringed the goal; the ring test would then reject layout after layout for
# a reason the gradient caused. Widening the plateau spreads the extra
# density over the approach instead of stacking it on the goal, which is
# also what "more obstacles as you get closer" should look like when there
# are twice as many.
#
# WHAT DOES NOT CHANGE: OBS_Y_MIN. No obstacle in either pair crosses
# y = 0, so the southern half of the disc -- 353 m^2, exactly half the
# arena -- is open floor in all four. That is the large open area, and it
# is a construction guarantee, not an outcome of the sampling.
VARIANTS = [
    dict(name='circ_lm10_r15_o10', n_obstacles=10, full_d=3.0, fade_d=9.0),
    dict(name='circ_lm10_r15_o20', n_obstacles=20, full_d=5.0, fade_d=13.0),
]

# Set by apply_variant() before anything is sampled. They are module
# globals rather than an argument threaded through a dozen functions
# because every function below needs one or two of them and none needs all
# four; a config object would appear in every signature and be unpacked at
# the top of every body. apply_variant is the ONLY thing that writes them.
NAME        = None
NAME_TEX    = None
N_OBSTACLES = None


def apply_variant(v):
    global NAME, NAME_TEX, N_OBSTACLES, OBS_FULL_D, OBS_FADE_D
    NAME        = v['name']
    NAME_TEX    = NAME + '_tex'
    N_OBSTACLES = v['n_obstacles']
    OBS_FULL_D  = v['full_d']
    OBS_FADE_D  = v['fade_d']

# Matching vpce/make_envs.py and make_rl_env.py, so an arena from any of the
# three is built to the same physical conventions.
PANEL       = 0.75      # fixed physical cue size, m
WALL_H      = 0.5
WALL_THICK  = 0.5       # circular wall
SUBDIV      = 160       # 128 at r = 10; kept at ~0.6 m per facet at r = 15
HALF_THICK  = 0.015     # half a panel's own thickness
MARGIN      = 0.2       # collection keep-out from the perimeter wall, m

# Obstacles. Thin and wall-height, so they occlude and read on the lidar
# exactly as the perimeter does -- the lidar sits 0.185 m off the floor and
# the camera at 0.188 m, both well under 0.5 m.
OBS_H       = 0.5
OBS_W       = 0.1       # see make_rl_env.py: at the PROTO's 0.012 m default
                        # an obstacle is invisible to the camera edge-on
OBS_HALF    = OBS_W / 2
OBS_LEN     = (1.5, 3.0)    # segment length range, m
OBS_MARGIN  = 0.3           # collection keep-out from an obstacle, m

GOAL        = (0.0, 7.5)    # due north, half way out
GOAL_R      = 0.8           # hambot.check_at_goal: distance_to_goal < 0.8

# ---------------------------------------------------- the density gradient
#
# Obstacle centres are sampled uniformly over the admissible region and then
# kept with probability w(d), d being the distance from the centre to the
# GOAL. Rejection on a uniform sample is what makes the accepted density
# proportional to w per unit AREA; sampling (d, phi) directly from w would
# make it proportional to w/d and pile everything onto the goal.
OBS_FULL_D  = None      # within this of the goal, full weight   (variant)
OBS_FADE_D  = None      # beyond this, none at all -- a hard cap  (variant)
OBS_POWER   = 1.0       # 1.0 is a linear ramp between the two

# The southern half is empty BY CONSTRUCTION, not by low probability. Both
# endpoints of every obstacle must sit at y >= this. The fade alone would
# not do it: a segment centred at d = 9 due south of the goal is centred at
# y = -1.5 and would put a tip at y = -3.
OBS_Y_MIN   = 0.0

# Free space the agent needs. get_possible_actions refuses an action unless
# the 45-degree sector ahead is clear to action_length + 0.25 = 0.75 m, so
# 0.8 m is the honest width of a corridor it will actually use.
CLEAR       = 0.8
GAP         = 2 * CLEAR     # minimum separation between two obstacles
WALL_GAP    = 1.0           # minimum gap between an obstacle tip and the wall
START_KEEP  = 1.2           # obstacle keep-out around a start, m
GOAL_KEEP   = 2.0           # obstacle keep-out around the goal, m

# The goal must stay approachable from most directions, not just one. See
# the module docstring: a density gradient centred on the goal can ring it.
RING_R      = GOAL_KEEP + 0.5   # radius of the ring that is sampled
RING_N      = 36                # bearings sampled on it
RING_OPEN   = 0.60              # fraction that must be in the free component

RES         = 0.05          # flood-fill resolution, m

# ---------------------------------------------------------------- starts
#
# Bearings FROM THE GOAL, outward. Their back-bearings -- the start-to-goal
# bearings the agent would have to fly -- are 157.5, 112.5, 67.5 and 22.5
# degrees, every one of them exactly 22.5 off an action ray.
START_RAY   = np.radians([-22.5, -67.5, -112.5, -157.5])
START_DIST  = [12.0, 17.0, 19.5, 14.0]      # along the ray, m
START_LABEL = ['east', 'south-east', 'south-west', 'west']

COLORS = [(1.00, 0.00, 0.00), (0.00, 1.00, 0.00), (0.00, 0.00, 1.00),
          (1.00, 1.00, 0.00), (0.00, 1.00, 1.00), (1.00, 0.50, 0.00),
          (0.50, 0.00, 0.50), (0.00, 0.50, 0.50), (1.00, 0.00, 1.00),
          (0.50, 1.00, 0.00)]

TEX_DIR = '../protos/world_objects/textures/wall_textures/'
CAUTION = TEX_DIR + 'caution_tape.jpg'

# Obstacle k gets OBS_TEXTURES[k] in the _tex arena. Ten obstacles, ten
# textures, caution tape among them so the pair shares one member and the
# uniform arena is not a texture the varied arena never shows. The
# `plot` colour is this texture's dominant hue, used only in the figure.
# Obstacle k gets OBS_TEXTURES[k]. The o10 pair uses the first ten, the o20
# pair all twenty, so an obstacle at a given rank wears the same texture in
# both -- the two pairs are then comparable obstacle by obstacle and not
# just in aggregate. ORDER MUST MATCH make_wall_textures.TEXTURES, with
# caution tape first: that file's own comment says to append rather than
# insert, for the same reason.
OBS_TEXTURES = [
    ('caution_tape.jpg',        '#e8b100', 'yellow · diagonal'),
    ('brick_red.png',           '#a8402f', 'red · running bond'),
    ('orange_chevron.png',      '#ef7a1a', 'orange · chevron'),
    ('lime_diamond.png',        '#b5d92b', 'lime · diamond lattice'),
    ('green_check.png',         '#1f7a3d', 'green · checkerboard'),
    ('teal_grid.png',           '#17838c', 'teal · thin grid'),
    ('blue_stripe.png',         '#1b49a8', 'blue · vertical bands'),
    ('violet_dot.png',          '#6a3bbf', 'violet · polka dots'),
    ('magenta_herringbone.png', '#c2158c', 'magenta · herringbone'),
    ('grey_corrugated.png',     '#7d8285', 'grey · corrugation'),
    ('navy_wave.png',           '#101c42', 'navy · waves'),
    ('crimson_scale.png',       '#6e1024', 'crimson · fish scale'),
    ('amber_basket.png',        '#e0a022', 'amber · basketweave'),
    ('mint_pinstripe.png',      '#8fc4ab', 'mint · pinstripe'),
    ('slate_triangle.png',      '#20364a', 'slate · triangles'),
    ('rust_concentric.png',     '#a3501a', 'rust · concentric rings'),
    ('olive_arrow.png',         '#6b7016', 'olive · arrows'),
    ('plum_vzigzag.png',        '#4a1245', 'plum · vertical zigzag'),
    ('ice_speckle.png',         '#9dc2d4', 'ice · speckle'),
    ('charcoal_bar.png',        '#1c1f22', 'charcoal · bars'),
]

# --------------------------------------------------------- sampling density
#
# The r = 10 arena's grid came out at 0.09372 m -- 30,162 positions over the
# 264.8 m^2 its obstacles left free, 113.9 positions per m^2. These arenas
# use THE SAME SPACING, so the floor is covered at the same density and a
# per-area statistic from here sits directly beside one from there.
#
# THE COUNT STILL RISES, because the floor did. At r = 15 the obstacles
# leave 651-670 m^2 free against the r = 10 arena's 264.8, so an equal
# density is ~74,000-76,000 positions, about 2.53x as many. There is no
# setting that holds both density and count across arenas of different
# size; one of them has to move, and the choice is which comparison stays
# clean.
#
# Density is the one that was chosen. Every arena under `vpce/` and the
# r = 10 arena here carry ~30,100 positions REGARDLESS of area,
# deliberately, so that field count could not scale with area whether or
# not the model did anything (see collect_data.py). That convention still
# does not hold here -- it cannot, at a fixed density -- so a raw field
# COUNT from these arenas is not comparable with one from those. A field
# count per square metre is.
#
# This was briefly 1.5x the r = 10 density (spacing 0.0765 m, ~114,000
# positions). It was reverted on 2026-12-02: 1.5x density over 2.53x the
# floor is 3.8x the rows, which put the collection at 8.8 GB an arena and
# the agglomeration's N x N working set at 129 GB, past what a 128 GB node
# can hold. Equal density is 5.9 GB and 66 GB. If a denser grid is ever
# wanted, raise DENSITY_X and re-read those two numbers first -- both go
# as N^2 in the fit.
REF_SPACING = 0.09372
DENSITY_X   = 1.0
SPACING     = REF_SPACING / np.sqrt(DENSITY_X)


def fmt(v, prec):
    """Leading-space alignment, matching the existing world files."""
    s = f'{v:.{prec}f}'
    if s.startswith('-') and float(s) == 0.0:
        s = s[1:]
    return s if s.startswith('-') else ' ' + s


def landmark_angles(n):
    """Bearings anchored at 90 degrees, so no panel sits on a camera seam.

    The robot captures at headings 0, 45 ... 315 with a 45-degree camera, so
    the views partition the circle at 22.5 + 45k. Ten panels at 36-degree
    spacing cannot all sit mid-view the way eight can: four of them land 4.5
    degrees from a seam. At r = 15 a 0.75 m panel seen from the far side
    subtends 2.9 degrees, so 1.43 either side of centre and the margin to a
    seam is 3.07 degrees -- tighter than the 22.5 eight panels would enjoy,
    but wider than the same ten panels had at r = 10.
    """
    return (np.pi / 2.0) + np.arange(n) * (2.0 * np.pi / n)


def wall_mount_radius(radius, width=PANEL):
    """Centre radius that puts a panel's outer corners on the wall's face."""
    return float(np.sqrt(radius ** 2 - (width / 2) ** 2) - HALF_THICK)


def starts():
    """The four episode starts, as (x, y, theta) facing the goal."""
    out = []
    for ray, d in zip(START_RAY, START_DIST):
        x = GOAL[0] + d * np.cos(ray)
        y = GOAL[1] + d * np.sin(ray)
        out.append((float(x), float(y), float(ray + np.pi)))
    return out


# ------------------------------------------------------------- geometry

def seg_seg_dist(s1, s2, n=41):
    """Distance between two segments, by sampling one against the other."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    p1 = s1[0:2] + t * (s1[2:4] - s1[0:2])
    p2 = s2[0:2] + t * (s2[2:4] - s2[0:2])
    d1 = point_seg_dist(p1[:, 0], p1[:, 1], s2[None, :]).min()
    d2 = point_seg_dist(p2[:, 0], p2[:, 1], s1[None, :]).min()
    return float(min(d1, d2))


def density(d):
    """w(d): obstacle weight at distance d from the goal, in [0, 1]."""
    t = (OBS_FADE_D - np.asarray(d, dtype=float)) / (OBS_FADE_D - OBS_FULL_D)
    return np.clip(t, 0.0, 1.0) ** OBS_POWER


def sample_obstacles(rng, start_xy):
    """One candidate layout. Returns (N_OBSTACLES, 4) of x1,y1,x2,y2."""
    segs = []
    guard = 0
    while len(segs) < N_OBSTACLES:
        guard += 1
        # Per obstacle, not per layout: the last one placed is by far the
        # hardest, and a fixed budget that is generous at ten is tight at
        # twenty for no reason anyone would guess from the failure.
        if guard > 6000 * N_OBSTACLES:
            return None
        length = rng.uniform(*OBS_LEN)
        ang = rng.uniform(0.0, np.pi)
        # Centre uniform over the disc of radius OBS_FADE_D about the GOAL,
        # then kept with probability w(d). Uniform-then-reject is what makes
        # the accepted density proportional to w per unit area.
        rad = OBS_FADE_D * np.sqrt(rng.uniform(0.0, 1.0))
        phi = rng.uniform(0.0, 2 * np.pi)
        if rng.uniform(0.0, 1.0) > density(rad):
            continue
        cx, cy = GOAL[0] + rad * np.cos(phi), GOAL[1] + rad * np.sin(phi)
        dx, dy = (length / 2) * np.cos(ang), (length / 2) * np.sin(ang)
        cand = np.array([cx - dx, cy - dy, cx + dx, cy + dy])

        # The southern half stays empty, both tips included.
        if min(cand[1], cand[3]) < OBS_Y_MIN:
            continue
        # Inside the wall, with a passable gap left at each tip.
        if max(np.hypot(cand[0], cand[1]),
               np.hypot(cand[2], cand[3])) > RADIUS - WALL_GAP - OBS_HALF:
            continue
        # Clear of the goal, so it stays approachable from several bearings.
        if point_seg_dist(np.array([GOAL[0]]), np.array([GOAL[1]]),
                          cand[None, :])[0, 0] < GOAL_KEEP + OBS_HALF:
            continue
        # Clear of every start, so no episode begins wedged against one.
        sx = np.array([s[0] for s in start_xy])
        sy = np.array([s[1] for s in start_xy])
        if point_seg_dist(sx, sy, cand[None, :]).min() < START_KEEP + OBS_HALF:
            continue
        # Clear of each other, so no pair forms a gap too narrow to use.
        if any(seg_seg_dist(cand, s) < GAP + OBS_W for s in segs):
            continue
        segs.append(cand)
    return np.array(segs)


def occupancy(segs):
    """Free-space mask at RES, with obstacles and the wall inflated by CLEAR.

    Returns (free, xs, ys). `free` is True where the robot's centre can be
    with CLEAR metres to every obstacle and to the wall.
    """
    n = int(np.ceil(2 * RADIUS / RES)) + 1
    xs = np.linspace(-RADIUS, RADIUS, n)
    ys = np.linspace(-RADIUS, RADIUS, n)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    inside = np.hypot(X, Y) <= RADIUS - CLEAR
    d = point_seg_dist(X, Y, segs).min(axis=1).reshape(X.shape)
    return inside & (d >= CLEAR + OBS_HALF), xs, ys


def flood(free, seed_ij):
    """8-connected component of `free` containing seed_ij."""
    seen = np.zeros_like(free, dtype=bool)
    if not free[seed_ij]:
        return seen
    q = deque([seed_ij])
    seen[seed_ij] = True
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
            (0, 1), (1, -1), (1, 0), (1, 1)]
    ni, nj = free.shape
    while q:
        i, j = q.popleft()
        for di, dj in nbrs:
            a, b = i + di, j + dj
            if 0 <= a < ni and 0 <= b < nj and free[a, b] and not seen[a, b]:
                seen[a, b] = True
                q.append((a, b))
    return seen


def cell(xs, ys, x, y):
    return int(np.argmin(np.abs(xs - x))), int(np.argmin(np.abs(ys - y)))


def ring_open(comp, xs, ys):
    """Fraction of the goal's approach ring that is in the free component."""
    a = np.arange(RING_N) * (2 * np.pi / RING_N)
    hits = 0
    for th in a:
        x = GOAL[0] + RING_R * np.cos(th)
        y = GOAL[1] + RING_R * np.sin(th)
        if np.hypot(x, y) > RADIUS - CLEAR:
            continue                      # outside the arena, not a blockage
        hits += bool(comp[cell(xs, ys, x, y)])
    return hits / RING_N


def check_layout(segs, start_xy):
    """Goal and every start in one component, and the goal not ringed in."""
    free, xs, ys = occupancy(segs)
    gi = cell(xs, ys, *GOAL)
    if not free[gi]:
        return None
    comp = flood(free, gi)
    for (x, y, _th) in start_xy:
        si = cell(xs, ys, x, y)
        if not comp[si]:
            return None
    open_frac = ring_open(comp, xs, ys)
    if open_frac < RING_OPEN:
        return None
    return free, comp, xs, ys, open_frac


def straight_blocked(x, y, segs):
    """Does the straight line from (x, y) to the goal pass an obstacle?"""
    t = np.linspace(0.0, 1.0, 400)
    px = x + t * (GOAL[0] - x)
    py = y + t * (GOAL[1] - y)
    return bool(point_seg_dist(px, py, segs).min() < CLEAR + OBS_HALF)


# ----------------------------------------------------------------- output

def write_xml(segs, start_xy, path, textures, varied):
    # Wrapped into [0, 360). landmark_angles counts up from 90 deg and
    # runs past a full turn, so the raw values end '378.0, 414.0' and
    # read like a mistake in a comment meant to be checked by eye.
    a_deg = np.round(np.degrees(landmark_angles(N_LANDMARKS)) % 360.0,
                     1).tolist()
    cover = 100 * N_LANDMARKS * PANEL / (2 * np.pi * RADIUS)
    which = ('one distinct texture per obstacle'
             if varied else 'caution tape on every obstacle')
    lines = [
        '<?xml version="1.0" encoding="us-ascii"?>\n\n',
        f'<!-- Circular arena, radius {RADIUS:g} m, area {np.pi*RADIUS**2:.2f} m^2, '
        f'with {N_LANDMARKS} landmarks of {PANEL} m\n'
        f'     and {N_OBSTACLES} internal obstacles: {which}.\n\n'
        f'     Generated by make_rl_env_r15.py at seed {SEED}, together with\n'
        f'     its sibling arena, which carries THE SAME GEOMETRY under the\n'
        f'     other texture scheme. DO NOT EDIT BY HAND: the layout was\n'
        f'     accepted only after a flood fill proved the goal reachable\n'
        f'     from all four starts through free space {CLEAR} m wide and A*\n'
        f'     found a route over the agent\'s own action set, and moving a\n'
        f'     segment by hand voids that proof and desynchronises the pair.\n\n'
        f'     The goal is at ({GOAL[0]:g}, {GOAL[1]:g}), not the centre. No obstacle\n'
        f'     crosses y = {OBS_Y_MIN:g}, so the southern half of the disc is open\n'
        f'     floor; obstacle density then rises toward the goal, at full\n'
        f'     weight within {OBS_FULL_D:g} m of it and fading to nothing at {OBS_FADE_D:g} m.\n\n'
        f'     XML `radius` is the inner walkable radius; the wall material\n'
        f'     extends outward by `thickness`. Panels sit flush on the inner\n'
        f'     face. Interlandmark spacing along the wall is '
        f'{2*np.pi*RADIUS/N_LANDMARKS:.2f} m; the panels\n'
        f'     cover {cover:.1f}% of the circumference. Landmark bearings are\n'
        f'     anchored at 90 deg: {a_deg} -->\n\n',
        '<world>\n',
        f'\t<circular_wall radius="{RADIUS:g}" height="{WALL_H}" '
        f'thickness="{WALL_THICK}" subdivision="{SUBDIV}"/>\n\n',
    ]
    r_mount = wall_mount_radius(RADIUS)
    for k, a in enumerate(landmark_angles(N_LANDMARKS)):
        x, y, th = r_mount * np.cos(a), r_mount * np.sin(a), a - np.pi
        r, g, b = COLORS[k % len(COLORS)]
        lines.append(
            f'    <landmark type="panel" x="{fmt(x,4)}" y="{fmt(y,4)}" '
            f'theta="{fmt(th,4)}" height="{PANEL}" width="{PANEL}"\n'
            f'              texture="../protos/world_objects/textures/flags/flag_{k}.png"\n'
            f'              red="{r:.2f}" green="{g:.2f}" blue="{b:.2f}"/>\n')

    if varied:
        note = (f'\n    <!-- {N_OBSTACLES} obstacles, {OBS_LEN[0]}-{OBS_LEN[1]} m segments at random\n'
                f'         orientations. EACH WEARS ITS OWN TEXTURE, so an obstacle is a\n'
                f'         cue in its own right and the arena holds ten more landmarks\n'
                f'         than its sibling does. The geometry is identical to\n'
                f'         {NAME}.xml to the fourth decimal; the texture attribute is\n'
                f'         the only difference between the two files. -->\n')
    else:
        note = (f'\n    <!-- {N_OBSTACLES} obstacles, {OBS_LEN[0]}-{OBS_LEN[1]} m segments at random\n'
                f'         orientations, centres sampled under a density that rises\n'
                f'         toward the goal. Every pair is at least {GAP} m apart and every\n'
                f'         tip at least {WALL_GAP} m from the wall, so no two of them form a\n'
                f'         gap narrower than the {CLEAR} m the action mask needs to enter\n'
                f'         it. ALL TEN ARE CAUTION TAPE: they are one kind of thing,\n'
                f'         distinguishable from the flat black perimeter but not from\n'
                f'         each other. {NAME_TEX}.xml is this same layout with ten\n'
                f'         different textures instead. -->\n')
    lines.append(note)
    for s, tex in zip(segs, textures):
        lines.append(
            f'    <wall x1="{fmt(s[0],4)}" y1="{fmt(s[1],4)}" '
            f'x2="{fmt(s[2],4)}" y2="{fmt(s[3],4)}"\n'
            f'          height="{OBS_H}" width="{OBS_W}"\n'
            f'          texture="{tex}"/>\n')

    lines.append(
        '\n    <!-- Four starts, east / south-east / south-west / west of the goal,\n'
        '         at 12, 17, 19.5 and 14 m from it so they differ in difficulty as\n'
        '         well as in bearing. They sit on rays leaving the GOAL at -22.5,\n'
        '         -67.5, -112.5 and -157.5 degrees, which makes every start-to-goal\n'
        '         bearing exactly 22.5 degrees off an action ray: the action set is\n'
        '         allocentric, so a start at a multiple of 45 degrees is solvable by\n'
        '         repeating one action and puts a success floor under every\n'
        '         condition. theta is cosmetic, since the VPCE observation spans all\n'
        '         eight headings; it faces the goal to read better in the path\n'
        '         plots. -->\n'
        '    <train_start_positions>\n')
    for (x, y, th), ray, d, lab in zip(start_xy, np.degrees(START_RAY),
                                       START_DIST, START_LABEL):
        bear = (np.degrees(np.arctan2(GOAL[1] - y, GOAL[0] - x))) % 360.0
        lines.append(f'        <pos x="{fmt(x,4)}" y="{fmt(y,4)}" '
                     f'theta="{fmt(th,4)}"/>   '
                     f'<!-- {lab:<10s} d = {d:4.1f} m, bearing to goal '
                     f'{bear:5.1f} deg -->\n')
    lines.append('    </train_start_positions>\n\n'
                 '    <test_start_positions>\n'
                 f'        <pos x="{GOAL[0]:.1f}" y="{GOAL[1]:.1f}" theta="0.0"/>\n'
                 '    </test_start_positions>\n\n'
                 f'    <goal id="0" x="{GOAL[0]:.1f}" y="{GOAL[1]:.1f}"/>\n'
                 '</world>\n')
    text = ''.join(lines)
    # `--` is illegal inside an XML comment, and every one of these files is
    # mostly comment. ElementTree rejects the whole file for it, pointing at a
    # line number rather than at the dashes, so check it here where the
    # message can say what is actually wrong.
    for n, line in enumerate(text.splitlines(), start=1):
        body = line.split('-->')[0]
        if '--' in body.replace('<!--', ''):
            raise ValueError(f'line {n} has a double hyphen inside an XML '
                             f'comment, which no parser will accept:\n  {line}')
    with open(path, 'w') as f:
        f.write(text)


def write_positions(segs, path):
    """Collection grid at SPACING over the free floor.

    Unlike make_rl_env.py this solves for a SPACING, not for a count: the
    spec is 1.5x the r = 10 arena's samples per square metre, and the count
    is whatever that comes to over this arena's free area.
    """
    usable = RADIUS - MARGIN
    probe = np.linspace(-usable, usable, 901)
    PX, PY = np.meshgrid(probe, probe, indexing='ij')
    ok = np.hypot(PX, PY) <= usable
    ok &= (point_seg_dist(PX, PY, segs).min(axis=1).reshape(PX.shape)
           >= OBS_MARGIN + OBS_HALF)
    cell_area = (probe[1] - probe[0]) ** 2
    free_area = float(ok.sum() * cell_area)

    n = int(np.floor(usable / SPACING + 1e-9))
    ax = np.round(np.arange(-n, n + 1) * SPACING, 5)
    X, Y = np.meshgrid(ax, ax, indexing='ij')
    keep = np.hypot(X, Y) <= usable + 1e-9
    keep &= (point_seg_dist(X, Y, segs).min(axis=1).reshape(X.shape)
             >= OBS_MARGIN + OBS_HALF)
    xs, ys = X[keep], Y[keep]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write('x,y,theta\n')
        for x, y in zip(xs, ys):
            f.write(f'{x:g},{y:g},0.0\n')
    return (xs, ys), free_area


# --------------------------------------------------------------------- A*
#
# The search itself lives in realm_tools/rl_lib/optimal_paths.py, because
# the training job needs the same numbers: the extra-step ratio it stops on
# is measured against exactly this optimum, over exactly this action set.
ACTION_LENGTH  = OP.ACTION_LENGTH
ROBOT_BUFFER   = OP.ROBOT_BUFFER
SWEEP_STEP     = OP.SWEEP_STEP


def route_clearance(path, segs):
    """Smallest distance from the robot's centre to a surface, on a route."""
    worst = np.inf
    for a, b in zip(path, path[1:]):
        n = max(2, int(np.ceil(ACTION_LENGTH / SWEEP_STEP)) + 1)
        t = np.linspace(0.0, 1.0, n)
        px = a[0] + t * (b[0] - a[0])
        py = a[1] + t * (b[1] - a[1])
        worst = min(worst,
                    float(point_seg_dist(px, py, segs).min()) - OBS_HALF,
                    float(RADIUS - np.hypot(px, py).max()))
    return worst


# -------------------------------------------------------------- the figure

def _draw_arena(ax, segs, start_xy, varied, faint=False):
    """Walls, obstacles, landmarks, goal, starts. Nothing else."""
    from matplotlib.patches import Circle
    alpha = 0.3 if faint else 1.0

    # The density gradient, as the two radii that define it, plus the line
    # the obstacles are not allowed to cross.
    for r, ls in ((OBS_FULL_D, '-'), (OBS_FADE_D, '--')):
        ax.add_patch(Circle(GOAL, r, fill=False, lw=0.8, ls=ls,
                            color='0.72', alpha=alpha * 0.9, zorder=1))
    ax.plot([-RADIUS, RADIUS], [OBS_Y_MIN, OBS_Y_MIN], lw=0.8, ls=':',
            color='0.72', alpha=alpha * 0.9, zorder=1)

    ax.add_patch(Circle((0, 0), RADIUS, fill=False, lw=2.5, color='0.15',
                        alpha=alpha, zorder=2))

    for k, sg in enumerate(segs):
        col = OBS_TEXTURES[k][1] if varied else '#e8b100'
        ax.plot([sg[0], sg[2]], [sg[1], sg[3]], lw=5.0, color=col,
                solid_capstyle='round', alpha=alpha, zorder=3)
        if not varied:
            ax.plot([sg[0], sg[2]], [sg[1], sg[3]], lw=5.0, color='0.1',
                    solid_capstyle='butt', alpha=alpha, zorder=4,
                    dashes=(0.9, 1.1))

    r_mount = wall_mount_radius(RADIUS)
    for k, a in enumerate(landmark_angles(N_LANDMARKS)):
        x, y = r_mount * np.cos(a), r_mount * np.sin(a)
        tx, ty = -np.sin(a), np.cos(a)
        ax.plot([x - PANEL / 2 * tx, x + PANEL / 2 * tx],
                [y - PANEL / 2 * ty, y + PANEL / 2 * ty],
                lw=6, color=COLORS[k], solid_capstyle='butt',
                alpha=alpha, zorder=5)
        ax.text(16.0 * np.cos(a), 16.0 * np.sin(a), str(k), fontsize=8,
                ha='center', va='center', color='0.4', alpha=alpha)

    ax.add_patch(Circle(GOAL, GOAL_R, fill=False, lw=1.0, ls='--',
                        color='crimson', alpha=alpha, zorder=6))
    ax.plot(*GOAL, 'o', ms=11, color='crimson', alpha=alpha, zorder=7)
    for i, ((x, y, _th), lab) in enumerate(zip(start_xy, START_LABEL), start=1):
        ax.plot(x, y, 'o', ms=11, color='darkgreen', alpha=alpha, zorder=7)
        ax.annotate(f'{i}  {lab}', (x, y), textcoords='offset points',
                    xytext=(11, 8), fontsize=10, fontweight='bold',
                    color='darkgreen', alpha=alpha)

    ax.set_aspect('equal')
    ax.set_xlim(-RADIUS - 2.0, RADIUS + 2.0)
    ax.set_ylim(-RADIUS - 2.0, RADIUS + 2.0)
    ax.set_xticks(range(-15, 16, 5))
    ax.set_yticks(range(-15, 16, 5))
    ax.set_xlabel('x (m)')


def plot(segs, start_xy, paths, path_png, varied):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 8.0))

    _draw_arena(ax1, segs, start_xy, varied)
    name = NAME_TEX if varied else NAME
    ax1.set_title(f'{name}   (r = {RADIUS:g} m, goal at '
                  f'{GOAL[0]:g}, {GOAL[1]:g})', fontsize=12)
    ax1.set_ylabel('y (m)')
    if varied:
        handles = [Line2D([], [], color=OBS_TEXTURES[k][1], lw=5,
                          label=f'{k}  {OBS_TEXTURES[k][2]}')
                   for k in range(len(segs))]
        # Two columns past ten, or the legend grows taller than the arena
        # and covers the south-west start.
        ax1.legend(handles=handles, loc='lower left', fontsize=7.0,
                   framealpha=0.92, title='obstacle textures',
                   title_fontsize=8, ncol=1 if len(segs) <= 10 else 2,
                   columnspacing=1.0, handlelength=1.6)
    else:
        ax1.legend(handles=[
            Line2D([], [], color='0.72', ls='-', lw=0.8,
                   label=f'full obstacle density, {OBS_FULL_D:g} m'),
            Line2D([], [], color='0.72', ls='--', lw=0.8,
                   label=f'density reaches zero, {OBS_FADE_D:g} m'),
            Line2D([], [], color='0.72', ls=':', lw=0.8,
                   label=f'no obstacle below y = {OBS_Y_MIN:g}')],
            loc='lower left', fontsize=8, framealpha=0.92)

    _draw_arena(ax2, segs, start_xy, varied, faint=True)
    route = ['#1f77b4', '#d62728', '#7b3fa0', '#0d7d5a']
    for i, path in enumerate(paths):
        if path is None:
            continue
        px = [p[0] for p in path]
        py = [p[1] for p in path]
        ax2.plot(px, py, '-', lw=2.0, color=route[i % len(route)], zorder=9,
                 label=f'start {i + 1} ({START_LABEL[i]}): {len(path) - 1} '
                       f'actions, {(len(path) - 1) * ACTION_LENGTH:.1f} m')
        ax2.plot(px, py, 'o', ms=2.6, color=route[i % len(route)], zorder=10)
    ax2.legend(loc='lower left', fontsize=8.5, framealpha=0.92)
    ax2.set_title('Shortest path estimated by A*', fontsize=12)

    fig.tight_layout()
    fig.savefig(path_png, dpi=140)
    plt.close(fig)


def build(v):
    """Sample, check and write one variant's pair of arenas."""
    apply_variant(v)
    start_xy = starts()
    # A fresh stream per variant, seeded the same way. Sharing one stream
    # across variants would make the o20 layout depend on how many
    # candidates the o10 sampler happened to reject, so adding a variant,
    # or reordering the table, would silently change an arena that already
    # has a dataset behind it.
    rng = np.random.default_rng(SEED)
    for attempt in range(1, 501):
        segs = sample_obstacles(rng, start_xy)
        if segs is None:
            continue
        got = check_layout(segs, start_xy)
        if got is None:
            continue
        free, comp, xs, ys, open_frac = got
        # The flood fill says a corridor exists; A* over the real action set
        # says the agent can actually take it. The mask refuses a direction
        # on a whole 45-degree sector, so a passage wide enough to stand in
        # is not always one the agent will enter. A layout that survives the
        # fill but not the search is rejected like any other.
        blocked, _bxs, _bys = OP.blocked_field(segs, OBS_HALF, RADIUS)
        paths = [OP.astar(p[:2], blocked, segs, OBS_HALF, RADIUS,
                          GOAL, GOAL_R) for p in start_xy]
        if all(p is not None for p in paths):
            break
        print(f'  attempt {attempt}: flood fill passed but A* found no route '
              f'from {sum(p is None for p in paths)} start(s); resampling')
    else:
        raise SystemExit(
            f'{NAME}: no layout passed the reachability check in 500 '
            f'attempts. {N_OBSTACLES} obstacles may not fit between '
            f'{GOAL_KEEP} and {OBS_FADE_D} m of the goal at a {GAP} m '
            f'separation -- raise fade_d for this variant, or lower its '
            f'obstacle count.')

    # Obstacles are written in order of distance from the goal, nearest
    # first. In the varied arena that makes the texture an obstacle wears a
    # function of how close to the goal it is, which is reproducible and
    # readable off the figure, rather than an accident of sampling order.
    order = np.argsort([point_seg_dist(np.array([GOAL[0]]),
                                       np.array([GOAL[1]]),
                                       s[None, :])[0, 0] for s in segs])
    segs = segs[order]
    blocked, _bxs, _bys = OP.blocked_field(segs, OBS_HALF, RADIUS)
    paths = [OP.astar(p[:2], blocked, segs, OBS_HALF, RADIUS,
                      GOAL, GOAL_R) for p in start_xy]

    uniform_tex = [CAUTION] * N_OBSTACLES
    varied_tex = [TEX_DIR + t[0] for t in OBS_TEXTURES[:N_OBSTACLES]]

    outputs = []
    for nm, tex, varied in ((NAME, uniform_tex, False),
                            (NAME_TEX, varied_tex, True)):
        xml_path = os.path.join(HERE, nm + '.xml')
        csv_path = os.path.join(HERE, 'positions', nm + '_positions.csv')
        png_path = os.path.join(HERE, nm + '.png')
        write_xml(segs, start_xy, xml_path, tex, varied)
        grid_xy, free_area = write_positions(segs, csv_path)
        plot(segs, start_xy, paths, png_path, varied)
        outputs += [xml_path, csv_path, png_path]
    npts = len(grid_xy[0])

    gap = min(seg_seg_dist(segs[i], segs[j])
              for i in range(len(segs)) for j in range(i + 1, len(segs)))
    reach = 100.0 * comp.sum() / max(1, free.sum())
    mean_len = float(np.mean(np.hypot(segs[:, 2] - segs[:, 0],
                                      segs[:, 3] - segs[:, 1])))
    d_goal = np.array([point_seg_dist(np.array([GOAL[0]]),
                                      np.array([GOAL[1]]),
                                      s[None, :])[0, 0] for s in segs])
    cx = (segs[:, 0] + segs[:, 2]) / 2
    cy = (segs[:, 1] + segs[:, 3]) / 2
    south = int((cy < 0).sum())

    print(f'{NAME} / {NAME_TEX}  seed {SEED}, accepted on attempt {attempt}')
    print(f'  obstacles      : {len(segs)}, {mean_len:.2f} m mean length, '
          f'{south} in the southern half')
    print(f'  distance to goal: '
          + ', '.join(f'{d:.1f}' for d in np.sort(d_goal)) + ' m')
    print(f'    within {OBS_FULL_D:g} m of the goal : '
          f'{int((d_goal <= OBS_FULL_D).sum())}')
    print(f'    {OBS_FULL_D:g} to {OBS_FADE_D:g} m              : '
          f'{int(((d_goal > OBS_FULL_D) & (d_goal <= OBS_FADE_D)).sum())}')
    print(f'  closest pair   : {gap:.2f} m  (need {GAP:.2f})')
    print(f'  goal ring      : {100*open_frac:.0f}% of {RING_N} bearings at '
          f'{RING_R:g} m are open  (need {100*RING_OPEN:.0f}%)')
    print(f'  free space     : {free_area:.1f} m^2 of {np.pi*RADIUS**2:.1f}')
    print(f'  reachable      : {reach:.1f}% of the {CLEAR} m free space '
          f'is connected to the goal')
    print(f'  positions      : {npts:,} at {SPACING:.5f} m spacing = '
          f'{1/SPACING**2:.1f} per m^2, {DENSITY_X:g}x the r = 10 arena\'s '
          f'{1/REF_SPACING**2:.1f}')
    print(f'  {"start":<28s} {"direct":>7s} {"A* actions":>11s} '
          f'{"A* walked":>10s} {"detour":>7s}  straight line')
    for i, ((x, y, _t), path, lab) in enumerate(
            zip(start_xy, paths, START_LABEL), start=1):
        d = float(np.hypot(x - GOAL[0], y - GOAL[1]))
        steps = len(path) - 1
        walked = steps * ACTION_LENGTH
        blocked_line = straight_blocked(x, y, segs)
        print(f'  {i} {lab:<11s} ({x:7.3f},{y:7.3f}) {d:7.2f}m {steps:11d} '
              f'{walked:9.1f}m {walked/d:7.2f}  '
              f'{"BLOCKED" if blocked_line else "clear"}')
    worst = max(len(p) - 1 for p in paths)
    tight = min(route_clearance(p, segs) for p in paths)
    cap = int(os.environ.get('REALM_MAX_STEPS', 200))
    print(f'  longest route is {worst} actions against the '
          f'{cap}-step episode cap')
    print(f'  tightest squeeze on any route: {tight:.2f} m from the robot\'s '
          f'centre to a surface (buffer {ROBOT_BUFFER})')
    for p in outputs:
        print(f'  -> {p}')
    return outputs


def main():
    only = os.environ.get('REALM_ARENA_VARIANT', '').strip()
    todo = [v for v in VARIANTS if not only or v['name'] == only]
    if not todo:
        raise SystemExit(
            f'REALM_ARENA_VARIANT={only!r} matches none of '
            + ', '.join(v['name'] for v in VARIANTS))
    for i, v in enumerate(todo):
        if i:
            print()
        build(v)


if __name__ == '__main__':
    main()
