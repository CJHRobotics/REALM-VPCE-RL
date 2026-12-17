#!/usr/bin/env python3
"""The two sets of positions the alpha study needs rendering at.

WHY NEW POSITIONS AT ALL. Every map we have is evaluated at the same
locations the cells were fitted on. A cell's centre IS one of those feature
vectors, so of course the library answers there: the maps measure how the
encoder behaves on its training set and nothing else. Clipping is exactly
the operation that set cannot speak for -- whether a cell clears its own
bar at a place it has never seen is the question -- so the study needs
locations that are NOT in collect_data.

Two sets come out of here:

  heldout   a dense grid offset HALF A LATTICE STEP in both axes from the
            collection, so no point of it coincides with a collected one
            and every point is maximally far from the four around it. At
            the r = 10 arenas the collection spacing is 0.0937 m and the
            offset grid is the same density, which doubles the sampled
            floor without re-measuring any of it. --dense n subdivides
            further, still skipping the collection's own points.

  paths     waypoints along A* routes between opposite sides of the arena,
            planned on the robot's own action set: eight headings 45
            degrees apart, 0.5 m a step. A route is what the agent would
            actually walk, so the activity along one says what the policy
            would actually be handed, which a grid average cannot.

Both are written as positions CSVs for the collection controller, and the
routes also as JSON so a viewer can draw them.

    python analysis/study_positions.py --arena circ_lm10_r10_o10_tex
"""

import argparse
import csv
import heapq
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from realm_tools.simulation_lib.arena_paths import arena_xml   # noqa: E402

STEP_M = 0.5                       # MyRobot.action_length
HEADINGS = [math.radians(a) for a in range(0, 360, 45)]   # action_set order


def arena_geometry(arena):
    path = arena_xml(arena, REPO)
    if not os.path.isabs(path):
        path = os.path.join(REPO, path)
    root = ET.parse(path).getroot()
    cw = root.find('circular_wall')
    R = float(cw.get('radius')) if cw is not None else 10.0
    segs = [(float(w.get('x1')), float(w.get('y1')),
             float(w.get('x2')), float(w.get('y2')))
            for w in root.findall('wall')]
    return R, segs, root


def seg_dist(px, py, s):
    x1, y1, x2, y2 = s
    vx, vy = x2 - x1, y2 - y1
    L = vx * vx + vy * vy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - x1) * vx
                                              + (py - y1) * vy) / L))
    return math.hypot(px - (x1 + t * vx), py - (y1 + t * vy))


def free(x, y, R, segs, wall_margin, clearance):
    """Somewhere the robot could stand: inside the wall, clear of obstacles."""
    if x * x + y * y > (R - wall_margin) ** 2:
        return False
    return all(seg_dist(x, y, s) >= clearance for s in segs)


def segment_free(x0, y0, x1, y1, R, segs, wall_margin, clearance, n=6):
    """The whole 0.5 m step, not just where it lands.

    A step that ends in free space can still pass through an obstacle --
    0.5 m is five times the lattice spacing and longer than some gaps
    between segments -- so the move is only legal if every point along it
    is. Six samples at this step length puts a check every 10 cm, finer
    than the clearance it is testing against.
    """
    for i in range(n + 1):
        t = i / n
        if not free(x0 + t * (x1 - x0), y0 + t * (y1 - y0),
                    R, segs, wall_margin, clearance):
            return False
    return True


def astar(start, goal, R, segs, wall_margin, clearance, step=STEP_M):
    """A route on the robot's own action set, or None.

    The search lattice is the step itself: from any node the eight
    successors are one `step` at the eight action headings, so a route is a
    sequence of actions the agent can take rather than a line it would have
    to approximate. Nodes are snapped to a grid a tenth of the step so the
    frontier stays finite.
    """
    q = round(step / 10, 4)
    key = lambda p: (round(p[0] / q), round(p[1] / q))          # noqa: E731
    h = lambda p: math.dist(p, goal)                            # noqa: E731
    open_q = [(h(start), 0.0, start, None)]
    came, best = {}, {key(start): 0.0}
    while open_q:
        _f, g, cur, parent = heapq.heappop(open_q)
        k = key(cur)
        if k in came:
            continue
        came[k] = (cur, parent)
        if math.dist(cur, goal) <= step:
            out, node = [goal], k
            while node is not None:
                p, node = came[node]
                out.append(p)
            return out[::-1]
        for th in HEADINGS:
            nx, ny = cur[0] + step * math.cos(th), cur[1] + step * math.sin(th)
            if not segment_free(cur[0], cur[1], nx, ny, R, segs,
                                wall_margin, clearance):
                continue
            nk, ng = key((nx, ny)), g + step
            if nk in came or ng >= best.get(nk, float('inf')):
                continue
            best[nk] = ng
            heapq.heappush(open_q, (ng + h((nx, ny)), ng, (nx, ny), k))
    return None


def opposite_pairs(n, R, segs, wall_margin, clearance, ring=0.80):
    """`n` start/goal pairs on opposite sides, spread evenly in angle.

    Each pair is a diameter, so every route crosses the arena and passes
    the obstacles in the middle rather than skirting one quadrant. A pair
    whose ends are not free is nudged inwards along its own radius before
    it is given up on, because the obstacle ring reaches the wall in
    places and a fixed radius would lose those angles entirely.
    """
    out = []
    for i in range(n):
        th = math.pi * i / n
        pair = []
        for sign in (1, -1):
            for r in (ring, 0.72, 0.64, 0.56):
                x, y = sign * r * R * math.cos(th), sign * r * R * math.sin(th)
                if free(x, y, R, segs, wall_margin, clearance):
                    pair.append((round(x, 4), round(y, 4)))
                    break
        if len(pair) == 2:
            out.append(tuple(pair))
    return out


def heldout_grid(R, segs, wall_margin, clearance, spacing, dense):
    """The collection's lattice, offset half a step, optionally subdivided.

    The offset is what keeps every point out of the collected set. At
    dense=1 the result interleaves with the collection exactly; at dense=2
    it adds the quarter points too, and the multiples of the original
    lattice are dropped so a collected location never reappears.
    """
    s = spacing / dense
    n = int(math.ceil(R / s)) + 2
    pts = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, y = (i + 0.5) * s, (j + 0.5) * s
            # Drop anything that lands on the collection lattice. The
            # half-step offset already guarantees it at dense=1; at higher
            # dense the subdivision can land back on it.
            if (abs((x / spacing) - round(x / spacing)) < 1e-6
                    and abs((y / spacing) - round(y / spacing)) < 1e-6):
                continue
            if free(x, y, R, segs, wall_margin, clearance):
                pts.append((round(x, 4), round(y, 4)))
    return pts


def write_csv(path, pts):
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        # theta, because collect_data teleports with pos.theta before it
        # spins through the eight headings. It is 0 for every row: the
        # panorama is world-aligned, so where the robot starts facing
        # changes nothing about what is captured.
        w.writerow(['x', 'y', 'theta'])
        w.writerows((x, y, 0.0) for x, y in pts)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arena', default='circ_lm10_r10_o10_tex')
    ap.add_argument('--spacing', type=float, default=0.09372,
                    help='the collection lattice spacing, m (default is the '
                         'r = 10 arenas’ measured 0.09372)')
    ap.add_argument('--dense', type=int, default=1,
                    help='subdivide the offset grid by this factor '
                         '(1 = same density as the collection)')
    ap.add_argument('--pairs', type=int, default=6)
    ap.add_argument('--wall-margin', type=float, default=0.20)
    ap.add_argument('--clearance', type=float, default=0.25,
                    help='keep-out from an obstacle segment, m')
    ap.add_argument('--out-dir', default=None)
    args = ap.parse_args()

    R, segs, _ = arena_geometry(args.arena)
    out_dir = args.out_dir or f'{REPO}/data/vpce/alpha_study'
    os.makedirs(out_dir, exist_ok=True)

    grid = heldout_grid(R, segs, args.wall_margin, args.clearance,
                        args.spacing, args.dense)
    gpath = f'{out_dir}/{args.arena}_heldout_positions.csv'
    write_csv(gpath, grid)

    pairs = opposite_pairs(args.pairs, R, segs, args.wall_margin,
                           args.clearance)
    routes, way = [], []
    for n, (a, b) in enumerate(pairs):
        p = astar(a, b, R, segs, args.wall_margin, args.clearance)
        if p is None:
            print(f'  route {n}: no path from {a} to {b}')
            continue
        p = [(round(x, 4), round(y, 4)) for x, y in p]
        routes.append(dict(route=n, start=list(a), goal=list(b),
                           length_m=round(STEP_M * (len(p) - 1), 2),
                           points=[list(q) for q in p]))
        way.extend(p)
    wpath = f'{out_dir}/{args.arena}_path_positions.csv'
    write_csv(wpath, way)
    jpath = f'{out_dir}/{args.arena}_paths.json'
    with open(jpath, 'w') as fh:
        json.dump(dict(arena=args.arena, step_m=STEP_M,
                       headings_deg=list(range(0, 360, 45)), routes=routes),
                  fh, separators=(',', ':'))

    area = math.pi * R ** 2
    print(f'{args.arena}: R={R:g} m, {len(segs)} obstacle segments')
    print(f'  held-out grid : {len(grid):6d} positions at '
          f'{args.spacing/args.dense:.4f} m, offset half a step\n'
          f'                  -> {gpath}')
    print(f'  A* routes     : {len(routes)} of {args.pairs} pairs, '
          f'{len(way)} waypoints ({len(set(way))} distinct)')
    for r in routes:
        print(f'      route {r["route"]}: ({r["start"][0]:6.2f},'
              f'{r["start"][1]:6.2f}) -> ({r["goal"][0]:6.2f},'
              f'{r["goal"][1]:6.2f})   {len(r["points"]):3d} steps, '
              f'{r["length_m"]:5.1f} m')
    print(f'                  -> {wpath}\n                  -> {jpath}')
    print(f'\n  rendering {len(grid) + len(way)} positions; the collection '
          f'did {int(area/args.spacing**2 * 0.91):,} in its own job')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
