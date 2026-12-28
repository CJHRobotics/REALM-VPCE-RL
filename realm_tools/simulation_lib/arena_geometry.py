"""Analytic range scans from the arena XML, without Webots.

An arena in this project is a circular wall plus a handful of thin internal
barriers, which is a geometry a ray cast solves in closed form. That makes a
360-beam range image at an arbitrary position a few array operations instead
of a simulator step, and it is the difference between a figure or a page you
can rebuild on a laptop and one that needs a cluster render first.

WHAT IT IS AND IS NOT A SUBSTITUTE FOR. The rendered scan is the sensor the
robot actually reads: `hambot.proto` mounts a 360-beam RpLidar at z = 0.095
with 0.000833 m noise, 0.01 m quantisation and a 40 m reach, and the
collection stores what it returned. This module returns the ideal distance to
the nearest surface along each beam. Against these arenas the two agree to
about the noise -- the obstacles are 0.5 m tall and the beam sits well below
their top, so every surface the cast sees is a surface the lidar sees -- with
two known differences:

  * `<wall>` barriers carry a `width` (0.1 m in the vpce-rl arenas) and are
    cast as zero-thickness segments through their centre line, so a reading
    onto a barrier's face is up to half a width -- 0.05 m -- long.
  * There is no noise, no quantisation and no miss.

So: fine for building and reviewing a figure, and for anything whose answer
is the SHAPE of a field. Anything reported as a measurement of the encoder
should come from the rendered scan, and whatever reads this should say which
it got.

The landmark panels are not cast. They sit flush on the inner wall face
(`make_rl_env_open.py` places them at radius - thickness/2 and the XML's
radius is the inner walkable one), so they add nothing the wall does not
already occlude.
"""

import numpy as np

# The robot's own scan width. Taken from hambot.proto's
# `horizontalResolution 360`; passed explicitly anywhere it might differ.
N_BEAMS = 360


def surfaces_from_xml(xml_root):
    """(radius, barriers) for the ray cast, from a world XML root.

    `radius` is the inner walkable radius of the enclosing circular wall.
    `barriers` is a list of ((x0, y0), (x1, y1)) centre-line segments, one
    per `<wall>` element -- the internal obstacles.

    A world with no `<circular_wall>` raises rather than guessing: every
    arena this is used on has one, and a default would silently put the wall
    somewhere the robot's scan does not.
    """
    cw = xml_root.find('circular_wall')
    if cw is None:
        raise ValueError('this world has no <circular_wall>, so there is no '
                         'enclosing radius to cast against')
    radius = float(cw.get('radius'))
    barriers = [((float(w.get('x1')), float(w.get('y1'))),
                 (float(w.get('x2')), float(w.get('y2'))))
                for w in xml_root.findall('wall')]
    return radius, barriers


def beam_directions(n_beams=N_BEAMS):
    """Unit vector per beam, for a robot facing world east.

    Beam `n_beams // 2` looks along the robot's nose and the index advances
    CLOCKWISE -- Webots' convention, and the one `WEDGE_CENTRE_DEG` is
    written in. At heading 0 the nose points along +x, so beam i points at
    world angle -(i - n_beams/2) * 360 / n_beams degrees.
    """
    i = np.arange(int(n_beams))
    ang = np.deg2rad(-(i - int(n_beams) // 2) * 360.0 / int(n_beams))
    return np.stack([np.cos(ang), np.sin(ang)], axis=1)


def cast_scan(xy, radius, barriers=(), n_beams=N_BEAMS, chunk=4096):
    """(n, n_beams) distance to the nearest surface along each beam.

    `xy` is (n, 2) or a single (2,) position; the robot faces world east at
    every one of them, which is the heading the collection stores its scan
    at, so the result can be handed straight to `BoundaryVectorCells.activate`
    with `heading_index=0`.

    Chunked over positions because the working set is (chunk, n_beams) per
    barrier and the held-out grid is 33,000 positions: unchunked, ten
    barriers on a 360-beam scan is several gigabytes of intermediates for an
    answer that is 96 MB.
    """
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    d = beam_directions(n_beams)
    out = np.empty((len(xy), int(n_beams)), dtype=np.float64)
    for s in range(0, len(xy), int(chunk)):
        p = xy[s:s + int(chunk)]
        # Circle: |p + t d| = R with |d| = 1, so
        #   t = -p.d + sqrt((p.d)^2 - |p|^2 + R^2)
        pd = p @ d.T                                        # (m, b)
        pp = (p ** 2).sum(axis=1, keepdims=True)            # (m, 1)
        disc = pd ** 2 - pp + radius ** 2
        # A position outside the wall has no forward hit. Clamped rather
        # than left as nan so one stray grid point cannot poison a panel.
        t = -pd + np.sqrt(np.maximum(disc, 0.0))
        best = np.where(disc > 0, t, np.inf)
        for (x0, y0), (x1, y1) in barriers:
            a = np.array([x0, y0], dtype=np.float64)
            e = np.array([x1 - x0, y1 - y0], dtype=np.float64)
            # p + t d = a + s e, by 2x2 Cramer; denom is d x e.
            denom = d[:, 0] * e[1] - d[:, 1] * e[0]         # (b,)
            rel = a[None, :] - p                            # (m, 2)
            with np.errstate(divide='ignore', invalid='ignore'):
                tb = (rel[:, 0:1] * e[1] - rel[:, 1:2] * e[0]) / denom[None, :]
                sb = (rel[:, 0:1] * d[None, :, 1]
                      - rel[:, 1:2] * d[None, :, 0]) / denom[None, :]
            hit = np.isfinite(tb) & (tb > 1e-9) & (sb >= 0.0) & (sb <= 1.0)
            best = np.where(hit, np.minimum(best, tb), best)
        out[s:s + int(chunk)] = best
    return out
