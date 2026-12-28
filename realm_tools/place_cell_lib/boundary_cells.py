"""Egocentric boundary vector cells over the lidar scan.

Eight cells, one per 45-degree wedge of the range image, each reporting how
close the nearest boundary is in its own direction. They are the geometric
counterpart to the visual place-cell library: where that library asks "which
of my remembered views is this", a boundary cell asks "is there a surface
*that* way, *that* far", and answers on a graded scale instead of a cluster
index.

WHY THIS AND NOT MORE CLUSTERING. The lidar channel is currently a 360-beam
range image fed to the same agglomeration as the camera channels (see
`channels.py`). That works, but clustering a 360-dimensional scan has no
cellular analogue -- nothing in the hippocampal formation computes a
k-means over a range image. A Gaussian receptive field over (distance,
bearing) does have one, and it is the published model of the cells that
feed hippocampal place fields, which makes this a swap of an ad-hoc
dimensionality reduction for the canonical one rather than a new invention.

The biology, briefly, because the parameter choices below only make sense
against it:

  * Boundary vector cells (BVCs) were predicted by Hartley, Burgess, Lever,
    Cacucci & O'Keefe (2000) as the input layer to place cells, and found in
    the subiculum by Lever, Burton, Jeewajee, O'Keefe & Burgess (2009),
    where up to 24% (45/186) of cells qualified. A BVC fires when a boundary
    sits at a preferred distance in a preferred direction, regardless of
    what the boundary is made of -- wall, sheer drop at a platform edge, or
    a traversable gap in the floor all drive it alike.

  * ONE BVC IS NOT ONE PLACE. It fires at every location where some boundary
    falls in its receptive field, so its rate map is a band running parallel
    to a wall, not a spot; a cell tuned between the perpendiculars of two
    adjacent walls fires along both. Insert a barrier and the band
    duplicates. That is the point: BVCs are a basis, and a place cell is a
    thresholded sum of about ten of them.

  * Border cells in medial entorhinal cortex (Solstad et al. 2008) are the
    same idea restricted to boundaries within whisking range. The default
    configuration here is a border cell, not a far-tuned BVC -- see
    `BORDER_RESPONSE_AT_CLEARANCE`.

  * The egocentric version -- tuned to bearing relative to the animal's own
    facing rather than to a world direction -- has been found in dorsomedial
    striatum (Hinman et al. 2019), dysgranular retrosplenial cortex
    (Alexander et al. 2020, ~15-23% of 555 RSC neurons), lateral entorhinal
    and postrhinal cortex. Models put the egocentric population upstream of
    the allocentric one, with head direction as the gain signal that rotates
    between them (Byrne, Becker & Burgess 2007; Bicanski & Burgess 2018).
    `frame=` below is exactly that rotation, and it needs no finer a heading
    signal than the 45-degree action grid already provides -- the models get
    by on ~20 discrete head-direction bins.

TUNING FORM. Hartley's BVC is a product of two Gaussians, one in distance to
the boundary and one in its bearing, integrated over the angle the boundary
subtends at the animal:

    g(r, theta) ~ N(r ; d, sigma_rad(d)) * N(theta ; phi, sigma_ang)

with two properties worth copying rather than paraphrasing: the radial width
GROWS with the preferred distance, so far-tuned cells are deliberately
coarse, and the angular width does not. Here the angular Gaussian is
replaced by a hard 45-degree wedge, because the wedges already exist -- the
robot's action mask is built from them (`RelativeDistances`) -- and reusing
them is what makes a cell's activation and the mask that gates its action
the same quantity rather than two near-duplicates that can drift.

WHAT THAT COSTS, said plainly. Real preferred directions are distributed
continuously; eight cardinal and intercardinal wedges are an engineering
choice, defensible as a coarse basis but not a claim about rodents. Real
boundary cells also fire for boundaries behind the animal and beyond its
sensory reach, and subicular vector trace cells go on firing after a
boundary is removed, so they are not a pure readout of the current scan --
these are. Both simplifications belong in the paper, not in a footnote.

EIGHT CELLS IS A FLOOR, NOT THE DESIGN. What makes these vector cells is the
distance-by-direction conjunction; eight bearings at one distance collapses
the distance axis and cannot tell a wall at 0.8 m from a wall at 3 m. Pass
several `preferred_distances` to get the full basis -- 8 bearings x 4 rings
is 32 cells, still two orders of magnitude smaller than the 360-beam scan,
and it is the configuration that can actually disambiguate a corner from a
mid-wall position. The eight-cell default exists because it is the one that
lines up exactly with the action set.
"""

import numpy as np

from realm_tools.robot_lib.navigation_tools import (
    N_ACTIONS,
    WEDGE_HALF_WIDTH_DEG,
    WEDGE_CENTRE_DEG,
    action_clearance,
)

# How many cells, in the default one-ring configuration: one per action.
N_BOUNDARY_CELLS = N_ACTIONS

# The response a proximity-tuned cell gives when the nearest boundary sits
# exactly at the action-clearance radius -- the distance at which
# `get_possible_actions` stops calling that direction clear.
#
# This is the anchor that ties the cell to the task. With it at 0.5, cell k
# crosses half its maximum at precisely the range where action k flips from
# available to blocked, so the population is a graded restatement of the
# action mask rather than a second, differently-calibrated opinion about the
# same walls. The mask stays a hard gate (the agent still may not drive into
# a wall); this is what the agent gets to SEE about how close it is to that
# gate, which the binary mask throws away.
BORDER_RESPONSE_AT_CLEARANCE = 0.5

# Growth of radial tuning width with preferred distance, after Hartley et
# al. (2000): sigma_rad(d) = sigma_0 * (d / beta + 1). Far-tuned cells are
# broader, so distant geometry is represented coarsely -- which is both what
# subicular BVCs do (Lever et al. 2009: fields peaked farther from the
# animal are broader) and what you want from a range sensor whose angular
# wedge subtends more metres the farther out you look.
#
# beta is in metres. The published value is for a rat in a box a metre
# across; these arenas are 6 to 20 m, so it is set to the same fraction of
# arena scale rather than copied. sigma_0 is derived from the clearance, not
# set here, so that the d = 0 cell keeps the anchor above.
SIGMA_GROWTH_BETA = 3.0

# How a wedge's 45 beams become one number. See `BoundaryVectorCells.reduce`
# for what each one means and REDUCER_NOTES for the one-line version the
# figures print.
REDUCERS = ('min', 'mean', 'subtend')

REDUCER_NOTES = {
    'min': 'nearest beam in the wedge \u2014 the same reduction the action '
           'mask makes',
    'mean': 'mean range over the wedge\u2019s beams, then the Gaussian',
    'subtend': 'every beam\u2019s own Gaussian, averaged \u2014 Hartley\u2019s '
               'subtended-angle integral',
}

FRAMES = ('egocentric', 'action')


def wedge_bounds(n_beams=360):
    """First beam index of each 45-degree wedge, and the beams per wedge.

    Returns (start, per_wedge) where wedge b occupies beams
    start + b * per_wedge ... start + (b + 1) * per_wedge - 1, modulo
    n_beams, in the clockwise-from-front order that `RelativeDistances`
    uses: front, front-right, right, rear-right, rear, rear-left, left,
    front-left.

    Beam 180 of a 360-beam Webots scan looks straight ahead and the index
    advances clockwise; `WEDGE_CENTRE_DEG` carries that convention and this
    derives the tiling from it, so a lidar at a different resolution needs
    no second copy of the arithmetic.

    At 360 beams this reproduces `RelativeDistances` exactly: 45 beams a
    wedge, the first starting at beam 158, which is `WEDGE_HALF_WIDTH_DEG`
    before the front centre. At any other resolution the wedges are
    n_beams / 8 beams wide and still centred on `WEDGE_CENTRE_DEG`, so the
    half-width in BEAMS follows the resolution while the half-width in
    DEGREES stays 22.5 either side of centre.
    """
    n_beams = int(n_beams)
    if n_beams % N_ACTIONS:
        raise ValueError(
            f'n_beams={n_beams} does not divide into {N_ACTIONS} equal '
            f'wedges; the tiling would be lopsided')
    per_deg = n_beams / 360.0
    per_wedge = n_beams // N_ACTIONS
    start = int(round((WEDGE_CENTRE_DEG[0] - WEDGE_HALF_WIDTH_DEG) * per_deg))
    return start % n_beams, per_wedge


def wedge_ranges(scan, n_beams=None):
    """Split a range image into the 8 wedges, as (..., 8, per_wedge).

    Non-finite beams -- the sensor reporting no hit -- become +inf, which is
    the honest reading (nothing out there within reach) and the one value
    that cannot win a minimum or add weight to a sum. NaN would poison both.

    `scan` may be a single (n_beams,) scan or a stack (n, n_beams); any
    leading shape is preserved.
    """
    scan = np.asarray(scan, dtype=np.float64)
    if scan.ndim == 0:
        raise ValueError('scan must have at least one dimension')
    if n_beams is None:
        n_beams = scan.shape[-1]
    if scan.shape[-1] != n_beams:
        raise ValueError(f'scan has {scan.shape[-1]} beams, expected {n_beams}')

    scan = np.where(np.isfinite(scan), scan, np.inf)
    start, per_wedge = wedge_bounds(n_beams)
    rolled = np.roll(scan, -start, axis=-1)
    return rolled.reshape(*scan.shape[:-1], N_ACTIONS, per_wedge)


def wedge_min(scan, n_beams=None):
    """Distance to the nearest boundary in each of the 8 wedges, in metres.

    (..., 8) float64, clockwise from front. This is the same reduction the
    action mask performs -- `get_possible_actions` compares exactly this
    against `action_clearance` -- which is why it is worth having once.
    """
    return wedge_ranges(scan, n_beams).min(axis=-1)


def wedge_mean(scan, n_beams=None):
    """Mean range over each wedge's beams, in metres.

    (..., 8) float64, clockwise from front, and the companion to
    `wedge_min`: where that asks how close the nearest surface is, this asks
    how far away the wedge is on average.

    A WEDGE WITH NO RETURNS IS +inf, not nan. `wedge_ranges` already maps a
    non-finite beam to +inf, and a mean that includes one is +inf, which
    `_tuning` then reads as "nothing out there" and answers 0 to. That is
    deliberately blunt: one missing beam among 45 takes the whole wedge
    silent. It is the honest reading when the cap is infinite, because then
    a non-finite beam means the sensor itself failed rather than that the
    surface was out of range -- in a closed arena every beam returns, and
    `load_channel_blocks` prints the share that did not.
    """
    return wedge_ranges(scan, n_beams).mean(axis=-1)


def sigma_rad(preferred_distance, sigma_0, beta=SIGMA_GROWTH_BETA):
    """Radial tuning width, broadening linearly with preferred distance.

    sigma_rad(d) = sigma_0 * (d / beta + 1), after Hartley et al. (2000).
    """
    d = np.asarray(preferred_distance, dtype=np.float64)
    return float(sigma_0) * (d / float(beta) + 1.0)


def proximity_sigma(clearance, response_at_clearance=BORDER_RESPONSE_AT_CLEARANCE):
    """The sigma that puts a d = 0 cell at `response_at_clearance` there.

    Solving exp(-c^2 / (2 s^2)) = a for s. With the default a = 0.5 the cell
    is at half maximum exactly where the action mask blocks, which is the
    whole reason the two numbers are tied together.
    """
    a = float(response_at_clearance)
    if not 0.0 < a < 1.0:
        raise ValueError(f'response_at_clearance must be in (0, 1), got {a}')
    return float(clearance) / np.sqrt(2.0 * np.log(1.0 / a))


class BoundaryVectorCells:
    """An egocentric boundary-cell population over the lidar wedges.

    Parameters
    ----------
    preferred_distances : sequence of float
        One ring of 8 cells per entry. The default `(0.0,)` is the
        proximity (border-cell) configuration the action mask implies: 8
        cells, maximal with a surface against the robot, at
        `BORDER_RESPONSE_AT_CLEARANCE` when it sits at the clearance
        radius. Pass e.g. `(0.0, 0.75, 1.5, 3.0)` for the conjunctive
        distance-by-bearing basis, which is 32 cells.
    action_length : float
        The robot's action length, in metres. Only used to derive the
        clearance -- pass the robot's own, never a literal, so the cells and
        the mask cannot disagree about what "close" means.
    reduce : {'min', 'mean', 'subtend'}
        How a wedge's 45 beams become one activation. All three agree
        closely against a flat wall straight ahead and diverge around
        obstacles, corners and doorways, which makes them a free ablation --
        the sweep costs one extra pass over an array of 360 floats.

        'min' takes the nearest boundary in the wedge and is exactly what
        the action mask uses, which is why it is the default: cell k and the
        gate on action k are then the same number read at two precisions.
        It is also the most cautious, and the most easily fooled -- a single
        beam clipping a thin post saturates the cell as hard as a wall.

        'mean' takes the mean of the wedge's RANGES and then the Gaussian.
        It is the obvious alternative and the one to be careful with: a wall
        met obliquely is farther at the wedge's edges than at its centre, so
        the mean sits beyond the nearest point and the cell UNDER-reports
        proximity relative to the mask it is supposed to restate. Against a
        wall perpendicular to the wedge centre the gap is the 1/cos factor
        over 22 degrees, about 4%; into a corner it is far larger.

        'subtend' gives every beam its own Gaussian and averages those, which
        is the discrete form of Hartley's integral over the angle the
        boundary subtends at the animal. It is the literature's form, and
        the only one of the three in which a long wall drives the cell
        harder than a narrow post at the same range. Note it is NOT a
        distance reduction at all -- there is no single range it reports --
        so a figure that prints "the range this cell saw" beside it is
        printing the minimum, which belongs to 'min'.
    frame : {'egocentric', 'action'}
        'egocentric' indexes the output by wedge, clockwise from the robot's
        own front: cell 0 is "boundary ahead". 'action' rotates by the
        robot's heading so cell k is "boundary in the direction action k
        would take me", matching `get_possible_actions`. This is the
        head-direction gain-field transformation of the models, and it is
        one array gather here because the robot knows its own yaw.

        WHICH ONE YOU WANT DEPENDS ON WHAT READS IT. An egocentric code
        changes when the robot spins on the spot, which is the wrong
        invariance for anything feeding a place code -- a place cell built
        on it would not be a place cell. Use 'action' for the place-cell
        input and the collection; 'egocentric' is the honest model of the
        striatal and retrosplenial populations and the right thing to feed a
        policy that thinks in turns.

        In the collection the two coincide: `collect_data` reads the scan at
        heading 0, so wedge 0 already points along action 0.
    normalize : bool
        Divide each row by its sum. OFF by default, and that is deliberate:
        these are inputs, not a place-cell population, and normalising eight
        proximity cells destroys the "how enclosed am I" signal that
        distinguishes a corridor from an open floor. Row normalisation is
        right for the place-cell readout downstream, not here.
    """

    def __init__(self, preferred_distances=(0.0,), action_length=0.5,
                 reduce='min', frame='action', normalize=False,
                 response_at_clearance=BORDER_RESPONSE_AT_CLEARANCE,
                 beta=SIGMA_GROWTH_BETA):
        if reduce not in REDUCERS:
            raise ValueError(f'unknown reduce={reduce!r}; expected one of {REDUCERS}')
        if frame not in FRAMES:
            raise ValueError(f'unknown frame={frame!r}; expected one of {FRAMES}')

        self.preferred_distances = np.asarray(preferred_distances, dtype=np.float64)
        if self.preferred_distances.ndim != 1 or not self.preferred_distances.size:
            raise ValueError('preferred_distances must be a non-empty 1-D sequence')
        if (self.preferred_distances < 0).any():
            raise ValueError('preferred_distances must be non-negative')

        self.action_length = float(action_length)
        self.clearance = action_clearance(self.action_length)
        self.reduce = reduce
        self.frame = frame
        self.normalize = bool(normalize)
        self.beta = float(beta)
        self.response_at_clearance = float(response_at_clearance)

        self.sigma_0 = proximity_sigma(self.clearance, self.response_at_clearance)
        self.sigmas = sigma_rad(self.preferred_distances, self.sigma_0, self.beta)

    # ------------------------------------------------------------ geometry

    @property
    def n_rings(self):
        return int(self.preferred_distances.size)

    @property
    def n_cells(self):
        return self.n_rings * N_ACTIONS

    def cell_table(self):
        """One row per cell: (ring, wedge, preferred_distance, sigma).

        Flattened in ring-major order, so the first 8 entries are the first
        ring's wedges. Used by the figure and by anything that has to label
        an activation vector.
        """
        rings = np.repeat(np.arange(self.n_rings), N_ACTIONS)
        wedges = np.tile(np.arange(N_ACTIONS), self.n_rings)
        return dict(ring=rings, wedge=wedges,
                    preferred_distance=self.preferred_distances[rings],
                    sigma=self.sigmas[rings])

    def bearings_deg(self):
        """Egocentric bearing of each wedge centre, degrees CCW of straight ahead.

        0, -45, -90, ... : the beam index advances clockwise, so wedge b sits
        45 * b degrees to the RIGHT of the robot's nose.
        """
        return (-45.0 * np.arange(N_ACTIONS)) % 360.0

    # ------------------------------------------------------------- response

    def _tuning(self, r):
        """Gaussian response of every ring to a boundary at distance `r`.

        `r` is (..., 8) or (..., 8, per_wedge); the ring axis is appended,
        giving (..., 8, n_rings) or (..., 8, per_wedge, n_rings).

        A non-finite r -- no hit in that wedge -- gives 0 for every ring,
        including the d = 0 ring, which is correct: nothing out there is not
        the same as something at the preferred distance.
        """
        r = np.asarray(r, dtype=np.float64)[..., None]
        d = self.preferred_distances
        s = self.sigmas
        with np.errstate(invalid='ignore'):
            out = np.exp(-((r - d) ** 2) / (2.0 * s ** 2))
        return np.where(np.isfinite(r), out, 0.0)

    def activate(self, scan, heading_index=0, n_beams=None):
        """Activations for one scan or a stack of them.

        Parameters
        ----------
        scan : (n_beams,) or (n, n_beams)
            Raw range image in metres, beam 180 straight ahead, non-finite
            where the sensor got no return.
        heading_index : int or (n,) ints
            The robot's heading as an action index (0-7), i.e.
            `get_closest_action_index()`. Ignored when `frame` is
            'egocentric'. A stored collection scan is taken at heading 0.

        Returns
        -------
        (n_cells,) or (n, n_cells) float32, ring-major: ring 0's eight
        wedges, then ring 1's, and so on.
        """
        scan = np.asarray(scan, dtype=np.float64)
        single = scan.ndim == 1
        if single:
            scan = scan[None, :]
        if scan.ndim != 2:
            raise ValueError(f'scan must be 1-D or 2-D, got shape {scan.shape}')

        if self.reduce == 'min':
            r = wedge_min(scan, n_beams)                    # (n, 8)
            resp = self._tuning(r)                          # (n, 8, rings)
        elif self.reduce == 'mean':
            r = wedge_mean(scan, n_beams)                   # (n, 8)
            resp = self._tuning(r)                          # (n, 8, rings)
        else:
            beams = wedge_ranges(scan, n_beams)             # (n, 8, per_wedge)
            # The mean over beams is the subtended-angle integral in
            # discrete form: a wedge whose every beam lands on a wall at the
            # preferred distance saturates at 1, while one where a single
            # beam clips a post barely responds. Mean rather than sum so the
            # scale does not move with the lidar's resolution.
            resp = self._tuning(beams).mean(axis=-2)        # (n, 8, rings)

        if self.frame == 'action':
            resp = self._to_action_frame(resp, heading_index)

        # (n, 8, rings) -> ring-major (n, rings * 8)
        out = np.moveaxis(resp, -1, -2).reshape(resp.shape[0], -1)

        if self.normalize:
            total = out.sum(axis=1, keepdims=True)
            out = np.divide(out, total, out=np.zeros_like(out), where=total > 0)

        out = out.astype(np.float32)
        return out[0] if single else out

    def _to_action_frame(self, resp, heading_index):
        """Rotate wedge-indexed responses into action-indexed ones.

        `get_possible_actions` writes wedge b to action (h - b) % 8, with h
        the robot's heading as an action index. Inverting that, action a
        reads wedge (h - a) % 8 -- the gather below. Same convention, one
        statement of it, so the cells and the mask cannot come apart.

        NOTE THE MINUS SIGN, which is not a quirk: beam index advances
        CLOCKWISE and action index advances ANTICLOCKWISE, so the rotation
        is a reflection as well as a shift. Even at heading 0 the two frames
        are mirror images -- action 0 reads wedge 0 (front), but action 1
        reads wedge 7 (front-left), not wedge 1. Only cell 0 is shared.
        Anything that assumes the frames agree at heading 0 is wrong, and
        `test_boundary_cells.py` asserts the mirror explicitly so the
        assumption cannot creep back in.
        """
        h = np.asarray(heading_index, dtype=np.int64)
        if h.ndim == 0:
            h = np.full(resp.shape[0], int(h), dtype=np.int64)
        if h.shape != (resp.shape[0],):
            raise ValueError(
                f'heading_index has shape {h.shape}, expected a scalar or '
                f'{(resp.shape[0],)}')
        take = (h[:, None] - np.arange(N_ACTIONS)[None, :]) % N_ACTIONS
        return np.take_along_axis(resp, take[:, :, None], axis=1)

    # ---------------------------------------------------------------- misc

    def blocked_mask(self, scan, heading_index=0, n_beams=None):
        """The hard action mask, from the same wedges: 1 where action k is clear.

        A cross-check, not a replacement -- the robot reads its own lidar
        live. Driving both off one reduction is what lets a test assert that
        the graded cells and the binary gate describe the same walls.
        """
        scan = np.asarray(scan, dtype=np.float64)
        single = scan.ndim == 1
        if single:
            scan = scan[None, :]
        clear = (wedge_min(scan, n_beams) > self.clearance).astype(np.float32)
        if self.frame == 'action':
            clear = self._to_action_frame(clear[..., None], heading_index)[..., 0]
        return clear[0] if single else clear

    def __repr__(self):
        return (f'BoundaryVectorCells(n_cells={self.n_cells}, '
                f'rings={np.round(self.preferred_distances, 3).tolist()}, '
                f'clearance={self.clearance:.2f}m, sigma_0={self.sigma_0:.3f}, '
                f'reduce={self.reduce!r}, frame={self.frame!r})')


def encode_dataset(lidar, action_length=0.5, heading_index=0, **kwargs):
    """Activations for a stored collection's lidar block.

    `lidar` is (n_loc, n_beams) as `load_channel_blocks` returns it BEFORE
    `mask_lidar` -- the raw scan, with non-finite beams still non-finite.
    Pass the masked block and the sentinel (-1) reads as a boundary 1 m
    behind the robot, which is worse than useless.
    """
    cells = BoundaryVectorCells(action_length=action_length, **kwargs)
    return cells.activate(lidar, heading_index=heading_index), cells
