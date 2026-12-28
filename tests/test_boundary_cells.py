"""The boundary cells and the action mask must describe the same walls.

The whole value of building the cells on `RelativeDistances`' wedges is that
a cell's activation and the mask that gates its action are two readings of
one quantity. That only holds if the new vectorised wedge code agrees with
the old list-slicing code beam for beam, and if the wedge-to-action rotation
matches the one `get_possible_actions` performs. Neither is obvious by
inspection -- the beam index runs clockwise while the action index runs
anticlockwise, and the rotation is a subtraction in one and a gather in the
other -- so both are asserted here against the original implementations.

`MyRobot` cannot be imported outside a running Webots, so the mask reference
below reproduces `get_possible_actions`' arithmetic over a plain list rather
than calling it. That is the one duplicated line in the project, and it
exists so the duplication can be tested.
"""

import numpy as np
import pytest

from realm_tools.robot_lib.navigation_tools import (
    N_ACTIONS,
    WEDGE_CENTRE_DEG,
    WEDGE_HALF_WIDTH_DEG,
    RelativeDistances,
    action_clearance,
)
from realm_tools.place_cell_lib.boundary_cells import (
    BoundaryVectorCells,
    REDUCERS,
    REDUCER_NOTES,
    proximity_sigma,
    sigma_rad,
    wedge_bounds,
    wedge_mean,
    wedge_min,
    wedge_ranges,
)

ACTION_LENGTH = 0.5
CLEARANCE = action_clearance(ACTION_LENGTH)       # 0.75 m


# --------------------------------------------------------------- helpers

def scan_from_bearing(fn, n_beams=360):
    """Build a range image from a function of egocentric bearing.

    `fn` takes degrees anticlockwise of straight ahead and returns a range.
    Beam 180 looks ahead and the index advances clockwise, so beam i sits at
    bearing -(i - 180) * 360 / n_beams.
    """
    i = np.arange(n_beams)
    bearing = (-(i - n_beams // 2) * 360.0 / n_beams) % 360.0
    return np.array([fn(b) for b in bearing], dtype=np.float64)


def wall_ahead(distance, half_width_deg=22.0, far=50.0):
    """A surface `distance` away spanning one wedge straight ahead."""
    def fn(bearing):
        off = min(bearing, 360.0 - bearing)        # degrees either side of 0
        return distance if off <= half_width_deg else far
    return scan_from_bearing(fn)


def reference_mask(scan, front_action_index, clearance=CLEARANCE):
    """`MyRobot.get_possible_actions`' arithmetic, over a plain list."""
    rd = RelativeDistances(lidar_range_image=list(scan))
    available = [0] * N_ACTIONS
    for bin_index, bin_ in enumerate(rd.distance_bins):
        action_index = (front_action_index - bin_index) % N_ACTIONS
        available[action_index] = min(bin_) > clearance
    return np.multiply(available, 1).astype(np.float32)


# ------------------------------------------------------- the wedge tiling

def test_wedges_tile_the_circle_exactly():
    start, per_wedge = wedge_bounds(360)
    assert per_wedge == 2 * WEDGE_HALF_WIDTH_DEG + 1 == 45
    assert per_wedge * N_ACTIONS == 360
    assert start == (WEDGE_CENTRE_DEG[0] - WEDGE_HALF_WIDTH_DEG) % 360 == 158

    # Every beam lands in exactly one wedge.
    covered = np.concatenate([
        (start + b * per_wedge + np.arange(per_wedge)) % 360
        for b in range(N_ACTIONS)])
    assert sorted(covered.tolist()) == list(range(360))


def test_wedge_ranges_match_relative_distances_beam_for_beam():
    # Distinct values, so a misordered or off-by-one wedge cannot pass.
    scan = (np.arange(360, dtype=np.float64) + 1) / 100.0
    mine = wedge_ranges(scan)
    theirs = RelativeDistances(lidar_range_image=list(scan)).distance_bins

    assert mine.shape == (N_ACTIONS, 45)
    for b in range(N_ACTIONS):
        np.testing.assert_allclose(mine[b], np.asarray(theirs[b]),
                                   err_msg=f'wedge {b} disagrees')


def test_wedge_min_matches_relative_distances():
    rng = np.random.default_rng(0)
    scan = rng.uniform(0.2, 9.0, size=360)
    theirs = [min(b) for b in
              RelativeDistances(lidar_range_image=list(scan)).distance_bins]
    np.testing.assert_allclose(wedge_min(scan), theirs)


def test_wedge_centres_are_where_the_labels_say():
    # A wall in the front wedge only: the front wedge is near, the rest far.
    r = wedge_min(wall_ahead(0.4))
    assert r[0] == pytest.approx(0.4)
    assert (r[1:] > 10.0).all()

    # Rolling the scan a quarter turn clockwise moves it to wedge 2 (right).
    rolled = np.roll(wall_ahead(0.4), 90)
    assert wedge_min(rolled)[2] == pytest.approx(0.4)


def test_non_finite_beams_become_inf_not_nan():
    scan = np.full(360, np.inf)
    scan[180] = 1.0
    r = wedge_min(scan)
    assert r[0] == pytest.approx(1.0)
    assert np.isinf(r[1:]).all()
    assert not np.isnan(r).any()


def test_odd_beam_count_is_refused():
    with pytest.raises(ValueError, match='wedges'):
        wedge_bounds(100)


# ------------------------------------------------------------- the tuning

def test_half_maximum_sits_exactly_at_the_action_clearance():
    cells = BoundaryVectorCells(action_length=ACTION_LENGTH)
    a = cells.activate(wall_ahead(CLEARANCE), heading_index=0)
    assert a[0] == pytest.approx(0.5, abs=1e-5)


def test_response_is_maximal_against_the_robot_and_decays():
    cells = BoundaryVectorCells(action_length=ACTION_LENGTH)
    d = [0.0, 0.25, 0.5, CLEARANCE, 1.0, 2.0, 4.0]
    front = [float(cells.activate(wall_ahead(x), heading_index=0)[0]) for x in d]
    assert front[0] == pytest.approx(1.0, abs=1e-6)
    assert all(a > b for a, b in zip(front, front[1:])), front
    assert front[-1] < 1e-3


def test_an_empty_wedge_is_silent_in_every_ring():
    cells = BoundaryVectorCells(preferred_distances=(0.0, 1.0, 3.0),
                                action_length=ACTION_LENGTH)
    a = cells.activate(np.full(360, np.inf), heading_index=0)
    assert a.shape == (24,)
    np.testing.assert_allclose(a, 0.0)


def test_radial_width_grows_with_preferred_distance():
    s0 = proximity_sigma(CLEARANCE)
    widths = sigma_rad(np.array([0.0, 1.0, 3.0, 6.0]), s0)
    assert widths[0] == pytest.approx(s0)
    assert all(a < b for a, b in zip(widths, widths[1:]))

    # And a far ring really is broader in response, not just in parameter.
    cells = BoundaryVectorCells(preferred_distances=(3.0,),
                                action_length=ACTION_LENGTH)
    near = BoundaryVectorCells(preferred_distances=(0.0,),
                               action_length=ACTION_LENGTH)
    # Half a metre off its own preferred distance, the far ring has lost
    # less of its peak than the near one has.
    far_off = float(cells.activate(wall_ahead(3.5), heading_index=0)[0])
    near_off = float(near.activate(wall_ahead(0.5), heading_index=0)[0])
    assert far_off > near_off


def test_rings_are_ring_major_and_each_peaks_at_its_own_distance():
    rings = (0.0, 1.0, 3.0)
    cells = BoundaryVectorCells(preferred_distances=rings,
                                action_length=ACTION_LENGTH)
    assert cells.n_cells == 24
    table = cells.cell_table()
    np.testing.assert_array_equal(table['ring'][:8], 0)
    np.testing.assert_array_equal(table['wedge'][:8], np.arange(8))
    np.testing.assert_array_equal(table['ring'][8:16], 1)

    for k, d in enumerate(rings):
        a = cells.activate(wall_ahead(d), heading_index=0)
        front = a[k * N_ACTIONS]                       # this ring, wedge 0
        others = [a[j * N_ACTIONS] for j in range(len(rings)) if j != k]
        assert front == pytest.approx(1.0, abs=1e-6)
        assert all(front > o for o in others)


# ------------------------------------------- the egocentric/allocentric frame

@pytest.mark.parametrize('heading', range(N_ACTIONS))
def test_action_frame_rotation_matches_get_possible_actions(heading):
    rng = np.random.default_rng(heading)
    scan = rng.uniform(0.2, 3.0, size=360)
    cells = BoundaryVectorCells(action_length=ACTION_LENGTH, frame='action')
    np.testing.assert_array_equal(
        cells.blocked_mask(scan, heading_index=heading),
        reference_mask(scan, heading))


@pytest.mark.parametrize('heading', range(N_ACTIONS))
def test_a_wall_ahead_lights_the_cell_for_the_action_that_faces_it(heading):
    """Facing heading h with a wall ahead, action-frame cell h is the one lit.

    This is the head-direction gain field in miniature: the sensory wedge
    never moves off the robot's nose, and the cell that reports it does.
    """
    cells = BoundaryVectorCells(action_length=ACTION_LENGTH, frame='action')
    a = cells.activate(wall_ahead(0.3), heading_index=heading)
    assert int(np.argmax(a)) == heading
    # 0.3 m against sigma_0 = 0.637 is exp(-0.09 / 0.812) = 0.895, not 1:
    # a proximity cell peaks with the surface ON the robot, which nothing in
    # an arena with a 0.75 m clearance will ever produce.
    assert a[heading] == pytest.approx(0.895, abs=0.01)
    assert a[heading] > 10 * np.sort(a)[-2]


def test_egocentric_frame_ignores_heading():
    cells = BoundaryVectorCells(action_length=ACTION_LENGTH,
                                frame='egocentric')
    scan = wall_ahead(0.3)
    base = cells.activate(scan, heading_index=0)
    for h in range(N_ACTIONS):
        np.testing.assert_allclose(cells.activate(scan, heading_index=h), base)
    assert int(np.argmax(base)) == 0


def test_at_heading_zero_the_frames_are_mirrored_not_equal():
    """Only cell 0 is shared between the frames, even at heading 0.

    Beam index advances clockwise and action index anticlockwise, so the
    wedge-to-action map is a reflection as well as a rotation: action 1
    reads wedge 7, not wedge 1. This is the one thing about the two frames
    that is easy to get wrong and invisible once wrong -- a scan symmetric
    about the robot's nose passes either way -- so it is asserted on an
    asymmetric one.
    """
    scan = np.random.default_rng(7).uniform(0.2, 3.0, size=360)
    ego = BoundaryVectorCells(action_length=ACTION_LENGTH, frame='egocentric')
    act = BoundaryVectorCells(action_length=ACTION_LENGTH, frame='action')
    e = ego.activate(scan, 0)
    a = act.activate(scan, 0)

    assert e[0] == pytest.approx(a[0])
    np.testing.assert_allclose(a[1:], e[1:][::-1], rtol=1e-6)
    # ... and they are genuinely different, so the assertion above has teeth.
    assert not np.allclose(a, e)


# --------------------------------------------------------------- reducers

def test_subtend_reads_an_extended_wall_higher_than_a_narrow_post():
    """Hartley's integral over subtended angle, in discrete form.

    A post clipped by a few beams and a wall filling the wedge are the same
    distance, so 'min' cannot tell them apart. 'subtend' can, which is the
    point of having it.
    """
    wall = wall_ahead(0.3, half_width_deg=22.0)
    post = wall_ahead(0.3, half_width_deg=2.0)

    m = BoundaryVectorCells(action_length=ACTION_LENGTH, reduce='min')
    s = BoundaryVectorCells(action_length=ACTION_LENGTH, reduce='subtend')

    assert m.activate(wall, 0)[0] == pytest.approx(m.activate(post, 0)[0])
    assert s.activate(wall, 0)[0] > 5 * s.activate(post, 0)[0]


def test_subtend_saturates_on_a_wall_filling_the_wedge():
    wall = wall_ahead(0.0, half_width_deg=180.0)       # surface all round
    s = BoundaryVectorCells(action_length=ACTION_LENGTH, reduce='subtend')
    np.testing.assert_allclose(s.activate(wall, 0), 1.0, atol=1e-6)


def test_wedge_mean_is_the_mean_of_the_wedge_s_beams():
    """Beam for beam against wedge_ranges, so the reduction is the stated one."""
    scan = np.linspace(1.0, 9.0, 360)
    np.testing.assert_allclose(wedge_mean(scan),
                               wedge_ranges(scan).mean(axis=-1), rtol=1e-12)
    # Flat all round: every wedge reads the one distance, min and mean alike.
    np.testing.assert_allclose(wedge_mean(np.full(360, 2.5)), 2.5)
    np.testing.assert_allclose(wedge_min(np.full(360, 2.5)), 2.5)


def test_one_missing_beam_silences_the_whole_wedge_under_mean():
    """A mean that includes +inf is +inf, and _tuning reads that as nothing.

    Blunt on purpose, and documented as such: with the cap at infinity a
    non-finite beam means the sensor failed, not that the surface was out
    of range. 'min' is unaffected, which is the contrast worth pinning.
    """
    scan = np.full(360, 0.3)
    scan[0] = np.inf                                   # one beam, wedge 4
    mn = BoundaryVectorCells(action_length=ACTION_LENGTH, reduce='min')
    mu = BoundaryVectorCells(action_length=ACTION_LENGTH, reduce='mean')
    a_min, a_mean = mn.activate(scan, 0), mu.activate(scan, 0)
    hit = int(np.flatnonzero(a_mean < 1e-9)[0])
    assert a_mean[hit] == 0.0 and a_min[hit] > 0.8, (a_min[hit], a_mean[hit])
    assert (a_mean > 0.8).sum() == N_ACTIONS - 1, a_mean


def test_mean_under_reports_proximity_against_an_oblique_wall():
    """The warning in the docstring, as a number.

    A wall met obliquely is farther at the wedge's edges than at its
    centre, so the mean range sits beyond the nearest point and the cell
    reads lower than the mask it is meant to restate. Against a surface
    straight ahead and perpendicular the two agree.
    """
    mn = BoundaryVectorCells(action_length=ACTION_LENGTH, reduce='min')
    mu = BoundaryVectorCells(action_length=ACTION_LENGTH, reduce='mean')

    flat = wall_ahead(0.6, half_width_deg=180.0)       # same range all round
    assert mu.activate(flat, 0)[0] == pytest.approx(mn.activate(flat, 0)[0])

    # A straight wall 0.6 m ahead: range grows as 0.6 / cos(bearing).
    oblique = scan_from_bearing(
        lambda b: 0.6 / max(np.cos(np.deg2rad(b)), 1e-3)
        if min(b, 360.0 - b) < 89.0 else 50.0)
    assert mn.activate(oblique, 0)[0] > mu.activate(oblique, 0)[0], \
        'the mean did not read the oblique wall as farther than the nearest'
    # At the clearance the mask flips and 'min' reads exactly 0.5; 'mean'
    # reads less, so a cell on 'mean' crosses its own half-maximum only
    # after the action has already been refused.
    at_clear = scan_from_bearing(
        lambda b: CLEARANCE / max(np.cos(np.deg2rad(b)), 1e-3)
        if min(b, 360.0 - b) < 89.0 else 50.0)
    assert mn.activate(at_clear, 0)[0] == pytest.approx(0.5, abs=1e-5)
    assert mu.activate(at_clear, 0)[0] < 0.5


def test_every_reducer_is_named_and_reachable():
    """The page builds its toggle from REDUCERS, so an unlisted one is invisible."""
    assert set(REDUCER_NOTES) == set(REDUCERS), (REDUCERS, list(REDUCER_NOTES))
    wall = wall_ahead(0.4)
    for red in REDUCERS:
        a = BoundaryVectorCells(action_length=ACTION_LENGTH,
                                reduce=red).activate(wall, 0)
        assert a.shape == (N_ACTIONS,) and a[0] > 0.5, (red, a)


# ----------------------------------------------------------------- shapes

def test_stacked_scans_match_one_at_a_time():
    rng = np.random.default_rng(3)
    scans = rng.uniform(0.2, 5.0, size=(16, 360))
    headings = rng.integers(0, N_ACTIONS, size=16)
    cells = BoundaryVectorCells(preferred_distances=(0.0, 1.5),
                                action_length=ACTION_LENGTH)

    batch = cells.activate(scans, heading_index=headings)
    assert batch.shape == (16, 16)
    assert batch.dtype == np.float32
    for i in range(16):
        np.testing.assert_allclose(
            batch[i], cells.activate(scans[i], heading_index=int(headings[i])),
            atol=1e-6)


def test_normalize_rows_sum_to_one_and_a_silent_row_stays_silent():
    cells = BoundaryVectorCells(action_length=ACTION_LENGTH, normalize=True)
    scans = np.stack([np.full(360, 0.3), np.full(360, np.inf)])
    a = cells.activate(scans, heading_index=0)
    assert a[0].sum() == pytest.approx(1.0, abs=1e-6)
    assert a[1].sum() == pytest.approx(0.0)


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError, match='reduce'):
        BoundaryVectorCells(reduce='median')
    with pytest.raises(ValueError, match='frame'):
        BoundaryVectorCells(frame='world')
    with pytest.raises(ValueError, match='non-negative'):
        BoundaryVectorCells(preferred_distances=(-1.0,))
    with pytest.raises(ValueError, match='non-empty'):
        BoundaryVectorCells(preferred_distances=())
    with pytest.raises(ValueError, match='heading_index'):
        BoundaryVectorCells().activate(np.ones((4, 360)),
                                       heading_index=np.zeros(3, dtype=int))


def test_clearance_is_the_robots_not_a_literal():
    assert action_clearance(0.5) == pytest.approx(0.75)
    long_ = BoundaryVectorCells(action_length=1.0)
    assert long_.clearance == pytest.approx(1.25)
    # The anchor follows the clearance, so the half-maximum moves with it.
    assert long_.activate(wall_ahead(1.25), 0)[0] == pytest.approx(0.5, abs=1e-5)


# ------------------------------------------------- the collection pipeline

def test_channel_loader_derives_a_bvc_block(tmp_path):
    """`load_channel_blocks` must produce 'bvc' for any dataset with lidar.

    Derived, not read: the nine arenas already on disk were collected before
    boundary cells existed, and they must still get the block. This builds
    the minimal file the loader accepts and checks the block appears, has
    the right width, and equals what the encoder gives for the same scans.
    """
    h5py = pytest.importorskip('h5py')
    from realm_tools.place_cell_lib.channels import (
        BVC_ACTION_LENGTH, CHANNEL_SETS, assemble, load_channel_blocks)

    n_loc, n_orient = 5, 8
    rng = np.random.default_rng(11)
    scans = rng.uniform(0.3, 6.0, size=(n_loc, 360)).astype(np.float32)
    scans[2, :40] = np.inf                       # a position with no returns

    path = tmp_path / 'tiny.h5'
    with h5py.File(path, 'w') as f:
        f['x'] = np.repeat(np.arange(n_loc, dtype=np.float64), n_orient)
        f['y'] = np.zeros(n_loc * n_orient, dtype=np.float64)
        f['lidar'] = scans

    blocks, xy = load_channel_blocks(str(path), verbose=False)

    assert 'bvc' in blocks
    assert blocks['bvc'].shape == (n_loc, N_ACTIONS)
    assert xy.shape == (n_loc, 2)

    expected = BoundaryVectorCells(
        action_length=BVC_ACTION_LENGTH).activate(scans, heading_index=0)
    np.testing.assert_allclose(blocks['bvc'], expected)

    # The non-finite row is quiet in those wedges rather than saturated,
    # which is the whole reason the block comes off the RAW scan and not
    # the sentinel-filled one.
    assert np.isfinite(blocks['bvc']).all()
    assert blocks['bvc'].max() <= 1.0

    # And it is reachable as a named channel set.
    assert CHANNEL_SETS['bvc'] == ('bvc',)
    assert assemble(blocks, ('bvc',), normalize=False).shape == (n_loc, N_ACTIONS)
