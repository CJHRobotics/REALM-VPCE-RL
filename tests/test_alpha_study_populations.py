#!/usr/bin/env python3
"""Two populations on one page: which inputs are picked, and what is skipped.

The alpha study carries place cells (a fitted camera library, swept over a
held-out grid) and boundary cells (eight analytic cells over the lidar
wedges). The expensive halves -- sprites, coverage panels, the route encode
-- are tested where they are produced, in test_alpha_sweep.py and
test_boundary_cells.py. What is worth pinning here is the WIRING: which
library stem a population resolves to, when a missing input is a warning and
when it is an error, which path-activation file wins, and the one invariant
that ties the two populations together -- that they are binned on the same
grid, because the floor view adds their counts.

THE OLD LIDAR LIBRARY IS GONE. This file used to test the selection of a
SECOND fitted library, agglomerated over the lidar channel and called the
vector boundary cells. It was replaced by the eight analytic cells, which
need no fit and therefore no stem to select; the tests that guarded that
selection went with it. What survives is the half that was never about the
fit: the lidar cap every reader has to share, and the path-file precedence.

The heavy renderers are stubbed. They are not what this file is about, and
building a real RGBA sprite sheet and coverage npz per case would make these
tests slower than the thing they guard.
"""

import json
import os
import sys
import tempfile
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))

import alpha_study as A                                        # noqa: E402
from realm_tools.place_cell_lib.boundary_cells import REDUCERS  # noqa: E402
from realm_tools.robot_lib.navigation_tools import (            # noqa: E402
    ACTION_BEARING_DEG, ACTION_LABELS, COMPASS_GRID_3X3, COMPASS_ORDER,
    N_ACTIONS)

ARENA = 'circ_lm10_r10_o10_tex'
ALPHAS = (0.0, 0.25, 0.5)

# The real functions, captured before anything stubs them. Stubbing is done
# by rebinding module attributes, which is sticky across tests in one
# process: a test that wants the genuine article has to say so, or it gets
# whichever stub ran last and passes for the wrong reason.
ORIG = {name: getattr(A, name) for name in
        ('binary_sprite', 'cover_payload', 'compass_montage',
         'place_cell_paths')}


class Args(types.SimpleNamespace):
    """Just the fields the builders read."""

    def __init__(self, **kw):
        kw.setdefault('arena', ARENA)
        kw.setdefault('lib', None)
        kw.setdefault('paths_json', None)
        kw.setdefault('bvc_paths_json', None)
        kw.setdefault('probe', 'probe')
        kw.setdefault('top', 60)
        super().__init__(**kw)


def facts(swept, stem, alphas=ALPHAS, n_cells=7):
    """The minimum alpha_facts.json that build_place_cells reads."""
    with open(os.path.join(swept, f'{stem}_alpha_facts.json'), 'w') as fh:
        json.dump(dict(
            n_cells=n_cells, cols=2, rows=1, tile_px=8,
            cells=[dict(cell=i, scale=0) for i in range(n_cells)],
            frames=[dict(alpha=a, sprite=f'{stem}_alpha{int(a*1000):03d}'
                                        f'_sprite.png') for a in alphas],
        ), fh)


def grid(gx=6, gy=6):
    """A tiny floor grid both populations can claim to have been binned on."""
    GX, GY = np.meshgrid(np.linspace(-1, 1, gx), np.linspace(-1, 1, gy),
                         indexing='ij')
    in_env = (GX ** 2 + GY ** 2) <= 1.0
    return dict(in_env=in_env, occupied=in_env.copy(),
                xc=np.linspace(-1, 1, gx).astype(np.float32),
                yc=np.linspace(-1, 1, gy).astype(np.float32))


def pc_coverage(swept, stem, g, n_cells=7):
    np.savez_compressed(
        os.path.join(swept, f'{stem}_alpha_coverage.npz'),
        alphas=np.asarray(ALPHAS, dtype=np.float32),
        cover=np.zeros((len(ALPHAS),) + g['in_env'].shape, dtype=np.int16),
        in_env=g['in_env'], occupied=g['occupied'],
        xc=g['xc'], yc=g['yc'], bin_m=np.float32(0.4),
        n_cells=np.int32(n_cells), arena=np.str_(ARENA),
        name=np.str_(stem))


def bvc_maps(swept, g, n_cells=N_ACTIONS):
    shape = (len(REDUCERS), n_cells) + g['in_env'].shape
    np.savez_compressed(
        os.path.join(swept, f'{ARENA}_bvc_maps.npz'),
        maps=np.linspace(0, 1, int(np.prod(shape)), dtype=np.float32
                         ).reshape(shape),
        peaks=np.ones((len(REDUCERS), n_cells), dtype=np.float32),
        reducers=np.array(REDUCERS), labels=np.array(ACTION_LABELS),
        labels_long=np.array(ACTION_LABELS),
        rings=np.asarray([0.0], dtype=np.float32),
        in_env=g['in_env'], occupied=g['occupied'],
        xc=g['xc'], yc=g['yc'], bin_m=np.float32(0.4),
        n_loc=np.int32(10), n_cells=np.int32(n_cells),
        clearance=np.float32(0.75), sigma_0=np.float32(0.637),
        action_length=np.float32(0.5), arena=np.str_(ARENA),
        source=np.str_('geometry'))


def stub_renderers(store):
    """Replace the heavy steps with records of what they were asked for."""
    store['binary'], store['cover'], store['montage'] = [], [], []
    A.binary_sprite = lambda src, dst: (store['binary'].append(dst), 1)[1]
    A.cover_payload = lambda cover, *a, **k: (
        store['cover'].append(np.asarray(cover).copy()),
        dict(panels=[], stats=[], top=1, n_cells=1,
             sampled_m2=1.0, unsampled_m2=0.0))[1]
    A.compass_montage = lambda *a, **k: (store['montage'].append(a), 1)[1]
    # The route encode is a separate question, tested below against the
    # real function; here it would only reach for an ensemble that is not
    # on this machine.
    A.place_cell_paths = lambda args, lib: None


def fresh(tmp):
    swept = os.path.join(tmp, 'alpha_sweep')
    os.makedirs(swept, exist_ok=True)
    store = {}
    stub_renderers(store)
    return swept, store


# ------------------------------------------- picking the place-cell library

def test_the_heldout_sweep_wins_over_the_fit_s_own():
    """Both stems can be on disk; the study is about the HELD-OUT grid."""
    with tempfile.TemporaryDirectory() as tmp:
        swept, _ = fresh(tmp)
        g = grid()
        for stem, n in ((f'{ARENA}_visual_eff15', 3),
                        (f'{ARENA}_visual_eff15_heldout', 5)):
            facts(swept, stem, n_cells=n)
            pc_coverage(swept, stem, g, n_cells=n)
        old, A.REPO = A.REPO, tmp
        try:
            got, _, pairs = A.build_place_cells(Args(), swept)
        finally:
            A.REPO = old
        assert got['lib'] == f'{ARENA}_visual_eff15_heldout', got['lib']
        assert got['n_cells'] == 5, got['n_cells']
        # One beta column from a sweep that predates the knob, and the
        # pairs line up with the frames the facts carry.
        assert got['betas'] == [0.0], got['betas']
        assert pairs == [(a, 0.0) for a in ALPHAS], pairs
    return 'the held-out sweep is preferred over the fit\u2019s own'


def test_no_place_cell_sweep_at_all_is_fatal():
    """The page is a study OF the clip; without the swept library there is none."""
    with tempfile.TemporaryDirectory() as tmp:
        swept, _ = fresh(tmp)
        try:
            A.build_place_cells(Args(), swept)
        except SystemExit as exc:
            assert 'alpha_sweep' in str(exc), str(exc)
            return 'a missing place-cell sweep stops the build'
        raise AssertionError('a page was built with no place cells')


def test_a_library_asked_for_by_name_must_exist():
    """--lib names a stem; silently falling back to another would be worse."""
    with tempfile.TemporaryDirectory() as tmp:
        swept, _ = fresh(tmp)
        facts(swept, f'{ARENA}_visual_eff15')
        try:
            A.build_place_cells(Args(lib='no_such_library'), swept)
        except SystemExit as exc:
            assert 'no_such_library' in str(exc), str(exc)
            return 'an explicitly named library that is missing is fatal'
        raise AssertionError('a missing --lib fell back to another stem')


# ------------------------------------------------------- the boundary cells

def test_a_page_builds_without_the_boundary_cells():
    """The sweep is cheap but separate; a missing npz is a skip, not a stop."""
    with tempfile.TemporaryDirectory() as tmp:
        swept, _ = fresh(tmp)
        got = A.build_boundary_cells(Args(), swept, list(ALPHAS), None)
        assert got is None, f'expected a skip, got {type(got)}'
    return 'no boundary-cell sweep means no boundary-cell views, not a crash'


def test_the_boundary_cells_carry_every_reducer():
    """The page's wedge toggle offers what the sweep wrote, not a literal."""
    with tempfile.TemporaryDirectory() as tmp:
        swept, _ = fresh(tmp)
        bvc_maps(swept, grid())
        old, A.REPO = A.REPO, tmp
        try:
            got = A.build_boundary_cells(Args(), swept, list(ALPHAS), None)
        finally:
            A.REPO = old
        assert got['reducers'] == list(REDUCERS), got['reducers']
        for red in REDUCERS:
            assert set(got['reds'][red]['sheets']) == {'activity', 'binary'}
            assert len(got['reds'][red]['facts']) == len(ALPHAS)
            assert got['reds'][red]['both'] is None, \
                'a combined floor was built with no place-cell counts'
    return f'{len(REDUCERS)} reducers reach the page: {", ".join(REDUCERS)}'


def test_the_two_populations_must_share_one_grid():
    """The floor view ADDS their counts, so a differing grid is a silent lie.

    Different bins, same picture: the combined panel would still draw, the
    dead area would still be a number, and both would be meaningless.
    """
    with tempfile.TemporaryDirectory() as tmp:
        swept, _ = fresh(tmp)
        bvc_maps(swept, grid(6, 6))
        theirs = grid(8, 8)
        pc = dict(in_env=theirs['in_env'], occupied=theirs['occupied'],
                  xc=theirs['xc'], yc=theirs['yc'],
                  cover=np.zeros((len(ALPHAS), 8, 8), dtype=np.int16),
                  n_cells=np.int32(3))
        old, A.REPO = A.REPO, tmp
        try:
            A.build_boundary_cells(Args(), swept, list(ALPHAS), pc)
        except SystemExit as exc:
            assert 'disagree' in str(exc), str(exc)
            return 'mismatched grids are refused rather than added together'
        finally:
            A.REPO = old
        raise AssertionError('two different grids were added together')


def test_the_combined_count_is_the_sum_of_the_two():
    """'Both populations' is place cells PLUS boundary cells, per bin."""
    with tempfile.TemporaryDirectory() as tmp:
        swept, store = fresh(tmp)
        g = grid()
        bvc_maps(swept, g)
        pc_cover = np.full((len(ALPHAS),) + g['in_env'].shape, 4,
                           dtype=np.int16)
        pc = dict(in_env=g['in_env'], occupied=g['occupied'],
                  xc=g['xc'], yc=g['yc'], cover=pc_cover, n_cells=np.int32(4))
        old, A.REPO = A.REPO, tmp
        try:
            got = A.build_boundary_cells(Args(), swept, list(ALPHAS), pc)
        finally:
            A.REPO = old
        # cover_payload is called own-then-both for each reducer, so the
        # stack it recorded alternates.
        for own, both in zip(store['cover'][0::2], store['cover'][1::2]):
            assert np.array_equal(both, own.astype(np.int32) + pc_cover), \
                'the combined count is not the two counts added'
        assert got['reds'][REDUCERS[0]]['both'] is not None
    return 'the combined floor count is exactly the per-bin sum'


# ------------------------------------------------------- the action compass

def test_the_compass_labels_match_the_action_bearings():
    """Action k heads at 45k degrees anticlockwise of east, so 0 is E, 2 is N.

    Getting this backwards relabels every panel of the cells view and every
    bar of the path view without breaking anything.
    """
    want = {0: 'E', 2: 'N', 4: 'W', 6: 'S'}
    for k, lab in want.items():
        assert ACTION_LABELS[k] == lab, \
            f'action {k} is at {ACTION_BEARING_DEG[k]} deg and labelled ' \
            f'{ACTION_LABELS[k]}, expected {lab}'
    assert ACTION_BEARING_DEG == tuple(45 * k for k in range(N_ACTIONS))
    return 'E, NE, N, ... anticlockwise, as the action set drives'


def test_the_compass_layouts_are_permutations():
    """Each of the eight appears once, or a cell is drawn twice and one not at all."""
    assert sorted(COMPASS_ORDER) == list(range(N_ACTIONS)), COMPASS_ORDER
    assert ACTION_LABELS[COMPASS_ORDER[0]] == 'N', 'compass order starts at N'
    grid3 = [c for c in COMPASS_GRID_3X3 if c is not None]
    assert sorted(grid3) == list(range(N_ACTIONS)), COMPASS_GRID_3X3
    assert COMPASS_GRID_3X3[4] is None, 'the middle tile is not the key'
    # Top row runs NW, N, NE and the left column NW, W, SW: north is up and
    # east is right, which is the whole claim the montage layout makes.
    assert [ACTION_LABELS[c] for c in COMPASS_GRID_3X3[:3]] == ['NW', 'N', 'NE']
    assert [ACTION_LABELS[COMPASS_GRID_3X3[i]] for i in (0, 3, 6)] \
        == ['NW', 'W', 'SW']
    return 'north up, east right, each direction once'


# ------------------------------------------------------- the path responses

def test_the_library_name_beats_the_arena_name():
    """An arena-named file dates from when one population owned the waypoints."""
    with tempfile.TemporaryDirectory() as tmp:
        study = os.path.join(tmp, 'data/vpce/alpha_study')
        os.makedirs(study)
        lib = f'{ARENA}_visual_eff15'
        for name, tag in ((f'{lib}_path_activations.json', 'by library'),
                          (f'{ARENA}_path_activations.json', 'by arena')):
            with open(os.path.join(study, name), 'w') as fh:
                json.dump(dict(states=[tag], routes=[]), fh)
        old, A.REPO = A.REPO, tmp
        try:
            got = ORIG['place_cell_paths'](Args(), f'{lib}_heldout')
        finally:
            A.REPO = old
        assert got['states'] == ['by library'], got
    return 'the library-named file wins; the arena-named one is the fallback'


def test_the_arena_name_is_still_read_for_the_place_cells():
    """Runs that predate the rename wrote the arena name and still work."""
    with tempfile.TemporaryDirectory() as tmp:
        study = os.path.join(tmp, 'data/vpce/alpha_study')
        os.makedirs(study)
        with open(os.path.join(study,
                               f'{ARENA}_path_activations.json'), 'w') as fh:
            json.dump(dict(states=['legacy'], routes=[]), fh)
        old, A.REPO = A.REPO, tmp
        try:
            got = ORIG['place_cell_paths'](
                Args(), f'{ARENA}_visual_eff15_heldout')
        finally:
            A.REPO = old
        assert got['states'] == ['legacy'], got
    return 'an arena-named file from before the rename is still read'


def test_the_boundary_cells_read_their_own_path_file():
    """Never the place cells'. One holds camera responses, the other ranges."""
    with tempfile.TemporaryDirectory() as tmp:
        study = os.path.join(tmp, 'data/vpce/alpha_study')
        os.makedirs(study)
        with open(os.path.join(study,
                               f'{ARENA}_path_activations.json'), 'w') as fh:
            json.dump(dict(states=['camera'], routes=[]), fh)
        old, A.REPO = A.REPO, tmp
        try:
            missing = A.boundary_paths(Args())
            with open(os.path.join(
                    study, f'{ARENA}_bvc_path_activations.json'), 'w') as fh:
                json.dump(dict(states=['wedges'], routes=[]), fh)
            got = A.boundary_paths(Args())
        finally:
            A.REPO = old
        assert missing is None, f'the camera file was served as wedges: {missing!r}'
        assert got['states'] == ['wedges'], got
    return 'the boundary cells read <arena>_bvc_path_activations.json alone'


# --------------------------------------------------- one cap, every reader

def test_every_reader_uses_one_lidar_cap():
    """A fit and a readout at different caps is invisible to every check.

    The feature matrix comes out the right WIDTH either way -- the mask
    channel is appended regardless -- so the width guards downstream pass
    and the responses are quietly wrong.
    """
    from realm_tools.place_cell_lib import channels as ch
    from realm_tools.rl_lib import vpce_observer as vo
    import fit_place_fields as fit
    import inspect

    loader = inspect.signature(ch.load_channel_blocks).parameters
    mask = inspect.signature(ch.mask_lidar).parameters
    caps = {
        'channels.LIDAR_MAX_RANGE': ch.LIDAR_MAX_RANGE,
        'load_channel_blocks default': loader['lidar_max_range'].default,
        'mask_lidar default': mask['max_range'].default,
        'fit_place_fields': fit.LIDAR_MAX_RANGE,
        'vpce_observer': vo.LIDAR_MAX_RANGE,
    }
    assert len(set(caps.values())) == 1, \
        'readers disagree on the lidar cap: ' + repr(caps)
    sentinels = {
        'channels.LIDAR_SENTINEL': ch.LIDAR_SENTINEL,
        'load_channel_blocks default': loader['lidar_sentinel'].default,
        'mask_lidar default': mask['sentinel'].default,
        'fit_place_fields': fit.LIDAR_SENTINEL,
        'vpce_observer': vo.LIDAR_SENTINEL,
    }
    assert len(set(sentinels.values())) == 1, \
        'readers disagree on the sentinel: ' + repr(sentinels)
    return (f'{len(caps)} readers, cap {ch.LIDAR_MAX_RANGE} m, '
            f'sentinel {ch.LIDAR_SENTINEL}')


def test_an_uncapped_scan_keeps_every_beam():
    """No threshold means no sentinel in a closed arena: all of it is kept.

    The arenas are 20 m across and the sensor reaches 40 m, so every beam
    hits a surface. Under the 8 m cap this dataset loses most of its beams;
    the contrast is the point of the test.
    """
    import h5py
    from realm_tools.place_cell_lib import channels as ch

    n_loc, n_or, beams = 4, 8, 360
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, 'd.h5')
        with h5py.File(p, 'w') as f:
            f['x'] = np.repeat(np.arange(n_loc, dtype=float), n_or)
            f['y'] = np.repeat(np.arange(n_loc, dtype=float), n_or)
            f['hog'] = rng.random((n_loc * n_or, 12), dtype=np.float32)
            f['lidar'] = (2.0 + 17.0 * rng.random((n_loc, beams))
                          ).astype(np.float32)
        wide = ch.load_channel_blocks(p, verbose=False)[0]['lidar']
        tight = ch.load_channel_blocks(p, lidar_max_range=8.0,
                                       verbose=False)[0]['lidar']
    kept = wide[:, :beams]
    assert not np.isfinite(ch.LIDAR_MAX_RANGE), \
        f'the cap is back on at {ch.LIDAR_MAX_RANGE}'
    assert (kept == ch.LIDAR_SENTINEL).sum() == 0, 'uncapped still sentinelled'
    lost = float((tight[:, :beams] == ch.LIDAR_SENTINEL).mean())
    assert lost > 0.3, f'the 8 m cap only dropped {100*lost:.0f}% here'
    return (f'every beam kept uncapped; an 8 m cap would drop '
            f'{100*lost:.0f}% of them')


def test_the_raw_scan_is_read_in_one_place():
    """load_lidar and load_channel_blocks must return the same scan.

    The boundary cells read the RAW range image and the fit reads the
    masked block; they are the same numbers before the sentinel goes in,
    and the reshape that gets from the file's layout to one scan per
    location is written once. A second copy would read every eighth
    location's scan on a per-row dataset and look entirely normal.
    """
    import h5py
    from realm_tools.place_cell_lib import channels as ch

    n_loc, n_or, beams = 5, 8, 360
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, 'd.h5')
        scans = (2.0 + 17.0 * rng.random((n_loc * n_or, beams))
                 ).astype(np.float32)
        with h5py.File(p, 'w') as f:
            f['x'] = np.repeat(np.arange(n_loc, dtype=float), n_or)
            f['y'] = np.repeat(np.arange(n_loc, dtype=float), n_or)
            f['lidar'] = scans                     # one row per heading
        raw, xy = ch.load_lidar(p)
        blocks, xy2 = ch.load_channel_blocks(p, verbose=False)
    assert raw.shape == (n_loc, beams), raw.shape
    # Heading 0 of each location, not every eighth row of the flat array.
    assert np.array_equal(raw, scans.reshape(n_loc, n_or, beams)[:, 0, :])
    assert np.array_equal(raw, blocks['lidar'][:, :beams]), \
        'the raw scan and the feature block disagree'
    assert np.array_equal(xy, xy2)
    assert blocks['bvc'].shape == (n_loc, N_ACTIONS), blocks['bvc'].shape
    return 'one reshape, one scan: load_lidar is what the block is built from'


def test_a_constant_mask_channel_moves_no_distance():
    """Why the all-ones mask is waste and not a bug, for a lidar-only fit.

    Uncapped in a closed arena the companion channel is all ones. Constant
    dimensions cancel in every pairwise difference, so the agglomeration
    sees exactly the geometry it would without them.
    """
    from scipy.spatial.distance import pdist
    from realm_tools.place_cell_lib.channels import mask_lidar

    scan = 2.0 + 17.0 * np.random.default_rng(1).random((12, 360))
    block = mask_lidar(scan)                      # uncapped by default
    ranges, mask = block[:, :360], block[:, 360:]
    assert np.unique(mask).tolist() == [1.0], f'mask not constant: {mask}'
    moved = float(np.abs(pdist(block) - pdist(ranges)).max())
    assert moved == 0.0, f'the constant mask moved a distance by {moved}'
    return 'all-ones mask leaves every pairwise distance identical'


def test_the_analysis_readers_do_not_restate_the_cap():
    """They take the default. A literal here is how the caps drift apart."""
    bad = []
    for name in ('cell_field_maps.py', 'path_activations.py',
                 'boundary_cell_sweep.py'):
        src = open(os.path.join(REPO, 'analysis', name)).read()
        for line in src.splitlines():
            if 'lidar_max_range=' in line or 'lidar_sentinel=' in line:
                bad.append(f'{name}: {line.strip()}')
    assert not bad, 'the cap is restated instead of taken from channels:\n  ' \
                    + '\n  '.join(bad)
    return 'the maps and both route encodes take channels.py\u2019s default'


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    width = max(len(t.__name__) for t in tests)
    failed = 0
    for t in tests:
        try:
            print(f'  PASS  {t.__name__:<{width}}  {t()}')
        except Exception as exc:                            # noqa: BLE001
            failed += 1
            print(f'  FAIL  {t.__name__:<{width}}  '
                  f'{exc.__class__.__name__}: {exc}')
    print(f'\n{len(tests) - failed}/{len(tests)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
