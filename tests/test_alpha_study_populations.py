#!/usr/bin/env python3
"""Two populations on one page: which library is picked, and what is skipped.

The alpha study now carries place cells (camera) and vector boundary cells
(lidar) side by side. The expensive half -- sprites, coverage panels, the
route encode -- is tested where it is produced, in test_alpha_sweep.py. What
is new and worth pinning here is the SELECTION: which library stem a
population resolves to, when a missing one is a warning and when it is an
error, and which path-activation file wins.

The two heavy renderers are stubbed. They are not what this file is about,
and building a real RGBA sprite sheet and coverage npz per case would make
these tests slower than the thing they guard.
"""

import json
import os
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))

import alpha_study as A                                        # noqa: E402

PC = next(s for s in A.POPULATIONS if s['key'] == 'pc')
VBC = next(s for s in A.POPULATIONS if s['key'] == 'vbc')
ARENA = 'circ_lm10_r10_o10_tex'


class Args(types.SimpleNamespace):
    """Just the fields build_population and population_paths read."""

    def __init__(self, **kw):
        super().__init__(arena=ARENA, lib=None, vbc_lib=None,
                         paths_json=None, probe='probe', top=60, **kw)


def facts(swept, stem, alphas=(0.0, 0.25, 0.5), n_cells=7):
    """The minimum alpha_facts.json that build_population reads."""
    with open(os.path.join(swept, f'{stem}_alpha_facts.json'), 'w') as fh:
        json.dump(dict(
            n_cells=n_cells, cols=2, rows=1, tile_px=8,
            cells=[dict(cell=i, scale=0) for i in range(n_cells)],
            frames=[dict(alpha=a, sprite=f'{stem}_alpha{int(a*1000):03d}'
                                        f'_sprite.png') for a in alphas],
        ), fh)


def stub_renderers(monkey_store):
    """Replace the two heavy steps with records of what they were asked for."""
    monkey_store['binary'] = []
    monkey_store['cover'] = []
    A.binary_sprite = lambda src, dst: (monkey_store['binary'].append(dst), 1)[1]
    A.coverage_payload = lambda p: (monkey_store['cover'].append(p),
                                    dict(panels=[], stats=[], top=1,
                                         sampled_m2=1.0, unsampled_m2=0.0))[1]


def fresh(tmp):
    """A swept directory with the renderers stubbed out."""
    swept = os.path.join(tmp, 'alpha_sweep')
    os.makedirs(swept, exist_ok=True)
    store = {}
    stub_renderers(store)
    # Every candidate sprite exists, so the binary step is never skipped for
    # the wrong reason; its content does not matter because it is stubbed.
    return swept, store


# --------------------------------------------------------------- selection

def test_a_library_that_was_never_swept_is_skipped():
    """Not an error: the lidar fit is new and the page must build without it."""
    with tempfile.TemporaryDirectory() as tmp:
        swept, _ = fresh(tmp)
        facts(swept, f'{ARENA}_visual_eff15')
        got = A.build_population(VBC, Args(), swept, None)
        assert got is None, f'expected a skip, got {got!r}'
    return 'a population with no sweep is skipped, not fatal'


def test_a_library_asked_for_by_name_must_exist():
    """--vbc-lib names a stem; silently ignoring a typo would be worse."""
    with tempfile.TemporaryDirectory() as tmp:
        swept, _ = fresh(tmp)
        try:
            A.build_population(VBC, Args(), swept, 'no_such_library')
        except SystemExit as exc:
            assert 'no_such_library' in str(exc), str(exc)
            return 'an explicitly named library that is missing is fatal'
        raise AssertionError('a missing --vbc-lib was accepted')


def test_the_heldout_sweep_wins_over_the_fit_s_own():
    """Both stems can be on disk; the study is about the HELD-OUT grid."""
    with tempfile.TemporaryDirectory() as tmp:
        swept, _ = fresh(tmp)
        facts(swept, f'{ARENA}_lidar_eff15', n_cells=3)
        facts(swept, f'{ARENA}_lidar_eff15_heldout', n_cells=5)
        got = A.build_population(VBC, Args(), swept, None)
        assert got['lib'] == f'{ARENA}_lidar_eff15_heldout', got['lib']
        assert got['n_cells'] == 5, got['n_cells']
    return 'the held-out sweep is preferred over the fit\u2019s own'


def test_each_population_keeps_its_own_tint_and_label():
    """The two are told apart by colour wherever both are drawn at once."""
    assert PC['tint'] != VBC['tint'], 'both populations drawn in one colour'
    assert PC['key'] != VBC['key'], 'the two keys collide'
    with tempfile.TemporaryDirectory() as tmp:
        swept, _ = fresh(tmp)
        facts(swept, f'{ARENA}_visual_eff15')
        facts(swept, f'{ARENA}_lidar_eff15')
        a, b = (A.build_population(s, Args(), swept, None)
                for s in (PC, VBC))
        assert a['tint'] != b['tint'] and a['label'] != b['label']
    return f'{PC["tint"]} vs {VBC["tint"]}, carried onto each population'


# ------------------------------------------------------------- alpha grids

def test_two_populations_must_share_the_alpha_grid():
    """One slider drives both; frame 7 has to mean one clip, not two."""
    pops = [dict(lib='a', alphas=[0.0, 0.5]),
            dict(lib='b', alphas=[0.0, 0.25, 0.5])]
    try:
        A.shared_alphas(pops)
    except SystemExit as exc:
        assert 'different alphas' in str(exc), str(exc)
        return 'mismatched sweeps are refused rather than drawn'
    raise AssertionError('two different alpha grids were accepted')


def test_one_grid_is_returned_once():
    pops = [dict(lib='a', alphas=[0.0, 0.25, 0.5]),
            dict(lib='b', alphas=[0.0, 0.25, 0.5])]
    assert A.shared_alphas(pops) == [0.0, 0.25, 0.5]
    assert 'alphas' not in pops[0], 'the grid was left on the population too'
    return 'a shared grid is returned once and taken off the populations'


# ------------------------------------------------------- the path responses

def test_the_library_name_beats_the_arena_name():
    """Two populations, one arena: an arena-named file would serve both."""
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
            got = A.population_paths(PC, Args(), f'{lib}_heldout')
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
            got = A.population_paths(PC, Args(),
                                     f'{ARENA}_visual_eff15_heldout')
        finally:
            A.REPO = old
        assert got['states'] == ['legacy'], got
    return 'an arena-named file from before the rename is still read'


def test_the_arena_name_is_not_read_for_the_boundary_cells():
    """It holds the CAMERA responses; serving them as lidar would be a lie."""
    with tempfile.TemporaryDirectory() as tmp:
        study = os.path.join(tmp, 'data/vpce/alpha_study')
        os.makedirs(study)
        with open(os.path.join(study,
                               f'{ARENA}_path_activations.json'), 'w') as fh:
            json.dump(dict(states=['camera'], routes=[]), fh)
        old, A.REPO = A.REPO, tmp
        try:
            got = A.population_paths(VBC, Args(),
                                     f'{ARENA}_lidar_eff15_heldout')
        finally:
            A.REPO = old
        assert got is None, f'the camera file was served as lidar: {got!r}'
    return 'the camera\u2019s arena-named file is never served as lidar'


def test_a_lidar_population_never_falls_back_to_the_panoramas():
    """The probe saved camera strips and no scans; there is nothing to replay."""
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, 'data/vpce/alpha_study'))
        old, A.REPO = A.REPO, tmp
        try:
            got = A.population_paths(VBC, Args(),
                                     f'{ARENA}_lidar_eff15_heldout')
        finally:
            A.REPO = old
        assert got is None, f'expected no path view, got {type(got)}'
    return 'no path view rather than a fabricated one'


# --------------------------------------------------- one cap, every reader

def test_every_reader_uses_one_lidar_cap():
    """A fit and a readout at different caps is invisible to every check.

    The feature matrix comes out the right WIDTH either way -- the mask
    channel is appended regardless -- so the width guards downstream pass
    and the responses are quietly wrong. Before the boundary cells nothing
    read the lidar block in anger and four copies of 8.0 happened to agree.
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
    import numpy as np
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


def test_a_constant_mask_channel_moves_no_distance():
    """Why the all-ones mask is waste and not a bug, for a lidar-only fit.

    Uncapped in a closed arena the companion channel is all ones. Constant
    dimensions cancel in every pairwise difference, so the agglomeration
    sees exactly the geometry it would without them.
    """
    import numpy as np
    from scipy.spatial.distance import pdist
    from realm_tools.place_cell_lib.channels import mask_lidar

    scan = 2.0 + 17.0 * np.random.default_rng(1).random((12, 360))
    block = mask_lidar(scan)                      # uncapped by default
    ranges, mask = block[:, :360], block[:, 360:]
    assert np.unique(mask).tolist() == [1.0], f'mask not constant: {mask}'
    moved = float(np.abs(pdist(block) - pdist(ranges)).max())
    assert moved == 0.0, f'the constant mask moved a distance by {moved}'
    return 'all-ones mask leaves every pairwise distance identical'


def test_the_two_analysis_readers_do_not_restate_the_cap():
    """They take the default. A literal here is how the caps drift apart."""
    bad = []
    for name in ('cell_field_maps.py', 'path_activations.py'):
        src = open(os.path.join(REPO, 'analysis', name)).read()
        for line in src.splitlines():
            if 'lidar_max_range=' in line or 'lidar_sentinel=' in line:
                bad.append(f'{name}: {line.strip()}')
    assert not bad, 'the cap is restated instead of taken from channels:\n  ' \
                    + '\n  '.join(bad)
    return 'the maps and the route encode take channels.py\u2019s default'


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
