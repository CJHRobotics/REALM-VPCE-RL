"""The alpha sweep's measurements, against a response whose answer is known.

A clip at alpha keeps the floor where the response is at or above alpha of
that cell's peak, so for an exactly Gaussian field both quantities have a
closed form and neither is a matter of opinion:

    area above alpha * peak   =  2 pi sigma^2 ln(1/alpha)
    share of the response kept = 1 - alpha

The second is the one worth testing hardest. It is exact, it has no sigma in
it, and it says that a cut at 0.5 of peak throws away half of what an honest
field ever answers -- which is the whole reason the sweep exists.

    python3 tests/test_alpha_sweep.py
"""

import json
import math
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))

import numpy as np                                             # noqa: E402

import matplotlib                                              # noqa: E402
matplotlib.use('Agg')

from alpha_sweep import (arena_facts, clip_facts, coverage_map,  # noqa: E402
                         ellipses_from_mask, parse_alphas, pick_cells)
from realm_tools.place_cell_lib.rules import field_shape       # noqa: E402

BIN = 0.1
SIGMA = 2.0
# Tracked in the repo, so the subprocess tests need no collected dataset.
ARENA = 'circ_lm10_r10_o10_tex'


def synthetic_bank(path, n=8):
    """A bank with the columns the sweep reads, and nothing else.

    The real banks live under data/, which is not tracked, so a test that
    read one would pass here and fail on a fresh checkout. Everything the
    sweep touches is geometry, so inventing it is enough and the arena XML
    it is drawn over is the real one.
    """
    import pandas as pd
    rng = np.random.default_rng(0)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a = np.linspace(0.6, 3.0, n)
    pd.DataFrame(dict(
        cell_index=np.arange(n),
        scale=np.arange(n) % 5,
        n_members=rng.integers(20, 200, n),
        area_env_m2=np.pi * a * (0.7 * a),
        radius_env_m=a,
        area_eff_m2=np.pi * a * (0.7 * a) * np.linspace(2, 12, n),
        semi_major_m=a, semi_minor_m=0.7 * a,
        elongation=np.full(n, 1 / 0.7),
        orientation_rad=ang,
        centroid_x=6.0 * np.cos(ang), centroid_y=6.0 * np.sin(ang),
    )).to_csv(path, index=False)
    return path


def gaussian(cx=0.0, cy=0.0, sigma=SIGMA, half=15.0, bin_m=BIN):
    """(map, in_env) for one exact Gaussian on a square of floor.

    The centre sits on a bin centre, so the peak bin holds exactly 1 and the
    measured peak is the analytic one. Without that the discretised peak is
    a little under 1 and every ratio measured against it drifts.
    """
    g = np.arange(-half, half + bin_m / 2, bin_m)
    GX, GY = np.meshgrid(g, g, indexing='ij')
    m = np.exp(-((GX - cx) ** 2 + (GY - cy) ** 2) / (2 * sigma ** 2))
    return m.astype(np.float32), np.ones_like(m, dtype=bool)


def test_keep_is_one_minus_alpha():
    m, in_env = gaussian()
    for a in (0.1, 0.2, 0.35, 0.5):
        got = clip_facts(m, in_env, BIN ** 2, a)['keep']
        assert abs(got - (1 - a)) < 0.01, f'alpha {a}: kept {got}, want {1-a}'
    return 'a Gaussian field keeps 1 - alpha of its response'


def test_area_matches_the_closed_form():
    m, in_env = gaussian()
    for a in (0.1, 0.2, 0.35, 0.5):
        want = 2 * math.pi * SIGMA ** 2 * math.log(1 / a)
        got = clip_facts(m, in_env, BIN ** 2, a)['area']
        assert abs(got - want) / want < 0.02, f'alpha {a}: {got} vs {want}'
    return 'area above alpha of peak is 2 pi sigma^2 ln(1/alpha)'


def test_one_blob_is_one_region():
    m, in_env = gaussian()
    f = clip_facts(m, in_env, BIN ** 2, 0.5)
    assert f['nc'] == 1 and f['cc'] == 1.0, f
    return 'a single field reports one region holding all of it'


def test_two_blobs_are_told_apart():
    a, in_env = gaussian(cx=-8.0, sigma=2.0)
    b, _ = gaussian(cx=8.0, sigma=1.0)
    f = clip_facts(np.maximum(a, b), in_env, BIN ** 2, 0.5)
    assert f['nc'] == 2, f
    # Both peak at 1, so the cut takes both; the wider one is 4x the area.
    assert 0.75 < f['cc'] < 0.85, f
    return 'two separated blobs give two regions and cc below 1'


def test_a_pedestal_is_what_alpha_removes():
    """The case the sweep is for: a spike on a plateau that reaches everywhere.

    At a low alpha the mask is the whole floor and the cell is useless as a
    place cell. At a high one it is the spike. Nothing about the field has
    changed between the two, only where the boundary was drawn.
    """
    spike, in_env = gaussian(sigma=0.8)
    m = np.maximum(spike, 0.25)
    wide = clip_facts(m, in_env, BIN ** 2, 0.2)
    tight = clip_facts(m, in_env, BIN ** 2, 0.5)
    floor = float(in_env.sum()) * BIN ** 2
    assert wide['area'] > 0.98 * floor, wide
    assert tight['area'] < 0.02 * floor, tight
    return 'a pedestal fills the floor at alpha 0.2 and vanishes at 0.5'


def test_dead_floor_is_counted_over_every_cell():
    """`dead` is the share of floor no cell reaches, which bounds alpha."""
    a, in_env = gaussian(cx=-8.0, cy=-8.0, sigma=1.0)
    b, _ = gaussian(cx=8.0, cy=8.0, sigma=1.0)
    maps = np.stack([a, b])
    lo = arena_facts(maps, in_env, BIN ** 2, 0.05)
    hi = arena_facts(maps, in_env, BIN ** 2, 0.5)
    assert lo['dead'] < hi['dead'], (lo, hi)
    assert hi['dead'] > 0.9, hi
    assert lo['cover_mean'] > hi['cover_mean'], (lo, hi)
    return 'raising alpha raises the floor no cell covers'


def test_a_silent_cell_covers_nothing():
    """0 >= 0 would otherwise put a dead cell on at every point."""
    m, in_env = gaussian()
    maps = np.stack([m, np.zeros_like(m)])
    f = arena_facts(maps, in_env, BIN ** 2, 0.5)
    assert f['cover_med'] <= 1, f
    return 'a cell with no response is on nowhere, not everywhere'


def test_alphas_parse_both_ways():
    a = parse_alphas('0.05:0.50:0.05')
    assert len(a) == 10 and a[0] == 0.05 and a[-1] == 0.5, a
    assert parse_alphas('0.1,0.25') == [0.1, 0.25]
    return 'lo:hi:step and a comma list both parse'


def test_every_cell_is_the_default():
    import pandas as pd
    with tempfile.TemporaryDirectory() as d:
        bank = pd.read_csv(synthetic_bank(os.path.join(d, 'b.csv'), n=20))
    assert pick_cells(bank, 0) == list(range(20)), pick_cells(bank, 0)
    return 'per_scale 0 draws the whole library, in index order'


def test_picked_cells_span_the_scales():
    import pandas as pd
    with tempfile.TemporaryDirectory() as d:
        bank = pd.read_csv(synthetic_bank(os.path.join(d, 'b.csv'), n=20))
    cells = pick_cells(bank, 2)
    scales = bank.set_index('cell_index').loc[cells, 'scale']
    assert set(scales.unique()) == set(bank['scale'].unique()), sorted(set(scales))
    assert pick_cells(bank, 2, want=['3', '7']) == [3, 7]
    return f'{len(cells)} cells drawn, every scale represented'


def test_the_page_builds_and_leaves_no_token():
    """alpha_viewer substitutes by token, so an unreplaced one is a bug."""
    with tempfile.TemporaryDirectory() as d:
        sub = subprocess.run(
            [sys.executable, f'{REPO}/analysis/alpha_sweep.py',
             '--arena', ARENA, '--demo', '--ensemble', f'{d}/lib.h5',
             '--bank', synthetic_bank(f'{d}/lib_bank.csv'),
             '--cells', '1,6', '--alphas', '0.1,0.4',
             '--tile-px', '60', '--out-dir', d],
            capture_output=True, text=True)
        assert sub.returncode == 0, sub.stderr[-800:]
        facts = [f for f in os.listdir(d) if f.endswith('_alpha_facts.json')]
        assert len(facts) == 1, os.listdir(d)
        with open(os.path.join(d, facts[0])) as fh:
            j = json.load(fh)
        assert j['demo'] is True and len(j['frames']) == 2, j['frames']
        # The page's sort reads these, and a missing key sorts as -1 rather
        # than failing, so an absent one would be invisible in the browser.
        for c in j['cells']:
            assert set(c) >= {'cell', 'scale', 'lobes', 'a_env', 'a_eff',
                              'spread'}, c
        for fr in j['frames']:
            for c in fr['cells']:
                assert set(c) == {'area', 'keep', 'cc', 'nc'}, c
        sub = subprocess.run(
            [sys.executable, f'{REPO}/analysis/alpha_viewer.py',
             '--facts', os.path.join(d, facts[0]), '--embed'],
            capture_output=True, text=True)
        assert sub.returncode == 0, sub.stderr[-800:]
        with open(os.path.join(d, 'alpha_sweep.html')) as fh:
            html = fh.read()
        for tok in ('__TITLE__', '__PICKER__', '__LIBS__'):
            assert tok not in html, tok
        assert 'data:image/png;base64,' in html
    return 'the sweep writes sprites and facts, and the page embeds them'


def test_every_sprite_has_the_same_layout():
    """The page slices one tile grid, so a frame of another size would shear."""
    from PIL import Image
    with tempfile.TemporaryDirectory() as d:
        sub = subprocess.run(
            [sys.executable, f'{REPO}/analysis/alpha_sweep.py',
             '--arena', ARENA, '--demo', '--ensemble', f'{d}/lib.h5',
             '--bank', synthetic_bank(f'{d}/lib_bank.csv'),
             '--cells', '0,3,6', '--alphas', '0.1,0.3,0.5',
             '--tile-px', '60', '--out-dir', d],
            capture_output=True, text=True)
        assert sub.returncode == 0, sub.stderr[-800:]
        sizes = {Image.open(os.path.join(d, f)).size
                 for f in sorted(os.listdir(d)) if f.endswith('_sprite.png')}
        assert len(sizes) == 1, sizes
    return f'every alpha renders one {sizes.pop()} sheet'


def _grid(n=240, span=6.0):
    xc = np.linspace(-span, span, n)
    yc = np.linspace(-span, span, n)
    bin_m = xc[1] - xc[0]
    return dict(xc=xc, yc=yc, bin_area=bin_m ** 2,
                in_env=np.ones((n, n), dtype=bool)), xc, yc


def _tilted_gaussian(xc, yc, sx=1.2, sy=0.5, deg=30.0):
    XX, YY = np.meshgrid(xc, yc, indexing='ij')
    t = math.radians(deg)
    u = math.cos(t) * XX + math.sin(t) * YY
    v = -math.sin(t) * XX + math.cos(t) * YY
    return np.exp(-(u ** 2 / (2 * sx ** 2) + v ** 2 / (2 * sy ** 2)))


def test_the_sweep_ellipse_is_the_fit_estimator():
    """At alpha = ACT_THRESH it must reproduce field_shape exactly.

    The sweep refits the ellipse to whatever the clip leaves. If that is a
    different estimator from the one the bank was built with, the sweep and
    the bank stop being comparable and the frame at 0.5 silently disagrees
    with the library it came from.
    """
    G, xc, yc = _grid()
    resp = _tilted_gaussian(xc, yc)
    keep = resp >= 0.5 * resp.max()
    want = field_shape(keep, G)
    got = ellipses_from_mask(keep, G)
    assert len(got) == 1, f'{len(got)} ellipses for one blob'
    cx, cy, a, b, th = got[0]
    for name, g, w in (('a', a, want['a']), ('b', b, want['b']),
                       ('theta', th, want['theta'])):
        assert abs(g - w) < 1e-12, (name, g, w)
    return 'identical to field_shape on the same mask'


def test_the_sweep_ellipse_tracks_the_clip():
    """It must grow as alpha falls -- the bank's does not move at all."""
    G, xc, yc = _grid()
    resp = _tilted_gaussian(xc, yc)
    peak = resp.max()
    prev, thetas = 0.0, []
    for al in (0.8, 0.6, 0.5, 0.3, 0.1, 0.05):
        (cx, cy, a, b, th), = ellipses_from_mask(resp >= al * peak, G)
        assert a > prev, f'semi-major {a} did not grow below alpha {al}'
        prev = a
        thetas.append(math.degrees(th) % 180.0)
    # One Gaussian has one orientation, whatever the cut.
    assert max(thetas) - min(thetas) < 1.5, thetas
    # And the axis ratio is the Gaussian's, not the cut's.
    assert abs(a / b - 1.2 / 0.5) < 0.05, a / b
    return f'semi-major 0.80 -> {prev:.2f} m as alpha falls, axis ratio held'


def test_each_lobe_of_a_clipped_field_gets_its_own_ellipse():
    G, xc, yc = _grid()
    XX, YY = np.meshgrid(xc, yc, indexing='ij')
    resp = np.maximum(
        np.exp(-((XX - 2.5) ** 2 + YY ** 2) / (2 * 0.45 ** 2)),
        np.exp(-((XX + 2.5) ** 2 + YY ** 2) / (2 * 0.30 ** 2)))
    got = ellipses_from_mask(resp >= 0.5 * resp.max(), G)
    assert len(got) == 2, f'{len(got)} ellipses for two lobes'
    assert got[0][2] >= got[1][2], 'not largest first'
    assert abs(abs(got[0][0]) - 2.5) < 0.1, got[0][0]
    return 'two lobes, two ellipses, largest first'


def test_a_clip_that_leaves_nothing_draws_nothing():
    """No ellipse rather than a fabricated one, and no crash."""
    G, _, _ = _grid(n=60)
    assert ellipses_from_mask(np.zeros((60, 60), dtype=bool), G) == []
    speck = np.zeros((60, 60), dtype=bool)
    speck[10, 10] = speck[10, 11] = True
    assert ellipses_from_mask(speck, G) == [], 'a 2-bin speck got an ellipse'
    return 'empty mask and a sub-three-bin speck both give no ellipse'


def test_the_coverage_map_and_the_summary_are_one_count():
    """The figure and the facts line must not be able to disagree.

    arena_facts reports the median and the dead share as single numbers;
    coverage_map reports the same count per bin. They go through
    active_mask together, and this is what says so.
    """
    a, in_env = gaussian(cx=-4.0, cy=0.0, sigma=1.5)
    b, _ = gaussian(cx=4.0, cy=0.0, sigma=1.5)
    maps = np.stack([a, b])
    for alpha in (0.05, 0.25, 0.5):
        f = arena_facts(maps, in_env, BIN ** 2, alpha)
        cov = coverage_map(maps, in_env, alpha)[in_env]
        assert float(np.median(cov)) == f['cover_med'], (alpha, f)
        assert round(float((cov == 0).mean()), 4) == f['dead'], (alpha, f)
    return 'the per-bin count medians and deads to the summary, at 3 alphas'


def test_coverage_is_zero_off_the_floor():
    """Outside in_env the map holds 0, the same value a dead bin holds.

    They are told apart by the masks the figure is given, never by the
    count, so the count outside has to be the quiet one.
    """
    m, in_env = gaussian()
    cov = coverage_map(np.stack([m]), in_env, 0.5)
    assert cov.shape == in_env.shape, cov.shape
    assert not cov[~in_env].any(), 'a bin outside the arena was counted'
    return 'bins outside the arena count nothing'


def test_coverage_only_falls_as_alpha_rises():
    """A higher clip can only switch cells off, never on -- bin by bin."""
    maps = np.stack([gaussian(cx=x, cy=y, sigma=s)[0]
                     for x, y, s in ((-5, 0, 2.0), (5, 0, 1.0), (0, 5, 3.0))])
    _, in_env = gaussian()
    prev = None
    for alpha in (0.05, 0.1, 0.2, 0.35, 0.5):
        cov = coverage_map(maps, in_env, alpha)
        if prev is not None:
            assert (cov <= prev).all(), f'coverage rose at alpha {alpha}'
        prev = cov
    return 'raising alpha never lights a bin that was dark'


def test_a_silent_cell_adds_nothing_to_the_count():
    """The 0 >= 0 trap again, in the shape the figure draws.

    Ungarded, a cell with no response anywhere is on at every bin and the
    whole map reads one cell higher than it is -- and no bin is ever dead,
    so the figure would show no dead spots at all.
    """
    m, in_env = gaussian(cx=-6.0, cy=-6.0, sigma=1.0)
    live = coverage_map(np.stack([m]), in_env, 0.5)
    with_dead = coverage_map(np.stack([m, np.zeros_like(m)]), in_env, 0.5)
    assert (live == with_dead).all(), 'a silent cell changed the count'
    assert (with_dead[in_env] == 0).any(), 'a silent cell filled the floor'
    return 'a cell with no response leaves every bin count untouched'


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
