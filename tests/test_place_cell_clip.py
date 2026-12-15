"""The clip: a place cell silent outside its own field.

The claim the whole thing rests on is that a cut in feature space and a cut
on the response are the same cut. The response falls monotonically with
distance, so

    d <= r_i    where    r_i^2 = d_min^2 + 2 sigma^2 ln(1/alpha)

and

    raw >= alpha * peak    where    peak = exp(-d_min^2 / 2 sigma^2)

select the same points, which is why the encoder needs one level per cell
and no distance. `test_a_level_is_a_radius` checks that directly.

The rest is the plumbing that would fail silently: clipping on the wrong
side of the normalization, an ensemble asked for a clip it has no peaks
for, and an old library quietly encoding differently after the change.

    python3 tests/test_place_cell_clip.py
"""

import math
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np                                             # noqa: E402

from realm_tools.place_cell_lib.place_cells import (           # noqa: E402
    VisualPlaceCellEnsemble, apply_clip, rbf_activations)

D, K, N = 32, 24, 40


def library(seed=0):
    """(features, centers, radii, peaks) for a small synthetic ensemble."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(K, D)).astype(np.float32)
    feats = rng.normal(size=(N, D)).astype(np.float32)
    radii = rng.uniform(1.5, 4.0, K).astype(np.float32)
    raw = rbf_activations(feats, centers, radii, normalize=None)
    return feats, centers, radii, raw.max(axis=0)


def test_a_level_is_a_radius():
    """raw >= alpha*peak and d <= r_i pick out the same observations."""
    feats, centers, radii, peaks = library()
    d2 = ((feats[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    d_min2 = d2.min(axis=0)
    for alpha in (0.05, 0.2, 0.5, 0.9):
        by_level = rbf_activations(feats, centers, radii,
                                   normalize=None) >= alpha * peaks
        r2 = d_min2 + 2 * radii.astype(np.float64) ** 2 * math.log(1 / alpha)
        by_radius = d2 <= r2 + 1e-6
        assert np.array_equal(by_level, by_radius), alpha
    return 'a cut on the response is a cut at r_i in feature space'


def test_hard_keeps_and_soft_slides():
    raw = np.array([[0.0, 0.1, 0.5, 0.9]])
    thr = np.array([0.4, 0.4, 0.4, 0.4])
    hard = apply_clip(raw.copy(), thr, 'hard')
    soft = apply_clip(raw.copy(), thr, 'soft')
    assert np.allclose(hard, [[0, 0, 0.5, 0.9]]), hard
    assert np.allclose(soft, [[0, 0, 0.1, 0.5]]), soft
    # Both reach zero at the same place, which is the point of having two.
    assert np.array_equal(hard > 0, soft > 0)
    return 'hard keeps the value, soft subtracts the level, same support'


def test_an_unknown_mode_is_refused():
    try:
        apply_clip(np.ones((1, 2)), np.zeros(2), 'clamp')
    except ValueError as exc:
        assert 'clamp' in str(exc), exc
        return 'a misspelt clip mode raises rather than passing through'
    raise AssertionError('no error for an unknown clip mode')


def test_the_clip_runs_before_the_normalization():
    """Applied after, it would test a share against a raw level."""
    feats, centers, radii, peaks = library()
    thr = 0.3 * peaks
    out = rbf_activations(feats, centers, radii, normalize='row',
                          thresholds=thr)
    raw = rbf_activations(feats, centers, radii, normalize=None)
    sums = out.sum(axis=1)
    live = (raw >= thr).any(axis=1)
    assert np.allclose(sums[live], 1.0), sums[live][:3]
    assert np.all(sums[~live] == 0.0), sums[~live][:3]
    # Zero exactly where the RAW response was under the level, not where
    # the normalized share was.
    assert np.array_equal(out > 0, raw >= thr)
    return 'the surviving row sums to 1 and is zero on the raw cut'


def test_a_place_no_cell_covers_comes_back_silent():
    """Row normalization must not invent a unit of evidence from nothing."""
    feats, centers, radii, peaks = library()
    out = rbf_activations(feats, centers, radii, normalize='row',
                          thresholds=0.95 * peaks)
    silent = out.sum(axis=1) == 0
    assert silent.any(), 'nothing went silent at alpha 0.95; widen the test'
    assert (out[silent] == 0).all()
    return f'{silent.sum()} of {len(out)} observations silent at alpha 0.95'


def test_clipping_sparsifies():
    feats, centers, radii, peaks = library()
    dense = rbf_activations(feats, centers, radii, normalize='row')
    assert (dense > 0).all(), 'an unclipped Gaussian answers everywhere'
    on = [( rbf_activations(feats, centers, radii, normalize='row',
                            thresholds=a * peaks) > 0).mean()
          for a in (0.05, 0.2, 0.5)]
    assert on[0] > on[1] > on[2], on
    assert on[2] < 0.5, on
    return f'share of cells on: {on[0]:.2f}, {on[1]:.2f}, {on[2]:.2f}'


def test_an_ensemble_without_peaks_refuses_a_clip():
    _, centers, radii, _ = library()
    ens = VisualPlaceCellEnsemble(centers, radii)
    assert ens.alpha == 0.0 and ens.thresholds is None
    try:
        ens.set_clip(0.2)
    except ValueError as exc:
        assert 'ensemble_peaks' in str(exc), exc
        return 'asking for a clip with no peaks names the job that adds them'
    raise AssertionError('a clip was accepted with no peak to clip against')


def test_alpha_out_of_range_is_refused():
    _, centers, radii, peaks = library()
    ens = VisualPlaceCellEnsemble(centers, radii, peaks=peaks)
    for bad in (-0.1, 1.0, 2.5):
        try:
            ens.set_clip(bad)
        except ValueError:
            continue
        raise AssertionError(f'alpha={bad} was accepted')
    return 'alpha outside [0, 1) raises'


def test_the_ensemble_applies_its_own_clip():
    feats, centers, radii, peaks = library()
    ens = VisualPlaceCellEnsemble(centers, radii, peaks=peaks)
    dense = ens.activate(feats)
    ens.set_clip(0.3)
    sparse = ens.activate(feats)
    want = rbf_activations(feats, centers, radii, normalize='row',
                           thresholds=0.3 * peaks)
    assert np.allclose(sparse, want)
    assert (sparse == 0).sum() > 0 and (dense == 0).sum() == 0
    return 'activate honours the ensemble\'s alpha without being told'


def test_the_h5_carries_peaks_and_alpha():
    feats, centers, radii, peaks = library()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'lib.h5')
        VisualPlaceCellEnsemble(centers, radii, channels=('hog',),
                                scales=(1.0,), peaks=peaks,
                                alpha=0.25, clip='soft').save(p)
        back = VisualPlaceCellEnsemble.load(p)
        assert back.alpha == 0.25 and back.clip == 'soft'
        assert np.allclose(back.peaks, peaks, atol=1e-6)
        assert np.allclose(back.activate(feats),
                           rbf_activations(feats, centers, radii,
                                           normalize='row',
                                           thresholds=0.25 * peaks,
                                           clip='soft'), atol=1e-6)
    return 'peaks, alpha and clip survive a save and load'


def test_a_library_without_them_still_loads_unclipped():
    """Every ensemble written before the change has neither, and must not
    start encoding differently because the reader learned about them."""
    import h5py
    feats, centers, radii, _ = library()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'old.h5')
        with h5py.File(p, 'w') as f:
            f.create_dataset('centers', data=centers)
            f.create_dataset('radii', data=radii)
            f.create_dataset('scales', data=np.array([1.0]))
            f.attrs['channels'] = 'hog'
            f.attrs['n_cells'] = K
        back = VisualPlaceCellEnsemble.load(p)
        assert back.peaks is None and back.alpha == 0.0
        assert np.allclose(back.activate(feats),
                           rbf_activations(feats, centers, radii,
                                           normalize='row'), atol=1e-6)
    return 'an ensemble with no peaks loads unclipped and encodes as before'


def test_the_observation_stays_in_the_box():
    """WebotsEnv declares Box(0, 1, (K,)); a clip must not break that."""
    feats, centers, radii, peaks = library()
    for mode in ('hard', 'soft'):
        ens = VisualPlaceCellEnsemble(centers, radii, peaks=peaks,
                                      alpha=0.3, clip=mode)
        out = ens.activate(feats)
        assert out.min() >= 0.0 and out.max() <= 1.0, (mode, out.min(), out.max())
        sums = out.sum(axis=1)
        # 1 where some cell answered, 0 where none did. Both are inside the
        # Box; neither is outside it.
        assert np.all(np.isclose(sums, 1.0) | (sums == 0.0)), (mode, sums[:5])
    return 'clipped observations are non-negative and fit [0, 1]'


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
