"""Size is the only admission rule; this is what it measures.

The rule compares a cell's effective area against bounds scaled by
`eff_scale`, and the whole of that scaling rests on one closed form: for a
Gaussian field the response integral is a fixed multiple of the half-max
footprint, so an honest cell at the footprint ceiling sits exactly at the
effective ceiling and clipping the integral does not tighten the rule for it.
If that multiple is wrong, Rule 9 silently admits or rejects the wrong cells
and nothing else in the pipeline notices.

    python3 tests/test_place_cell_size_rule.py

`test_the_calibration_holds_for_a_gaussian_field` REPLICATES the two lines it
checks rather than calling them -- `environment_readout` needs a device, a
grid and an arena, which is more scaffolding than the arithmetic is worth.
The lines it mirrors are the clipped mean in `environment_readout` and the
`area_eff` division in `prepare_candidates`; if either changes shape, this
test keeps passing and the real path is what to re-read.
"""

import importlib.util
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Loaded by path, not as realm_tools.place_cell_lib.rules: the package
# __init__ imports the k-means/GMM module and so needs sklearn, which the
# agglomerative path does not.
_spec = importlib.util.spec_from_file_location(
    'vpce_rules', os.path.join(REPO, 'realm_tools', 'place_cell_lib', 'rules.py'))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def cfg(**kw):
    C = dict(R.DEFAULT_CFG)
    C.update(kw)
    return C


# ---------------------------------------------------------------- the form

def test_eff_scale_matches_the_closed_form():
    """(1 - a) / ln(1/t), and 1 / ln(1/t) when nothing is clipped."""
    for t in (0.25, 0.5, 0.75):
        for a in (0.0, 0.25, 0.5, 0.9):
            got = R.eff_scale(cfg(ACT_THRESH=t, AREA_EFF_ALPHA=a))
            want = (1.0 - a) / math.log(1.0 / t)
            assert abs(got - want) < 1e-12, (t, a, got, want)
        got = R.eff_scale(cfg(ACT_THRESH=t, AREA_EFF_ALPHA=None))
        assert abs(got - 1.0 / math.log(1.0 / t)) < 1e-12, (t, got)
    return 'the ratio is (1-alpha)/ln(1/t), untruncated 1/ln(1/t)'


def test_the_untruncated_scale_is_the_factor_the_module_hard_coded():
    """Backward compatibility: AREA_EFF_ALPHA=None must reproduce /LN2."""
    got = R.eff_scale(cfg(ACT_THRESH=0.5, AREA_EFF_ALPHA=None))
    assert abs(got - 1.0 / R.LN2) < 1e-12, got
    # And the default clip halves it exactly, at ACT_THRESH 0.5.
    clipped = R.eff_scale(cfg(ACT_THRESH=0.5, AREA_EFF_ALPHA=0.5))
    assert abs(clipped - 0.5 / R.LN2) < 1e-12, clipped
    assert abs(got / clipped - 2.0) < 1e-12
    return f'untruncated {got:.4f} = 1/ln2, clipped {clipped:.4f}, ratio 2'


def test_a_bad_threshold_or_alpha_is_refused():
    bad = 0
    for kw in (dict(ACT_THRESH=0.0), dict(ACT_THRESH=1.0), dict(ACT_THRESH=-1),
               dict(AREA_EFF_ALPHA=1.0), dict(AREA_EFF_ALPHA=-0.1),
               dict(AREA_EFF_ALPHA=2.5)):
        try:
            R.eff_scale(cfg(**kw))
        except ValueError:
            bad += 1
            continue
        raise AssertionError(f'{kw} was accepted')
    return f'{bad} out-of-range settings raise rather than scaling silently'


# ------------------------------------------------------- against a readout

def _readout(sigma, t, a, spacing=0.01, half_width=4.0):
    """area_eff, area_eff_full and the half-max footprint for one Gaussian."""
    g = np.arange(-half_width, half_width, spacing)
    XX, YY = np.meshgrid(g, g, indexing='ij')
    u = np.exp(-(XX ** 2 + YY ** 2) / (2.0 * sigma ** 2)).ravel()
    samp_area = float(u.size) * spacing ** 2
    peak = u.max()
    mean_full = u.mean()
    mean_clip = mean_full if a is None else np.where(u >= a * peak, u, 0.0).mean()
    return (mean_clip / peak * samp_area,
            mean_full / peak * samp_area,
            float((u >= t * peak).sum()) * spacing ** 2)


def test_the_calibration_holds_for_a_gaussian_field():
    """area_eff / footprint must equal eff_scale, which is the whole claim."""
    worst = 0.0
    for a in (0.5, 0.25, None):
        for sigma in (0.3, 0.6, 1.0):
            ae, _, fp = _readout(sigma, 0.5, a)
            want = R.eff_scale(cfg(ACT_THRESH=0.5, AREA_EFF_ALPHA=a))
            err = abs(ae / fp - want) / want
            worst = max(worst, err)
            assert err < 0.01, (a, sigma, ae / fp, want, err)
    return f'worst relative error {worst:.2e} over alpha and sigma'


def test_the_clipped_integral_cannot_exceed_its_footprint():
    """alpha * footprint <= area_eff <= footprint, at alpha = ACT_THRESH.

    This is the bound that costs the rule its blindness to spread, so it is
    asserted rather than left as a remark: on the thresholded set the
    normalised response lies in [alpha, 1], and no cell escapes that.
    """
    for sigma in (0.2, 0.5, 1.0, 2.0):
        ae, _, fp = _readout(sigma, 0.5, 0.5)
        assert 0.5 * fp - 1e-9 <= ae <= fp + 1e-9, (sigma, ae, fp)
    return 'the clipped integral stays between half the footprint and all of it'


def test_the_clip_gives_up_the_sprawl_it_was_added_to_catch():
    """A plateau under a spike reads small clipped and huge untruncated.

    Not a defect -- a decision. The clipped measure is what Rules 8 and 9
    read, so this cell is admitted; `area_eff_full_m2` is written so that it
    stays auditable. If this test ever fails because the two agree, the clip
    stopped doing what AREA_EFF_ALPHA says it does.
    """
    spacing = 0.01
    g = np.arange(-4.0, 4.0, spacing)
    XX, YY = np.meshgrid(g, g, indexing='ij')
    d2 = XX ** 2 + YY ** 2
    u = (0.30 * np.exp(-d2 / (2.0 * 3.0 ** 2))
         + 1.0 * np.exp(-d2 / (2.0 * 0.12 ** 2))).ravel()
    samp_area = float(u.size) * spacing ** 2
    peak = u.max()
    clipped = np.where(u >= 0.5 * peak, u, 0.0).mean() / peak * samp_area
    full = u.mean() / peak * samp_area
    fp = float((u >= 0.5 * peak).sum()) * spacing ** 2
    assert clipped <= fp + 1e-9, (clipped, fp)
    assert full > 20 * clipped, (full, clipped)
    return (f'plateau+spike: clipped {clipped:.3f} m^2 vs untruncated '
            f'{full:.1f} m^2 ({full/clipped:.0f}x)')


# ------------------------------------------------------------ the settings

def test_the_default_is_effective_at_a_fifteen_percent_ceiling():
    C = R.resolve_cfg()
    assert C['SIZE_MEASURE'] == 'effective', C['SIZE_MEASURE']
    assert C['AREA_EFF_ALPHA'] == 0.50, C['AREA_EFF_ALPHA']
    assert C['RULE9_AREA_FRAC'] == 0.15, C['RULE9_AREA_FRAC']
    # A Gaussian field is admitted up to a 15% FOOTPRINT, which is what the
    # ceiling is meant to mean; the effective bound is that times eff_scale.
    eff = R.eff_scale(C)
    assert abs(eff - 0.5 / R.LN2) < 1e-12, eff
    return (f'effective, alpha 0.50, ceiling 15% of the floor '
            f'(x{eff:.3f} on the integral)')


def test_the_removed_rules_left_no_parameters_behind():
    """Rules 1, 2, 11 and 12 are gone, not merely switched off."""
    C = R.resolve_cfg()
    for k in ('CC_FRAC_MIN', 'SPLIT_HALF_IOU_MIN', 'SAME_SCALE_SEPARATION',
              'SAME_SCALE_COMPETITION', 'TILING_FRAC_MIN'):
        assert k not in C, f'{k} is still a configuration key'
    for fn in ('rule11_competition', 'rule12_tiling', '_index_mask'):
        assert not hasattr(R, fn), f'{fn} is still defined'
    # What they measured is still measured.
    assert hasattr(R, 'scale_coverage'), 'coverage is no longer computed'
    assert hasattr(R, 'largest_component_fraction'), 'cc_frac is no longer computed'
    assert hasattr(R, 'mask_iou'), 'split-half IoU is no longer computed'
    return 'no parameters, functions still there for the measurements'


def test_a_size_measure_that_reads_a_position_is_refused():
    """'area' was the paper's and is gone: it selects on ground truth."""
    src = open(os.path.join(REPO, 'realm_tools', 'place_cell_lib',
                            'rules.py'), encoding='utf-8').read()
    assert "SIZE_MEASURE must be 'effective' or 'members'" in src, \
        'the SIZE_MEASURE guard no longer names exactly two measures'
    assert "== 'area'" not in src, "'area' is still a live size measure"
    return "only 'effective' and 'members' are accepted"


def test_every_caller_unpacks_the_readout_correctly():
    """environment_readout's return arity, against every call site in the repo.

    This exists because the arity was changed in one place and a caller in
    analysis/cell_field_maps.py was left at five, which ran for a whole fit
    before failing in the figure step with "too many values to unpack". The
    readout is called from scripts that need a GPU and a 7 GB feature matrix,
    so nothing cheap exercises them; an AST walk does.
    """
    import ast

    rules_src = open(os.path.join(REPO, 'realm_tools', 'place_cell_lib',
                                  'rules.py'), encoding='utf-8').read()
    arity = None
    for node in ast.walk(ast.parse(rules_src)):
        if (isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple)
                and any(getattr(e, 'id', '') == 'out_all'
                        for e in node.value.elts)):
            arity = len(node.value.elts)
    assert arity, 'could not find the readout return'

    seen = 0
    for dirpath, dirnames, filenames in os.walk(REPO):
        # Skip the vendored trees: a virtualenv in the repo holds thousands
        # of site-packages files, none of them a call site, and walking them
        # is most of this test's runtime.
        dirnames[:] = [d for d in dirnames
                       if d not in ('.git', '__pycache__', 'figures', 'data')
                       and not d.startswith(('venv', '.venv', 'env-'))]
        for fn in filenames:
            if not fn.endswith('.py'):
                continue
            path = os.path.join(dirpath, fn)
            try:
                tree = ast.parse(open(path, encoding='utf-8').read())
            except (SyntaxError, UnicodeDecodeError, OSError):
                # Not every .py in the tree is this project's source: a
                # vendored or generated file that will not decode is not a
                # call site, and refusing to walk past it would make this
                # test fail for a reason unrelated to the readout.
                continue
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Assign)
                        and isinstance(node.value, ast.Call)):
                    continue
                f = node.value.func
                if getattr(f, 'attr', getattr(f, 'id', '')) != 'environment_readout':
                    continue
                tgt = node.targets[0]
                got = len(tgt.elts) if isinstance(tgt, (ast.Tuple, ast.List)) else 1
                rel = os.path.relpath(path, REPO)
                assert got == arity, (f'{rel}:{node.lineno} unpacks {got} '
                                      f'values, the readout returns {arity}')
                seen += 1
    assert seen >= 2, f'only found {seen} call sites; the walk is not reaching them'
    return f'{seen} call sites all unpack {arity} values'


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
