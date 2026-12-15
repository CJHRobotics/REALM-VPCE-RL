"""Agglomerative place-field construction under a single admission rule.

Ward linkage over the feature distances builds a tree; every node in the
size window is a candidate field; SIZE IS THE ONLY RULE THAT REJECTS ONE.

    Rule 4  spatial weighting merge cost = feature distance + lambda * space
    Rule 7  anisotropy        fields described by two axes + orientation
    Rule 8  size floor        nothing smaller than the smallest measured field
    Rule 9  size ceiling      nothing larger than the largest measured field

ONE RULE ADMITS A FIELD, and it is the whole of admission:

    size range    Rules 8 and 9 — the field is neither smaller than the
                  smallest nor larger than the largest measured field,
                  measured on whichever quantity SIZE_MEASURE names.

Rule 4 is a merge cost, not an admission test, and at the default LAMBDA = 0
it contributes nothing. Rule 7 describes an admitted field; it never rejects
one.

Rules 1, 2, 3, 5, 6, 10, 11 and 12 are not implemented. Rules 1, 2, 11 and 12
were implemented and are gone as of 15 December 2026; each had already been
switched off by default, and `analysis/fit_place_fields.py` turned all four
off in every preset, so removing them changes no library built after the
dates in the git history. What they measured, they still measure:

    contiguity    `cc_frac` and `n_components` per field, in the bank.
    reliability   `split_half_iou` per field, in the bank.
    tiling        per-scale floor coverage, in `report['coverage']`.

Competition (Rule 11) left no measurement behind because it never made one:
it only chose between fields. Without it a node and its own ancestors can
both be admitted, so admitted fields are nested and correlated by
construction. That is intended for a multiscale library; `--scale` narrows
the band selection when it is not.

MEASURING IS NOT FILTERING. That distinction is the whole design of this
module, and it is why the three columns above outlive the rules that used to
read them. Distance-to-the-wall is the oldest instance: it never enters any
merge or admission decision, and is computed only as a reported measurement,
because the claim under test is that wall-dependent field size *emerges*
from the features.

Compute notes
-------------
The two heavy steps run on GPU when one is available:

  * the N x N feature Gram matrix (the dominant cost, ~5e16 MACs for the
    full 59632-d configuration at N = 30147), and
  * the environment readout, an (N x D) @ (D x n_cand) product per run.

Ward linkage itself is sequential and stays in scipy on the CPU. The
feature distance matrix is computed once per channel configuration and
reused across every lambda, since Rule 4 only adds a positional term.
"""

import os
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy import ndimage

# The constant that relates the two size measures. A Gaussian field's total
# response over its peak is its half-max footprint divided by ln 2, so
# untruncated area_eff = area_env / LN2 exactly for an honest field. Once the
# integral is cut at AREA_EFF_ALPHA the factor is no longer 1/ln 2; see
# `eff_scale` and AREA_EFF_NOTE.
LN2 = float(np.log(2.0))

# The contiguity level `frag_rate` is reported against. It is NOT a rule: no
# field is rejected for falling below it. It was Rule 1's CC_FRAC_MIN until
# 15 December 2026 and is kept at the same value so the reported rate stays
# comparable across that change, and so field_plots reads the same number.
FRAG_REPORT_FRAC = 0.80

try:
    import torch
    _HAS_TORCH = True
except ImportError:                                        # pragma: no cover
    _HAS_TORCH = False


# ---------------------------------------------------------------- config

DEFAULT_CFG = dict(
    # --- environment readout ---------------------------------------------
    # Analysis bin size in metres, and the quantum of every field area: a
    # field's area is its bin count times the bin area, so this sets the
    # resolution of every size statistic downstream -- CV, min/median/max,
    # max/min, coverage, and the shape of the size distribution itself.
    #
    # None = derive it from the collection lattice (`lattice_spacing`) and
    # align bins to that lattice. This is the default because it is the only
    # setting that cannot go stale when an arena changes size.
    #
    # It was a fixed 0.25 m, chosen when the arena was r = 10 and 80 bins
    # across. The landmark sweep dropped to r = 3 and the bin did not follow,
    # so the median field fell from 13 bins to 2 and the smallest to exactly
    # 1 -- a measurement of the grid rather than of the field, with every
    # reported area an integer multiple of one bin. It also silently disabled
    # Rule 8, whose floor (0.035 m^2 in a 28.3 m^2 arena) sat BELOW a single
    # 0.0625 m^2 bin and so could never reject anything. At the lattice that
    # floor is ~43 bins and the rule does what it was written to do.
    #
    # A fixed BIN_M is also an absolute length held against arenas that vary
    # in area, so the quantum as a FRACTION of the arena tracks 1/area: 1.27%
    # of the floor at r = 1.25 against 0.02% at r = 10, a 64x swing sitting
    # directly on fractional coverage, which is one of the quantities the
    # area sweep measures. The lattice spacing is instead solved to hold
    # ~N_TARGET positions in every arena, so it scales as sqrt(area) and the
    # quantum stays a near-constant fraction of the floor.
    #
    # It is simultaneously the finest bin the sampling supports: exactly one
    # sample per bin, hence no empty in-arena bins to punch holes in a mask.
    # Rule 1 needs that -- a mask riddled with empty bins fragments under
    # connected-component analysis and every field would fail contiguity
    # spuriously.
    BIN_M            = None,
    # Place bin CENTRES on the collection lattice instead of spanning the
    # arena with linspace. Only meaningful when BIN_M equals the lattice
    # spacing, and then it is essential: with linspace edges every sampled
    # position falls exactly ON a bin boundary, so floating point scatters
    # neighbours into the same bin and leaves others empty -- a checkerboard
    # of holes that fails contiguity everywhere. None = follow BIN_M: on when
    # BIN_M was derived from the lattice (where it is not optional but
    # required), off when an explicit BIN_M was given. Set True/False to
    # override.
    BIN_ALIGN_TO_LATTICE = None,
    # Shrink the analysed region by the collection keep-out, so every measure
    # is taken over floor that was actually visited. The keep-out is absolute
    # (0.2 m) while arenas vary in size, so at BIN_M = lattice spacing the
    # unsampled ring is 4% of the r = 10 arena and 23% of the r = 1.25 one --
    # a scale-dependent slab of interpolated bins sitting directly on
    # coverage-against-area, which is one of the quantities being measured.
    #
    # None = measure it, as the smallest wall distance any sampled position
    # reaches. This is not cosmetic at a lattice-derived BIN_M. The keep-out
    # was under one bin at 0.25 m and is seven bins wide at 0.029 m, and an
    # unsampled bin holds response 0 while _fill_empty_bins repairs only one
    # bin deep -- so a ring of zeros would truncate and fragment precisely the
    # wall-adjacent fields, and Rule 1 would reject them. Wall-dependent field
    # size is a headline claim, so corrupting the wall-adjacent fields is the
    # worst available failure. Measured: it removes every unsampled in-arena
    # bin (12.9% of the disc, 24.2% of the corridor) and leaves in-arena bins
    # exactly equal to sampled positions.
    IN_ENV_MARGIN_M  = None,
    # Field boundary as a fraction of the field's own peak response. The
    # ephys convention; commonly 0.2 of peak, 0.5 is the stricter reading.
    ACT_THRESH       = 0.50,
    # Field width in feature space: percentile of within-node pairwise
    # distance. The max is an outlier statistic (one stray member sets the
    # width), so a high percentile is used instead.
    SIGMA_PCTL       = 90,
    SIGMA_MAX_MEMBERS = 512,       # subsample cap for the percentile

    # How a node's width becomes a field extent.
    #
    #   'pairwise'  sigma = SIGMA_PCTL of within-node pairwise distance, and
    #               the mask is ACT_THRESH of the node's own peak. This is
    #               the rule everything published so far was built with.
    #
    #   'quantile'  the mask is placed directly at EXTENT_PCTL of the node's
    #               own centroid-distance distribution, by solving for the
    #               sigma that puts the ACT_THRESH cut exactly there.
    #
    # 'pairwise' fails in a way that is invisible until you test it against a
    # known answer. The mask sits at d <= sqrt(d_min^2 + 2 sigma^2 ln(1/T)),
    # where d_min is the closest any location gets to the centroid. As
    # dimensionality rises, distances concentrate: d_min grows toward the
    # global mean distance and the spread of d across the arena shrinks, so
    # that cut engulfs the whole floor unless sigma is far *below* d_min.
    # No percentile of a within-node distance distribution can deliver that
    # -- every member is at least d_min from the centroid, so every such
    # percentile is too large by construction. The statistic is not merely
    # mistuned; it cannot reach the right value.
    #
    # Measured by run_field_recovery.py across all six channels: construct an
    # ideal place cell (a disc of floor of known size and position), hand the
    # model its views, and compare what comes back.
    #
    #   given a 1 m ideal place cell   'pairwise'  6.9 - 10.0 m
    #                                  'quantile'  0.96 - 1.37 m
    #   area error, pooled             'pairwise'  x20 to x68
    #                                  'quantile'  x0.82 to x1.52
    #   ideal cells admitted           'pairwise'  0 - 20%
    #                                  'quantile'  75 - 100%
    #
    # EXTENT_PCTL = 80, from run_extent_validation.py (job 494145, 29
    # September 2026): ideal cells at every scale and 24 sites, in all eight
    # arenas and six channels, drawn at every q from 5 to 100 and scored on
    # three criteria fixed before the run. Pooled:
    #
    #                    best q (95% CI)   within tolerance   at 65      at 80
    #   overlap (IoU)    80 (75-85)        70-85              0.625      0.692
    #   area ratio       82 (79-85)        75-85              x0.67      x0.95
    #   Youden's J       75                65-85              0.697      0.700
    #
    # Only 75-85 passes all three; 80 is the accuracy peak, nearest the
    # right-size point, and near-best for scales 0-4 and all four wall
    # contours. Below ~70 almost no look-alike floor enters, so the drawn field
    # is simply the inner q% of the group -- at 65, a third too small in area.
    #
    # It was 65 until then, chosen by run_field_recovery.py in the r = 10
    # disc, where small cues in a large room made much of the floor look
    # alike and a tighter cut paid. The best q falls as a space gets more
    # ambiguous -- 85-90 in the r = 3 discs, 40-60 in the corridor without
    # landmarks -- so 80 is a value for these arenas, not a constant of the
    # model. Rebuilding every library at 50, 65 and 80 moved field counts by
    # about 20% per step and left the scales occupied and both wall
    # correlations unchanged.
    #
    # Non-fields excluded from the J count are `split` and `ring`: a cluster
    # described by one centroid cannot represent a two-lobed response -- the
    # centroid sits between the lobes, so the field fills the gap -- and no
    # EXTENT_PCTL repairs it. That is a limit of the single-centroid
    # description, and the route past it is multi-field place cells.
    SIGMA_MODE       = 'quantile',
    EXTENT_PCTL      = 80,

    # --- Rule 4 -----------------------------------------------------------
    # cost(a,b) = d_feature^2 / med(d_feature^2) + LAMBDA * d_xy^2 / med(d_xy^2)
    # Both terms are normalised to unit median, so LAMBDA is a pure relative
    # weight and means the same thing for every channel. LAMBDA = 0 is the
    # feature-only rule.
    LAMBDA           = 0.0,

    # --- What a field is -------------------------------------------------
    # 'subfield' (the paper's model): a cluster's mask is split into its
    # 8-connected regions, every region at least as large as the Rule 8 floor
    # is a SUBFIELD, and each subfield is a candidate field of its own -- its
    # own area, centre, ellipse and scale, tested on size and competing on
    # its own. Fragments below the floor are not fields. A cluster with two
    # or more selected subfields is a multifield unit. Rule 1 (contiguity)
    # does not apply: a field divided among separate regions is kept as its
    # regions, as cells with several fields are.
    # 'cluster': one field per cluster over its whole mask, fragments
    # included. This is what the fit's presets use, so the bank has one row
    # per ensemble cell. Fragmentation is reported per field (cc_frac,
    # n_components) and rejects nothing -- Rule 1 enforced it here until
    # 15 December 2026. Bank file names say which unit built them (see
    # run_scale_distribution.rules_tag).
    FIELD_UNIT       = 'subfield',

    # --- what "too small" and "too large" are measured ON -----------------
    # TWO METHODS, and both are position-free.
    #
    # 'effective' (the standard) the cell's response integrated over the
    #           samples and divided by its peak, as an area. Integrated only
    #           where the response is at or above AREA_EFF_ALPHA of that
    #           peak -- the same cut the encoder's clip makes -- so size is
    #           admitted on the map the encoder actually emits. See
    #           AREA_EFF_NOTE.
    # 'members' how many sampled locations the node holds. Equivalent in
    #           intent -- members ~ density * area -- but computed from the
    #           dendrogram alone.
    #
    # Neither reads an individual position. 'members' uses only the global
    # density (N / arena area); 'effective' takes its mean and peak over the
    # SAMPLES, not over the floor bins, and the sampled floor enters as one
    # global constant. So no admission decision consults ground truth, which
    # is the point for a representation whose claim is that it needs none.
    #
    # The spatial measures are all still computed and written to the bank --
    # footprint area, equivalent radius, elongation, centroid, distance to
    # wall -- they just no longer decide anything.
    #
    # 'area', the field's half-max footprint on the floor, WAS a third option
    # and was the paper's. Removed 15 December 2026: it is the one measure
    # that reaches through the readout to where each member lies, so a
    # library admitted that way was selected using ground-truth position. It
    # is still reported, as area_env_m2.
    SIZE_MEASURE     = 'effective',

    # The response level, as a fraction of each cell's own peak, at or above
    # which the 'effective' integral is taken. 0.50 matches ACT_THRESH and
    # the encoder's alpha, so the admitted size is measured on the clipped
    # map the agent sees rather than on the unclipped tail.
    #
    # None restores the untruncated integral -- every sample contributes --
    # which is what 'effective' meant before 15 December 2026.
    #
    # WHAT THIS COSTS, stated plainly. On the thresholded set the normalised
    # response lies in [alpha, 1], so the integral is bounded by the
    # footprint it is taken over:
    #
    #     alpha * area_env_m2  <=  area_eff_m2  <=  area_env_m2
    #
    # when alpha = ACT_THRESH. The measure therefore CANNOT exceed the
    # half-max footprint, and cannot see a response that sprawls BELOW half
    # the peak -- which is the exact pathology the untruncated integral was
    # added to catch (AREA_EFF_NOTE). The untruncated value is still computed
    # and written as area_eff_full_m2 so that pathology stays auditable; it
    # no longer rejects anything.
    AREA_EFF_ALPHA   = 0.50,

    # AREA_EFF_NOTE -- why 'effective' exists.
    #
    # 'area' measures the footprint above HALF THE CELL'S OWN PEAK. A cell
    # that answers over the whole arena with one sharp spike on top of that
    # plateau has a small such footprint, so it passes Rule 9, lands in a
    # fine scale band, and gets an ellipse describing the spike rather than
    # the cell. Measured on both r = 10 arenas by reading every cell's
    # response map: 14% of cells respond over more than 31 m^2 of a 314 m^2
    # arena while their half-max mask is under 3 m^2. The worst,
    # circ_lm10_r10_o10_tex cell 433, spreads 142 m^2 against a 0.69 m^2
    # mask, a factor of 205.
    #
    # 'members' does not catch them either: it measures the node's size in
    # the dendrogram, which says nothing about how far the cell's response
    # reaches.
    #
    # 'effective' is the integral of the response divided by its peak:
    #
    #     area_eff = (mean response over the samples / peak) * sampled floor
    #
    # the area a box-shaped field at full strength would need to carry the
    # same total response, taken over the samples at or above
    # AREA_EFF_ALPHA of that peak.
    #
    # CALIBRATION. For a Gaussian field the integral is a fixed multiple of
    # the half-max footprint, so Rules 8 and 9 compare against the bounds
    # TIMES that multiple, and an honest field at the footprint ceiling sits
    # exactly at the effective ceiling. Writing t = ACT_THRESH and
    # a = AREA_EFF_ALPHA, for u = exp(-d^2 / 2 s^2):
    #
    #     footprint         A = 2 pi s^2 ln(1/t)
    #     integral over a   I = 2 pi s^2 (1 - a)
    #     untruncated       I = 2 pi s^2
    #
    # so eff_scale = I / A is (1 - a) / ln(1/t), or 1 / ln(1/t) untruncated.
    # At t = 0.5 that is 1/ln 2 = 1.443 untruncated -- the factor this module
    # hard-coded until 15 December 2026 -- and 0.5/ln 2 = 0.721 at a = 0.5.
    # Neither tightens the rule for an honest cell; they change only what
    # counts as spread. See `eff_scale`.
    #
    # IT IS POSITION-FREE, which is why it can be the standard measure. The mean and the peak are taken over the SAMPLES, not over the
    # floor bins, so no individual position is read; env_area enters as one
    # global constant, exactly as the density does in radius_members_m.
    #
    # It is recorded as area_eff_m2 in the bank whatever SIZE_MEASURE is, so
    # a library fitted the old way can still be audited for this.

    # --- Rules 8 / 9 ------------------------------------------------------
    # Both expressed as a fraction of environment area. The floor is
    # Harland 2021's smallest field (0.023 m^2 in an 18.6 m^2 arena).
    #
    # THE CEILING IS NO LONGER THE LITERATURE'S, and that is the point of it.
    # It was 0.20, picked to sit just above the largest field either paper
    # reports (Harland 19%, Eliav 16%), so Rule 9 rejected only fields bigger
    # than anything measured in an animal -- a sanity bound, not a filter
    # that did much work.
    #
    # At 0.15 it still rejects fields that both papers report as real
    # (Harland's largest is 19% and Eliav's 16%). That makes it OUR pruning
    # choice rather than a biological one, and it has to be described that
    # way wherever the number appears: a 15% ceiling is a modelling decision
    # about how large a "place" is allowed to be in these arenas, and neither
    # paper supports it.
    #
    # Changed 2026-12-15 from 0.10, which was itself changed 2026-12-02 from
    # 0.20. Libraries built under different ceilings are not comparable, on
    # field count or on size distribution: the statistic Rule 9 shapes most
    # directly is the upper tail of field size, which is exactly what the
    # arena-size comparison measures. Rebuild rather than mix, and say which
    # ceiling a figure was made under.
    #
    # The ceiling is on the measured size, so under SIZE_MEASURE='effective'
    # it is scaled by `eff_scale` before the comparison and a Gaussian field
    # is admitted up to a 15% FOOTPRINT. See AREA_EFF_NOTE.
    #
    # --scale-m overrides this per run (fit_place_fields.py computes a
    # RULE9_AREA_FRAC from the requested radius), so a comparison against the
    # old ceiling needs no edit here: --scale-m with the matching upper
    # radius reproduces it.
    RULE8_AREA_FRAC  = 0.023 / 18.6,
    RULE9_AREA_FRAC  = 0.15,

    # --- scale bands: grouping only, never admission ----------------------
    # Band edges are geometric with this ratio, starting at the Rule 8 floor
    # radius. Bands label a field's scale and group fields for the per-scale
    # coverage report. THEY NEVER ADMIT OR REJECT ONE, so the ladder spacing
    # is measured rather than imposed (Rule 10 is not in force).
    #
    # Until 15 December 2026 bands also fed Rule 11 (same-scale competition)
    # and Rule 12 (per-scale tiling). Both rules are gone; the bands and the
    # coverage they group are kept because they are measurements.
    BAND_RATIO       = 1.6,

    # --- runtime ----------------------------------------------------------
    READOUT_BATCH    = 256,
    RANDOM_SEED      = 0,
    USE_GPU          = True,
)


def resolve_cfg(cfg=None):
    C = dict(DEFAULT_CFG)
    C.update(cfg or {})
    return C


def eff_scale(C):
    """Gaussian ratio of the effective-area integral to the half-max footprint.

    For u = exp(-d^2 / 2 s^2) on the plane the footprint above t is
    A = 2 pi s^2 ln(1/t), and the integral of u over the set where u >= a is
    I = 2 pi s^2 (1 - a); untruncated it is 2 pi s^2. So I / A is
    (1 - a) / ln(1/t), or 1 / ln(1/t) when nothing is clipped.

    Rules 8 and 9 multiply their bounds by this, so an honest Gaussian field
    sitting exactly at the FOOTPRINT ceiling sits exactly at the effective
    ceiling: clipping the integral does not tighten the rule for a clean
    cell. At ACT_THRESH 0.5 it is 1/ln 2 = 1.443 untruncated and
    0.5/ln 2 = 0.721 at AREA_EFF_ALPHA 0.5. See AREA_EFF_NOTE.
    """
    t = C['ACT_THRESH']
    if not 0.0 < t < 1.0:
        raise ValueError(f"ACT_THRESH must lie in (0, 1), not {t!r}")
    a = C['AREA_EFF_ALPHA']
    if a is None:
        return 1.0 / float(np.log(1.0 / t))
    if not 0.0 <= a < 1.0:
        raise ValueError(f"AREA_EFF_ALPHA must lie in [0, 1) or be None, "
                         f"not {a!r}")
    return (1.0 - a) / float(np.log(1.0 / t))


def gpu_holders():
    """What nvidia-smi says is on the cards, as lines for the log.

    When a card refuses a context the useful question is who has it, and the
    answer is one subprocess away. Without it the log says "unavailable" and
    the next person starts by doubting torch -- which is exactly the wrong
    place to look, and costs an afternoon.
    """
    out = []
    for title, args in (
            ('cards', ['--query-gpu=index,name,compute_mode,memory.used',
                       '--format=csv,noheader']),
            ('compute processes', ['--query-compute-apps=pid,process_name,'
                                   'used_memory', '--format=csv,noheader'])):
        try:
            r = subprocess.run(['nvidia-smi'] + args, capture_output=True,
                               text=True, timeout=30)
            body = r.stdout.strip() or '(none reported)'
        except Exception as exc:                            # noqa: BLE001
            body = f'(nvidia-smi unavailable: {exc.__class__.__name__})'
        out.append(f'{title}:')
        out += [f'  {ln}' for ln in body.splitlines()]
    out.append('a process above that belongs to no live job is a leftover, '
               'and the compute mode')
    out.append('column says what that costs: under Exclusive_Process one '
               'context is the limit,')
    out.append('under Default they share. Webots counts as a holder either '
               'way -- it keeps a')
    out.append('context for rendering for as long as it runs.')
    return out


def pick_device(use_gpu=True, verbose=True):
    if _HAS_TORCH and use_gpu and torch.cuda.is_available():
        # TF32 needs Ampere (sm_80+). On the cluster's 1080Ti (sm_61) and
        # TitanRTX (sm_75) this flag does nothing and matmuls run in true
        # fp32 — correct, just without the Ampere speedup. Request an A40
        # (--gres=gpu:A40:1, case-sensitive) for both TF32 and 48 GB VRAM.
        cap = torch.cuda.get_device_capability(0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Does this wheel have kernels for THIS card? Worth knowing, but
        # NOT decisive, and the difference matters.
        #
        # SETTLED, 2026-11-24, and the answer is no. Both environments on
        # this cluster list sm_50, sm_60, sm_70, sm_75, sm_80, sm_86, sm_90
        # and neither lists sm_61, and on the same 1080 Ti, same node, same
        # driver, torch 2.5.1+cu121 allocates and 2.14.1+cu126 does not. A
        # missing arch was the obvious reading for most of a day and it was
        # wrong: CUDA binary compatibility runs upward within a generation,
        # so sm_60 cubins load on a 6.1 device. What differed was the CUDA
        # BUILD against the driver -- see setup/requirements.txt.
        #
        # The warning stays because the list is still worth seeing in a log,
        # and because on some other cluster it will be the answer. It is not
        # a verdict here; only trying is.
        #
        # What it does buy is an explanation ready for when the allocation
        # fails, and a reason not to spend a minute retrying: if the arch is
        # the cause, waiting cannot fix it, and if it is not, a card this
        # idle was never busy either.
        arches = list(torch.cuda.get_arch_list())
        mine = f'sm_{cap[0]}{cap[1]}'
        arch_gap = bool(arches) and mine not in arches
        if arch_gap and verbose:
            print(f'  device: this torch lists no {mine} kernels '
                  f'(built for CUDA {torch.version.cuda}, has '
                  f'{", ".join(arches)}); trying anyway')

        # PROVE the device before returning it, and WAIT for it if it is
        # busy. Everything above answers from the driver without creating a
        # CUDA context: is_available() counts devices, and the capability,
        # name and memory queries read properties. All of them succeed on a
        # card that cannot actually give this process a context. The first
        # real ALLOCATION is what fails, and on the fit that is seven
        # gigabytes, reached a minute after this decision was made -- so the
        # run died long after it could have chosen differently, with a CUDA
        # error that read like a bug in torch. It was not.
        #
        # One float costs nothing and moves the decision to here. The wait
        # is for the common case on a shared node, which is a card held by
        # something that is about to finish; a card held by a 24-hour job
        # will not come free and the log says who has it instead.
        wait = float(os.environ.get('REALM_GPU_WAIT', 5 if arch_gap else 60))
        deadline = time.time() + wait
        held = None
        while True:
            try:
                torch.zeros(1, device='cuda')
                break
            except Exception as exc:                        # noqa: BLE001
                held = exc
                if time.time() >= deadline:
                    break
                if verbose:
                    print(f'  device: cuda is busy, retrying for '
                          f'{deadline - time.time():.0f} more seconds '
                          f'(REALM_GPU_WAIT={wait:g})', flush=True)
                time.sleep(min(10.0, max(1.0, deadline - time.time())))

        if held is not None:
            msg = (f'cuda is present but unusable after {wait:g}s: '
                   f'{held.__class__.__name__}: '
                   f'{str(held).splitlines()[0]}')
            if arch_gap:
                msg += (f'  -- and this torch lists no {mine} kernels, which '
                        f'is the likeliest reason: install a build that has '
                        f'{mine}, or use a card whose arch is in '
                        f'{", ".join(arches)}')
            if verbose:
                print(f'  device: {msg}')
                for line in gpu_holders():
                    print(f'    {line}')
            if os.environ.get('REALM_REQUIRE_GPU', '0') == '1':
                raise RuntimeError(
                    msg + '  (REALM_REQUIRE_GPU=1, so this is fatal rather '
                          'than a fall back to CPU)')
            if verbose:
                print('  device: cpu (falling back; set REALM_REQUIRE_GPU=1 '
                      'to fail here instead)')
            return torch.device('cpu')

        dev = torch.device('cuda')
        if verbose:
            if arch_gap:
                print(f'  device: {mine} works despite not being listed '
                      f'(binary compatibility runs upward within a '
                      f'generation)')
            name = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            tf32 = 'active' if cap[0] >= 8 else 'unavailable (pre-Ampere)'
            print(f'  device: cuda ({name}, {mem:.1f} GB, sm_{cap[0]}{cap[1]}, '
                  f'tf32 {tf32})')
        return dev
    if verbose:
        print('  device: cpu' + ('' if _HAS_TORCH else ' (torch unavailable)'))
    return torch.device('cpu') if _HAS_TORCH else None


# ---------------------------------------------------------------- geometry

def build_env(xy, xml_tree_root=None):
    """Environment geometry from the world XML, falling back to the data extent."""
    env = {}
    cwalls = xml_tree_root.findall('circular_wall') if xml_tree_root is not None else []
    if cwalls:
        cw = cwalls[0]
        env['is_circular'] = True
        env['env_cx'] = float(cw.get('x', 0.0))
        env['env_cy'] = float(cw.get('y', 0.0))
        env['env_R']  = float(cw.get('radius'))
        env['env_area'] = float(np.pi * env['env_R'] ** 2)
        env['x_min'], env['x_max'] = env['env_cx'] - env['env_R'], env['env_cx'] + env['env_R']
        env['y_min'], env['y_max'] = env['env_cy'] - env['env_R'], env['env_cy'] + env['env_R']
        env['long_dim'] = 2 * env['env_R']
    else:
        env['is_circular'] = False
        # Prefer the declared boundary walls over the extent of the sampled
        # positions. The two differ by the collection grid's keep-out margin
        # (0.2 m), which understates a rectangular arena's area by 5-8% and
        # puts every wall_distance 0.2 m short. The circular branch above
        # already takes its radius from the XML rather than from the data, so
        # reading the walls here is what makes the two branches consistent.
        #
        # Assumes an axis-aligned rectangular boundary: for any other wall
        # layout this is the bounding box, which overestimates the area.
        bw = [w for w in (xml_tree_root.findall('wall')
                          if xml_tree_root is not None else [])
              if w.get('type') == 'boundary']
        if bw:
            xs = [float(w.get(k)) for w in bw for k in ('x1', 'x2')]
            ys = [float(w.get(k)) for w in bw for k in ('y1', 'y2')]
            env['x_min'], env['x_max'] = min(xs), max(xs)
            env['y_min'], env['y_max'] = min(ys), max(ys)
            env['from_walls'] = True
        else:
            env['x_min'], env['x_max'] = float(xy[:, 0].min()), float(xy[:, 0].max())
            env['y_min'], env['y_max'] = float(xy[:, 1].min()), float(xy[:, 1].max())
            env['from_walls'] = False
        env['env_area'] = (env['x_max'] - env['x_min']) * (env['y_max'] - env['y_min'])
        env['long_dim'] = max(env['x_max'] - env['x_min'], env['y_max'] - env['y_min'])
    return env


def plant_sites_by_wall(xy, env, wall_dists, n_sites, rng, tol=0.15):
    """Ideal-place-cell centers at chosen distances from the nearest wall.

    Geometry-agnostic, unlike planting on rings of a nominal arena radius:
    it selects from the sampled positions by their actual `wall_distance`,
    so it behaves the same in a disc, a rectangle and a corridor. Sites on
    one contour are chosen by farthest-point sampling, which spreads them
    over whatever shape that contour happens to be -- a circle in the disc,
    a rounded rectangle in the room, two long lines in the corridor.

    Target distances with too few candidate positions are skipped, so an
    environment simply contributes fewer contours rather than silently
    planting cells outside its own floor. A corridor 1.68 m wide has no
    position 1 m from a wall, and should report none.

    Returns [(x, y, target_w, actual_w), ...].
    """
    d = wall_distance(xy[:, 0], xy[:, 1], env)
    sites = []
    for w in wall_dists:
        cand = np.flatnonzero(np.abs(d - w) <= tol)
        if len(cand) < n_sites:
            continue
        P = xy[cand]
        picked = [int(rng.integers(len(cand)))]
        while len(picked) < n_sites:
            far = ((P[:, None, :] - P[picked][None]) ** 2).sum(-1).min(axis=1)
            picked.append(int(np.argmax(far)))
        for i in picked:
            j = cand[i]
            sites.append((float(xy[j, 0]), float(xy[j, 1]), float(w), float(d[j])))
    return sites


def wall_distance(cx, cy, env):
    """Shortest distance from a point to the environment boundary.

    Reported only. Never consulted by any merge or admission rule.
    """
    cx, cy = np.asarray(cx), np.asarray(cy)
    if env['is_circular']:
        return np.clip(env['env_R'] - np.hypot(cx - env['env_cx'], cy - env['env_cy']), 0, None)
    return np.clip(np.minimum.reduce([cx - env['x_min'], env['x_max'] - cx,
                                      cy - env['y_min'], env['y_max'] - cy]), 0, None)


# ---------------------------------------------------------------- distances

def _fits_on_gpu(X, device, headroom=1.35):
    """Will the feature matrix plus working space fit in free VRAM?

    A live question on the smaller cards: the widest configuration is
    7.2 GB against the 11 GB of a 1080 Ti. Checking up front and falling
    back to the CPU beats an OOM part-way through a long run.
    """
    try:
        free, _ = torch.cuda.mem_get_info(device)
    except Exception:
        return True
    return X.nbytes * headroom < free


def _row_sqnorm(X, chunk=2048):
    """Row-wise squared norms, accumulated in float64 a chunk at a time.

    Casting the whole feature matrix to float64 first would double a 7 GB
    array — enough to exhaust GPU memory on the widest configuration — for
    a result that is only N values wide.
    """
    if _HAS_TORCH and torch.is_tensor(X):
        out = torch.empty(X.shape[0], dtype=torch.float64, device=X.device)
        for s in range(0, X.shape[0], chunk):
            e = min(s + chunk, X.shape[0])
            out[s:e] = (X[s:e].double() ** 2).sum(1)
        return out.float()
    out = np.empty(X.shape[0], dtype=np.float64)
    for s in range(0, X.shape[0], chunk):
        e = min(s + chunk, X.shape[0])
        out[s:e] = (X[s:e].astype(np.float64) ** 2).sum(1)
    return out.astype(np.float32)


def feature_sq_distances(X, device=None, chunk=2048, verbose=True):
    """Full N x N squared Euclidean distance matrix, float32 on the CPU.

    Uses the Gram identity ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b, chunked
    over rows so the GPU only ever holds the feature matrix plus one chunk
    of output.
    """
    N = X.shape[0]
    t0 = time.time()

    if device is not None and device.type == 'cuda' and not _fits_on_gpu(X, device):
        if verbose:
            print(f'  feature matrix {X.nbytes/1e9:.1f} GB exceeds free VRAM '
                  f'— computing distances on CPU')
        device = None

    if device is not None and device.type == 'cuda':
        Xg = torch.from_numpy(np.ascontiguousarray(X)).to(device, non_blocking=True)
        sq = _row_sqnorm(Xg, chunk)
        D2 = np.empty((N, N), dtype=np.float32)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            g = Xg[s:e] @ Xg.T
            d2 = sq[s:e, None] + sq[None, :] - 2.0 * g
            torch.clamp_(d2, min=0)
            D2[s:e] = d2.cpu().numpy()
            del g, d2
        del Xg, sq
        torch.cuda.empty_cache()
    else:
        Xc = np.ascontiguousarray(X, dtype=np.float32)
        sq = _row_sqnorm(Xc, chunk)
        D2 = np.empty((N, N), dtype=np.float32)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            D2[s:e] = sq[s:e, None] + sq[None, :] - 2.0 * (Xc[s:e] @ Xc.T)
        np.maximum(D2, 0, out=D2)

    # Exact zero on the diagonal; floating-point error there breaks linkage.
    np.fill_diagonal(D2, 0.0)
    if verbose:
        print(f'  feature distances: {N}x{N} in {time.time()-t0:.1f}s '
              f'({D2.nbytes/1e9:.2f} GB)')
    return D2


def _median_offdiag(D2, rng, n_sample=2_000_000):
    """Median of the off-diagonal entries, from a random sample of pairs."""
    N = D2.shape[0]
    i = rng.integers(0, N, size=n_sample)
    j = rng.integers(0, N, size=n_sample)
    keep = i != j
    vals = D2[i[keep], j[keep]]
    m = float(np.median(vals))
    return m if m > 0 else 1.0


def ward_linkage(D2_feat, xy, lam, feat_med, xy_med, verbose=True):
    """Rule 4 — Ward linkage on the combined feature + positional metric.

    The condensed distance vector is built row by row so the positional term
    never needs its own N x N array. Ward's update rule is valid here
    because the combined metric is itself Euclidean: it is the ordinary
    distance in the space formed by the features augmented with scaled
    (x, y) coordinates.
    """
    N = D2_feat.shape[0]
    t0 = time.time()
    cond = np.empty(N * (N - 1) // 2, dtype=np.float64)
    xy64 = np.asarray(xy, dtype=np.float64)
    pos = 0
    for i in range(N - 1):
        m = N - i - 1
        d2 = D2_feat[i, i + 1:].astype(np.float64) / feat_med
        if lam:
            dxy = ((xy64[i + 1:] - xy64[i]) ** 2).sum(axis=1) / xy_med
            d2 = d2 + lam * dxy
        np.sqrt(d2, out=d2)
        cond[pos:pos + m] = d2
        pos += m
    Z = linkage(cond, method='ward')
    del cond
    if verbose:
        print(f'  ward linkage (lambda={lam}): {time.time()-t0:.1f}s')
    return Z


# ---------------------------------------------------------------- tree

def tree_from_linkage(Z, N):
    """Parent / children / depth / member-count arrays for all 2N-1 nodes."""
    n_nodes = 2 * N - 1
    parent   = np.full(n_nodes, -1, dtype=np.int64)
    children = np.full((n_nodes, 2), -1, dtype=np.int64)
    depth    = np.zeros(n_nodes, dtype=np.int32)
    count    = np.ones(n_nodes, dtype=np.int64)
    for k in range(N - 1):
        a, b = int(Z[k, 0]), int(Z[k, 1])
        nid = N + k
        parent[a] = parent[b] = nid
        children[nid] = (a, b)
        depth[nid] = 1 + max(depth[a], depth[b])
        count[nid] = count[a] + count[b]
    return parent, children, depth, count


def node_members(nid, children, N):
    """Leaf indices under a node."""
    stack, leaves = [nid], []
    while stack:
        n = stack.pop()
        if n < N:
            leaves.append(n)
        else:
            a, b = children[n]
            stack.append(int(a)); stack.append(int(b))
    return np.asarray(leaves, dtype=np.int64)


# ---------------------------------------------------------------- readout

def _lattice_edges(lo, hi, s):
    """Bin edges at (k + 1/2)*s, so multiples of s land on bin centres."""
    k0 = int(np.floor(lo / s + 0.5))
    k1 = int(np.ceil(hi / s - 0.5))
    return (np.arange(k0, k1 + 2) - 0.5) * s


def lattice_spacing(xy, axis=0):
    """Spacing of the collection lattice, for use as BIN_M.

    Positions are generated on a regular grid, so the spacing is the smallest
    non-zero gap between distinct coordinates on an axis. Taken from the
    coordinates rather than assumed, because the environment-size sweep uses
    a different spacing in every arena.
    """
    u = np.unique(np.round(np.asarray(xy)[:, axis], 6))
    d = np.diff(u)
    d = d[d > 1e-9]
    return float(np.median(d)) if len(d) else 1.0


def resolve_grid_cfg(cfg, xy, env=None, verbose=True):
    """Resolve BIN_M and IN_ENV_MARGIN_M against the collection lattice.

    Separate from `resolve_cfg` because it needs the sampled positions, which
    plain config resolution never sees. Idempotent, and an explicit value
    passes through untouched, so a sweep over either still works.

    Call this instead of `resolve_cfg` anywhere a grid is about to be built.
    """
    C = resolve_cfg(cfg)
    if C.get('BIN_M') is None:
        C['BIN_M'] = lattice_spacing(xy)
        if C.get('BIN_ALIGN_TO_LATTICE') is None:
            # Not optional at this bin size. With linspace edges every sampled
            # position falls exactly ON a boundary, floating point scatters
            # neighbours into the same bin, and the result is a checkerboard
            # of holes that fails contiguity everywhere.
            C['BIN_ALIGN_TO_LATTICE'] = True
        if verbose:
            print(f'  BIN_M from the collection lattice: {C["BIN_M"]:.4f} m '
                  f'({C["BIN_M"] ** 2:.3g} m^2 per bin)')
    elif C.get('BIN_ALIGN_TO_LATTICE') is None:
        C['BIN_ALIGN_TO_LATTICE'] = False
    if C.get('IN_ENV_MARGIN_M') is None:
        # The keep-out, measured rather than assumed, so it is right for any
        # arena shape and any collection margin. Without `env` there is no
        # boundary to measure against, so analyse everything and say so.
        if env is None:
            C['IN_ENV_MARGIN_M'] = 0.0
            if verbose:
                print('  IN_ENV_MARGIN_M: no env given, analysing every bin '
                      'including any never sampled')
        else:
            C['IN_ENV_MARGIN_M'] = float(
                wall_distance(xy[:, 0], xy[:, 1], env).min())
            if verbose:
                print(f'  IN_ENV_MARGIN_M from the collection keep-out: '
                      f'{C["IN_ENV_MARGIN_M"]:.4f} m')
    return C


def _grid_setup(env, C):
    if C.get('BIN_M') is None:
        raise ValueError(
            'BIN_M is None: call rules.resolve_grid_cfg(cfg, xy) rather than '
            'resolve_cfg() before building a grid, so the bin size can be '
            'derived from the collection lattice.')
    if C.get('BIN_ALIGN_TO_LATTICE'):
        x_edges = _lattice_edges(env['x_min'], env['x_max'], C['BIN_M'])
        y_edges = _lattice_edges(env['y_min'], env['y_max'], C['BIN_M'])
        gx, gy = len(x_edges) - 1, len(y_edges) - 1
    else:
        gx = max(2, int(np.ceil((env['x_max'] - env['x_min']) / C['BIN_M'])))
        gy = max(2, int(np.ceil((env['y_max'] - env['y_min']) / C['BIN_M'])))
        x_edges = np.linspace(env['x_min'], env['x_max'], gx + 1)
        y_edges = np.linspace(env['y_min'], env['y_max'], gy + 1)
    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
    bin_area = (x_edges[1] - x_edges[0]) * (y_edges[1] - y_edges[0])
    GX, GY = np.meshgrid(xc, yc, indexing='ij')
    m = C.get('IN_ENV_MARGIN_M', 0.0)
    if env['is_circular']:
        rr = max(env['env_R'] - m, 1e-6)
        in_env = (GX - env['env_cx']) ** 2 + (GY - env['env_cy']) ** 2 <= rr ** 2
    else:
        in_env = ((GX >= env['x_min'] + m) & (GX <= env['x_max'] - m) &
                  (GY >= env['y_min'] + m) & (GY <= env['y_max'] - m))
    return dict(gx=gx, gy=gy, xc=xc, yc=yc, x_edges=x_edges, y_edges=y_edges,
                bin_area=bin_area, bin_m=float(C['BIN_M']),
                aligned=bool(C.get('BIN_ALIGN_TO_LATTICE')),
                in_env=in_env, GX=GX, GY=GY)


def _bin_indices(xy, G):
    ix = np.clip(np.searchsorted(G['x_edges'], xy[:, 0], side='right') - 1, 0, G['gx'] - 1)
    iy = np.clip(np.searchsorted(G['y_edges'], xy[:, 1], side='right') - 1, 0, G['gy'] - 1)
    return (ix * G['gy'] + iy).astype(np.int64)


def environment_readout(X, xy, cand_mu, cand_sigma, G, C, device, half_id, verbose=True):
    """Per-candidate response map on the floor, plus the two split-half maps.

    Returns three (n_cand, n_bins) float32 arrays of per-bin peak response —
    over all locations, over half 0, and over half 1 — and three (n_cand,)
    arrays: the mean of the response over the SAMPLES, its peak, and the mean
    taken only over the samples at or above AREA_EFF_ALPHA of that peak. The
    expensive part, the (N x D) @ (D x batch) product, is shared by all of
    them, so the extra reductions are free.

    The per-sample reductions are what area_eff is built from, and they are
    taken before the floor binning on purpose: a mean over samples reads no
    position, while a mean over bins would. The clipped mean is taken in the
    same pass because a candidate's peak over the samples is already known
    within the batch — `raw` spans every sample — so no second pass is
    needed to threshold against it. See AREA_EFF_NOTE.
    """
    n_cand, D = cand_mu.shape
    n_bins = G['gx'] * G['gy']
    flat = _bin_indices(xy, G)
    alpha = C['AREA_EFF_ALPHA']

    out_all = np.zeros((n_cand, n_bins), dtype=np.float32)
    out_a   = np.zeros((n_cand, n_bins), dtype=np.float32)
    out_b   = np.zeros((n_cand, n_bins), dtype=np.float32)
    samp_mean = np.zeros(n_cand, dtype=np.float64)
    samp_peak = np.zeros(n_cand, dtype=np.float64)
    samp_mean_clip = np.zeros(n_cand, dtype=np.float64)
    t0 = time.time()

    on_gpu = device is not None and device.type == 'cuda' and _fits_on_gpu(X, device)
    if device is not None and device.type == 'cuda' and not on_gpu and verbose:
        print('  readout: feature matrix exceeds free VRAM — using CPU')
    if on_gpu:
        Xg    = torch.from_numpy(np.ascontiguousarray(X)).to(device)
        Xsq   = _row_sqnorm(Xg)
        flatg = torch.from_numpy(flat).to(device)
        m0    = torch.from_numpy(half_id == 0).to(device)
        m1    = torch.from_numpy(half_id == 1).to(device)

        for s in range(0, n_cand, C['READOUT_BATCH']):
            e = min(s + C['READOUT_BATCH'], n_cand)
            M = torch.from_numpy(np.ascontiguousarray(cand_mu[s:e])).to(device)
            S = torch.from_numpy(cand_sigma[s:e].astype(np.float32)).to(device)
            d2 = Xsq[:, None] - 2.0 * (Xg @ M.T) + _row_sqnorm(M)[None, :]
            torch.clamp_(d2, min=0)
            S = torch.where(S > 0, S, torch.ones_like(S))
            raw = torch.exp(-d2 / (2.0 * S[None, :] ** 2))          # (N, b)
            pk = raw.amax(dim=0)
            samp_mean[s:e] = raw.mean(dim=0).double().cpu().numpy()
            samp_peak[s:e] = pk.double().cpu().numpy()
            if alpha is not None:
                over = torch.where(raw >= alpha * pk[None, :],
                                   raw, torch.zeros((), device=raw.device))
                samp_mean_clip[s:e] = over.mean(dim=0).double().cpu().numpy()
                del over
            for tgt, sel in ((out_all, None), (out_a, m0), (out_b, m1)):
                r = raw if sel is None else raw[sel]
                idx = flatg if sel is None else flatg[sel]
                grid = torch.zeros((e - s, n_bins), device=device)
                grid.scatter_reduce_(1, idx[None, :].expand(e - s, -1),
                                     r.T.contiguous(), reduce='amax',
                                     include_self=True)
                tgt[s:e] = grid.cpu().numpy()
                del grid
            del M, S, d2, raw, pk
        del Xg, Xsq, flatg, m0, m1
        torch.cuda.empty_cache()
    else:
        Xc  = np.ascontiguousarray(X, dtype=np.float32)
        Xsq = _row_sqnorm(Xc)
        sel_a, sel_b = half_id == 0, half_id == 1
        for s in range(0, n_cand, C['READOUT_BATCH']):
            e = min(s + C['READOUT_BATCH'], n_cand)
            M = np.ascontiguousarray(cand_mu[s:e])
            S = cand_sigma[s:e].astype(np.float32)
            d2 = Xsq[:, None] - 2.0 * (Xc @ M.T) + _row_sqnorm(M)[None, :]
            np.maximum(d2, 0, out=d2)
            S = np.where(S > 0, S, 1.0).astype(np.float32)
            raw = np.exp(-d2 / (2.0 * S[None, :] ** 2))
            pk = raw.max(axis=0)
            samp_mean[s:e] = raw.mean(axis=0)
            samp_peak[s:e] = pk
            if alpha is not None:
                samp_mean_clip[s:e] = np.where(raw >= alpha * pk[None, :],
                                               raw, 0.0).mean(axis=0)
            for tgt, sel in ((out_all, None), (out_a, sel_a), (out_b, sel_b)):
                r = raw if sel is None else raw[sel]
                idx = flat if sel is None else flat[sel]
                for j in range(e - s):
                    np.maximum.at(tgt[s + j], idx, r[:, j])
            del d2, raw
    if alpha is None:
        # Untruncated: the clipped mean IS the mean, so every caller can read
        # one array without asking whether a threshold was in force.
        samp_mean_clip = samp_mean.copy()
    if verbose:
        print(f'  environment readout: {n_cand} candidates in {time.time()-t0:.1f}s')
    return out_all, out_a, out_b, samp_mean, samp_peak, samp_mean_clip


def _fill_empty_bins(grid2d, occupied, in_env):
    """Give unsampled in-arena bins the max of their sampled neighbours.

    Without this, the handful of bins that happen to contain no sample
    locations punch holes in every mask and Rule 1 rejects fields for a
    sampling artifact rather than for genuine fragmentation.
    """
    holes = in_env & ~occupied
    if not holes.any():
        return grid2d
    filled = grid2d.copy()
    filled[holes] = ndimage.maximum_filter(grid2d, size=3)[holes]
    return filled


def mask_from_grid(flat_grid, G, occupied, C):
    """Field mask: bins at or above ACT_THRESH times the field's own peak."""
    g = _fill_empty_bins(flat_grid.reshape(G['gx'], G['gy']), occupied, G['in_env'])
    peak = g.max()
    if not np.isfinite(peak) or peak <= 0:
        return np.zeros_like(g, dtype=bool), 0.0
    return (g >= C['ACT_THRESH'] * peak) & G['in_env'], float(peak)


# ---------------------------------------------------------------- Rule 7

def field_shape(mask, G):
    """Rule 7 — describe a field by two axes and an orientation, not a radius.

    Second moments of the mask give the axis ratio and orientation; the
    absolute scale is then set so that pi * a * b equals the measured area.
    A single equivalent-disc radius understates an elongated field along one
    axis and overstates it along the other, which corrupts every size
    statistic computed from it.

    Returns dict with area, semi-axes a >= b, elongation, orientation (rad),
    equivalent-disc radius, and the response-weighted centre.
    """
    idx = np.flatnonzero(mask.ravel())
    n = len(idx)
    area = n * G['bin_area']
    if n == 0:
        return dict(area=0.0, a=0.0, b=0.0, elongation=1.0, theta=0.0,
                    r_eq=0.0, cx=np.nan, cy=np.nan)

    ii, jj = np.unravel_index(idx, mask.shape)
    px, py = G['xc'][ii], G['yc'][jj]
    cx, cy = px.mean(), py.mean()
    r_eq = np.sqrt(area / np.pi)

    bin_side = np.sqrt(G['bin_area'])
    if n < 3:
        return dict(area=area, a=r_eq, b=r_eq, elongation=1.0, theta=0.0,
                    r_eq=r_eq, cx=float(cx), cy=float(cy))

    cov = np.cov(np.stack([px - cx, py - cy]))
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    # Discretisation floor: an axis can never be measured below one bin.
    evals = np.clip(evals, (bin_side ** 2) / 12.0, None)

    # Uniform ellipse: variance along a semi-axis of length a is a^2 / 4.
    a_raw, b_raw = 2.0 * np.sqrt(evals[0]), 2.0 * np.sqrt(evals[1])
    scale = np.sqrt(area / (np.pi * a_raw * b_raw)) if a_raw * b_raw > 0 else 1.0
    a, b = a_raw * scale, b_raw * scale
    theta = float(np.arctan2(evecs[1, 0], evecs[0, 0]))
    return dict(area=float(area), a=float(a), b=float(b),
                elongation=float(a / b) if b > 0 else 1.0,
                theta=theta, r_eq=float(r_eq), cx=float(cx), cy=float(cy))


# ---------------------------------------------------------------- Rules 1, 2

def largest_component_fraction(mask):
    """Rule 1 — share of the mask held by its largest connected component."""
    total = int(mask.sum())
    if total == 0:
        return 0.0, 0
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if n <= 1:
        return 1.0, n
    sizes = np.bincount(lab.ravel())[1:]
    return float(sizes.max() / total), int(n)


def split_subfields(mask, min_bins):
    """A mask's subfields: its 8-connected regions of at least `min_bins`
    bins, largest first, each as its own mask.

    A mask with no region that large still yields one candidate -- its
    largest region, or the empty mask -- so a cluster that projects only
    fragments is a candidate rejected on size, as it was before, rather than
    no candidate at all.
    """
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return [mask]
    sizes = np.bincount(lab.ravel())[1:]
    order = np.argsort(sizes)[::-1]
    keep = [i for i in order if sizes[i] >= min_bins] or [order[0]]
    return [lab == (i + 1) for i in keep]


def mask_iou(m1, m2):
    """Rule 2 — agreement between the two independent split-half masks."""
    inter = int(np.logical_and(m1, m2).sum())
    union = int(np.logical_or(m1, m2).sum())
    return inter / union if union else 0.0


# ---------------------------------------------------------------- Rules 11, 12

def assign_bands(radii, r_min, ratio):
    """Geometric scale bands. Grouping only — never an admission test."""
    radii = np.asarray(radii, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        b = np.floor(np.log(np.maximum(radii, 1e-9) / r_min) / np.log(ratio))
    return np.clip(b, 0, None).astype(int)


def scale_coverage(kept, band, masks, G):
    """Per-scale coverage of the floor, as a reported measurement.

    The fields in each scale band are unioned and the result expressed as a
    fraction of the in-arena bins. NOTHING IS REJECTED HERE: this used to be
    Rule 12, which dropped whole scales that covered less than
    TILING_FRAC_MIN of the floor, and the rule is gone as of 15 December
    2026. Two things decided that. The scales it deleted are ones worth
    describing -- it policed both ends of the ladder, removing the coarsest
    for having too few fields to tile and the finest for needing more than
    the tree produces, and in both cases the fields existed and had passed
    the size rule. And it deleted them WHOLESALE: a scale at 0.49 went
    entirely while one at 0.51 was kept entirely, a large difference in the
    library for an arbitrarily small difference in coverage.

    Coverage is still computed for every scale and returned in the report,
    the same way split-half agreement is still computed and written to the
    bank. Measuring is not filtering.

    Returns (coverage_by_band, band_range).
    """
    env_bins = int(G['in_env'].sum())
    coverage, kept_arr = {}, np.asarray(kept, dtype=int)
    if kept_arr.size == 0:
        return coverage, (-1, -1)
    for bk in sorted({int(band[k]) for k in kept_arr}):
        union = np.zeros(G['in_env'].shape, dtype=bool)
        for k in kept_arr[band[kept_arr] == bk]:
            union |= masks[k]
        coverage[bk] = float(union.sum() / env_bins) if env_bins else 0.0
    return coverage, (min(coverage), max(coverage))


# ---------------------------------------------------------------- pipeline

def build_tree(D2_feat, xy, feat_med, xy_med, cfg=None, verbose=True):
    """The Ward tree alone.

    Depends on LAMBDA and on nothing else — no width statistic, no threshold,
    no admission parameter — so one tree serves a whole sweep of those. Split
    out for the same reason prepare_candidates and admit_fields are split: a
    sweep that rebuilds the tree per setting is both slower and, if anything
    in the build is stochastic, not strictly like-for-like.

    Reuse is valid only across settings that share LAMBDA.
    """
    C = resolve_cfg(cfg)
    N = len(xy)
    Z = ward_linkage(D2_feat, xy, C['LAMBDA'], feat_med, xy_med, verbose=verbose)
    parent, children, depth, count = tree_from_linkage(Z, N)
    return dict(Z=Z, parent=parent, children=children, depth=depth,
                count=count, lam=C['LAMBDA'])


def prepare_candidates(X, xy, env, D2_feat, feat_med, xy_med, cfg=None,
                       device=None, tag='', verbose=True, tree=None):
    """Everything up to, but not including, the admission rules.

    Builds the tree, selects candidate nodes, measures each one's centre and
    width, and evaluates its response across the environment. None of this
    depends on the response threshold or on any admission parameter, so the
    result can be reused across a sweep of those — which makes such a sweep
    both cheaper and provably like-for-like, since every setting is then
    scored against an identical tree and identical candidates.

    Returns a context dict for `admit_fields`.
    """
    C = resolve_grid_cfg(cfg, xy, env=env, verbose=verbose)
    rng = np.random.default_rng(C['RANDOM_SEED'])
    N, D = X.shape
    G = _grid_setup(env, C)

    area_min = C['RULE8_AREA_FRAC'] * env['env_area']       # Rule 8
    area_max = C['RULE9_AREA_FRAC'] * env['env_area']       # Rule 9
    r_min, r_max = np.sqrt(area_min / np.pi), np.sqrt(area_max / np.pi)

    occupied = np.zeros(G['gx'] * G['gy'], dtype=bool)
    occupied[_bin_indices(xy, G)] = True
    occupied = occupied.reshape(G['gx'], G['gy'])
    if verbose:
        occ = float((occupied & G['in_env']).sum() / max(G['in_env'].sum(), 1))
        print(f'[{tag}] grid {G["gx"]}x{G["gy"]} @ {C["BIN_M"]} m  '
              f'({100*occ:.1f}% of in-arena bins sampled)')
        print(f'[{tag}] Rule 8 floor r >= {r_min:.3f} m   '
              f'Rule 9 ceiling r <= {r_max:.3f} m')

    # --- tree -------------------------------------------------------------
    if tree is None:
        tree = build_tree(D2_feat, xy, feat_med, xy_med, cfg=C, verbose=verbose)
    elif tree.get('lam') != C['LAMBDA'] and verbose:
        print(f'[{tag}] !! reusing a tree built at lambda={tree.get("lam")} '
              f'under lambda={C["LAMBDA"]}')
    parent, children, depth, count = (tree['parent'], tree['children'],
                                      tree['depth'], tree['count'])

    # Candidate prefilter. A field at the Rule 8 floor holds about
    # density * area_min locations; require at least half of that so the
    # size rules, not the member count, do the actual work.
    density = N / env['env_area']
    if C['SIZE_MEASURE'] == 'members':
        # No longer a prefilter with slack: under SIZE_MEASURE='members' this
        # IS Rules 8 and 9, so the bounds are the size bounds exactly. The 8
        # floor stays -- sigma over fewer than a handful of members is noise,
        # whatever the arena.
        min_members = max(8, int(round(density * area_min)))
        max_members = int(round(density * area_max))
    else:
        # SIZE_MEASURE='effective': a prefilter with slack, not the rule. It
        # only keeps the tree walk and the readout off nodes no size bound
        # could admit; the effective integral does the actual deciding.
        min_members = max(8, int(0.5 * density * area_min))
        max_members = int(2.0 * density * area_max)
    cand = np.flatnonzero((count >= min_members) & (count <= max_members))
    if verbose:
        print(f'[{tag}] candidates: {len(cand)} / {2*N-1} nodes '
              f'({min_members} <= members <= {max_members})')

    # --- mu, sigma --------------------------------------------------------
    t0 = time.time()
    cand_mu = np.empty((len(cand), D), dtype=np.float32)
    cand_sigma = np.empty(len(cand), dtype=np.float32)
    members_of = []
    quantile_mode = C['SIGMA_MODE'] == 'quantile'
    log_inv_t = np.log(1.0 / C['ACT_THRESH'])
    for k, nid in enumerate(cand):
        m = node_members(int(nid), children, N)
        members_of.append(m)
        cand_mu[k] = X[m].mean(axis=0)
        s = m if len(m) <= C['SIGMA_MAX_MEMBERS'] else rng.choice(m, C['SIGMA_MAX_MEMBERS'], replace=False)
        sub = D2_feat[np.ix_(s, s)]
        iu = np.triu_indices(len(s), k=1)
        if not quantile_mode:
            cand_sigma[k] = np.sqrt(np.percentile(sub[iu], C['SIGMA_PCTL']))
            continue
        # Squared distance of each member to the node centroid, straight from
        # the pairwise block: ||x_i - mu||^2 = mean_j d2_ij - mean_jk d2_jk / 2.
        dc2 = sub.mean(axis=1) - 0.5 * sub.mean()
        np.maximum(dc2, 0, out=dc2)
        q2 = float(np.percentile(dc2, C['EXTENT_PCTL']))
        d_min2 = float(dc2.min())
        # sigma placing the ACT_THRESH cut at that quantile. Degenerate when
        # the quantile is not above the closest member (identical vectors, as
        # in lidar's out-of-range centre); sigma = 0 there, and the readout
        # already treats that as a point response.
        cand_sigma[k] = np.sqrt((q2 - d_min2) / (2.0 * log_inv_t)) if q2 > d_min2 else 0.0
    if verbose:
        print(f'  centres + widths: {time.time()-t0:.1f}s')

    # --- environment readout ---------------------------------------------
    half_id = rng.integers(0, 2, size=N)
    (resp_all, resp_a, resp_b, samp_mean, samp_peak,
     samp_mean_clip) = environment_readout(
        X, xy, cand_mu, cand_sigma, G, C, device, half_id, verbose=verbose)

    # The spread measure. mean/peak is the fraction of its own peak the cell
    # holds on average over the sampled set; times the floor those samples
    # tile, that is the integral of the normalised response. Both terms come
    # from the samples, so no position is read -- see AREA_EFF_NOTE. A
    # degenerate candidate (sigma 0, identical vectors) has peak 0 and is
    # given area 0, which Rule 8 then rejects as too small.
    #
    # N * spacing^2, NOT env_area. The collection keeps out of a margin at
    # the wall and out of the obstacles, so the sampled floor is smaller
    # than the arena and scaling by the arena would inflate every cell's
    # area_eff by the same factor -- harmless for ranking, wrong against a
    # ceiling in m^2. Measured on circ_lm10_r10_o10: 32,732 samples at
    # 0.09372 m tile 287 m^2 of a 314 m^2 arena, so the arena would read 9%
    # high. The spacing is the lattice's, not C['BIN_M'], because an
    # explicit --bin-m leaves BIN_M unrelated to the sampling.
    samp_area = float(N) * lattice_spacing(xy) ** 2
    denom = np.maximum(samp_peak, 1e-300)
    # The admitted measure: integrated only over the samples at or above
    # AREA_EFF_ALPHA of the cell's own peak. Equal to area_eff_full when
    # AREA_EFF_ALPHA is None, because the readout then returns one mean twice.
    area_eff = np.where(samp_peak > 0, samp_mean_clip / denom, 0.0) * samp_area
    # The untruncated integral, kept as a REPORTED property only. It is the
    # one quantity that can see a response sprawling below half the peak, so
    # it stays computed and written (area_eff_full_m2) even though the clipped
    # measure is what Rules 8 and 9 read. Measuring is not filtering.
    area_eff_full = np.where(samp_peak > 0, samp_mean / denom, 0.0) * samp_area
    if verbose:
        print(f'  sampled floor: {samp_area:.1f} m^2 of a {env["env_area"]:.1f} '
              f'm^2 arena ({100 * samp_area / env["env_area"]:.0f}%)')
        a_eff = C['AREA_EFF_ALPHA']
        cut = 'untruncated' if a_eff is None else f'clipped at alpha {a_eff:g}'
        print(f'  effective area ({cut}): median {np.median(area_eff):.2f} '
              f'm^2, p99 {np.percentile(area_eff, 99):.1f}, '
              f'max {area_eff.max():.1f}')
        if a_eff is not None:
            print(f'  untruncated, for audit: median '
                  f'{np.median(area_eff_full):.2f} m^2, '
                  f'p99 {np.percentile(area_eff_full, 99):.1f}, '
                  f'max {area_eff_full.max():.1f}')
    if not 0.4 < samp_area / env['env_area'] < 1.6:
        print(f'  WARNING: the lattice tiles {samp_area:.0f} m^2 against an '
              f'arena of {env["env_area"]:.0f} m^2. area_eff assumes the '
              f'samples cover the floor uniformly; if they do not, '
              f"SIZE_MEASURE='effective' is comparing against the wrong "
              f'ceiling.')

    return dict(G=G, occupied=occupied, env=env, N=N, D=D, tag=tag,
                feat_med=feat_med, tree=tree,
                cand=cand, cand_mu=cand_mu, cand_sigma=cand_sigma,
                parent=parent, children=children, depth=depth, count=count,
                resp_all=resp_all, resp_a=resp_a, resp_b=resp_b,
                area_eff=area_eff, area_eff_full=area_eff_full,
                samp_peak=samp_peak,
                area_min=area_min, area_max=area_max, r_min=r_min, r_max=r_max,
                min_members=min_members, max_members=max_members)


def admit_fields(ctx, cfg=None, verbose=True):
    """Apply the response threshold and the admission rules to a context.

    Returns
    -------
    bank_df : one row per surviving field
    kept_mu : (n_fields, D) feature-space centres, aligned to bank_df
    report  : funnel counts, band coverage, and per-rule diagnostics
    """
    C = resolve_cfg(cfg)
    G, occupied, env = ctx['G'], ctx['occupied'], ctx['env']
    N, D, tag = ctx['N'], ctx['D'], ctx['tag']
    cand, cand_mu, cand_sigma = ctx['cand'], ctx['cand_mu'], ctx['cand_sigma']
    parent, children, depth, count = (ctx['parent'], ctx['children'],
                                      ctx['depth'], ctx['count'])
    resp_all, resp_a, resp_b = ctx['resp_all'], ctx['resp_a'], ctx['resp_b']
    area_eff_cand = ctx['area_eff']
    area_eff_full_cand = ctx['area_eff_full']
    # The largest response each candidate reaches over the samples. It is
    # what ACT_THRESH is a fraction of, so it is the quantity a clip is set
    # against, and until now it was computed and dropped.
    samp_peak = ctx.get('samp_peak')
    feat_med = ctx['feat_med']
    area_min, area_max = ctx['area_min'], ctx['area_max']
    r_min, r_max = ctx['r_min'], ctx['r_max']
    min_members, max_members = ctx['min_members'], ctx['max_members']

    # --- per-candidate masks, shapes, rule tests --------------------------
    n_cand = len(cand)
    masks = [None] * n_cand
    shape = [None] * n_cand
    cc_frac = np.zeros(n_cand); n_comp = np.zeros(n_cand, dtype=int)
    sh_iou = np.zeros(n_cand)
    for k in range(n_cand):
        m_all, _ = mask_from_grid(resp_all[k], G, occupied, C)
        masks[k] = m_all
        shape[k] = field_shape(m_all, G)
        cc_frac[k], n_comp[k] = largest_component_fraction(m_all)
        ma, _ = mask_from_grid(resp_a[k], G, occupied, C)
        mb, _ = mask_from_grid(resp_b[k], G, occupied, C)
        sh_iou[k] = mask_iou(ma, mb)

    # --- candidate fields: one per subfield ------------------------------
    # From here on a candidate is a candidate FIELD. With FIELD_UNIT
    # 'subfield' that is one region of a cluster's mask, and `clu` maps it
    # back to its cluster; with 'cluster' it is the cluster itself.
    n_clusters = n_cand
    clu = np.arange(n_cand)
    sub_id = np.zeros(n_cand, dtype=int)
    if C['FIELD_UNIT'] == 'subfield':
        min_bins = area_min / G['bin_area']
        ex_masks, ex_clu, ex_sub = [], [], []
        for k in range(n_clusters):
            for j, m in enumerate(split_subfields(masks[k], min_bins)):
                ex_masks.append(m)
                ex_clu.append(k)
                ex_sub.append(j)
        clu = np.asarray(ex_clu, dtype=int)
        sub_id = np.asarray(ex_sub, dtype=int)
        masks = ex_masks
        shape = [field_shape(m, G) for m in masks]
        cc_frac, n_comp, sh_iou = cc_frac[clu], n_comp[clu], sh_iou[clu]
        n_cand = len(masks)
    elif C['FIELD_UNIT'] != 'cluster':
        raise ValueError(f"FIELD_UNIT must be 'subfield' or 'cluster', "
                         f"not {C['FIELD_UNIT']!r}")
    # Subfields per cluster that are candidates (at least the floor).
    n_sub = np.bincount(clu, minlength=n_clusters)[clu]

    area = np.array([s['area'] for s in shape])
    a_ax = np.array([s['a'] for s in shape])
    b_ax = np.array([s['b'] for s in shape])
    elong = np.array([s['elongation'] for s in shape])
    theta = np.array([s['theta'] for s in shape])
    r_eq = np.array([s['r_eq'] for s in shape])
    cx = np.array([s['cx'] for s in shape])
    cy = np.array([s['cy'] for s in shape])

    # --- funnel -----------------------------------------------------------
    funnel = [('candidates', n_cand)]

    # Members per candidate field, and the radius a field of that many
    # members would have at the arena's mean sampling density. Both are
    # position-free: density is N / arena area, a single global constant.
    density = N / env['env_area']
    n_mem = count[cand[clu]].astype(np.float64)
    r_mem = np.sqrt(n_mem / max(density * np.pi, 1e-12))

    # Spread is a property of the CELL, not of one of its lobes, so every
    # lobe of a split cluster carries the cluster's value.
    area_eff = area_eff_cand[clu]
    area_eff_full = area_eff_full_cand[clu]
    # How the effective integral relates to the half-max footprint for a
    # clean Gaussian cell. Rules 8 and 9 scale their bounds by it, and the
    # equivalent radius below divides it out, so the scale labels stay
    # comparable across size measures and across AREA_EFF_ALPHA.
    eff = eff_scale(C)
    eff_min, eff_max = area_min * eff, area_max * eff
    # The equivalent honest-field radius: the r_eq a Gaussian field holding
    # this much response would have. Equal to r_eq for a clean field.
    r_eff = np.sqrt(area_eff / (np.pi * eff))

    if C['SIZE_MEASURE'] == 'members':
        pass_size = (n_mem >= min_members) & (n_mem <= max_members)
    elif C['SIZE_MEASURE'] == 'effective':
        pass_size = (area_eff >= eff_min) & (area_eff <= eff_max)      # Rules 8, 9
    else:
        raise ValueError(f"SIZE_MEASURE must be 'effective' or 'members', "
                         f"not {C['SIZE_MEASURE']!r}")
    funnel.append(('rule_8_9_size', int(pass_size.sum())))
    if verbose and C['SIZE_MEASURE'] == 'effective':
        a_eff = C['AREA_EFF_ALPHA']
        cut = 'untruncated' if a_eff is None else f'clipped at alpha {a_eff:g}'
        too_big = int((area_eff > eff_max).sum())
        too_small = int((area_eff < eff_min).sum())
        print(f'[{tag}] Rules 8/9 on effective area ({cut}, floor '
              f'{eff_min:.3f} m^2, ceiling {eff_max:.1f} m^2 = '
              f'{100 * C["RULE9_AREA_FRAC"]:.0f}% of the floor at '
              f'eff_scale {eff:.3f}): {too_small} of {n_cand} candidate '
              f'fields rejected as too small, {too_big} as too large')
        if a_eff is not None:
            # The clipped integral cannot exceed the footprint it is taken
            # over, so it cannot see a response sprawling below the cut. Say
            # how many cells the untruncated measure WOULD have rejected,
            # since that is exactly what this configuration gives up.
            hidden = int(((area_eff <= eff_max)
                          & (area_eff_full > area_max / LN2)).sum())
            print(f'[{tag}] spread not acted on: {hidden} admitted fields '
                  f'would fail Rule 9 on the untruncated integral '
                  f'(area_eff_full_m2 records it)')

    # Everything that passed on size is a field. There is no second stage:
    # contiguity, reliability, competition and tiling all used to sit here
    # and all are gone, so `kept` is simply the size rule's verdict.
    kept = [int(k) for k in np.flatnonzero(pass_size)]

    # Scale bands label a field and group the coverage report. Under
    # 'members' the label is the radius the member count implies, so a
    # position-free admission is not reported under a position-derived
    # label; under 'effective' it is the equivalent honest-field radius.
    band = assign_bands(r_mem if C['SIZE_MEASURE'] == 'members' else r_eff,
                        r_min, C['BAND_RATIO'])
    coverage, band_range = scale_coverage(kept, band, masks, G)

    if verbose:
        print(f'[{tag}] funnel: ' + ' -> '.join(f'{n}={c}' for n, c in funnel))
        print(f'[{tag}] scale coverage: '
              + ', '.join(f'S{b}={coverage[b]*100:.0f}%' for b in sorted(coverage))
              + f'  (scales {band_range[0]}..{band_range[1]})')
        if not kept:
            print(f'[{tag}] !! no field passed the size rule — every '
                  f'candidate fell outside '
                  f'[{100*C["RULE8_AREA_FRAC"]:.3f}%, '
                  f'{100*C["RULE9_AREA_FRAC"]:.0f}%] of the floor')

    # --- bank -------------------------------------------------------------
    kept = sorted(kept, key=lambda k: r_eq[k])
    d_wall = wall_distance(cx[kept], cy[kept], env) if kept else np.array([])
    rows = []
    for i, k in enumerate(kept):
        nid = int(cand[clu[k]])
        rows.append(dict(
            node_id=nid, subfield_id=int(sub_id[k]),
            n_subfields=int(n_sub[k]),
            depth=int(depth[nid]), n_members=int(count[nid]),
            sigma_feature=float(cand_sigma[clu[k]]),
            # The cell's largest response over the samples, in raw RBF
            # units. The field boundary is ACT_THRESH of it, and so is the
            # clip the encoder applies: alpha * peak_response is an
            # absolute level this cell's response is compared against.
            peak_response=(float(samp_peak[clu[k]])
                           if samp_peak is not None else float('nan')),
            # The position-free scale: the radius this member count implies
            # at the arena's mean density. Under SIZE_MEASURE='members' this
            # is the quantity admission actually used, so analysis asking how
            # scale affects anything should prefer it to radius_env_m, which
            # is measured through the floor projection.
            radius_members_m=float(r_mem[k]),
            area_env_m2=float(area[k]), radius_env_m=float(r_eq[k]),
            # Total response over peak, as an area. area_eff_m2 /
            # (area_env_m2 / ln 2) is 1 for a Gaussian field and large for a
            # cell whose ellipse understates it. Written whatever
            # SIZE_MEASURE is, so an old library can still be audited.
            area_eff_m2=float(area_eff[k]), radius_eff_m=float(r_eff[k]),
            # The untruncated integral. area_eff_full_m2 / area_eff_m2 is
            # 1 / (1 - AREA_EFF_ALPHA) ... 2 for a clean cell and far larger
            # for one whose response sprawls below the clip; nothing rejects
            # on it, so it is the audit trail for the spread the clipped
            # measure cannot see. See AREA_EFF_NOTE.
            area_eff_full_m2=float(area_eff_full[k]),
            semi_major_m=float(a_ax[k]), semi_minor_m=float(b_ax[k]),
            elongation=float(elong[k]), orientation_rad=float(theta[k]),
            centroid_x=float(cx[k]), centroid_y=float(cy[k]),
            dist_to_wall_m=float(d_wall[i]),
            scale=int(band[k]),
            cc_frac=float(cc_frac[k]), n_components=int(n_comp[k]),
            split_half_iou=float(sh_iou[k]),
            parent_id=int(parent[nid]), is_leaf=bool(nid < N),
        ))
    # Explicit schema so a channel that admits nothing still writes a
    # well-formed, readable bank.csv with headers rather than an empty file.
    BANK_COLUMNS = ['node_id', 'subfield_id', 'n_subfields',
                    'n_selected_subfields', 'multifield',
                    'depth', 'n_members', 'sigma_feature', 'peak_response',
                    'radius_members_m',
                    'area_env_m2', 'radius_env_m', 'area_eff_m2',
                    'area_eff_full_m2',
                    'radius_eff_m', 'semi_major_m', 'semi_minor_m',
                    'elongation', 'orientation_rad', 'centroid_x', 'centroid_y',
                    'dist_to_wall_m', 'scale', 'cc_frac', 'n_components',
                    'split_half_iou', 'parent_id', 'is_leaf']
    bank_df = pd.DataFrame(rows, columns=BANK_COLUMNS)
    # A unit is multifield when two or more of its subfields were selected.
    n_sel = bank_df.groupby('node_id').node_id.transform('size')
    bank_df['n_selected_subfields'] = n_sel.astype(int) if len(bank_df) else []
    bank_df['multifield'] = (n_sel >= 2) if len(bank_df) else []
    kept_mu = (cand_mu[clu[kept]] if kept
               else np.empty((0, D), dtype=np.float32))

    # How tight is a candidate relative to the whole dataset? sigma_ratio
    # near 1 means a node's members are as spread out in feature space as
    # two random locations are — the channel carries no usable locality at
    # that scale, the RBF response is near-flat, and the "field" covers the
    # arena. This is what separates a channel that fails to localise from
    # one that merely produces few fields.
    sigma_ratio = cand_sigma / np.sqrt(max(feat_med, 1e-12))

    report = dict(
        act_thresh=float(C['ACT_THRESH']),
        funnel=funnel, coverage=coverage,
        median_sigma_ratio=float(np.median(sigma_ratio)),
        cand_sigma_ratio=sigma_ratio,
        band_lo=int(band_range[0]), band_hi=int(band_range[1]),
        r_min=float(r_min), r_max=float(r_max),
        area_min=float(area_min), area_max=float(area_max),
        min_members=int(min_members), max_members=int(max_members),
        n_candidates=int(n_cand), n_clusters=int(n_clusters),
        field_unit=C['FIELD_UNIT'],
        # Each candidate field's cluster (an index into ctx['cand']) and its
        # place among that cluster's subfields, largest first.
        cand_cluster=clu, cand_subfield=sub_id, cand_n_subfields=n_sub,
        # Contiguity and reliability over the admitted fields. Measured and
        # reported; neither rejects anything. frag_rate is the share whose
        # largest connected region holds under FRAG_REPORT_FRAC of the mask.
        frag_rate=float((cc_frac[pass_size] < FRAG_REPORT_FRAC).mean()) if pass_size.any() else 0.0,
        median_cc_frac=float(np.median(cc_frac[pass_size])) if pass_size.any() else 0.0,
        frag_report_frac=float(FRAG_REPORT_FRAC),
        median_split_half_iou=float(np.median(sh_iou[pass_size])) if pass_size.any() else 0.0,
        cand_cc_frac=cc_frac, cand_split_half_iou=sh_iou,
        cand_pass_size=pass_size, cand_r_eq=r_eq, cand_elongation=elong,
        # Per-candidate measurements, so an audit can ask which candidates
        # died and where in the size window, without re-implementing the
        # rule and drifting from it (run_prune_audit.py). There is only one
        # stage left, so cand_pass_size IS the verdict. Callers that dump
        # this report to JSON already drop arrays, so it costs nothing there.
        cand_area=area, cand_band=band, cand_cx=cx, cand_cy=cy,
        cand_area_eff=area_eff, cand_area_eff_full=area_eff_full,
        eff_scale=float(eff), eff_min=float(eff_min), eff_max=float(eff_max),
        area_eff_alpha=C['AREA_EFF_ALPHA'],
        grid=dict(gx=G['gx'], gy=G['gy'], bin_area=G['bin_area']),
    )
    return bank_df, kept_mu, report


def build_bank(X, xy, env, D2_feat, feat_med, xy_med, cfg=None,
               device=None, tag='', verbose=True):
    """Prepare candidates and admit fields in one call.

    Thin wrapper over `prepare_candidates` + `admit_fields`, kept because
    most callers run a single configuration and do not need the split.
    """
    ctx = prepare_candidates(X, xy, env, D2_feat, feat_med, xy_med,
                             cfg=cfg, device=device, tag=tag, verbose=verbose)
    return admit_fields(ctx, cfg=cfg, verbose=verbose)
