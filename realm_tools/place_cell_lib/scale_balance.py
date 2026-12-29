"""Levelling the clip across place-field scales: the beta knob.

THE PROBLEM, measured on circ_lm10_r10_o10_tex's 994-cell eff15 library.
A cell is kept where `raw >= alpha * that cell's own peak`, one alpha for
every cell. Because a small-scale cell's response falls off steeply in
space -- its patch of feature space maps to about 2.5 m^2 of floor per unit
sigma, against 104 m^2 for a scale-4 cell -- the same alpha buys wildly
different amounts of floor:

    alpha 0.50, median active area    scale 0   0.57 m^2
                                      scale 4  30.80 m^2      1 : 54

The population is 603 scale-0 cells and 16 scale-4 cells, so per BAND the
imbalance largely cancels at a high alpha (1.29 against 1.86 cells expected
on at a random place) and badly does not at a lower one (3.58 against 7.10
at alpha 0.25, so sixteen cells outvote six hundred two to one). It also
shows up in the ranking: scale 0 is 60.7% of the library and 7.4% of the
top ten cells at a waypoint, while scale 4 is 1.6% and 35.1%.

THE KNOB. Give every cell its own effective alpha,

    alpha_eff_i = alpha * (A_i / A_ref) ** beta

where A_i is the cell's `area_eff` -- the untruncated integral of its
response over the floor, in m^2, which is what `environment_readout`
already measures as samp_mean / samp_peak * samp_area -- and A_ref is the
library median of it.

Read it three ways:

  * a cell of median size has A_i = A_ref, so the ratio is 1 and 1 to any
    power is 1. Its threshold does not move, whatever beta is: the knob
    pivots the library about its own median rather than sliding it.
  * a small cell has A_i < A_ref, so alpha_eff < alpha. Lower bar, more
    floor.
  * a large cell gets a higher bar and less floor.

beta is only how hard it pushes. beta = 0 reproduces the current rule
exactly, which is what makes this an ablation axis and not a redesign.

WHY beta = 1 IS A MECHANISM AND NOT A FUDGE. A cell's mean response over
the floor is mean_i = peak_i * A_i / floor_area. Substituting at beta = 1,

    raw_i >= alpha * peak_i * (A_i / A_ref)
           = (alpha * floor_area / A_ref) * mean_i

-- one global constant times the cell's own mean. Which is exactly:
multiplicatively scale every cell's output by 1 / mean_i so they all reach
a common target rate, then apply ONE shared threshold. That is synaptic
scaling toward a firing-rate set point (Turrigiano et al. 1998; Turrigiano
2008) plus a single inhibitory level, which is a standard homeostatic
circuit. beta is then how far scaling has run toward its set point, and
partial is what is observed anyway -- scaling is slow and does not fully
equalise.

There is a second reason to want to move in this direction. `alpha *
peak_i` requires every cell to know its own MAXIMUM response over the whole
environment, and no neuron can measure a maximum. A running mean is exactly
what a neuron can measure, and is the substrate of every known homeostatic
rule, so beta also walks the rule from something physiologically impossible
toward something standard.

WHY area_eff AND NOT THE SCALE BAND. It is continuous, so there is no cliff
at a band boundary and a cell that is atypical for its band is judged on its
own merits rather than its label's. And it is already measured per cell, so
nothing new has to be computed to use it.

HOW FAR TO PUSH IT. Measured on the held-out grid at alpha 0.30, expected
cells of each band on at a random place:

    beta   s0     s1     s2     s3     s4     s5
    0.00   2.60   6.52   7.14   7.31   5.93   1.43
    0.15   2.72   2.79   2.69   3.18   2.82   0.85
    1.00   8.19   1.91   1.28   1.43   1.86   0.53

beta around 0.15 flattens the bands. beta = 1 -- full synaptic scaling --
overshoots hard and inverts the imbalance, which is the argument for a knob
rather than for the pure mechanism.

WHAT IT DOES NOT DO. It changes how OFTEN a cell clears its bar, never how
loud it is when it does. The peaks are nearly scale-independent already
(median 0.370 at scale 0 against 0.440 at scale 4) and after the encoder's
row normalisation a small cell that is on actually contributes MORE, since
it is on only near its own peak while a large cell is usually just over its
threshold. Loudness is a job for the normalisation pool, not for this.
"""

import numpy as np

# The knob's neutral position: the rule the library has always used.
BETA_NONE = 0.0

# Where a sweep should look: the control, the point where the scale bands
# flatten on circ_lm10_r10_o10_tex, and twice that.
#
# These do NOT need the alpha grid widened to match, which is the natural
# worry. At beta 0.3 the largest cells' alpha_eff is about twice the
# nominal alpha and the very largest clamp just under 1 -- but a sweep
# computes alpha_eff per cell and masks against it directly, so there is
# no grid to run off the end of. (Interpolating a cell's area from a
# tabulated alpha sweep, which is a different thing, does run out at 0.5;
# that is a property of the table, not of the rule.)
BETA_SWEEP = (0.0, 0.15, 0.30)


def reference_area(area_eff):
    """The pivot: the library's median area_eff, in m^2.

    The MEDIAN rather than the mean, because area_eff spans two orders of
    magnitude and is heavily right-skewed -- 603 of the 994 cells are in
    the smallest band. A mean pivot would sit well above the typical cell
    and beta would then shift the whole library down rather than balance
    it about its middle.

    Cells with no measured response are left out; a zero would drag the
    pivot and their own ratio is undefined anyway.
    """
    a = np.asarray(area_eff, dtype=np.float64)
    live = a[np.isfinite(a) & (a > 0)]
    if not live.size:
        raise ValueError('no cell has a positive area_eff, so there is no '
                         'pivot to balance the library about')
    return float(np.median(live))


def alpha_effective(alpha, area_eff, beta=BETA_NONE, ref=None):
    """Per-cell clip level, as a fraction of each cell's own peak.

    Parameters
    ----------
    alpha : float
        The population-level clip, as before. At beta 0 every cell gets
        exactly this.
    area_eff : (n_cells,) float
        Each cell's untruncated response integral over the floor, m^2.
    beta : float
        0 is the current rule, 1 is full synaptic scaling. See the module
        docstring for why about 0.15 is where the bands flatten.
    ref : float, optional
        The pivot. Default is `reference_area(area_eff)`. Pass it
        explicitly when sweeping, so every frame of the sweep pivots about
        the same number -- recomputing it per frame would make beta and
        the pivot move together and the sweep would not be a sweep of one
        variable.

    Returns
    -------
    (n_cells,) float64 in [0, 1). Clipped below 1 because alpha_eff >= 1
    silences a cell everywhere including at its own peak, which is not a
    clip but a deletion, and the facts downstream would read it as a cell
    with no field rather than as one that was switched off.
    """
    a = np.asarray(area_eff, dtype=np.float64)
    alpha = float(alpha)
    if not 0.0 <= alpha < 1.0:
        raise ValueError(f'alpha must be in [0, 1), got {alpha}')
    if beta == 0.0:
        return np.full(a.shape, alpha)
    if ref is None:
        ref = reference_area(a)
    if not ref > 0:
        raise ValueError(f'the pivot must be positive, got {ref}')
    # A cell with no measured response keeps the population alpha: there is
    # no ratio to raise, and it is silent everywhere regardless.
    ratio = np.where(np.isfinite(a) & (a > 0), a / float(ref), 1.0)
    return np.clip(alpha * ratio ** float(beta), 0.0, 1.0 - 1e-9)


def parse_betas(text):
    """A comma list of betas, or a single one. Mirrors parse_alphas."""
    if text is None or text == '':
        return [BETA_NONE]
    return [float(v) for v in str(text).split(',')]


def tag(value):
    """Filename tag for an alpha or a beta: 0.15 -> '150'.

    Three digits of milli-units, the same convention alpha_sweep has always
    used for its sprites, so an (alpha, beta) pair reads as alphaNNN_bNNN
    and sorts the way it is swept.
    """
    return f'{int(round(float(value) * 1000)):03d}'
