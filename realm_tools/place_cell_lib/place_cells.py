"""
place_cells.py

Vectorised place cell ensembles for the REALM / VPCE framework.

Two ensemble types share the same RBF core:

    SpatialPlaceCellEnsemble   — cells defined in 2D (x, y) space
                                  used by navigation / RL agents

    VisualPlaceCellEnsemble    — cells defined in high-dimensional feature
                                  space (the VPCE model)

Both expose the same interface:

    ensemble.activate(inputs)  →  np.ndarray  shape (N, K)

where N is the number of observations and K is the number of place cells.
Activations are computed with a single vectorised pass — no per-cell Python
loops, no mutable state stored inside cell objects.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

CLIP_MODES = ('hard', 'soft')


def apply_clip(raw, thresholds, mode='hard'):
    """Silence a cell outside its own field.

    `thresholds` is one absolute response level per cell, alpha times that
    cell's peak response over the fitted dataset. A place cell in the
    standard RBF form is silent outside a radius r_i and Gaussian inside
    it, with alpha the response at that radius as a fraction of the
    response at the centre. The response falls monotonically with distance,
    so

        d <= r_i    is the same statement as    raw >= alpha * peak

    and a level per cell is all that is needed; no distance is recomputed
    and the encode costs one comparison.

    THE LEVEL IS AGAINST THE MEASURED PEAK, not against the analytic 1 at
    the centroid. The fit solves

        sigma^2 = (q2 - d_min2) / (2 ln(1/ACT_THRESH))

    so a cell's largest response over the samples is
    2^(-d_min2 / (q2 - d_min2)). In ~60,000 dimensions no view sits on a
    centroid, that number is far below 1 and differs cell to cell, and a
    cut at a fraction of 1 would silence the whole library.

    'hard' zeroes what is below the level and leaves the rest. It is the
    published form, and it is what the field boundary already means, so the
    drawn ellipse and the encoded vector come to agree.

    'soft' subtracts the level and rectifies. It reaches zero at the same
    boundary but continuously, so a cell does not appear at alpha of its
    peak the instant the robot crosses an edge, which under row
    normalization moves every other cell's share with it. It is also the
    threshold-linear shape of a rate-coded neuron. It changes the values
    inside the field as well as outside, so it describes a slightly
    different cell from the one the bank measured.

    A ROW CAN COME BACK ALL ZERO, where no cell's field covers the
    observation, and row normalization leaves it that way rather than
    manufacturing a unit of evidence out of nothing. That is the honest
    encoding of a place the library does not describe, and it is also
    information the policy cannot act on: one silent observation is
    indistinguishable from another. Measured over both r = 10 libraries,
    2.8% of the floor is reached by no cell at any alpha from 0.05 up,
    rising to 6.4% at 0.50. `VpceObserver` counts them, because a run that
    will not converge is otherwise the first symptom.
    """
    if mode == 'hard':
        return np.where(raw >= thresholds, raw, 0.0)
    if mode == 'soft':
        return np.maximum(raw - thresholds, 0.0)
    raise ValueError(f'unknown clip={mode!r}; expected one of {CLIP_MODES}')


def rbf_activations(features, centers, radii, normalize='row', c_sq=None,
                    thresholds=None, clip='hard'):
    """
    Compute the RBF activation matrix.

    Uses the identity  ||a-b||² = ||a||² - 2a·b + ||b||²  to compute all
    pairwise distances via matrix multiplication, avoiding the O(N·K·D)
    memory cost of the naive broadcast approach.

    Parameters
    ----------
    features : np.ndarray, shape (N, D)
        Observation feature vectors.  For SpatialPlaceCellEnsemble D=2.
    centers  : np.ndarray, shape (K, D)
        Place cell centroids in feature space.
    radii    : np.ndarray, shape (K,)
        RBF sigma (receptive field width) per cell.
    c_sq     : np.ndarray, shape (K,), optional
        Precomputed row norms of `centers`. The centres never change, so
        recomputing this on every call re-reads the whole centroid matrix
        for nothing -- at 1223 cells x 58912 features that is 576 MB a
        call, and it was the single largest cost in a training step.
    thresholds : np.ndarray, shape (K,), optional
        One absolute response level per cell, alpha times that cell's peak.
        None leaves the Gaussian running to the wall, which is what every
        run before this did. See `apply_clip`.
    clip : {'hard', 'soft'}
        How `thresholds` is applied. See `apply_clip`.
    normalize : {'row', 'minmax', None}
        How to normalise the raw RBF response.
        - 'row'    : each row sums to 1 (population code — default).
        - 'minmax' : per-cell min-max along the column so each cell's peak
                     response across the batch → 1 and its minimum → 0.
                     Only meaningful when features covers a range of
                     observations (e.g. a whole trajectory or arena sweep).
        - None     : raw Gaussian response in (0, 1].

    Returns
    -------
    np.ndarray, shape (N, K)
    """
    features = np.atleast_2d(features)
    f_sq     = np.sum(features ** 2, axis=1, keepdims=True)   # (N, 1)
    if c_sq is None:
        c_sq = np.sum(centers ** 2, axis=1)                    # (K,)
    fc       = features @ centers.T                             # (N, K)
    dist_sq  = np.maximum(f_sq - 2 * fc + c_sq, 0)            # (N, K)
    raw      = np.exp(-dist_sq / (2 * radii ** 2))             # (N, K)

    # BEFORE the normalization, never after. Row normalization divides by a
    # sum over cells, so a clip applied afterwards would test a cell's share
    # of this observation against a level measured on its raw response, and
    # the two are not in the same units.
    if thresholds is not None:
        raw = apply_clip(raw, thresholds, clip)

    if normalize == 'row':
        row_sums = raw.sum(axis=1, keepdims=True)
        return raw / np.where(row_sums == 0, 1, row_sums)
    if normalize == 'minmax':
        col_min = raw.min(axis=0, keepdims=True)
        col_max = raw.max(axis=0, keepdims=True)
        span    = col_max - col_min
        return (raw - col_min) / np.where(span == 0, 1, span)
    if normalize is None:
        return raw
    raise ValueError(f"unknown normalize={normalize!r}; expected 'row', 'minmax', or None")


# ---------------------------------------------------------------------------
# Ensemble classes
# ---------------------------------------------------------------------------

class SpatialPlaceCellEnsemble:
    """
    Place cell ensemble defined in 2D (x, y) physical space.

    Replaces the old PlaceCell / PlaceCellNetwork pair with a fully
    vectorised implementation.  No per-cell objects, no mutable activity
    state — activation is computed on demand and returned as a numpy array.

    Parameters
    ----------
    centers : array-like, shape (K, 2)   — cell centres in metres
    radii   : array-like, shape (K,)     — RBF sigma per cell in metres

    Example
    -------
    >>> ensemble = SpatialPlaceCellEnsemble(centers, radii)
    >>> act = ensemble.activate(np.array([[x, y]]))   # (1, K)
    >>> act = ensemble.activate(positions)             # (N, K)
    """

    def __init__(self, centers, radii):
        self.centers = np.asarray(centers, dtype=np.float64)   # (K, 2)
        self.radii   = np.asarray(radii,   dtype=np.float64)   # (K,)

    @property
    def n_cells(self):
        return len(self.radii)

    def activate(self, positions, normalize='row'):
        """
        Compute activations for one or more (x, y) positions.

        Parameters
        ----------
        positions : array-like, shape (N, 2) or (2,)
        normalize : {'row', 'minmax', None} — see `rbf_activations`.

        Returns
        -------
        np.ndarray, shape (N, K)
        """
        return rbf_activations(
            np.asarray(positions, dtype=np.float64),
            self.centers,
            self.radii,
            normalize=normalize,
        )


class VisualPlaceCellEnsemble:
    """
    Visual Place Cell (VPCE) ensemble defined in high-dimensional feature space.

    Replaces the old VisiualPlaceCell / VisualPlaceCellNetwork pair.
    Centers and radii are produced by fit_kmeans / fit_gmm in clustering.py
    and are stored in the PlaceCellEnsemble HDF5 model file.

    Parameters
    ----------
    centers : array-like, shape (K, D)   — cluster centroids in feature space
    radii   : array-like, shape (K,)     — RBF sigma per cell

    Example
    -------
    >>> ensemble = VisualPlaceCellEnsemble(centers, radii)
    >>> act = ensemble.activate(features_pca)   # (N, K)
    >>> act = ensemble.activate(single_obs)     # (1, K)
    """

    def __init__(self, centers, radii, channels=None, scales=None,
                 peaks=None, alpha=0.0, clip='hard'):
        # float32, not float64. The centroids are means of float32 features
        # (rules.py builds cand_mu as float32), so float64 stored nothing
        # that was not already an exact upcast -- it only doubled the memory
        # traffic of every activation. Measured at 1223 x 58912: 340 ms per
        # observation in float64 with c_sq recomputed each call, 9.8 ms in
        # float32 with it cached, agreeing to the last bit.
        self.centers = np.ascontiguousarray(centers, dtype=np.float32)
        self.radii   = np.asarray(radii, dtype=np.float32)
        # Accumulated in float64 for accuracy, kept in float32 to match the
        # matmul it is added to.
        self._c_sq = np.sum(np.asarray(self.centers, dtype=np.float64) ** 2,
                            axis=1).astype(np.float32)
        # How the feature space was built. Carried so a saved ensemble can be
        # applied to a NEW observation later -- see `encode`.
        self.channels = tuple(channels) if channels is not None else None
        self.scales   = (np.asarray(scales, dtype=np.float64)
                         if scales is not None else None)
        # Each cell's largest response over the dataset it was fitted on.
        # Carried because a clip is a fraction of it, and because nothing
        # downstream can recover it without the whole feature matrix.
        self.peaks = (np.asarray(peaks, dtype=np.float32)
                      if peaks is not None else None)
        self.set_clip(alpha, clip)

    def set_clip(self, alpha, clip='hard'):
        """Set the field boundary the encoder enforces, and check it can.

        alpha 0 is no clip, which is how every run before this one
        encoded. Anything above it needs `peaks`, so a library fitted
        before they were recorded is refused here rather than silently
        encoding without the clip the caller asked for.
        """
        alpha = float(alpha or 0.0)
        if not 0.0 <= alpha < 1.0:
            raise ValueError(f'alpha must be in [0, 1), got {alpha}')
        if clip not in CLIP_MODES:
            raise ValueError(f'unknown clip={clip!r}; expected one of {CLIP_MODES}')
        if alpha > 0 and self.peaks is None:
            raise ValueError(
                f'alpha={alpha:g} was asked for, but this ensemble carries no '
                f'per-cell peak response, so there is no level to clip at.\n'
                f'  Libraries fitted before 2026-12-15 lack it. Add it without '
                f'refitting:\n'
                f'    sbatch slurm/ensemble_peaks.sh <arena>')
        if self.peaks is not None and len(self.peaks) != self.n_cells:
            raise ValueError(f'{len(self.peaks)} peaks for {self.n_cells} cells')
        self.alpha, self.clip = alpha, clip
        return self

    @property
    def thresholds(self):
        """The absolute response level per cell, or None when alpha is 0."""
        if not self.alpha or self.peaks is None:
            return None
        return (self.alpha * self.peaks).astype(np.float32)

    @property
    def n_cells(self):
        return len(self.radii)

    @property
    def feature_dim(self):
        return self.centers.shape[1]

    # ----------------------------------------------------------- persistence

    def save(self, filename, method=None, maze=None):
        """Write the ensemble to an HDF5 file (PlaceCellEnsemble format)."""
        # Imported here, not at module scope: this module is pure numpy and
        # gets imported inside Webots controllers, where pulling h5py in for
        # an ensemble that is only ever constructed in memory is dead weight.
        from realm_tools.experiment_lib.loggers.place_cell_model import PlaceCellEnsemble
        model = PlaceCellEnsemble()
        model.centers, model.radii = self.centers, self.radii
        model.save(filename, method=method, maze=maze,
                   channels=self.channels, scales=self.scales,
                   peaks=self.peaks, alpha=self.alpha, clip=self.clip)
        return filename

    @classmethod
    def load(cls, filename):
        """Read an ensemble written by `save`, ready to `activate`.

        The stored alpha comes back with it, so an ensemble saved clipped
        encodes clipped without the caller having to know. Pass `alpha` to
        `VpceObserver`, or call `set_clip`, to override it.
        """
        from realm_tools.experiment_lib.loggers.place_cell_model import PlaceCellEnsemble
        model = PlaceCellEnsemble.load(filename)
        return cls(model.centers, model.radii,
                   channels=model.channels, scales=model.scales,
                   peaks=model.peaks, alpha=model.alpha, clip=model.clip)

    # ----------------------------------------------------------- new input

    def encode(self, blocks, normalize='row'):
        """Activations for new observations given their raw feature blocks.

        `blocks` is the dict that `channels.load_channel_blocks` returns, or
        any mapping of the same block names to (N, d) arrays. The stored
        channel order and RMS divisors are reapplied, so the result lands in
        the same space as the centroids.

        This is the method to use on new input. Calling `activate` with a
        freshly assembled matrix instead silently re-measures the divisors
        from whatever batch is at hand, which rescales the observation
        relative to the centroids and quietly corrupts every activation.
        """
        from realm_tools.place_cell_lib.channels import assemble
        if self.channels is None or self.scales is None:
            raise ValueError(
                'this ensemble carries no channel configuration, so new input '
                'cannot be encoded into its feature space. It was saved before '
                'channels/scales were recorded -- refit it, or assemble the '
                'features yourself with the original scales and call activate().')
        X = assemble(blocks, self.channels, scales=self.scales)
        if X.shape[1] != self.feature_dim:
            raise ValueError(f'assembled {X.shape[1]} features, '
                             f'but the ensemble has {self.feature_dim}')
        return self.activate(X, normalize=normalize)

    def activate(self, features, normalize='row'):
        """
        Compute activations for one or more feature vectors.

        Parameters
        ----------
        features : array-like, shape (N, D) or (D,)
        normalize : {'row', 'minmax', None} — see `rbf_activations`.

        Returns
        -------
        np.ndarray, shape (N, K)
        """
        return rbf_activations(
            np.asarray(features, dtype=np.float32),
            self.centers,
            self.radii,
            normalize=normalize,
            c_sq=self._c_sq,
            thresholds=self.thresholds,
            clip=self.clip,
        )
