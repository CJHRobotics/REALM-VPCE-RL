"""Feature-channel loading for the channel-isolation experiment.

Each descriptor channel is loaded as its own block so the agglomeration can
be run on one channel at a time (hog / color / spatial / lidar) as well as
on combinations. Two things differ from `load_selective_features`:

1. **Lidar range.** `LIDAR_MAX_RANGE` below is the one place the cap is
   set, and every caller takes it from here. Beams returning beyond it, and
   non-finite beams — the sensor reporting "no hit" — become the sentinel,
   flagged in the companion binary channel.

   IT HAS TO BE ONE NUMBER, which is why it lives here. The fit, the
   response maps, the route encode and the runtime observer each used to
   carry their own copy, and this module defaulted to infinity. They all
   happened to say 8.0, so nothing was wrong; but a library fitted at one
   cap and read out at another produces a feature matrix of exactly the
   right WIDTH and entirely wrong CONTENTS, which is the one mismatch the
   width check downstream cannot see. The same argument the module makes
   about per-block scales applies with more force here.

   Worth knowing what the cap does at 8 m in these arenas. The discs are
   20 m across and the sensor reaches 40 m, so an uncapped scan would be
   very close to a complete geometric readout of position — far more
   informative than any camera channel, and correspondingly less like
   bounded animal perception. The cap buys back the bound, at a cost:
   anywhere further than 8 m from every surface, all 360 beams return the
   sentinel and the mask is all zero, so those locations are identical to
   the model. In a bare r = 10 m disc that is a 2 m-radius hole at the
   centre; obstacles fill it in to the extent they stand in it.

   Raise it to `float('inf')` for the complete-geometry reading. It is one
   number and everything follows it, but a library fitted under one value
   cannot be read out under another — refit.

2. **Per-block scaling.** Channels have wildly different dimensionalities
   and magnitudes (hog 30240-d, lidar 720-d). Left raw, whichever block has
   the largest norm dominates every distance. Each block is divided by its
   RMS row norm so that all blocks contribute equally to squared distance,
   which is what makes the isolated-channel and combined runs comparable.

Visual blocks are concatenated across all 8 headings (fixed-heading 360°
view), matching the convention used elsewhere in the project.
"""

import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# NOTE: feature_block_sizes lives in realm_tools.image_lib.image_feature_lib,
# which imports cv2 at module level. It is only needed for datasets in the
# legacy single-'multimodal_features' layout, so it is imported lazily inside
# that branch. Importing it here would make every run of this analysis depend
# on a working OpenCV build — which is how a NumPy upgrade that broke cv2's
# ABI took down a run that never touches an image.


VISUAL_KEYS = ('hog', 'color_hist', 'spatial')

# THE LIDAR CAP, defined once. See note 1 in the module docstring: the fit,
# the maps, the route encode and the runtime observer must all use this
# value, because a mismatch between any two of them is invisible to every
# check downstream. Import it; do not restate it.
LIDAR_MAX_RANGE = 8.0            # metres; float('inf') for the raw scan
LIDAR_SENTINEL = -1.0            # what an out-of-range beam reads as

# Channel groupings run by the experiment. Each entry names the blocks
# that get concatenated for that configuration.
# 'visual' and 'all' lost the `spatial` block on 2026-12-02, when
# collect_data stopped writing it. VISUAL_KEYS above still names it, and
# load_channel_blocks only takes the keys a file actually has, so a dataset
# collected before that date still loads its spatial block and is still
# reachable through the 'spatial' set. What changed is what 'visual' MEANS:
# two blocks now, three before. A library built under one is not comparable
# with one built under the other, and the .h5 records `channels` so a bank
# always says which it was.
CHANNEL_SETS = {
    'hog'    : ('hog',),
    'color'  : ('color_hist',),
    'spatial': ('spatial',),          # legacy datasets only
    'lidar'  : ('lidar',),
    'visual' : ('hog', 'color_hist'),
    'all'    : ('hog', 'color_hist', 'lidar'),
}


def mask_lidar(lidar, max_range=LIDAR_MAX_RANGE,
               sentinel=LIDAR_SENTINEL, with_mask_channel=True):
    """Bound the agent's distance perception.

    Beams returning beyond `max_range`, and beams that are non-finite
    (the sensor's "no hit within range" code), are set to `sentinel`.

    Parameters
    ----------
    lidar             : (n, n_beams) raw range image, metres
    max_range         : float  perception limit
    sentinel          : float  value written for out-of-range beams
    with_mask_channel : bool   append a binary in-range indicator per beam,
                               doubling the block width

    Returns
    -------
    (n, n_beams) or (n, 2 * n_beams) float32

    Notes
    -----
    The sentinel alone puts a discontinuity in the feature space — a wall at
    4.99 m and a wall at 5.01 m sit `max_range - sentinel` apart. The
    companion mask channel makes that jump interpretable instead of
    accidental: two locations that both see nothing within range agree on
    the mask, whatever their sentinel values do.
    """
    lidar = np.asarray(lidar, dtype=np.float32)
    in_range = np.isfinite(lidar) & (lidar <= max_range)
    out = np.where(in_range, lidar, np.float32(sentinel)).astype(np.float32)
    if not with_mask_channel:
        return out
    return np.concatenate([out, in_range.astype(np.float32)], axis=1)


def load_channel_blocks(data_path,
                        n_orientations   = 8,
                        lidar_max_range  = LIDAR_MAX_RANGE,
                        lidar_sentinel   = LIDAR_SENTINEL,
                        lidar_mask_channel = True,
                        lidar_heading_index = 0,
                        verbose = True):
    """Load every feature channel separately, plus positions.

    Returns
    -------
    blocks : dict  name -> (n_loc, d) float32, one entry per available channel
    xy     : (n_loc, 2) float32 positions
    """
    import h5py

    blocks = {}
    with h5py.File(data_path, 'r') as f:
        keys = set(f.keys())
        xs = np.asarray(f['x'][:], dtype=np.float64)
        ys = np.asarray(f['y'][:], dtype=np.float64)
        n_loc = len(xs) // n_orientations

        # --- visual blocks -------------------------------------------------
        if VISUAL_KEYS[0] in keys:
            raw_visual = {k: np.asarray(f[k][:], dtype=np.float32)
                          for k in VISUAL_KEYS if k in keys}
        elif 'multimodal_features' in keys:
            # Legacy layout: one concatenated vector, split by known widths.
            from realm_tools.image_lib.image_feature_lib import feature_block_sizes
            combined_all = np.asarray(f['multimodal_features'][:], dtype=np.float32)
            sizes, offset = feature_block_sizes(), 0
            raw_visual = {}
            for k in VISUAL_KEYS:
                n = sizes[k]
                raw_visual[k] = combined_all[:, offset:offset + n]
                offset += n
        else:
            raw_visual = {}

        for name, arr in raw_visual.items():
            # (n_loc * n_orient, d) -> (n_loc, n_orient * d), fixed heading order
            blocks[name] = arr.reshape(n_loc, n_orientations, -1).reshape(n_loc, -1)

        # --- lidar ---------------------------------------------------------
        if 'lidar' in keys:
            lidar = np.asarray(f['lidar'][:], dtype=np.float32)
            if lidar.shape[0] == n_loc:
                pass                                    # one scan per location
            elif lidar.shape[0] == n_loc * n_orientations:
                lidar = lidar.reshape(n_loc, n_orientations, -1)[:, lidar_heading_index, :]
            else:
                raise ValueError(f'unexpected lidar shape {lidar.shape}')
            if verbose:
                fin = np.isfinite(lidar)
                beyond = float((fin & (lidar > lidar_max_range)).mean())
                print(f'  lidar: {100*(~fin).mean():.1f}% non-finite, '
                      f'{100*beyond:.1f}% beyond {lidar_max_range} m '
                      f'-> {100*(beyond + (~fin).mean()):.1f}% masked to {lidar_sentinel}')
            blocks['lidar'] = mask_lidar(lidar,
                                         max_range=lidar_max_range,
                                         sentinel=lidar_sentinel,
                                         with_mask_channel=lidar_mask_channel)

    xy = np.stack([xs.reshape(n_loc, n_orientations)[:, 0],
                   ys.reshape(n_loc, n_orientations)[:, 0]], axis=1).astype(np.float32)

    if verbose:
        print(f'  locations: {n_loc}')
        for k, v in blocks.items():
            print(f'  block {k:11s} {v.shape}')
    return blocks, xy


def assemble(blocks, names, normalize=True, scales=None, return_scales=False):
    """Concatenate the named blocks into one feature matrix.

    With `normalize`, each block is divided by its RMS row norm first, so
    every block contributes equal expected squared distance regardless of
    its width or units. Without it, hog (30240-d) would swamp lidar (720-d)
    in any combined configuration.

    That divisor is a property of the DATASET it was measured on, not of the
    feature extractor, so anything encoded later against an ensemble fitted
    here must be divided by the same numbers. Pass `return_scales=True` when
    fitting to get them, store them with the ensemble, and pass them back as
    `scales` when encoding new observations -- otherwise the new vectors sit
    at a different radius from the origin than the centroids do, and every
    activation is wrong in a way nothing downstream can detect.

    Parameters
    ----------
    scales : sequence of float, optional
        Divisors to apply, one per name, instead of measuring them here.
    return_scales : bool
        Also return the divisors actually applied, as (X, scales).
    """
    if scales is not None and len(scales) != len(names):
        raise ValueError(f'scales has {len(scales)} entries for {len(names)} channels')

    parts, used = [], []
    for i, name in enumerate(names):
        if name not in blocks:
            raise KeyError(f'channel {name!r} not present in this dataset')
        b = blocks[name].astype(np.float32, copy=True)
        if scales is not None:
            rms = float(scales[i])
        elif normalize:
            # Accumulated in chunks: casting a 30240-d block to float64 in
            # one go would double a multi-GB array to compute one scalar.
            total, n = 0.0, b.shape[0]
            for s in range(0, n, 2048):
                total += float((b[s:s + 2048].astype(np.float64) ** 2).sum())
            rms = float(np.sqrt(total / n)) if n else 0.0
        else:
            rms = 1.0
        if rms > 0:
            b /= np.float32(rms)
        used.append(rms)
        parts.append(b)
    X = np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
    return (X, np.asarray(used, dtype=np.float64)) if return_scales else X
