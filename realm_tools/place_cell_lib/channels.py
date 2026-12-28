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

   IT IS NOW INFINITE: the full scan, nothing thresholded. Only a
   non-finite beam — the sensor itself reporting no hit — becomes the
   sentinel.

   It was 8 m, on the argument that real range perception is bounded. The
   cost of that bound was a hole: anywhere further than 8 m from every
   surface, all 360 beams returned the sentinel and the mask was all zero,
   so every such location was IDENTICAL to the model. In these r = 10 m
   discs that is the middle of the arena — the one region a boundary cell
   has the least to say about, made into a region it cannot distinguish at
   all. Uncapped, every location gets a full scan and that hole closes.

   Be clear about what the uncapped channel then is. A 360-degree
   unbounded range scan in an arena 20 m across, with a sensor that
   reaches 40 m, is very close to a complete geometric readout of
   position — far more informative than any camera channel, and
   correspondingly less like bounded animal perception. It still cannot
   see a landmark panel, so it remains the landmark-null control, but a
   lidar-versus-camera comparison is now a comparison against something
   close to ground truth rather than against a second impoverished view.
   Expect the boundary-cell library to be sharp and its floor coverage to
   be near-complete; that is the channel, not the model.

   ONE CONSEQUENCE FOR THE MASK CHANNEL. With no cap, in a closed arena
   every beam hits something, so the companion binary channel is all ones
   at every location. Constant dimensions contribute nothing to any
   pairwise distance, so a lidar-only library is exactly unchanged by
   them — the RMS scale and the solved sigma absorb the offset together.
   They are 360 columns of nothing, though, and load_channel_blocks says
   so when it sees them. In a COMBINED fit they would also dilute the
   lidar block's share of the distance, since the RMS divisor counts them.

   A library fitted under one cap cannot be read out under another — the
   feature matrix comes out the right width and the wrong numbers. Change
   this and refit.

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
LIDAR_MAX_RANGE = float('inf')   # no threshold: the full scan, every beam
LIDAR_SENTINEL = -1.0            # what a beam with no reading reads as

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
    'bvc'    : ('bvc',),
    'visual' : ('hog', 'color_hist'),
    'all'    : ('hog', 'color_hist', 'lidar'),
}

# Boundary-cell rings for the 'bvc' block. One entry per ring of 8 cells.
#
# The default is the single proximity ring -- 8 cells, the border-cell
# configuration tied to the action clearance. It is the one that lines up
# with the action set, and it is the comparison the lidar channel exists to
# make: 8 numbers against the raw scan's 720.
#
# For the conjunctive distance-by-bearing basis pass several, e.g.
# (0.0, 0.75, 1.5, 3.0) for 32 cells. Eight bearings at ONE distance cannot
# tell a wall at 0.8 m from a wall at 3 m, so the single ring is a
# proximity code rather than a vector code; the rings are what make it a
# vector code. See boundary_cells.py.
BVC_RINGS = (0.0,)

# The action length the cells' tuning scale is derived from. It must be the
# robot's -- MyRobot's default is 0.5 -- because the clearance, and with it
# the distance at which a cell sits at half maximum, comes from it. A
# library fitted on cells built at one action length cannot be read out
# against another, exactly as with LIDAR_MAX_RANGE above.
BVC_ACTION_LENGTH = 0.5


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


def load_lidar(data_path, n_orientations=8, heading_index=0):
    """The RAW range image and the positions, one scan per location.

    (lidar, xy): (n_loc, n_beams) float32 with non-finite beams still
    non-finite, and (n_loc, 2) float32.

    THE ONE PLACE THE SCAN IS READ OFF DISK. `load_channel_blocks` below
    goes through it, and so does anything that wants the geometry rather
    than the feature block -- the boundary-cell sweep in particular, which
    needs several reductions of the same scan and must not reimplement the
    reshape. A collection writes one row per (location, heading) for the
    camera and, depending on when it was collected, either one scan per
    location or one per row; the two layouts are told apart by length, and
    getting that wrong silently reads every eighth location's scan.

    Returns the scan UNTOUCHED: no cap, no sentinel. `mask_lidar` applies
    those, and a boundary cell must not see them -- the sentinel is -1 and a
    proximity cell reads -1 as a surface one metre behind the robot.
    """
    import h5py

    with h5py.File(data_path, 'r') as f:
        if 'lidar' not in set(f.keys()):
            raise KeyError(f'{data_path} has no lidar field')
        xs = np.asarray(f['x'][:], dtype=np.float64)
        ys = np.asarray(f['y'][:], dtype=np.float64)
        n_loc = len(xs) // n_orientations
        lidar = np.asarray(f['lidar'][:], dtype=np.float32)
    if lidar.shape[0] == n_loc:
        pass                                        # one scan per location
    elif lidar.shape[0] == n_loc * n_orientations:
        lidar = lidar.reshape(n_loc, n_orientations, -1)[:, heading_index, :]
    else:
        raise ValueError(f'unexpected lidar shape {lidar.shape} for '
                         f'{n_loc} locations at {n_orientations} headings')
    xy = np.stack([xs.reshape(n_loc, n_orientations)[:, 0],
                   ys.reshape(n_loc, n_orientations)[:, 0]],
                  axis=1).astype(np.float32)
    return lidar, xy


def load_channel_blocks(data_path,
                        n_orientations   = 8,
                        lidar_max_range  = LIDAR_MAX_RANGE,
                        lidar_sentinel   = LIDAR_SENTINEL,
                        lidar_mask_channel = True,
                        lidar_heading_index = 0,
                        bvc_rings = BVC_RINGS,
                        bvc_action_length = BVC_ACTION_LENGTH,
                        verbose = True):
    """Load every feature channel separately, plus positions.

    Returns
    -------
    blocks : dict  name -> (n_loc, d) float32, one entry per available channel
    xy     : (n_loc, 2) float32 positions

    Notes
    -----
    The 'bvc' block is DERIVED from the raw lidar rather than read from the
    file, so it appears for every dataset that has a lidar field, including
    the ones collected before boundary cells existed. `bvc_rings` and
    `bvc_action_length` define the cells; a library fitted under one pair
    cannot be read out under another.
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
            # Through load_lidar, not a second reshape: see its docstring.
            # The file is open twice as a result, which costs a handle and
            # buys one statement of the per-location/per-row layout rule.
            lidar, _ = load_lidar(data_path, n_orientations=n_orientations,
                                  heading_index=lidar_heading_index)
            fin = np.isfinite(lidar)
            no_read = float((~fin).mean())
            beyond = float((fin & (lidar > lidar_max_range)).mean())
            masked = no_read + beyond
            if verbose:
                cap = ('uncapped' if not np.isfinite(lidar_max_range)
                       else f'capped at {lidar_max_range:g} m')
                print(f'  lidar: {lidar.shape[1]} beams, {cap}; '
                      f'{100*no_read:.1f}% no reading, '
                      f'{100*beyond:.1f}% beyond range -> '
                      f'{100*masked:.1f}% set to {lidar_sentinel}')
            blocks['lidar'] = mask_lidar(lidar,
                                         max_range=lidar_max_range,
                                         sentinel=lidar_sentinel,
                                         with_mask_channel=lidar_mask_channel)
            # Uncapped in a closed arena, every beam hits something, so the
            # companion mask is all ones. Said out loud because it is
            # otherwise invisible: the block is twice the width it needs to
            # be, which costs a lidar-only fit nothing (constant dimensions
            # drop out of every pairwise distance) but dilutes the lidar
            # share of the distance in a combined one, where the RMS
            # divisor counts them.
            if verbose and lidar_mask_channel and masked == 0.0:
                print(f'         every beam returned a range, so the mask '
                      f'channel is constant -- {lidar.shape[1]} of the '
                      f'block\'s {blocks["lidar"].shape[1]} columns carry no '
                      f'information. Harmless alone, dilutive combined; '
                      f'pass lidar_mask_channel=False to drop them.')

            # --- boundary cells, derived from the same raw scan ------------
            #
            # Computed here rather than read from the file's own `bvc`
            # field, which collect_data also writes. One source of truth:
            # the tuning is a modelling choice that will be tuned, and nine
            # arenas are already on disk collected before it existed. A
            # derived block means changing the cells is a rerun of the
            # analysis, not a recollection -- and a stored copy that drifts
            # from the live one cannot cause a silent mismatch, because
            # nothing reads it.
            #
            # From the RAW scan, before mask_lidar. The sentinel is -1, and
            # a cell handed -1 reads it as a boundary one metre BEHIND the
            # robot, which saturates the proximity ring at every location
            # the sensor failed to see anything from.
            #
            # LIDAR_MAX_RANGE does not enter. A boundary cell is bounded by
            # its own tuning -- the default ring is at half maximum by
            # 0.75 m and negligible past about 2 m -- so it already is the
            # bounded distance perception the cap was reaching for, and
            # capping the scan first would only flatten beams the Gaussian
            # has already discarded.
            from realm_tools.place_cell_lib.boundary_cells import (
                BoundaryVectorCells)
            cells = BoundaryVectorCells(preferred_distances=bvc_rings,
                                        action_length=bvc_action_length)
            blocks['bvc'] = cells.activate(lidar, heading_index=0)
            if verbose:
                print(f'  bvc: {cells!r}')
        elif verbose:
            print('  lidar: absent, so no boundary-cell block either')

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
