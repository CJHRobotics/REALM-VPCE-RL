#!/usr/bin/env python3
"""Measure each cell's peak response and write it into an existing ensemble.

A clip is a fraction of a cell's own peak, so the encoder needs one number
per cell that only the fitted dataset can supply. Fits from 2026-12-15 on
record it; everything fitted before does not, and a refit to recover one
number would change the library. This measures it and adds it in place.

    sbatch slurm/ensemble_peaks.sh circ_lm10_r10_o10_tex

THE SAME PEAK THE SWEEP USES. `alpha_sweep.py` thresholds each cell's
response map at alpha times `maps[:, in_env].max(1)`, so this takes the
peak from the same array through the same call. Taking it from a second
implementation would let the page and the policy disagree about where a
cell's boundary is, which is the one thing that must not happen.

It also writes `peak_response` into the bank beside the ensemble, so the
column is there whether a library was fitted before or after the change.

Nothing else in the file is touched. The ensemble is rewritten from what
was read, with `peaks` added and alpha left at 0: recording the level is
not the same as switching the clip on, and which alpha a run uses is the
run's decision (REALM_ALPHA).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))

import matplotlib                                              # noqa: E402
matplotlib.use('Agg')

from cell_field_maps import response_maps                      # noqa: E402
from realm_tools.place_cell_lib.place_cells import (           # noqa: E402
    VisualPlaceCellEnsemble)


def measure(arena, ens_path, use_gpu=True, subsample=None):
    """(peaks, n_locations): the largest response each cell reaches."""
    maps, G, n_loc, _, _ = response_maps(arena, ens_path, use_gpu=use_gpu,
                                         subsample=subsample)
    return maps[:, G['in_env']].max(axis=1).astype(np.float64), n_loc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arena', required=True)
    ap.add_argument('--ensemble', default=None)
    ap.add_argument('--bank', default=None)
    ap.add_argument('--out', default=None,
                    help='write here instead of in place')
    ap.add_argument('--subsample', type=int, default=None)
    ap.add_argument('--no-gpu', action='store_true')
    ap.add_argument('--force', action='store_true',
                    help='overwrite peaks the ensemble already carries')
    args = ap.parse_args()

    stem = f'{REPO}/data/vpce/place_fields/{args.arena}_visual'
    ens_path = args.ensemble or f'{stem}.h5'
    bank_path = args.bank or ens_path.replace('.h5', '_bank.csv')
    out = args.out or ens_path

    ens = VisualPlaceCellEnsemble.load(ens_path)
    if ens.peaks is not None and not args.force and out == ens_path:
        print(f'{ens_path} already carries peaks for {len(ens.peaks)} cells; '
              f'--force to measure them again.')
        return 0

    peaks, n_loc = measure(args.arena, ens_path, use_gpu=not args.no_gpu,
                           subsample=args.subsample)
    if len(peaks) != ens.n_cells:
        raise SystemExit(f'measured {len(peaks)} peaks for an ensemble of '
                         f'{ens.n_cells} cells')
    q = np.percentile(peaks, [0, 25, 50, 75, 100])
    print(f'peak response over {n_loc} locations: min {q[0]:.4g}, '
          f'median {q[2]:.4g}, max {q[4]:.4g}')
    print(f'  quartiles {q[1]:.4g} / {q[2]:.4g} / {q[3]:.4g}')
    if (peaks <= 0).any():
        print(f'  WARNING: {(peaks <= 0).sum()} cells never answer at all; '
              f'they are silent at every alpha.')

    # Carried over by hand: PlaceCellEnsemble.save writes `method` only when
    # it is passed, and VisualPlaceCellEnsemble.load drops it, so saving
    # without this would quietly strip how the library was built from a file
    # being rewritten for one extra dataset.
    import h5py
    with h5py.File(ens_path, 'r') as h5:
        method = h5.attrs.get('method')
        maze = h5.attrs.get('maze')
    ens.peaks = peaks.astype(np.float32)
    ens.save(out, method=None if method is None else str(method),
             maze=args.arena if maze is None else str(maze))
    print(f'  ensemble -> {out}')

    if os.path.exists(bank_path):
        bank = pd.read_csv(bank_path)
        # One row per lobe, so the cell's peak repeats down its rows. The
        # join is on cell_index and never on row position, which is the
        # mistake field_bank.per_cell exists to stop.
        bank['peak_response'] = peaks[bank['cell_index'].to_numpy(dtype=int)]
        bank.to_csv(bank_path, index=False)
        print(f'  bank     -> {bank_path}  (peak_response, '
              f'{len(bank)} rows over {bank["cell_index"].nunique()} cells)')
    else:
        print(f'  no bank at {bank_path}, ensemble only')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
