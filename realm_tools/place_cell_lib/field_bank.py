"""One row per cell, out of a bank that holds one row per lobe.

`fit_place_fields.py` writes the bank at whatever unit the rules selected.
Under `--rules size-only` that is the cluster, so the bank has one row per
ensemble cell and `cell_index` equals the row number. Under `--rules paper`
it is the subfield: a cluster's mask is split into connected regions
(`rules.py`, FIELD_UNIT 'subfield'), each region is admitted on its own, and
a cell whose field breaks into two blobs contributes two rows sharing one
`cell_index`.

Both are correct banks. The difference matters because everything that
consumes a mask indexes the bank BY CELL: `minimal_cells` returns positions
in the observation vector, and the code then asks what the cell at that
position looks like on the floor. On a subfield bank `bank.iloc[c]` is a row
belonging to some other cell, and nothing downstream would notice. The
measured case: circ_lm10_r10_o10 has 1143 rows over 1014 cells, and the
positional lookup goes wrong from row 242 on.

So the join goes through here instead.

  per_cell   one row per cell, reindexed 0..K-1, so `.iloc[c]` is right
             again. Geometry comes from the LARGEST lobe, `n_members` is
             summed over lobes, and `n_lobes` is added.
  lobes_of   every row for a set of cells, for anything that DRAWS.

WHY TWO, AND NOT JUST THE FIRST. A scalar per cell has to pick a lobe, and
the largest is the defensible pick: it holds most of the cell's area and its
scale band is the one the cell is usually described by. A PICTURE does not
have to pick. Drawing one centroid for a two-lobe cell puts a mark between
two blobs, possibly where the cell never fires, and the bank's own
`multifield` column exists because that was already known to be wrong. 19%
of circ_lm10_r10_o10's cells are multifield, so this is not a rare case to
be waved through with a caveat.

NOTHING HERE DROPS A LOBE. per_cell keeps one row but records `n_lobes`, so
a caller that wants to exclude multifield cells still can, and one that
wants to draw them all calls lobes_of.
"""

import numpy as np
import pandas as pd

# The column the largest lobe is chosen by. Area rather than n_members: the
# question a centroid answers is "where on the floor", and area is measured
# through the same projection the centroid is.
LOBE_SIZE = 'area_env_m2'

# Summed over lobes rather than taken from the representative. n_members is
# how many collection positions fall inside the field, which is what the
# exposure null in mask_run_figure.py weights by, and a two-lobe cell is
# exposed at the positions of both.
SUMMED = ('n_members',)


def per_cell(bank, n_cells=None):
    """One row per `cell_index`, positionally indexed 0..K-1.

    Safe to call on a bank that is already one row per cell: it returns the
    same frame with `n_lobes` added, in the same order.

    Raises ValueError if `cell_index` is not a contiguous 0-based range, or
    if `n_cells` is given and does not match. That check is the point of the
    function, so it is not optional.
    """
    if 'cell_index' not in bank.columns:
        raise ValueError('bank has no cell_index column, so it cannot be '
                         'joined to an observation vector. Refit with '
                         'analysis/fit_place_fields.py.')

    counts = bank.groupby('cell_index').size()
    idx = counts.index.to_numpy()
    if not np.array_equal(np.sort(idx), np.arange(len(idx))):
        raise ValueError(
            f'bank cell_index is not a contiguous 0-based range: '
            f'{len(idx)} distinct values from {idx.min()} to {idx.max()}. '
            f'The ensemble and the bank are not from the same fit.')
    if n_cells is not None and len(idx) != n_cells:
        raise ValueError(
            f'the ensemble has {n_cells} cells and the bank describes '
            f'{len(idx)}. They are not from the same fit.')

    # Largest lobe first, then one row per cell. drop_duplicates rather than
    # groupby().first(): first() is per column and skips NaN, so a row with
    # a missing value would silently take that field from a DIFFERENT lobe.
    # The representative has to be one whole row.
    order = bank.sort_values(['cell_index', LOBE_SIZE],
                             ascending=[True, False], kind='mergesort')
    rep = order.drop_duplicates('cell_index', keep='first')
    rep = rep.set_index('cell_index').sort_index()

    for col in SUMMED:
        if col in bank.columns:
            rep[col] = bank.groupby('cell_index')[col].sum()
    rep['n_lobes'] = counts.sort_index()

    return rep.reset_index()


def lobes_of(bank, cells):
    """Every bank row belonging to `cells`, in the order `cells` gives.

    Returned with its `cell_index` column intact, so a caller holding one
    weight per cell can spread it over that cell's lobes:

        sub = lobes_of(bank, idx)
        w = pd.Series(per_cell_weights, index=idx)
        per_lobe = w.loc[sub['cell_index']].to_numpy()
    """
    cells = np.asarray(cells, dtype=int)
    if not len(cells):
        return bank.iloc[[]]
    by_cell = {c: g for c, g in bank.groupby('cell_index')}
    parts = [by_cell[c] for c in cells if c in by_cell]
    if not parts:
        return bank.iloc[[]]
    return pd.concat(parts)


def spread(bank, cells, values):
    """(rows, values) for `cells`, with a cell's value repeated per lobe.

    The shape every drawing call wants: one row per blob on the floor, and
    one weight per row. A two-lobe cell contributes both blobs, each
    carrying the cell's whole value, because the value is a property of the
    cell and the question the picture answers is where that cell fires.

        field_panel(ax, env, xml, *spread(bank, cells, vals), st, ...)
        heat = heat_map(*spread(bank, cells, solo), R)
    """
    sub = lobes_of(bank, cells)
    if not len(sub):
        return sub, np.asarray([], dtype=float)
    per = pd.Series(np.asarray(values, dtype=float),
                    index=np.asarray(cells, dtype=int))
    return sub, per.loc[sub['cell_index']].to_numpy()
