#!/usr/bin/env python3
"""Recompute a probe run's observations from its saved panoramas.

The question this answers: when the robot's observation came out empty, was
it the IMAGES that excited no cell, or something in the live encode path?
The probe saves the eight frames behind every observation as a strip, so
the input is on disk and the whole encode can be run again here, away from
Webots, and held against what the run recorded.

    python analysis/replay_observation.py --run <probe run tag>

THE CONTROL IS THE POINT. The strips are JPEG at quality 88, so a replayed
feature vector is not bit-identical to the live one and a difference on the
empty states would prove nothing on its own. The 84 states that did produce
a response are the control: if the replay reproduces their active sets, the
loss is small enough to trust, and only then does the replay's verdict on
the eight empty ones mean anything. Both numbers are printed together for
that reason.

Everything the replay needs is in the run directory except the ensemble,
which carries the centres, the RBF widths, the channel scales and the
per-cell peaks the clip is measured against. It is named in the run's
config; the error says where to get it.
"""

import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import cv2                                                     # noqa: E402

from realm_tools.image_lib.image_feature_lib import (          # noqa: E402
    extract_feature_dict)
from realm_tools.place_cell_lib.place_cells import (           # noqa: E402
    VisualPlaceCellEnsemble)

N_HEADINGS = 8


def blocks_from_strip(path, keys, flags):
    """The feature blocks for one state, assembled as the runtime does.

    The strip is the eight frames concatenated along their width, in
    heading order, written by cv2 and so stored BGR. Both of those have to
    be undone in the right order: a strip read as BGR would put the colour
    histogram's channels in the wrong bins, and tiles taken in the wrong
    order would shuffle the per-heading blocks. Either one lands the
    observation somewhere else in feature space entirely and the replay
    would disagree with the run for a reason that has nothing to do with
    what is being measured.
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f'cannot read {path}')
    rgb = bgr[:, :, ::-1]
    h, w = rgb.shape[:2]
    if w % N_HEADINGS:
        raise SystemExit(f'{path} is {w} px wide, not divisible by '
                         f'{N_HEADINGS} headings')
    tile = w // N_HEADINGS
    per = [extract_feature_dict(np.ascontiguousarray(
        rgb[:, i * tile:(i + 1) * tile]), **flags) for i in range(N_HEADINGS)]
    # Heading order, matching load_channel_blocks' reshape and
    # VpceObserver.blocks_from_robot. Do not reorder.
    return {k: np.concatenate([p[k] for p in per]).reshape(1, -1)
            .astype(np.float32) for k in keys}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='mask_probe run tag')
    ap.add_argument('--ensemble', default=None,
                    help='override the ensemble named in the run config')
    ap.add_argument('--alpha', type=float, default=None,
                    help='override the clip; default is the run config\'s')
    ap.add_argument('--out', default=None,
                    help='write the replayed observations to this .npz')
    args = ap.parse_args()

    probe = f'{REPO}/data/vpce/mask_probe/{args.run}'
    with open(f'{probe}/config.json') as fh:
        cfg = json.load(fh)
    ens_path = os.path.join(REPO, args.ensemble or cfg['ensemble'])
    if not os.path.exists(ens_path):
        raise SystemExit(
            f'no ensemble at {ens_path}\n'
            f'  The replay needs its centres, widths, channel scales and\n'
            f'  per-cell peaks. Copy it down:\n'
            f"    scp 'gaivi:REALM-VPCE-RL/{cfg['ensemble']}' "
            f'{os.path.dirname(cfg["ensemble"])}/')

    alpha = cfg.get('alpha', 0.0) if args.alpha is None else args.alpha
    clip = cfg.get('clip', 'hard')
    ens = VisualPlaceCellEnsemble.load(ens_path)
    ens.set_clip(alpha, clip)
    keys = tuple(c for c in ens.channels if c != 'lidar')
    if 'lidar' in ens.channels:
        raise SystemExit('this ensemble uses lidar, which the strips do not '
                         'carry; the replay only covers visual channels')
    flags = dict(use_hog='hog' in ens.channels,
                 use_color_hist='color_hist' in ens.channels,
                 use_spatial='spatial' in ens.channels)
    print(f'{ens.n_cells} cells, {ens.feature_dim} features, '
          f'channels {",".join(ens.channels)}, clip {clip} at alpha {alpha:g}')

    z = np.load(f'{probe}/observations.npz')
    live = z['observations']
    starts, steps = z['start'], z['step']

    rep = np.zeros_like(live)
    for n in range(len(live)):
        strip = f'{probe}/pano/{int(starts[n])}_{int(steps[n]):04d}.jpg'
        if not os.path.exists(strip):
            raise SystemExit(f'missing strip {strip}')
        rep[n] = ens.encode(blocks_from_strip(strip, keys, flags),
                            normalize='row')[0]
        if n % 20 == 0:
            print(f'  {n}/{len(live)}', flush=True)

    was_empty = live.max(axis=1) <= 0
    print(f'\n{len(live)} states, {int(was_empty.sum())} of them empty in '
          f'the run\n')

    def line(tag, sel):
        if not sel.any():
            return
        l_n = (live[sel] > 0).sum(axis=1)
        r_n = (rep[sel] > 0).sum(axis=1)
        same = [len(set(np.flatnonzero(live[i] > 0).tolist())
                    & set(np.flatnonzero(rep[i] > 0).tolist()))
                for i in np.flatnonzero(sel)]
        union = [len(set(np.flatnonzero(live[i] > 0).tolist())
                     | set(np.flatnonzero(rep[i] > 0).tolist()))
                 for i in np.flatnonzero(sel)]
        j = np.mean([s / u for s, u in zip(same, union) if u]) if any(union) \
            else 1.0
        print(f'  {tag:34s} n={int(sel.sum()):3d}   live {l_n.sum():4d} '
              f'cells, replay {r_n.sum():4d}   agreement {j:.0%}')

    print('CONTROL -- states the run did produce a response for')
    line('(if agreement is high, trust it)', ~was_empty)
    print('\nTEST -- states the run left empty')
    line('(replay still empty?)', was_empty)
    r_on = (rep[was_empty] > 0).sum(axis=1)
    print(f'\n  replayed cells on those {int(was_empty.sum())} states: '
          f'{r_on.tolist()}')
    if r_on.sum() == 0:
        print('  -> the images themselves excite no cell above its clip.\n'
              '     The encode path is not the problem; what the robot was\n'
              '     looking at is. Compare these strips against the\n'
              '     collection\'s own frames at the same positions.')
    else:
        print('  -> the same images DO excite cells when encoded here.\n'
              '     Something in the live path differed from a plain\n'
              '     encode; the run, not the images, is where to look.')

    if args.out:
        np.savez_compressed(args.out, observations=rep, start=starts,
                            step=steps)
        print(f'\n  -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
