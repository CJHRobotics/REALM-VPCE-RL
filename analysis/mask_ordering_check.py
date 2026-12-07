"""Three diagnostics on the minimal-mask method, not on the policy.

`mask_saliency.minimal_cells` reports one number per state: the size of the
smallest top-ranked set whose deletion changes the greedy action. That
number is only interpretable as a property of the place-cell code if it
survives the checks below. On the pilot run it partly does not.

  A  THE WEIGHT DISTRIBUTION. Stage one is specified to give each cell a
     continuous deletion weight. The weights come out bimodal instead, a
     few hundred cells near 1 and the rest near 0, with the whole selected
     set inside a band about 0.004 wide. Stage one therefore returns a set,
     and the order within that set is numerical noise.

  B  SENSITIVITY TO THAT ORDER. Permute the order inside the flagged group
     and recompute k. The size of the change bounds how precisely k can be
     quoted. Permuting the whole vector is the control: it measures whether
     the flagged group contributes anything.

  C  CONFOUND WITH CONFIDENCE. Changing an argmax is easier when the top
     two actions are close. If k tracks the policy's top-action
     probability, k measures confidence in part and the place-cell reading
     is downstream of that.

Reads the observations the probe already saved, so it needs no simulator
and runs in seconds. Rerun it whenever a mask parameter changes.

    python analysis/mask_ordering_check.py --run circ_lm10_r10_o20_ppo_s0
    python analysis/mask_ordering_check.py --run <tag> --n-states 12 --repeats 8
"""

import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import matplotlib                                            # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.lines import Line2D                          # noqa: E402

from realm_tools.rl_lib.mask_saliency import (                # noqa: E402
    action_logits, deletion_weights, smallest_flipping_set)

FLAGGED = 0.99          # above this a cell counts as "the optimiser chose it"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='mask_probe run tag')
    ap.add_argument('--n-states', type=int, default=10,
                    help='states to test, spread evenly through the run')
    ap.add_argument('--repeats', type=int, default=5,
                    help='reshuffles per state')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    import torch
    import pandas as pd

    probe = f'{REPO}/data/vpce/mask_probe/{args.run}'
    if not os.path.isdir(probe):
        raise SystemExit(f'no mask-probe output at {probe}')
    with open(f'{probe}/config.json') as f:
        cfg = json.load(f)
    npz = f'{probe}/observations.npz'
    if not os.path.exists(npz):
        raise SystemExit(
            f'no {npz}.\n'
            f'  This run\'s CSVs arrived without the observation array, so '
            f'the masks cannot be recomputed. Rerun the probe, or fetch the '
            f'.npz from the cluster.')
    obs_all = np.load(npz)['observations']
    steps = pd.read_csv(f'{probe}/mask_steps.csv')

    from stable_baselines3 import DQN, PPO
    algo = {'DQN': DQN, 'PPO': PPO}[cfg['algo']]
    model = algo.load(f"{REPO}/data/vpce/rl_runs/{cfg['run']}/model.zip",
                      device='cpu',
                      custom_objects={'lr_schedule': lambda _: 0.0,
                                      'clip_range': lambda _: 0.0})
    policy = model.policy
    ref = cfg['mask_reference']
    cap = int(cfg.get('mask_cap', 400))

    # Evenly spread rather than the first n: a trajectory's early states are
    # all far from the goal and all look alike.
    pick = np.unique(np.linspace(0, len(obs_all) - 1,
                                 min(args.n_states, len(obs_all))).astype(int))
    rng = np.random.default_rng(args.seed)

    # ---- the policy's own confidence at each state, for panel C ----------
    with torch.no_grad():
        probs = torch.softmax(
            action_logits(policy, torch.as_tensor(
                np.asarray(obs_all, dtype=np.float32))), -1).numpy()
    top1 = np.sort(probs, axis=1)[:, ::-1][:, 0]

    rows, weights_shown = [], None
    for i in pick:
        x = obs_all[i]
        _action, w = deletion_weights(policy, x, reference=ref,
                                      l1=cfg['mask_l1'],
                                      steps=cfg['mask_steps'])
        order = np.argsort(-w)
        k0, _ = smallest_flipping_set(policy, x, order, reference=ref, cap=cap)
        hot = np.where(w > FLAGGED)[0]
        cold = order[~np.isin(order, hot)]

        # Same SET, different order inside it. Everything outside the
        # flagged group keeps its original place, so the only thing that
        # changed is the part the optimiser did not actually rank.
        k_shuf = []
        for _ in range(args.repeats):
            k, _a = smallest_flipping_set(
                policy, x, np.r_[rng.permutation(hot), cold],
                reference=ref, cap=cap)
            k_shuf.append(k)

        # The control: no selection at all.
        k_rand = []
        for _ in range(args.repeats):
            k, _a = smallest_flipping_set(
                policy, x, rng.permutation(len(w)), reference=ref, cap=cap)
            k_rand.append(k)

        rows.append(dict(state=int(i), k=k0, n_flagged=len(hot),
                         k_shuffled=k_shuf, k_random=k_rand, top1=top1[i]))
        if weights_shown is None:
            weights_shown = (int(i), w.copy())
        print(f'  state {i:3d}  k={k0}  flagged={len(hot)}  '
              f'shuffled={k_shuf}  random={k_rand}', flush=True)

    # ---------------------------------------------------------------------
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # ----------------------------------------------------------------- A
    si, w = weights_shown
    axA.hist(w, bins=60, color='#2171b5', edgecolor='white', lw=0.4)
    axA.set_yscale('log')
    axA.axvline(FLAGGED, color='crimson', ls=':', lw=1.4)
    axA.text(FLAGGED, axA.get_ylim()[1] * 0.4, f'  {(w > FLAGGED).sum()} cells\n'
             f'  above {FLAGGED}', color='crimson', fontsize=8.5, va='top')
    axA.set_xlabel('deletion weight')
    axA.set_ylabel('place cells')
    axA.set_title(f'A   distribution of the stage-one deletion weights\n'
                  f'state {si}: {(w > FLAGGED).sum()} cells above {FLAGGED}, '
                  f'spread within that group {w[w > FLAGGED].ptp():.4f}',
                  fontsize=9.5)
    axA.grid(alpha=0.25, lw=0.6)

    # ----------------------------------------------------------------- B
    xs = np.arange(len(rows), dtype=float)
    axB.plot(xs, [r['k'] for r in rows], 'o', ms=8, color='crimson', zorder=6)
    for j, r in enumerate(rows):
        axB.plot([j] * len(r['k_shuffled']), r['k_shuffled'], '_', ms=14,
                 color='#2171b5', mew=1.8, zorder=5)
        drew = [v for v in r['k_random'] if v is not None]
        if drew:
            axB.plot([j] * len(drew), drew, 'x', ms=6, color='0.45', mew=1.3,
                     zorder=4)
        # Draws that never flipped have no k to plot, and leaving them out
        # silently would make the control look better than it was. The
        # count sits under the cap line instead.
        miss = sum(v is None for v in r['k_random'])
        if miss:
            axB.text(j, cap * 1.03, f'{miss}', ha='center', fontsize=7,
                     color='0.45')
    axB.axhline(cap, color='0.45', ls=':', lw=1.0)
    # Headroom for the legend, so it never lands on a data point: the cap
    # line is the tallest thing plotted and the legend sits above it.
    axB.set_ylim(top=cap * 1.42)
    axB.set_xticks(xs)
    axB.set_xticklabels([str(r['state']) for r in rows], fontsize=8)
    axB.set_xlabel(f'state index in the run   (digits: of {args.repeats} '
                   f'unselected draws, how many never flipped by {cap})')
    axB.set_ylabel('cells deleted before the action changes')
    axB.set_title('B   set size under three orderings of the same cells\n'
                  'by deletion weight, permuted within the flagged group, '
                  'and unselected',
                  fontsize=9.5)
    # Built by hand: a state where every random draw ran past the cap
    # contributes no plotted point, so an automatic legend can silently
    # drop the control that matters most.
    axB.legend(handles=[
        Line2D([], [], ls='', marker='o', ms=8, color='crimson',
               label='by deletion weight'),
        Line2D([], [], ls='', marker='_', ms=12, mew=1.8, color='#2171b5',
               label='same set, reshuffled'),
        Line2D([], [], ls='', marker='x', ms=6, mew=1.3, color='0.45',
               label='no selection')],
        fontsize=8, loc='upper center', ncol=3, framealpha=0.95,
        handletextpad=0.4, columnspacing=1.1)
    axB.grid(alpha=0.25, lw=0.6)

    # ----------------------------------------------------------------- C
    kk = np.array([r['k'] for r in rows], dtype=float)
    pp = np.array([r['top1'] for r in rows])
    axC.scatter(pp, kk, s=42, color='crimson', zorder=5)
    if len(kk) > 2:
        m, b = np.polyfit(pp, kk, 1)
        gx = np.linspace(pp.min(), pp.max(), 10)
        axC.plot(gx, m * gx + b, '-', color='0.4', lw=1.4)
        axC.text(0.03, 0.95, f'r = {np.corrcoef(pp, kk)[0, 1]:+.2f}',
                 transform=axC.transAxes, fontsize=10, va='top')
    axC.axvline(1 / probs.shape[1], color='0.5', ls=':', lw=1.2)
    axC.text(1 / probs.shape[1], axC.get_ylim()[1], ' uniform', fontsize=8,
             color='0.5', va='top')
    axC.set_xlabel('policy probability of its own chosen action')
    axC.set_ylabel('cells deleted before the action changes')
    axC.set_title('C   set size against the policy\'s confidence\n'
                  'the top two actions are close where set size is small',
                  fontsize=9.5)
    axC.grid(alpha=0.25, lw=0.6)

    out = args.out or f'{probe}/mask_ordering_check.png'
    fig.suptitle(f'Diagnostics on the mask method: {cfg["run"]}, '
                 f'{len(rows)} states, {args.repeats} reshuffles each',
                 fontsize=12, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')

    flat = np.array([v for r in rows for v in r['k_shuffled']], dtype=float)
    base = np.array([r['k'] for r in rows for _ in r['k_shuffled']],
                    dtype=float)
    nmiss = sum(v is None for r in rows for v in r['k_random'])
    ntot = sum(len(r['k_random']) for r in rows)
    print()
    print(f'reshuffling the flagged group changes k by a factor of '
          f'{np.exp(np.abs(np.log(flat / base)).mean()):.2f} on average')
    print(f'an unselected order failed to flip the action within the cap '
          f'in {nmiss} of {ntot} draws')
    print(f'corr(k, top-action probability) = '
          f'{np.corrcoef(pp, kk)[0, 1]:+.3f}')
    print(f'  -> {out}')


if __name__ == '__main__':
    main()
