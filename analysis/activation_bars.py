#!/usr/bin/env python3
"""Every cell's raw response at one state, against the bar it has to clear.

The coverage map says nine cells should answer at start 0 step 5 and the
robot's observation was empty. This is the picture underneath that: the RBF
response of every cell to the panorama the robot actually saw, BEFORE the
clip, next to the level that cell has to reach.

WHY THE RATIO IS THE DEFAULT VIEW. The clip is per cell -- a cell survives
when its response reaches `alpha` of its OWN peak over the arena -- so the
raw numbers are not comparable between cells and a single threshold line
cannot be drawn over them. Dividing each cell's response by its own bar
puts every cell on one axis where 1.0 is the clip, and the question "how
close did it come" has a readable answer. The raw view is a toggle, with
each cell's own bar drawn on its own column.

    python analysis/activation_bars.py --run <probe run tag>

Needs the ensemble the run names, for the centres, the widths, the channel
scales and the per-cell peaks. Everything else is in the run directory.
"""

import argparse
import base64
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))

from replay_observation import blocks_from_strip                # noqa: E402
from realm_tools.place_cell_lib.place_cells import (            # noqa: E402
    VisualPlaceCellEnsemble)

TOP_N = 80


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='mask_probe run tag')
    ap.add_argument('--ensemble', default=None)
    ap.add_argument('--top', type=int, default=TOP_N,
                    help=f'cells charted per state, best first '
                         f'(default {TOP_N})')
    ap.add_argument('--strips', action='store_true',
                    help='fold the panorama strip into each state too')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    probe = f'{REPO}/data/vpce/mask_probe/{args.run}'
    with open(f'{probe}/config.json') as fh:
        cfg = json.load(fh)
    ens_path = os.path.join(REPO, args.ensemble or cfg['ensemble'])
    if not os.path.exists(ens_path):
        raise SystemExit(
            f'no ensemble at {ens_path}\n  Copy it down:\n'
            f"    scp 'gaivi:REALM-VPCE-RL/{cfg['ensemble']}' "
            f'{os.path.dirname(cfg["ensemble"])}/')

    alpha = float(cfg.get('alpha', 0.0) or 0.0)
    ens = VisualPlaceCellEnsemble.load(ens_path)
    # NO CLIP. The point is to see the response the clip would remove, so
    # the encode has to happen with the clip off; the bar it would have had
    # to clear is drawn instead.
    ens.set_clip(0.0)
    if ens.peaks is None:
        raise SystemExit('this ensemble carries no per-cell peaks, so there '
                         'is no bar to draw. Refit it.')
    keys = tuple(c for c in ens.channels if c != 'lidar')
    flags = dict(use_hog='hog' in ens.channels,
                 use_color_hist='color_hist' in ens.channels,
                 use_spatial='spatial' in ens.channels)
    thr = alpha * np.asarray(ens.peaks, dtype=np.float64)
    if not np.all(thr > 0):
        raise SystemExit('some cells have a zero clip level')

    z = np.load(f'{probe}/observations.npz')
    live, starts, steps = z['observations'], z['start'], z['step']
    xs, ys = z['robot_x'], z['robot_y']

    states, agree = [], 0
    for n in range(len(live)):
        strip = f'{probe}/pano/{int(starts[n])}_{int(steps[n]):04d}.jpg'
        raw = ens.encode(blocks_from_strip(strip, keys, flags),
                         normalize=None)[0].astype(np.float64)
        ratio = raw / thr
        order = np.argsort(-ratio)[:args.top]
        # The replay's verdict against the run's own: the clip is
        # `raw >= alpha * peak`, so `ratio >= 1` is the same test the
        # environment applied. If these disagree the chart is not showing
        # what the policy saw, and the header says so rather than leaving
        # it to be discovered.
        n_over = int((ratio >= 1.0).sum())
        agree += int(n_over == int((live[n] > 0).sum()))
        st = dict(start=int(starts[n]), step=int(steps[n]),
                  x=round(float(xs[n]), 2), y=round(float(ys[n]), 2),
                  over=n_over, ran=int((live[n] > 0).sum()),
                  top=round(float(ratio.max()), 4),
                  cells=[int(c) for c in order],
                  raw=[round(float(raw[c]), 6) for c in order],
                  thr=[round(float(thr[c]), 6) for c in order])
        if args.strips:
            with open(strip, 'rb') as fh:
                st['img'] = ('data:image/jpeg;base64,'
                             + base64.b64encode(fh.read()).decode('ascii'))
        states.append(st)
        if n % 20 == 0:
            print(f'  {n}/{len(live)}', flush=True)

    out = args.out or f'{probe}/activations.html'
    with open(out, 'w') as fh:
        fh.write(TEMPLATE
                 .replace('__TITLE__', f'{args.run} — raw activations')
                 .replace('__RUN__', args.run)
                 .replace('__ALPHA__', f'{alpha:g}')
                 .replace('__DATA__', json.dumps(
                     dict(alpha=alpha, n_cells=int(ens.n_cells),
                          states=states), separators=(',', ':'))))

    blank = [s for s in states if s['ran'] == 0]
    print(f'\n{len(states)} states, {ens.n_cells} cells, clip at alpha '
          f'{alpha:g}')
    print(f'  replay agrees with the run on {agree} of {len(states)} states')
    print(f'\n  the {len(blank)} states the run left empty:')
    print('   start step       x      y   cells over   best cell reached')
    for s in blank:
        print(f'   {s["start"]:5d} {s["step"]:4d} {s["x"]:7.2f} {s["y"]:6.2f} '
              f'{s["over"]:12d}   {s["top"]:.3f} of its bar')
    near = [s for s in blank if s['top'] >= 0.9]
    if near:
        print(f'\n  {len(near)} of them came within 10% of firing.')
    print(f'\n  -> {out}  ({os.path.getsize(out)/1e6:.1f} MB)')
    return 0


TEMPLATE = """<!DOCTYPE html>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
 body { margin:0; background:#111; color:#ddd;
        font:13px/1.45 ui-sans-serif,system-ui,sans-serif; }
 header { position:sticky; top:0; z-index:5; background:#191919;
          border-bottom:1px solid #333; padding:10px 14px;
          display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
 header b { color:#fff; font-weight:600; }
 label { color:#9a9a9a; }
 select,input,button { background:#222; color:#ddd; border:1px solid #3a3a3a;
          border-radius:4px; padding:3px 7px; font:inherit; }
 button { cursor:pointer; } button:hover { border-color:#00e5ff; }
 button.on { background:#00e5ff22; border-color:#00e5ff; color:#fff; }
 #s { width:300px; padding:0; vertical-align:middle; }
 #lab { color:#00e5ff; font-weight:600; font-variant-numeric:tabular-nums; }
 #sum { padding:12px 14px 0; font-variant-numeric:tabular-nums; }
 #sum .big { font-size:22px; color:#fff; font-weight:600; }
 #sum .warn { color:#ff8a76; }
 #sum .ok { color:#00e5ff; }
 #chart { padding:6px 14px 2px; }
 #strip { padding:0 14px 10px; } #strip img { width:100%; border-radius:4px; }
 .ax { fill:#7a7a7a; font-size:10px; }
 .gl { stroke:#2a2a2a; stroke-width:1; }
 .thr { stroke:#ff6b5a; stroke-width:1.5; stroke-dasharray:5 3; }
 .thrlab { fill:#ff8a76; font-size:11px; font-weight:600; }
 #tip { position:fixed; pointer-events:none; background:#000d; color:#eee;
        border:1px solid #444; border-radius:4px; padding:5px 8px;
        font-size:12px; display:none; z-index:20; white-space:pre; }
 footer { color:#6a6a6a; padding:2px 14px 20px; font-size:12px; }
</style>
<header>
  <b>__RUN__</b>
  <span><label>state</label> <select id="pick"></select></span>
  <span><input id="s" type="range" min="0" max="0" step="1" value="0">
        <span id="lab"></span></span>
  <span><button id="mr" class="on">ratio to its own clip</button>
        <button id="mw">raw response</button></span>
  <span><label><input type="checkbox" id="only"> only the empty states
        </label></span>
</header>
<div id="sum"></div>
<div id="chart"></div>
<div id="strip"></div>
<footer>Each bar is one place cell at this location, best first. The clip
keeps a cell when its response reaches &alpha;=__ALPHA__ of that cell's own
peak anywhere in the arena, so the bar to clear differs per cell: in the
ratio view it is the dashed line at 1.0, in the raw view it is the tick on
each column.</footer>
<div id="tip"></div>
<script>
const D = __DATA__;
let idx = 0, mode = 'ratio', only = false;
const pick = document.getElementById('pick'), sl = document.getElementById('s');
const tip = document.getElementById('tip');

function list() {
  const ids = D.states.map((s, i) => i).filter(i => !only || D.states[i].ran === 0);
  pick.innerHTML = ids.map(i => {
    const s = D.states[i];
    return '<option value="' + i + '">start ' + s.start + ' step ' + s.step
      + (s.ran === 0 ? '  — empty' : '  — ' + s.ran + ' cell'
         + (s.ran === 1 ? '' : 's')) + '</option>';
  }).join('');
  if (!ids.includes(idx)) idx = ids[0];
  sl.min = 0; sl.max = String(ids.length - 1);
  sl.value = String(ids.indexOf(idx));
  return ids;
}
let IDS = list();

function draw() {
  const s = D.states[idx];
  pick.value = String(idx);
  sl.value = String(IDS.indexOf(idx));
  document.getElementById('lab').textContent =
    'start ' + s.start + ' step ' + s.step;

  const cls = s.over === 0 ? 'warn' : 'ok';
  document.getElementById('sum').innerHTML =
    '<span class="big ' + cls + '">' + s.over + '</span> of ' + D.n_cells
    + ' cells clear their own clip &nbsp;·&nbsp; best cell reached <b>'
    + s.top.toFixed(3) + '</b> of its bar &nbsp;·&nbsp; at ('
    + s.x + ', ' + s.y + ') &nbsp;·&nbsp; the run recorded <b>' + s.ran
    + '</b>' + (s.ran !== s.over
      ? ' <span class="warn">(replay disagrees)</span>' : '');

  const W = Math.max(640, Math.min(1500, window.innerWidth - 30)), H = 330;
  const L = 52, Rm = 14, T = 12, B = 34, n = s.cells.length;
  const bw = (W - L - Rm) / n;
  const vals = mode === 'ratio'
    ? s.cells.map((_, i) => s.raw[i] / s.thr[i]) : s.raw.slice();
  const hi = mode === 'ratio' ? Math.max(1.15, Math.max(...vals) * 1.1)
                              : Math.max(...vals) * 1.12;
  const y = v => T + (H - T - B) * (1 - v / hi);
  let g = '';
  for (let t = 0; t <= 5; t++) {
    const v = hi * t / 5;
    g += '<line class="gl" x1="' + L + '" x2="' + (W - Rm) + '" y1="' + y(v)
      + '" y2="' + y(v) + '"/><text class="ax" x="' + (L - 6) + '" y="'
      + (y(v) + 3) + '" text-anchor="end">' + v.toFixed(mode === 'ratio' ? 2 : 3)
      + '</text>';
  }
  for (let i = 0; i < n; i++) {
    const over = s.raw[i] >= s.thr[i];
    const h = Math.max(0, y(0) - y(vals[i]));
    g += '<rect x="' + (L + i * bw) + '" y="' + y(vals[i]) + '" width="'
      + Math.max(1, bw - 1) + '" height="' + h + '" fill="'
      + (over ? '#00e5ff' : '#4a6b7a') + '" data-i="' + i + '"/>';
    if (mode === 'raw') {
      const ty = y(s.thr[i]);
      g += '<line x1="' + (L + i * bw) + '" x2="' + (L + i * bw + bw - 1)
        + '" y1="' + ty + '" y2="' + ty + '" stroke="#ff6b5a" '
        + 'stroke-width="1.4"/>';
    }
  }
  if (mode === 'ratio') {
    g += '<line class="thr" x1="' + L + '" x2="' + (W - Rm) + '" y1="' + y(1)
      + '" y2="' + y(1) + '"/><text class="thrlab" x="' + (W - Rm - 4)
      + '" y="' + (y(1) - 5) + '" text-anchor="end">the clip</text>';
  }
  g += '<text class="ax" x="' + L + '" y="' + (H - 10) + '">strongest cell'
    + '</text><text class="ax" x="' + (W - Rm) + '" y="' + (H - 10)
    + '" text-anchor="end">' + n + 'th</text>';
  document.getElementById('chart').innerHTML =
    '<svg width="' + W + '" height="' + H + '">' + g + '</svg>';
  document.getElementById('strip').innerHTML =
    s.img ? '<img src="' + s.img + '" alt="">' : '';

  document.querySelectorAll('#chart rect').forEach(r => {
    r.onmousemove = e => {
      const i = +r.dataset.i;
      tip.style.display = 'block';
      tip.style.left = (e.clientX + 14) + 'px';
      tip.style.top = (e.clientY + 14) + 'px';
      tip.textContent = 'cell ' + s.cells[i] + '\\nresponse  '
        + s.raw[i].toFixed(5) + '\\nits clip  ' + s.thr[i].toFixed(5)
        + '\\nratio     ' + (s.raw[i] / s.thr[i]).toFixed(3);
    };
    r.onmouseleave = () => { tip.style.display = 'none'; };
  });
}

pick.onchange = e => { idx = +e.target.value; draw(); };
sl.oninput = e => { idx = IDS[+e.target.value]; draw(); };
document.getElementById('only').onchange = e => {
  only = e.target.checked; IDS = list(); draw();
};
for (const [id, m] of [['mr', 'ratio'], ['mw', 'raw']]) {
  document.getElementById(id).onclick = () => {
    mode = m;
    document.getElementById('mr').className = m === 'ratio' ? 'on' : '';
    document.getElementById('mw').className = m === 'raw' ? 'on' : '';
    draw();
  };
}
function deckNav(d) {
  if (window.parent !== window) window.parent.postMessage({deck:'nav',dir:d}, '*');
}
document.onkeydown = e => {
  if (e.key === 'PageDown') { deckNav(1); e.preventDefault(); return; }
  if (e.key === 'PageUp') { deckNav(-1); e.preventDefault(); return; }
  if (e.target && e.target.tagName === 'INPUT') return;
  const at = IDS.indexOf(idx);
  if (e.key === 'ArrowRight' && at < IDS.length - 1) { idx = IDS[at+1]; draw(); }
  else if (e.key === 'ArrowLeft' && at > 0) { idx = IDS[at-1]; draw(); }
};
window.onresize = draw;
draw();
</script>
"""


if __name__ == '__main__':
    raise SystemExit(main())
