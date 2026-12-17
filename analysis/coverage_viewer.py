#!/usr/bin/env python3
"""Two arenas side by side under one alpha slider, with the numbers.

The static figure in coverage_maps.py answers "what does alpha do to the
floor" by laying ten panels out at once. This answers the other question --
"how do the two environments differ at the SAME cut" -- which a sheet of
panels cannot, because the two arenas end up in different figures and the
eye cannot hold one against the other across them.

Both arenas share one colour scale, taken over every alpha of both, so a
colour means the same count in either panel at every position of the
slider. Moving the slider is the comparison.

WHAT THE NUMBERS MEAN. All of them are counted over the SAMPLED floor, not
over the arena: the collection keeps out of a margin at the wall and out of
the obstacles, so about 4.7% of the disc holds no sample and is not a place
the encoder failed to represent. Dead area is reported in square metres as
the user asked for it -- dead bins times the area one sample stands for --
because a percentage of a floor nobody states the size of is not a number
anyone can act on.

    python analysis/coverage_viewer.py \\
        --npz analysis/figures/alpha_sweep/<tex>_alpha_coverage.npz \\
        --npz analysis/figures/alpha_sweep/<uniform>_alpha_coverage.npz

The panels are folded into the page as data URLs by default. Unlike the
cell sweep next door, which embeds a thousand tiles per frame and so leaves
it off, this page is two panels per alpha: under a megabyte in all, and one
self-contained file is what a deck and a shared link both want. --separate
writes the PNGs alongside instead.
"""

import argparse
import base64
import io
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))

import matplotlib                                              # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402

# The SAME drawing the static figure uses, imported rather than rewritten:
# the page and the PNG have to be the same picture or one of them is lying.
from coverage_maps import (DEAD_COLOR, RAMP, RAMP_FLOOR,       # noqa: E402
                           panel_facts, rgba_panel)
from realm_tools.place_cell_lib.field_plots import draw_env    # noqa: E402
from realm_tools.rl_lib.path_plots import env_from_xml         # noqa: E402
from realm_tools.simulation_lib.arena_paths import arena_xml   # noqa: E402

PANEL_PX = 460


def ramp(n=256):
    return matplotlib.colors.ListedColormap(
        plt.get_cmap(RAMP)(np.linspace(RAMP_FLOOR, 1.0, n)))


def panel_png(cover, in_env, occupied, xc, yc, env, xml_root, cmap, norm):
    """One arena, drawn exactly as the static figure draws it, as PNG bytes.

    White, not transparent. The page is dark, but draw_env puts the arena
    outline and the obstacles down in black, and on a dark page they would
    disappear -- and the colours were checked against a white surface, so
    the panel keeps the surface they were checked against and the page puts
    it on a card.
    """
    dpi = 100.0
    fig = plt.figure(figsize=(PANEL_PX / dpi, PANEL_PX / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.transpose(rgba_panel(cover, in_env, occupied, cmap, norm),
                           (1, 0, 2)),
              origin='lower', interpolation='nearest',
              extent=(xc[0], xc[-1], yc[0], yc[-1]), zorder=1)
    if env is not None:
        draw_env(ax, env, xml_root)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect('equal')
    ax.axis('off')
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, facecolor='white')
    plt.close(fig)
    return buf.getvalue()


def read_npz(path):
    d = np.load(path, allow_pickle=False)
    bin_area = float(d['bin_m']) ** 2
    in_env, occupied = d['in_env'], d['occupied']
    sampled = in_env & occupied
    return dict(
        path=path, alphas=[round(float(a), 4) for a in d['alphas']],
        cover=d['cover'], in_env=in_env, occupied=occupied,
        xc=d['xc'], yc=d['yc'], bin_area=bin_area,
        arena=str(d['arena']), name=str(d['name']),
        n_cells=int(d['n_cells']),
        sampled_bins=int(sampled.sum()),
        sampled_m2=round(float(sampled.sum() * bin_area), 1),
        unsampled_m2=round(float((in_env & ~occupied).sum() * bin_area), 1))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--npz', action='append', required=True, metavar='NPZ',
                    help='a *_alpha_coverage.npz; repeat for each arena '
                         '(two sit side by side, more wrap)')
    ap.add_argument('--out', default=None,
                    help='default: coverage.html beside the first npz')
    ap.add_argument('--separate', action='store_true',
                    help='write the panel PNGs beside the page instead of '
                         'folding them in')
    ap.add_argument('--vmax', type=float, default=None,
                    help='top of the shared colour scale, in cells. Default '
                         'is the largest count in any arena at any alpha')
    args = ap.parse_args()

    arenas = [read_npz(p) for p in args.npz]
    alphas = arenas[0]['alphas']
    for a in arenas[1:]:
        if a['alphas'] != alphas:
            raise SystemExit(
                f'{a["name"]} was swept at {a["alphas"]}\n  and '
                f'{arenas[0]["name"]} at {alphas}.\n  One slider cannot '
                f'drive two different sets of alphas; re-sweep them to '
                f'match.')

    out = args.out or os.path.join(
        os.path.dirname(os.path.abspath(args.npz[0])), 'coverage.html')
    out_dir = os.path.dirname(os.path.abspath(out))

    # ONE SCALE OVER BOTH ARENAS AND EVERY ALPHA. Per-arena scales would
    # make the two panels incomparable at a glance, which is the one thing
    # this page exists to do.
    hard_top = int(max(1, max(int(a['cover'].max()) for a in arenas)))
    top = max(int(args.vmax), 1) if args.vmax else hard_top
    cmap, norm = ramp(), matplotlib.colors.Normalize(vmin=1, vmax=top)

    payload = []
    n_png = 0
    for ar in arenas:
        xml_path = arena_xml(ar['arena'], REPO)
        if not os.path.isabs(xml_path):
            xml_path = os.path.join(REPO, xml_path)
        xml_root = (ET.parse(xml_path).getroot()
                    if os.path.exists(xml_path) else None)
        env = env_from_xml(xml_root) if xml_root is not None else None

        frames = []
        for k, al in enumerate(ar['alphas']):
            cover = ar['cover'][k].astype(np.int32)
            med, dead, _ = panel_facts(cover, ar['in_env'], ar['occupied'])
            sampled = ar['in_env'] & ar['occupied']
            vals = cover[sampled]
            dead_bins = int((vals == 0).sum())
            png = panel_png(cover, ar['in_env'], ar['occupied'],
                            ar['xc'], ar['yc'], env, xml_root, cmap, norm)
            n_png += 1
            if args.separate:
                rel = f'{ar["name"]}_cov_a{int(round(al * 1000)):03d}.png'
                with open(os.path.join(out_dir, rel), 'wb') as fh:
                    fh.write(png)
                src = rel
            else:
                src = ('data:image/png;base64,'
                       + base64.b64encode(png).decode('ascii'))
            frames.append(dict(
                alpha=al, img=src,
                med=int(med), mean=round(float(vals.mean()), 1),
                mx=int(vals.max()),
                dead_bins=dead_bins,
                dead_m2=round(dead_bins * ar['bin_area'], 2),
                dead_pct=round(100.0 * dead, 2)))
        payload.append(dict(
            arena=ar['arena'], name=ar['name'], n_cells=ar['n_cells'],
            sampled_m2=ar['sampled_m2'], sampled_bins=ar['sampled_bins'],
            unsampled_m2=ar['unsampled_m2'], frames=frames))

    stops = ', '.join(matplotlib.colors.to_hex(cmap(v))
                      for v in np.linspace(0, 1, 9))
    html = (TEMPLATE
            .replace('__TITLE__', ' vs '.join(a['arena'] for a in arenas)
                     + ' — coverage')
            .replace('__STOPS__', stops)
            .replace('__DEAD__', DEAD_COLOR)
            .replace('__TOP__', str(top))
            .replace('__HARDTOP__', str(hard_top))
            .replace('__DATA__', json.dumps(
                dict(alphas=alphas, top=top, hard_top=hard_top,
                     arenas=payload), separators=(',', ':'))))
    with open(out, 'w') as fh:
        fh.write(html)

    print(f'{len(arenas)} arena(s), {len(alphas)} alphas, {n_png} panels, '
          f'scale 1..{top}' + (f' (true max {hard_top})'
                               if top < hard_top else ''))
    for ar in payload:
        f0, f1 = ar['frames'][0], ar['frames'][-1]
        print(f'  {ar["arena"]:28s} {ar["n_cells"]:4d} cells   '
              f'dead {f0["dead_m2"]:6.2f} m2 at alpha {f0["alpha"]:.2f}  ->  '
              f'{f1["dead_m2"]:6.2f} m2 at {f1["alpha"]:.2f}'
              f'   (of {ar["sampled_m2"]:.0f} m2 sampled)')
    print(f'  -> {out}  ({os.path.getsize(out)/1e6:.1f} MB'
          + (', panels alongside)' if args.separate else ', self-contained)'))
    return 0


TEMPLATE = """<!DOCTYPE html>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
 body { margin:0; background:#111; color:#ddd;
        font:13px/1.45 ui-sans-serif,system-ui,sans-serif; }
 header { position:sticky; top:0; z-index:5; background:#191919;
          border-bottom:1px solid #333; padding:10px 14px;
          display:flex; gap:18px; align-items:center; flex-wrap:wrap; }
 header b { font-weight:600; color:#fff; }
 label { color:#9a9a9a; }
 input[type=range] { background:#222; border:1px solid #3a3a3a;
                     border-radius:4px; padding:0; vertical-align:middle; }
 #a { width:260px; }
 #aval { color:#00e5ff; font-weight:600; font-variant-numeric:tabular-nums;
         min-width:3.2em; display:inline-block; }
 #hint { color:#6a6a6a; font-size:12px; margin-left:auto; }
 #wrap { display:flex; gap:14px; padding:14px; align-items:flex-start;
         flex-wrap:wrap; }
 .col { flex:1 1 380px; min-width:320px; }
 .card { background:#fff; border-radius:6px; overflow:hidden; line-height:0; }
 .card img { width:100%; display:block; }
 .nm { color:#fff; font-weight:600; margin:0 0 6px; font-size:14px; }
 .nm span { color:#8a8a8a; font-weight:400; font-size:12px; }
 table { width:100%; border-collapse:collapse; margin-top:9px;
         font-variant-numeric:tabular-nums; }
 td { padding:3px 0; border-bottom:1px solid #262626; }
 td.k { color:#9a9a9a; }
 td.v { text-align:right; color:#eee; font-weight:600; }
 td.v em { color:#00e5ff; font-style:normal; }
 /* The scale sits between the two columns so neither owns it. */
 #key { flex:0 0 108px; padding-top:26px; color:#9a9a9a; font-size:12px; }
 #bar { height:210px; width:15px; border-radius:3px; border:1px solid #3a3a3a;
        background:linear-gradient(to top, __STOPS__); margin:4px 0 2px; }
 #key .t { display:flex; justify-content:space-between; width:84px; }
 .sw { display:inline-block; width:11px; height:11px; border-radius:2px;
       vertical-align:-1px; margin-right:5px; }
 #key .l { margin-top:11px; line-height:1.35; }
 footer { color:#6a6a6a; padding:4px 14px 18px; font-size:12px; }
</style>
<header>
  <b>cells above their own clip</b>
  <span><label>&alpha;</label> <input id="a" type="range" min="0" max="0"
        step="1" value="0"> <span id="aval"></span></span>
  <span id="hint">&larr; &rarr; move &alpha;</span>
</header>
<div id="wrap"></div>
<footer id="foot"></footer>
<script>
const D = __DATA__;
const TOP = __TOP__, HARD = __HARDTOP__, DEAD = '__DEAD__';
let ai = D.alphas.length - 1;

// Built once; the slider only writes the img src and the numbers. Rebuilding
// the DOM on every step made a drag stutter on the first run of this page.
const wrap = document.getElementById('wrap');
const ROWS = [['median cells', 'med'], ['mean cells', 'mean'],
              ['most cells at a point', 'mx'],
              ['dead area', 'dead_m2'], ['dead bins', 'dead_bins'],
              ['dead, share of sampled', 'dead_pct']];
D.arenas.forEach((ar, i) => {
  if (i === 1) {
    const k = document.createElement('div');
    k.id = 'key';
    k.innerHTML = '<div>cells</div><div id="bar"></div>'
      + '<div class="t"><span>1</span><span>' + TOP
      + (TOP < HARD ? '+' : '') + '</span></div>'
      + '<div class="l"><span class="sw" style="background:' + DEAD
      + '"></span>no cell<br>above threshold</div>'
      + '<div class="l"><span class="sw" style="background:#fff;'
      + 'border:1px solid #bbb"></span>never sampled</div>';
    wrap.appendChild(k);
  }
  const c = document.createElement('div');
  c.className = 'col';
  c.innerHTML = '<div class="nm">' + ar.arena + ' <span>' + ar.n_cells
    + ' cells &middot; ' + ar.sampled_m2 + ' m&sup2; sampled, '
    + ar.unsampled_m2 + ' m&sup2; not</span></div>'
    + '<div class="card"><img id="im' + i + '" alt=""></div>'
    + '<table>' + ROWS.map(r =>
        '<tr><td class="k">' + r[0] + '</td><td class="v" id="v' + i + '_'
        + r[1] + '"></td></tr>').join('') + '</table>';
  wrap.appendChild(c);
});

function show() {
  const al = D.alphas[ai];
  document.getElementById('aval').textContent = al.toFixed(2);
  D.arenas.forEach((ar, i) => {
    const f = ar.frames[ai];
    document.getElementById('im' + i).src = f.img;
    ROWS.forEach(r => {
      const v = f[r[1]];
      document.getElementById('v' + i + '_' + r[1]).innerHTML =
        r[1] === 'dead_m2' ? '<em>' + v.toFixed(2) + ' m&sup2;</em>'
        : r[1] === 'dead_pct' ? v.toFixed(2) + ' %'
        : r[1] === 'mean' ? v.toFixed(1) : String(v);
    });
  });
  document.getElementById('foot').textContent =
    'dead area is dead bins x the floor one sample stands for; every number '
    + 'is over the sampled floor, so the wall margin and the obstacles are '
    + 'excluded rather than counted as dead.';
}

const sl = document.getElementById('a');
sl.max = String(D.alphas.length - 1);
sl.value = String(ai);
sl.oninput = e => { ai = +e.target.value; show(); };

function step(d) {
  ai = Math.max(0, Math.min(D.alphas.length - 1, ai + d));
  sl.value = String(ai); show();
}
// PageUp/PageDown go to a deck around this page; the arrows belong to the
// slider. A focused range input already steps itself on the arrows and
// fires oninput, so handling them here too would move alpha twice a press.
function deckNav(d) {
  if (window.parent !== window) window.parent.postMessage({deck:'nav',dir:d}, '*');
}
document.onkeydown = e => {
  if (e.key === 'PageDown') { deckNav(1); e.preventDefault(); return; }
  if (e.key === 'PageUp') { deckNav(-1); e.preventDefault(); return; }
  if (e.target && e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowRight') { step(1); e.preventDefault(); }
  else if (e.key === 'ArrowLeft') { step(-1); e.preventDefault(); }
};
show();
</script>
"""


if __name__ == '__main__':
    raise SystemExit(main())
