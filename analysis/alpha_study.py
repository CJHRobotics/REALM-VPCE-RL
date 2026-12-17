#!/usr/bin/env python3
"""The alpha study as one page: the cells, the floor, and a walked path.

Three views under one alpha slider, because they are three readings of the
same cut and the question is how they move together.

  cells      every cell's map, as the sweep already draws it, with a
             second mode: the BINARY region a clip at this alpha leaves.
             The graded map says how strongly a cell answers; the binary
             one says where it is on at all, which is the only thing the
             encoder passes downstream. Both carry the ellipse refitted to
             this alpha.
  floor      how many cells answer at each place, and how much floor none
             of them reach.
  path       a route the agent could walk, and at every step along it the
             response of all 994 cells against the bar each has to clear.

WHAT THE BAR CHART IS PLOTTED IN, and why it makes the sweep free. A cell
survives when `raw >= alpha * its own peak`, so dividing its response by
its own peak puts every cell on one axis where the clip is a horizontal
line AT ALPHA. The bars never move as alpha changes; only the line does.
One encode per location therefore serves every alpha, which is also why
the render job behind this page is one pass and not eleven.

    python analysis/alpha_study.py --arena circ_lm10_r10_o10_tex

DEMO DATA. Run with --demo and it builds from what is already on this
machine: the existing sweep's sprites (collection lattice, alphas 0.05 to
0.50), the binary mode derived from those sprites' own alpha channel,
which is exactly the clip mask they were drawn with, and the path view
from the mask probe's greedy trajectories rather than the A* routes. Every
number in it is real; none of it is the held-out sampling the study needs,
and the page says so on every view.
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

import cv2                                                     # noqa: E402
import matplotlib                                              # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402

from cell_field_maps import ELLIPSE_COLOR                      # noqa: E402
from coverage_maps import RAMP, RAMP_FLOOR, panel_facts, rgba_panel  # noqa: E402
from realm_tools.place_cell_lib.field_plots import draw_env     # noqa: E402
from realm_tools.rl_lib.path_plots import env_from_xml          # noqa: E402
from realm_tools.simulation_lib.arena_paths import arena_xml    # noqa: E402

TOP_N = 60
# Solid where the clip keeps the cell, a whisper where it does not. The
# whisper is not decoration: a binary panel with nothing outside the region
# gives no sense of how much of the arena the region is a part of.
# Amber, not blue: the ellipse is drawn over this region in #00e5ff and a
# blue region under a cyan line is one shape at tile size. Amber against
# cyan separates at a glance, and both stand off the slate.
ON_BGR = (59, 176, 255)
OFF_BGR = (58, 50, 44)


def binary_sprite(src, dst):
    """The clip mask of an existing sprite, as its own sheet.

    The sweep draws the graded map with the kept region at full opacity and
    the rest at GHOST_ALPHA, so the sprite's ALPHA CHANNEL already is the
    binary answer -- 255 kept, 71 clipped away, 0 off the floor. Rebuilding
    from it needs no response map and cannot disagree with the graded view,
    because it is the same pixels.

    The ellipse is lifted out first and put back last. It is drawn opaque,
    so by alpha alone it is indistinguishable from the kept region, and at
    a high alpha it runs outside that region -- folding it in would widen
    the mask by a line's width exactly where the mask is being measured.
    """
    im = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if im is None or im.shape[2] != 4:
        raise SystemExit(f'{src} is not an RGBA sprite')
    a = im[:, :, 3]
    want = np.array([int(ELLIPSE_COLOR[5:7], 16),     # B
                     int(ELLIPSE_COLOR[3:5], 16),     # G
                     int(ELLIPSE_COLOR[1:3], 16)])    # R
    ell = (np.abs(im[:, :, :3].astype(np.int16) - want).sum(axis=2) < 40) \
        & (a > 250)
    keep = (a > 250) & ~ell
    ghost = (a > 0) & (a <= 250) & ~ell
    out = np.zeros_like(im)
    out[keep] = (*ON_BGR, 255)
    out[ghost] = (*OFF_BGR, 255)
    out[ell] = (*want.tolist(), 255)
    cv2.imwrite(dst, out, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return os.path.getsize(dst)


def coverage_payload(npz_path):
    d = np.load(npz_path, allow_pickle=False)
    in_env, occ = d['in_env'], d['occupied']
    bin_area = float(d['bin_m']) ** 2
    xc, yc = d['xc'], d['yc']
    arena = str(d['arena'])
    xml_path = arena_xml(arena, REPO)
    if not os.path.isabs(xml_path):
        xml_path = os.path.join(REPO, xml_path)
    root = ET.parse(xml_path).getroot() if os.path.exists(xml_path) else None
    env = env_from_xml(root) if root is not None else None
    top = int(max(1, d['cover'].max()))
    cmap = matplotlib.colors.ListedColormap(
        plt.get_cmap(RAMP)(np.linspace(RAMP_FLOOR, 1.0, 256)))
    norm = matplotlib.colors.Normalize(vmin=1, vmax=top)

    panels, stats = [], []
    for k, al in enumerate(d['alphas']):
        cov = d['cover'][k].astype(np.int32)
        med, dead, n_s = panel_facts(cov, in_env, occ)
        sampled = in_env & occ
        vals = cov[sampled]
        n_dead = int((vals == 0).sum())
        fig = plt.figure(figsize=(4.4, 4.4), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(np.transpose(rgba_panel(cov, in_env, occ, cmap, norm),
                               (1, 0, 2)), origin='lower',
                  interpolation='nearest',
                  extent=(xc[0], xc[-1], yc[0], yc[-1]), zorder=1)
        if env is not None:
            draw_env(ax, env, root)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
        ax.axis('off')
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, facecolor='white')
        plt.close(fig)
        panels.append('data:image/png;base64,'
                      + base64.b64encode(buf.getvalue()).decode('ascii'))
        stats.append(dict(alpha=round(float(al), 4), med=int(med),
                          mean=round(float(vals.mean()), 1),
                          mx=int(vals.max()), dead_bins=n_dead,
                          dead_m2=round(n_dead * bin_area, 2),
                          dead_pct=round(100.0 * dead, 2)))
    return dict(panels=panels, stats=stats, top=top,
                sampled_m2=round(float((in_env & occ).sum() * bin_area), 1),
                unsampled_m2=round(float((in_env & ~occ).sum() * bin_area), 1))


def path_payload(probe, ens, top_n):
    """Raw response of every cell at every state, best first.

    Stored as the share of each cell's own peak, which is alpha-free: the
    clip is a line at alpha on that axis, so one pass here serves the whole
    sweep. The ranking is alpha-free for the same reason, so a fixed
    top-`n` is the same `n` cells at every alpha.
    """
    from replay_observation import blocks_from_strip
    keys = tuple(c for c in ens.channels if c != 'lidar')
    flags = dict(use_hog='hog' in ens.channels,
                 use_color_hist='color_hist' in ens.channels,
                 use_spatial='spatial' in ens.channels)
    peaks = np.asarray(ens.peaks, dtype=np.float64)
    z = np.load(f'{probe}/observations.npz')
    st, sp = z['start'], z['step']
    xs, ys = z['robot_x'], z['robot_y']
    states, routes = [], {}
    for n in range(len(st)):
        strip = f'{probe}/pano/{int(st[n])}_{int(sp[n]):04d}.jpg'
        raw = ens.encode(blocks_from_strip(strip, keys, flags),
                         normalize=None)[0].astype(np.float64)
        share = raw / peaks
        order = np.argsort(-share)[:top_n]
        states.append(dict(x=round(float(xs[n]), 3), y=round(float(ys[n]), 3),
                           cells=[int(c) for c in order],
                           share=[round(float(share[c]), 4) for c in order],
                           raw=[round(float(raw[c]), 5) for c in order],
                           peak=[round(float(peaks[c]), 5) for c in order]))
        routes.setdefault(int(st[n]), []).append(n)
        if n % 20 == 0:
            print(f'    {n}/{len(st)}', flush=True)
    return dict(states=states,
                routes=[dict(name=f'greedy path from start {k}', states=v)
                        for k, v in sorted(routes.items())])


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arena', default='circ_lm10_r10_o10_tex')
    ap.add_argument('--lib', default=None,
                    help='library stem; default <arena>_visual_eff15')
    ap.add_argument('--demo', action='store_true',
                    help='build from the data already on this machine')
    ap.add_argument('--probe', default='circ_lm10_r10_o10_tex_ppo_s0_a50_vgl',
                    help='mask probe run the demo path view is built from')
    ap.add_argument('--paths-json', default=None,
                    help='<arena>_path_activations.json from '
                         'analysis/path_activations.py. Without it, and '
                         'without one in data/vpce/alpha_study, the path '
                         'view falls back to replaying the probe run\u2019s '
                         'saved panoramas, which is what --demo does'),
    ap.add_argument('--top', type=int, default=TOP_N)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    lib = args.lib or f'{args.arena}_visual_eff15'
    swept = f'{REPO}/analysis/figures/alpha_sweep'
    facts_path = f'{swept}/{lib}_alpha_facts.json'
    if not os.path.exists(facts_path):
        raise SystemExit(f'no sweep facts at {facts_path}')
    with open(facts_path) as fh:
        facts = json.load(fh)
    alphas = [fr['alpha'] for fr in facts['frames']]

    print(f'{lib}: {facts["n_cells"]} cells, alphas '
          f'{alphas[0]:g}..{alphas[-1]:g}')
    print('  binary sheets from the sprites’ own clip mask')
    binaries = []
    for fr in facts['frames']:
        src = f'{swept}/{fr["sprite"]}'
        dst = src.replace('_sprite.png', '_binary.png')
        if not os.path.exists(dst) or (os.path.getmtime(dst)
                                       < os.path.getmtime(src)):
            n = binary_sprite(src, dst)
            print(f'    alpha {fr["alpha"]:.2f}  {n/1e6:5.2f} MB', flush=True)
        binaries.append(os.path.basename(dst))

    print('  floor panels')
    cov = coverage_payload(f'{swept}/{lib}_alpha_coverage.npz')

    pj = args.paths_json or (f'{REPO}/data/vpce/alpha_study/'
                             f'{args.arena}_path_activations.json')
    if os.path.exists(pj):
        print(f'  path responses from {os.path.basename(pj)}')
        with open(pj) as fh:
            pay = json.load(fh)
        paths = dict(states=pay['states'], routes=pay['routes'])
    else:
        print('  path responses by replaying the probe\u2019s panoramas')
        from realm_tools.place_cell_lib.place_cells import (
            VisualPlaceCellEnsemble)
        ens_path = f'{REPO}/data/vpce/place_fields/{lib}.h5'
        if not os.path.exists(ens_path):
            raise SystemExit(
                f'no path activations at {pj} and no ensemble at '
                f'{ens_path} to fall back with.\n  Copy one down:\n'
                f"    scp 'gaivi:REALM-VPCE-RL/data/vpce/place_fields/"
                f"{lib}.h5' data/vpce/place_fields/")
        ens = VisualPlaceCellEnsemble.load(ens_path)
        ens.set_clip(0.0)
        paths = path_payload(f'{REPO}/data/vpce/mask_probe/{args.probe}',
                             ens, args.top)

    xml_path = arena_xml(args.arena, REPO)
    if not os.path.isabs(xml_path):
        xml_path = os.path.join(REPO, xml_path)
    root = ET.parse(xml_path).getroot()
    cw = root.find('circular_wall')
    env = dict(R=float(cw.get('radius')) if cw is not None else 10.0,
               segs=[[float(w.get('x1')), float(w.get('y1')),
                      float(w.get('x2')), float(w.get('y2'))]
                     for w in root.findall('wall')])
    planned = f'{REPO}/data/vpce/alpha_study/{args.arena}_paths.json'
    if os.path.exists(planned):
        with open(planned) as fh:
            env['planned'] = json.load(fh)['routes']

    out = args.out or f'{swept}/alpha_study.html'
    data = dict(arena=args.arena, lib=lib, n_cells=facts['n_cells'],
                alphas=alphas, demo=bool(args.demo),
                grid=dict(cols=facts['cols'], rows=facts['rows'],
                          tile=facts['tile_px'],
                          cells=[c['cell'] for c in facts['cells']],
                          static=facts['cells'],
                          activity=[fr['sprite'] for fr in facts['frames']],
                          binary=binaries),
                cover=cov, paths=paths, env=env)
    with open(out, 'w') as fh:
        fh.write(TEMPLATE
                 .replace('__TITLE__', f'{args.arena} — alpha study')
                 .replace('__DATA__', json.dumps(data, separators=(',', ':'))))
    print(f'\n  -> {out}  ({os.path.getsize(out)/1e6:.1f} MB, sprites '
          f'alongside)')
    return 0


TEMPLATE = """<!DOCTYPE html>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
 :root { --tile:120px; --sheet:none; --sheetsize:auto; }
 body { margin:0; background:#111; color:#ddd;
        font:13px/1.45 ui-sans-serif,system-ui,sans-serif; }
 header { position:sticky; top:0; z-index:6; background:#191919;
          border-bottom:1px solid #333; padding:9px 14px;
          display:flex; gap:15px; align-items:center; flex-wrap:wrap; }
 header b { color:#fff; }
 label { color:#9a9a9a; }
 select,input,button { background:#222; color:#ddd; border:1px solid #3a3a3a;
          border-radius:4px; padding:3px 7px; font:inherit; }
 button { cursor:pointer; } button:hover { border-color:#00e5ff; }
 .tab.on { background:#00e5ff22; border-color:#00e5ff; color:#fff; }
 #a { width:230px; padding:0; }
 #av { color:#00e5ff; font-weight:600; font-variant-numeric:tabular-nums;
       min-width:3em; display:inline-block; }
 #demo { color:#ffb86b; font-size:12px; }
 .view { display:none; } .view.on { display:block; }
 #grid { display:grid; gap:5px; padding:12px;
         grid-template-columns:repeat(auto-fill,minmax(var(--tile),1fr)); }
 .t { background:#000; border:1px solid #2a2a2a; border-radius:3px;
      overflow:hidden; cursor:pointer; }
 .t:hover { border-color:#00e5ff; }
 .t .im { width:100%; aspect-ratio:1; background-repeat:no-repeat;
          background-image:var(--sheet); background-size:var(--sheetsize); }
 .t .n { text-align:center; font-size:10px; color:#8a8a8a; padding:1px 0 2px; }
 #cov { display:flex; gap:18px; padding:14px; align-items:flex-start;
        flex-wrap:wrap; }
 #cov img { width:min(460px,46vw); background:#fff; border-radius:6px; }
 table { border-collapse:collapse; font-variant-numeric:tabular-nums; }
 td { padding:3px 14px 3px 0; border-bottom:1px solid #262626; }
 td.k { color:#9a9a9a; } td.v { text-align:right; color:#eee; font-weight:600; }
 #pwrap { display:flex; gap:16px; padding:14px; align-items:flex-start;
          flex-wrap:wrap; }
 #pmap { flex:0 0 300px; }
 #pbars { flex:1 1 520px; min-width:420px; }
 .ax { fill:#7a7a7a; font-size:10px; }
 .gl { stroke:#2a2a2a; } .thr { stroke:#ff6b5a; stroke-width:1.5;
       stroke-dasharray:5 3; }
 #tip { position:fixed; pointer-events:none; background:#0b0b0bf2; color:#eee;
        border:1px solid #444; border-radius:5px; padding:7px 9px;
        font-size:12px; display:none; z-index:30; }
 #tip .hm { width:150px; height:150px; background-repeat:no-repeat;
            background-image:var(--sheet); background-size:var(--sheetsize);
            border-radius:3px; background-color:#000; margin-bottom:5px; }
 #tip pre { margin:0; font:12px ui-monospace,monospace; color:#cfcfcf; }
 footer { color:#6a6a6a; padding:4px 14px 20px; font-size:12px; }
</style>
<header>
  <b id="hd"></b>
  <span><button class="tab on" data-v="g">cells</button>
        <button class="tab" data-v="c">floor</button>
        <button class="tab" data-v="p">path</button></span>
  <span><label>&alpha;</label> <input id="a" type="range" min="0" max="0"
        step="1"> <span id="av"></span></span>
  <span id="gonly"><label>show</label>
    <select id="mode">
      <option value="activity">activity level</option>
      <option value="binary">active region (activity &ge; &alpha;&middot;peak)</option>
    </select>
    <label>size</label><input id="zoom" type="range" min="70" max="300"
      value="120" style="width:90px"></span>
  <span id="ponly" style="display:none"><label>route</label>
    <select id="route"></select>
    <label>step</label><input id="w" type="range" min="0" max="0" step="1"
      style="width:150px"> <span id="wv"></span></span>
  <span id="demo"></span>
</header>

<div id="g" class="view on"><div id="grid"></div></div>

<div id="c" class="view"><div id="cov">
  <img id="covimg" alt="">
  <div><table id="covtab"></table></div>
</div></div>

<div id="p" class="view"><div id="pwrap">
  <div id="pmap"></div><div id="pbars"></div>
</div></div>

<footer id="ft"></footer>
<div id="tip"><div class="hm"></div><pre></pre></div>
<script>
const D = __DATA__;
let ai = D.alphas.length - 1, mode = 'activity', view = 'g', ri = 0, wi = 0;
const G = D.grid, EN = D.env;
const tileOf = {};                       // cell id -> slot in the sheet
G.cells.forEach((c, i) => { tileOf[c] = i; });

function sheet() {
  const f = (mode === 'binary' ? G.binary : G.activity)[ai];
  document.documentElement.style.setProperty('--sheet', 'url("' + f + '")');
  document.documentElement.style.setProperty(
    '--sheetsize', (G.cols * 100) + '% ' + (G.rows * 100) + '%');
}
function pos(i) {                        // background-position for slot i
  const cx = i % G.cols, cy = Math.floor(i / G.cols);
  return (G.cols > 1 ? cx * 100 / (G.cols - 1) : 0) + '% '
       + (G.rows > 1 ? cy * 100 / (G.rows - 1) : 0) + '%';
}
function buildGrid() {
  document.getElementById('grid').innerHTML = G.static.map((s, i) =>
    '<div class="t"><div class="im" style="background-position:' + pos(i)
    + '"></div><div class="n">' + s.cell + ' &middot; S' + s.scale
    + '</div></div>').join('');
}

function arenaSVG(w, pts, here) {
  const R = EN.R, S = w / (2.2 * R), cx = w / 2, cy = w / 2;
  const X = x => cx + x * S, Y = y => cy - y * S;
  let g = '<circle cx="' + cx + '" cy="' + cy + '" r="' + (R * S)
    + '" fill="#161616" stroke="#555" stroke-width="1.4"/>';
  for (const s of EN.segs)
    g += '<line x1="' + X(s[0]) + '" y1="' + Y(s[1]) + '" x2="' + X(s[2])
      + '" y2="' + Y(s[3]) + '" stroke="#888" stroke-width="2.2"/>';
  if (pts && pts.length) {
    g += '<polyline points="' + pts.map(p => X(p[0]) + ',' + Y(p[1])).join(' ')
      + '" fill="none" stroke="#3c7fb1" stroke-width="1.6"/>';
    for (const p of pts)
      g += '<circle cx="' + X(p[0]) + '" cy="' + Y(p[1])
        + '" r="2" fill="#3c7fb1"/>';
  }
  if (here)
    g += '<circle cx="' + X(here[0]) + '" cy="' + Y(here[1])
      + '" r="6.5" fill="none" stroke="#00e5ff" stroke-width="2.4"/>';
  return '<svg width="' + w + '" height="' + w + '">' + g + '</svg>';
}

function drawCover() {
  const s = D.cover.stats[ai];
  document.getElementById('covimg').src = D.cover.panels[ai];
  document.getElementById('covtab').innerHTML = [
    ['median cells', s.med], ['mean cells', s.mean],
    ['most at a point', s.mx],
    ['dead area', s.dead_m2.toFixed(2) + ' m&sup2;'],
    ['dead bins', s.dead_bins],
    ['dead, share of sampled', s.dead_pct.toFixed(2) + ' %'],
    ['sampled floor', D.cover.sampled_m2 + ' m&sup2;'],
    ['never sampled', D.cover.unsampled_m2 + ' m&sup2;'],
  ].map(r => '<tr><td class="k">' + r[0] + '</td><td class="v">' + r[1]
       + '</td></tr>').join('');
}

function drawPath() {
  const rt = D.paths.routes[ri], ids = rt.states;
  wi = Math.min(wi, ids.length - 1);
  const s = D.paths.states[ids[wi]], al = D.alphas[ai];
  document.getElementById('w').max = String(ids.length - 1);
  document.getElementById('w').value = String(wi);
  document.getElementById('wv').textContent = (wi + 1) + ' / ' + ids.length;
  const pts = ids.map(i => [D.paths.states[i].x, D.paths.states[i].y]);
  const over = s.share.filter(v => v >= al).length;
  document.getElementById('pmap').innerHTML = arenaSVG(300, pts, [s.x, s.y])
    + '<div style="color:#9a9a9a;margin-top:6px">at (' + s.x + ', ' + s.y
    + ')<br><span style="color:' + (over ? '#00e5ff' : '#ff8a76')
    + ';font-size:19px;font-weight:600">' + over + '</span> of ' + D.n_cells
    + ' cells clear the clip<br>best cell reaches '
    + s.share[0].toFixed(3) + ' of its own peak</div>';

  const W = Math.max(420, Math.min(1100, window.innerWidth - 380)), H = 300;
  const L = 46, Rm = 10, T = 10, B = 26, n = s.cells.length;
  const bw = (W - L - Rm) / n, hi = Math.max(1.02, s.share[0] * 1.08);
  const y = v => T + (H - T - B) * (1 - v / hi);
  let g = '';
  for (let t = 0; t <= 4; t++) {
    const v = hi * t / 4;
    g += '<line class="gl" x1="' + L + '" x2="' + (W - Rm) + '" y1="' + y(v)
      + '" y2="' + y(v) + '"/><text class="ax" x="' + (L - 5) + '" y="'
      + (y(v) + 3) + '" text-anchor="end">' + v.toFixed(2) + '</text>';
  }
  for (let i = 0; i < n; i++)
    g += '<rect x="' + (L + i * bw) + '" y="' + y(s.share[i]) + '" width="'
      + Math.max(1, bw - 1) + '" height="' + Math.max(0, y(0) - y(s.share[i]))
      + '" fill="' + (s.share[i] >= al ? '#00e5ff' : '#4a6b7a')
      + '" data-i="' + i + '"/>';
  g += '<line class="thr" x1="' + L + '" x2="' + (W - Rm) + '" y1="' + y(al)
    + '" y2="' + y(al) + '"/><text x="' + (W - Rm - 3) + '" y="' + (y(al) - 5)
    + '" text-anchor="end" fill="#ff8a76" font-size="11" font-weight="600">'
    + 'the clip, &alpha; = ' + al.toFixed(2) + '</text>';
  g += '<text class="ax" x="' + L + '" y="' + (H - 8)
    + '">strongest cell</text><text class="ax" x="' + (W - Rm) + '" y="'
    + (H - 8) + '" text-anchor="end">' + n + 'th</text>';
  document.getElementById('pbars').innerHTML =
    '<div style="color:#9a9a9a;margin-bottom:4px">response as a share of '
    + 'each cell\\u2019s own peak &mdash; the clip is the line at &alpha;</div>'
    + '<svg width="' + W + '" height="' + H + '">' + g + '</svg>';

  const tip = document.getElementById('tip');
  document.querySelectorAll('#pbars rect').forEach(r => {
    r.onmousemove = e => {
      const i = +r.dataset.i, c = s.cells[i], slot = tileOf[c];
      tip.style.display = 'block';
      tip.style.left = Math.min(e.clientX + 16, window.innerWidth - 185) + 'px';
      tip.style.top = Math.min(e.clientY + 16, window.innerHeight - 250) + 'px';
      // The hover map is a tile of the SAME sheet the cells view is
      // showing, at this alpha and in this mode: no second copy of the
      // picture, and it cannot fall out of step with the slider.
      tip.querySelector('.hm').style.backgroundPosition =
        slot === undefined ? '' : pos(slot);
      tip.querySelector('pre').textContent =
        'cell ' + c + (slot === undefined ? '  (not drawn)' : '')
        + '\\nresponse   ' + s.raw[i].toFixed(5)
        + '\\nits peak   ' + s.peak[i].toFixed(5)
        + '\\nshare      ' + s.share[i].toFixed(3)
        + '\\nclip here  ' + (al * s.peak[i]).toFixed(5)
        + '\\n           ' + (s.share[i] >= al ? 'ON' : 'off');
    };
    r.onmouseleave = () => { tip.style.display = 'none'; };
  });
}

function draw() {
  document.getElementById('av').textContent = D.alphas[ai].toFixed(2);
  document.getElementById('hd').textContent = D.arena + '  ·  ' + D.n_cells
    + ' cells';
  sheet();
  if (view === 'c') drawCover();
  if (view === 'p') drawPath();
  document.getElementById('ft').textContent =
    view === 'g' ? 'Each tile is one cell. The ellipse is refitted to what '
      + 'the clip at this alpha leaves, in both modes.'
    : view === 'c' ? 'Counted over the sampled floor; the wall margin and '
      + 'the obstacles are excluded rather than counted as dead.'
    : 'Hover a bar for that cell\\u2019s own map at this alpha.';
}

document.querySelectorAll('.tab').forEach(b => {
  b.onclick = () => {
    view = b.dataset.v;
    document.querySelectorAll('.tab').forEach(x =>
      x.className = 'tab' + (x === b ? ' on' : ''));
    document.querySelectorAll('.view').forEach(v =>
      v.className = 'view' + (v.id === view ? ' on' : ''));
    document.getElementById('gonly').style.display =
      view === 'g' ? '' : 'none';
    document.getElementById('ponly').style.display =
      view === 'p' ? '' : 'none';
    draw();
  };
});
const sl = document.getElementById('a');
sl.max = String(D.alphas.length - 1); sl.value = String(ai);
sl.oninput = e => { ai = +e.target.value; draw(); };
document.getElementById('mode').onchange = e => { mode = e.target.value; draw(); };
document.getElementById('zoom').oninput = e =>
  document.documentElement.style.setProperty('--tile', e.target.value + 'px');
const rs = document.getElementById('route');
rs.innerHTML = D.paths.routes.map((r, i) =>
  '<option value="' + i + '">' + r.name + '</option>').join('');
rs.onchange = e => { ri = +e.target.value; wi = 0; draw(); };
document.getElementById('w').oninput = e => { wi = +e.target.value; draw(); };
document.getElementById('demo').textContent = D.demo
  ? 'DEMO — collection lattice, not the held-out sampling; path view is the '
    + 'probe\\u2019s greedy trajectories'
  : '';
function deckNav(d) {
  if (window.parent !== window) window.parent.postMessage({deck:'nav',dir:d}, '*');
}
document.onkeydown = e => {
  if (e.key === 'PageDown') { deckNav(1); e.preventDefault(); return; }
  if (e.key === 'PageUp') { deckNav(-1); e.preventDefault(); return; }
  if (e.target && e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowRight' && ai < D.alphas.length - 1) { ai++; sl.value = ai; draw(); }
  else if (e.key === 'ArrowLeft' && ai > 0) { ai--; sl.value = ai; draw(); }
};
window.onresize = () => { if (view === 'p') draw(); };
buildGrid(); draw();
</script>
"""


if __name__ == '__main__':
    raise SystemExit(main())
