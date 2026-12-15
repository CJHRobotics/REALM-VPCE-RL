#!/usr/bin/env python3
"""The alpha sweep as one page: a slider, and the same cell under every cut.

`alpha_sweep.py` runs on the cluster and leaves one sprite per alpha plus a
facts json. This builds the page from them and runs anywhere, so the sprites
are the only thing to copy.

    scp -r 'gaivi:REALM-VPCE-RL/analysis/figures/alpha_sweep/*' \\
           analysis/figures/alpha_sweep/
    python analysis/alpha_viewer.py \\
        --facts analysis/figures/alpha_sweep/<name>_alpha_facts.json

Several libraries on one page, compared under the same slider:

    python analysis/alpha_viewer.py --facts a/..._alpha_facts.json \\
                                    --facts b/..._alpha_facts.json

The page reads the sprites by relative path, so it has to sit at or above
them; it is written beside the first facts file by default. --embed folds
them in instead, for one file.

The slider is the point. A column of ten static figures says what each alpha
does; moving one slider over the same cell says which alpha is the one to
take, because the eye picks up the frame where the mask stops being the
field and starts being speckle.

Sorting is the second half of that. At a thousand cells the question is
which ones go first, and spread, the factor by which a cell's total response
exceeds what its ellipse would carry, puts the worst of them at the front.
"""

import argparse
import base64
import json
import os

TEMPLATE = """<!DOCTYPE html>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
 :root { --tile: 130px; --sheet: none; --sheetsize: auto; }
 body { margin:0; background:#111; color:#ddd;
        font:13px/1.45 ui-sans-serif,system-ui,sans-serif; }
 header { position:sticky; top:0; z-index:5; background:#191919;
          border-bottom:1px solid #333; padding:10px 14px;
          display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
 header b { font-weight:600; color:#fff; }
 label { color:#9a9a9a; }
 select,input { background:#222; color:#ddd; border:1px solid #3a3a3a;
                border-radius:4px; padding:3px 6px; font:inherit; }
 input[type=range] { padding:0; vertical-align:middle; }
 #a { width:230px; }
 #aval { color:#00e5ff; font-weight:600; font-variant-numeric:tabular-nums; }
 #env { color:#9a9a9a; }
 #env em { color:#ddd; font-style:normal; font-variant-numeric:tabular-nums; }
 #grid { display:grid; gap:6px; padding:12px;
         grid-template-columns:repeat(auto-fill,minmax(var(--tile),1fr)); }
 .t { cursor:pointer; border-radius:3px; overflow:hidden; background:#000;
      border:1px solid #2a2a2a; }
 .t:hover { border-color:#00e5ff; }
 /* The sheet is a variable so changing alpha is one style write, not one
    per tile. At 1793 tiles the per-tile version stalled the slider. */
 .t .im { width:100%; aspect-ratio:1; background-repeat:no-repeat;
          background-image:var(--sheet); background-size:var(--sheetsize); }
 .t .n { text-align:center; font-size:11px; padding:1px 0 2px; color:#9a9a9a; }
 #over { position:fixed; inset:0; background:rgba(0,0,0,.93); display:none;
         flex-direction:column; align-items:center; justify-content:center;
         z-index:10; }
 #over.on { display:flex; }
 #big { width:min(70vh,70vw,720px); aspect-ratio:1; background-repeat:no-repeat;
        background-image:var(--sheet); background-size:var(--sheetsize); }
 #cap { margin-top:10px; text-align:center; }
 #cap .h { font-size:19px; color:#fff; }
 #cap .s { color:#9a9a9a; margin-top:3px; }
 #cap .d { color:#00e5ff; margin-top:3px; font-variant-numeric:tabular-nums; }
 .btn { background:#242424; color:#ddd; border:1px solid #3a3a3a;
        border-radius:5px; padding:6px 13px; cursor:pointer; font:inherit; }
 .btn:hover { border-color:#00e5ff; }
 #nav { margin-top:12px; display:flex; gap:10px; align-items:center; }
 #hint { color:#6a6a6a; font-size:12px; }
</style>
<header>
  <b id="head"></b>
  __PICKER__
  <span><label>sort</label>
    <select id="sort">
      <option value="cell">cell number</option>
      <option value="a_eff">effective area, largest first</option>
      <option value="spread">spread vs its ellipse</option>
      <option value="a_env">ellipse area, largest first</option>
      <option value="area">area kept at this &alpha;</option>
      <option value="keep">response kept at this &alpha;</option>
    </select></span>
  <span><label>&alpha;</label> <input id="a" type="range" min="0" max="0"
        step="1" value="0"> <span id="aval"></span></span>
  <span><label>size</label>
        <input id="zoom" type="range" min="80" max="320" value="130"></span>
  <span id="env"></span>
  <span id="hint">&larr; &rarr; move &alpha;</span>
</header>
<div id="grid"></div>
<div id="over">
  <div id="big"></div>
  <div id="cap"><div class="h"></div><div class="s"></div><div class="d"></div></div>
  <div id="nav">
    <button class="btn" id="prev">&#8593; previous cell</button>
    <button class="btn" id="close">close</button>
    <button class="btn" id="next">next cell &#8595;</button>
  </div>
</div>
<script>
const LIBS = __LIBS__;
const root = document.documentElement;
const grid = document.getElementById('grid');
const over = document.getElementById('over');
// `view` holds SPRITE SLOTS in display order. A cell's slot never moves,
// whatever the sort is, so sorting reorders the tiles and not the sheet.
let L = LIBS[0], ai = 0, view = [], cur = 0, open_on = false;

// Percentage background-position puts slot k at k/(n-1) of the travel, not
// at k/n. Getting that wrong shifts every tile but the first and the last,
// which looks like a rendering bug rather than an arithmetic one.
function place(el, slot) {
  const r = Math.floor(slot / L.cols), c = slot % L.cols;
  el.style.backgroundPosition =
    (L.cols > 1 ? (c * 100 / (L.cols - 1)) : 0) + '% ' +
    (L.rows > 1 ? (r * 100 / (L.rows - 1)) : 0) + '%';
}
function url(i) { return 'url("' + L.dir + L.frames[i].sprite + '")'; }

// NEIGHBOURS ONLY, not the whole sweep. At 1793 cells a sheet is about
// 5000 px square, which is ~100 MB once the browser decodes it, and holding
// ten of those is more than a tab should be asked for. Two either side
// covers a slider drag and lets the rest go.
const warmed = new Set();
function warm() {
  for (let d = -2; d <= 2; d++) {
    const i = ai + d;
    if (i < 0 || i >= L.frames.length) continue;
    const u = L.dir + L.frames[i].sprite;
    if (warmed.has(u)) continue;
    warmed.add(u);
    const im = new Image(); im.src = u;
  }
}
function stats(slot) {
  const f = L.cells[slot];
  return ['scale ' + f.scale, f.lobes > 1 ? f.lobes + ' lobes' : '1 lobe',
          'ellipse ' + f.a_env + ' m2', 'effective ' + f.a_eff + ' m2',
          'spread x' + f.spread].join('  \\u00b7  ');
}
function dyn(slot) {
  const c = L.frames[ai].cells[slot];
  return ['area ' + c.area.toFixed(2) + ' m2',
          (100 * c.keep).toFixed(0) + '% of its response kept',
          'largest region ' + (100 * c.cc).toFixed(0) + '%',
          c.nc + (c.nc === 1 ? ' region' : ' regions')].join('  \\u00b7  ');
}
// The last two keys live on the frame, not the cell, so they re-sort as the
// slider moves. That is the point of them: they answer which cells go first.
function keyed(slot, k) {
  if (k === 'cell') return L.cells[slot].cell;
  if (k === 'area' || k === 'keep') return L.frames[ai].cells[slot][k];
  const v = L.cells[slot][k];
  return (v === undefined || v === null) ? -1 : v;
}
function dynamic() {
  const k = document.getElementById('sort').value;
  return k === 'area' || k === 'keep';
}
function build() {
  const k = document.getElementById('sort').value;
  view = L.cells.map((f, i) => i);
  view.sort(k === 'cell' ? (x, y) => keyed(x, k) - keyed(y, k)
                         : (x, y) => keyed(y, k) - keyed(x, k));
  grid.replaceChildren(...view.map((slot, j) => {
    const d = document.createElement('div');
    d.className = 't';
    d.innerHTML = '<div class="im"></div><div class="n">' +
                  L.cells[slot].cell + '</div>';
    place(d.firstChild, slot);
    d.onclick = () => open_(j);
    return d;
  }));
  paint();
}
function paint() {
  const fr = L.frames[ai], e = fr.env;
  root.style.setProperty('--sheet', url(ai));
  root.style.setProperty('--sheetsize',
                         (L.cols * 100) + '% ' + (L.rows * 100) + '%');
  document.getElementById('aval').textContent = fr.alpha.toFixed(2);
  document.getElementById('a').value = ai;
  document.getElementById('head').textContent =
    L.arena + ': ' + L.cells.length + ' of ' + L.n_cells + ' cells';
  document.getElementById('env').innerHTML =
    'over all ' + L.n_cells + ' cells: <em>' + e.cover_med +
    '</em> cover a point, <em>' + (100 * e.dead).toFixed(1) +
    '%</em> of the floor has none, median field <em>' +
    e.area_med.toFixed(2) + '</em> m2';
  warm();
  if (open_on) show();
}
function show() {
  const slot = view[cur];
  place(document.getElementById('big'), slot);
  document.querySelector('#cap .h').textContent =
    'cell ' + L.cells[slot].cell + '   \\u03b1 = ' +
    L.frames[ai].alpha.toFixed(2) + '   (' + (cur + 1) + ' of ' + view.length + ')';
  document.querySelector('#cap .s').textContent = stats(slot);
  document.querySelector('#cap .d').textContent = dyn(slot);
}
function open_(j) {
  if (!view.length) return;
  cur = (j + view.length) % view.length;
  open_on = true; over.classList.add('on'); show();
}
const shut = () => { open_on = false; over.classList.remove('on'); };
// Rebuild holding the CELL being looked at, not its place in the list. A
// dynamic sort reorders under the slider, and following the index instead
// would walk the expanded view onto a different cell every step.
function rebuild() {
  const slot = view.length ? view[cur] : 0;
  build();
  cur = Math.max(0, view.indexOf(slot));
  if (open_on) show();
}
function step(d) {
  ai = Math.min(L.frames.length - 1, Math.max(0, ai + d));
  if (dynamic()) rebuild(); else paint();
}

document.getElementById('a').oninput = e => { ai = +e.target.value; step(0); };
document.getElementById('sort').onchange = rebuild;
document.getElementById('zoom').oninput = e =>
  root.style.setProperty('--tile', e.target.value + 'px');
document.getElementById('next').onclick = e => { e.stopPropagation(); open_(cur + 1); };
document.getElementById('prev').onclick = e => { e.stopPropagation(); open_(cur - 1); };
document.getElementById('close').onclick = e => { e.stopPropagation(); shut(); };
over.onclick = e => { if (e.target === over) shut(); };

// SLIDE KEYS WHEN THIS PAGE IS EMBEDDED. An iframe holds keyboard focus, so
// a deck around it never sees the keypress. The arrows belong to the slider
// here and are not forwarded; PageUp/PageDown are, because that is what a
// presenter remote sends.
function deckNav(d) {
  if (window.parent !== window) window.parent.postMessage({deck: 'nav', dir: d}, '*');
}
document.onkeydown = e => {
  if (e.key === 'PageDown') { deckNav(1); e.preventDefault(); return; }
  if (e.key === 'PageUp') { deckNav(-1); e.preventDefault(); return; }
  // A focused range input moves itself on the arrows and fires `oninput`,
  // which already steps alpha. Handling the key here as well moved it twice
  // per press, so a slider the user had clicked ran at double speed.
  if (e.target && e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowRight') { step(1); e.preventDefault(); }
  else if (e.key === 'ArrowLeft') { step(-1); e.preventDefault(); }
  else if (e.key === 'ArrowDown' && open_on) { open_(cur + 1); e.preventDefault(); }
  else if (e.key === 'ArrowUp' && open_on) { open_(cur - 1); e.preventDefault(); }
  else if (e.key === 'Escape') shut();
};
const pick = document.getElementById('lib');
if (pick) pick.onchange = e => {
  L = LIBS[+e.target.value];
  ai = Math.min(ai, L.frames.length - 1);
  document.getElementById('a').max = String(L.frames.length - 1);
  cur = 0; build();
};
document.getElementById('a').max = String(L.frames.length - 1);
build();
</script>
"""


def load(path, out_dir, embed=False):
    """One library's facts, with the sprites pointed at or folded in.

    `embed` writes the PNGs into the page as data URLs. That is the whole
    sweep in one file, which is what an embedded viewer in a deck needs and
    what a browser that refuses a relative path beside a local page needs,
    at the cost of a third more bytes and all of them resident. At the full
    library that is hundreds of megabytes in one page, so it is off by
    default and worth a thought before it is turned on.
    """
    with open(path) as fh:
        f = json.load(fh)
    here = os.path.dirname(os.path.abspath(path))
    missing = [fr['sprite'] for fr in f['frames']
               if not os.path.exists(os.path.join(here, fr['sprite']))]
    if missing:
        raise SystemExit(
            f'{path} names {len(missing)} sprite(s) that are not beside it, '
            f'first {missing[0]}.\n  Copy the whole alpha_sweep directory, '
            f'not just the json.')
    if embed:
        f['dir'] = ''
        for fr in f['frames']:
            with open(os.path.join(here, fr['sprite']), 'rb') as fh:
                fr['sprite'] = ('data:image/png;base64,'
                                + base64.b64encode(fh.read()).decode('ascii'))
        return f
    d = os.path.relpath(here, out_dir)
    f['dir'] = '' if d == '.' else d.replace(os.sep, '/') + '/'
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--facts', action='append', required=True,
                    help='a *_alpha_facts.json; repeat for several libraries')
    ap.add_argument('--out', default=None,
                    help='default: alpha_sweep.html beside the first facts file')
    ap.add_argument('--embed', action='store_true',
                    help='fold the sprites into the page as data URLs, for '
                         'one self-contained file')
    args = ap.parse_args()

    out = args.out or os.path.join(
        os.path.dirname(os.path.abspath(args.facts[0])), 'alpha_sweep.html')
    out_dir = os.path.dirname(os.path.abspath(out))
    libs = [load(p, out_dir, embed=args.embed) for p in args.facts]

    picker = ''
    if len(libs) > 1:
        opts = ''.join(f'<option value="{i}">{l["arena"]}</option>'
                       for i, l in enumerate(libs))
        picker = f'<span><label>library</label> <select id="lib">{opts}</select></span>'
    title = (libs[0]['arena'] if len(libs) == 1
             else ' + '.join(l['arena'] for l in libs)) + ' alpha sweep'

    with open(out, 'w') as fh:
        fh.write(TEMPLATE
                 .replace('__TITLE__', title)
                 .replace('__PICKER__', picker)
                 .replace('__LIBS__',
                          json.dumps(libs, separators=(',', ':'))))
    a = [fr['alpha'] for fr in libs[0]['frames']]
    print(f'{len(libs)} librar(y/ies), {len(libs[0]["cells"])} cells, '
          f'alpha {a[0]:.2f} to {a[-1]:.2f} in {len(a)} steps')
    print(f'  -> {out}  ({os.path.getsize(out)/1e6:.1f} MB'
          + (', sprites embedded)' if args.embed else ', sprites alongside)'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
