"""Step through the per-state figures in a browser, one page per run.

Run after `mask_state_figure.py --all`, which writes

    data/vpce/mask_probe/<run>/frames/s<start>/<step>.png

REPLACES mask_video.py. The mp4s were a worse answer to the same
question. A video cannot be paused on the frame you want to talk about
without fumbling a scrubber, cannot be stepped one state at a time, says
nothing about which start you are watching once it is playing, and costs
an encode and 8 MB a run on top of the frames that already exist. This
writes one HTML page that reads those frames directly: no encode, no
duplicate pixels, and it embeds in a slide deck as an iframe.

    python analysis/mask_frames_viewer.py --run circ_lm10_r10_o10_tex_ppo_s0_vgl

The page opens on the final paths, one card per start in a single row,
each cropped from panel A of that start's LAST frame, which is where the
whole walked trajectory is drawn. Click one to step through that start's
states; arrows or the buttons move a state at a time, space plays at one
state a second, Esc comes back to the paths.

SEVERAL RUNS ON ONE PAGE. Pass more than one --run and each becomes its
own labeled row, which is how two arenas are compared side by side in a
slide:

    python analysis/mask_frames_viewer.py \\
        --run circ_lm10_r10_o10_ppo_s0_vgl \\
        --run circ_lm10_r10_o10_tex_ppo_s0_vgl

With one run the page is written beside its frames. With several there is
no such place, so it goes to data/vpce/mask_probe/ above them all and
every frame path is relative to that.

LOCAL, NOT ON THE CLUSTER, for the same reason the encode was: the frames
are what GAIVI is for, and this only indexes files that already exist.

The page is written beside the frames and references them by relative
path, so the directory moves as a unit.
"""

import argparse
import glob
import html
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

THUMB_W = 520


def panel_a_box(size):
    """Where panel A sits in a state figure, as (l, t, r, b).

    Measured by proportion rather than hard-coded pixels: the renderer
    uses a fixed figsize, but a future change to it should shift this
    crop rather than silently cut the panel in half. On the 1815x836
    figures these fractions put the box at (46, 288, 525, 836), which is
    what reading the column gaps off a real frame gives.
    """
    w, h = size
    return (int(0.025 * w), int(0.345 * h), int(0.289 * w), h)


def make_thumb(last_frame, out, width=THUMB_W):
    """Crop panel A out of a frame and save it, or copy if PIL is absent."""
    try:
        from PIL import Image
    except ImportError:
        import shutil
        shutil.copyfile(last_frame, out)
        return False
    with Image.open(last_frame) as im:
        crop = im.crop(panel_a_box(im.size))
        scale = width / crop.width
        crop = crop.resize((width, int(crop.height * scale)),
                           Image.LANCZOS)
        crop.save(out)
    return True


def collect(probe):
    """Every start that has rendered frames, in order, with its files."""
    out = []
    for d in sorted(glob.glob(f'{probe}/frames/s*'),
                    key=lambda p: int(re.sub(r'\D', '', os.path.basename(p))
                                      or 0)):
        frames = sorted(glob.glob(f'{d}/*.png'))
        if frames:
            out.append((int(re.sub(r'\D', '', os.path.basename(d)) or 0), d,
                        frames))
    return out


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{title}</title>
<style>
 :root {{ --ink:#1b1b1f; --dim:#5c6066; --rule:#d7d9de; --accent:#2171b5; }}
 * {{ box-sizing:border-box; }}
 html, body {{ height:100%; }}
 body {{ margin:0; font:15px -apple-system,"Helvetica Neue",Arial,sans-serif;
        color:var(--ink); background:#fff; display:flex;
        flex-direction:column; overflow:hidden; }}
 /* The paths view divides the viewport between its rows rather than
    stacking fixed-width thumbnails, so two runs fit without scrolling
    however short the frame is. Everything in the chain needs min-height:0
    or the images refuse to shrink below their intrinsic size. */
 #paths {{ flex:1; min-height:0; display:flex; flex-direction:column;
          gap:8px; padding:10px 14px; }}
 #paths.off {{ display:none; }}
 .block {{ flex:1; min-height:0; display:flex; flex-direction:column; }}
 .runlabel {{ font-size:12px; font-weight:600; color:var(--dim);
             margin:0 0 4px; }}
 .row {{ flex:1; min-height:0; display:grid;
        grid-template-columns:repeat(4,1fr); gap:10px; }}
 .card {{ border:1px solid var(--rule); border-radius:7px; padding:5px;
         cursor:pointer; background:#fff; text-align:center;
         display:flex; flex-direction:column; min-height:0; }}
 .card:hover {{ border-color:var(--accent);
               box-shadow:0 2px 10px rgba(33,113,181,.18); }}
 .card img {{ flex:1; min-height:0; max-width:100%; object-fit:contain; }}
 .cap {{ font-size:12px; color:var(--dim); margin-top:3px; }}
 .cap b {{ color:var(--ink); }}
 #player {{ display:none; flex:1; min-height:0; padding:8px 14px 10px; }}
 #player.on {{ display:flex; flex-direction:column; }}
 #shot {{ flex:1; min-height:0; object-fit:contain; width:100%;
         border:1px solid var(--rule); }}
 .bar {{ display:flex; align-items:center; gap:10px; margin:9px 0 0;
        flex-wrap:wrap; }}
 button {{ font:inherit; font-size:13.5px; padding:5px 13px; cursor:pointer;
          border:1px solid var(--rule); background:#f3f4f6;
          border-radius:5px; }}
 button:hover {{ border-color:var(--accent); }}
 #scrub {{ flex:1; min-width:160px; }}
 #where {{ font-variant-numeric:tabular-nums; font-size:13.5px;
          color:var(--dim); min-width:112px; }}
 .hint {{ font-size:12px; color:var(--dim); margin:5px 0 0; }}
</style></head><body>
<div id="paths">{cards}</div>

<div id="player">
  <img id="shot" alt="state">
  <div class="bar">
    <button id="back">&larr; all paths</button>
    <button id="prev">&lsaquo; prev</button>
    <button id="play">play</button>
    <button id="next">next &rsaquo;</button>
    <input id="scrub" type="range" min="0" value="0">
    <span id="where"></span>
  </div>
  <div class="hint">Arrows step a state &middot; space plays at one state a
     second &middot; Esc returns to the paths.</div>
</div>

<script>
var RUN = {runs};
var si = 0, fi = 0, timer = null;
var paths = document.getElementById('paths');
var player = document.getElementById('player');
var shot = document.getElementById('shot');
var scrub = document.getElementById('scrub');
var where = document.getElementById('where');

function draw() {{
  var s = RUN[si];
  shot.src = s.frames[fi];
  scrub.max = s.frames.length - 1;
  scrub.value = fi;
  where.textContent = (s.run ? s.run + '  ·  ' : '') + 'start ' +
                      s.start + '  ·  ' + (fi + 1) + ' / ' +
                      s.frames.length;
}}

// Pull the rest of the start into cache once one is opened, so stepping
// does not flash white on a frame the browser has not fetched yet.
function warm(s) {{
  s.frames.forEach(function (f) {{ var i = new Image(); i.src = f; }});
}}

function open_(k) {{
  si = k; fi = 0;
  paths.classList.add('off');
  player.classList.add('on');
  warm(RUN[si]);
  draw();
}}

function close_() {{
  stop();
  player.classList.remove('on');
  paths.classList.remove('off');
}}

function step(d) {{
  var n = RUN[si].frames.length;
  fi = (fi + d + n) % n;
  draw();
}}

function stop() {{
  if (timer) {{ clearInterval(timer); timer = null;
                document.getElementById('play').textContent = 'play'; }}
}}

function toggle() {{
  if (timer) {{ stop(); return; }}
  document.getElementById('play').textContent = 'pause';
  timer = setInterval(function () {{
    if (fi === RUN[si].frames.length - 1) {{ stop(); return; }}
    step(1);
  }}, 1000);
}}

document.querySelectorAll('.card').forEach(function (c) {{
  c.addEventListener('click', function () {{ open_(+c.dataset.k); }});
}});
document.getElementById('back').addEventListener('click', close_);
document.getElementById('prev').addEventListener('click',
  function () {{ stop(); step(-1); }});
document.getElementById('next').addEventListener('click',
  function () {{ stop(); step(1); }});
document.getElementById('play').addEventListener('click', toggle);
scrub.addEventListener('input', function () {{
  stop(); fi = +scrub.value; draw();
}});


// SLIDE KEYS WHEN THIS PAGE IS EMBEDDED. An iframe holds keyboard focus,
// so a deck around it never sees the keypress and cannot advance. Forward
// the keys this view is not itself using. PageUp/PageDown always, because
// that is what a presenter remote sends; the arrows only when nothing
// inside is listening for them.
function deckNav(d) {{
  if (window.parent !== window) {{
    window.parent.postMessage({{deck: 'nav', dir: d}}, '*');
  }}
}}

document.addEventListener('keydown', function (e) {{
  if (e.key === 'PageDown') {{ deckNav(1); e.preventDefault(); return; }}
  if (e.key === 'PageUp') {{ deckNav(-1); e.preventDefault(); return; }}
  if (!player.classList.contains('on')) {{
    // On the paths grid nothing here wants the arrows.
    if (e.key === 'ArrowRight' || e.key === ' ') {{
      deckNav(1); e.preventDefault();
    }} else if (e.key === 'ArrowLeft') {{
      deckNav(-1); e.preventDefault();
    }}
    return;
  }}
  if (e.key === 'ArrowRight') {{ stop(); step(1); e.preventDefault(); }}
  else if (e.key === 'ArrowLeft') {{ stop(); step(-1); e.preventDefault(); }}
  else if (e.key === ' ') {{ toggle(); e.preventDefault(); }}
  else if (e.key === 'Escape') {{ close_(); }}
}});
</script>
</body></html>
"""

CARD = ('<div class="card" data-k="{k}"><img src="{thumb}" '
        'alt="start {s}"><div class="cap"><b>start {s}</b> &middot; '
        '{n} states</div></div>')


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, action='append',
                    metavar='TAG',
                    help='mask_probe run tag; repeat for one page per '
                         'several runs, each as its own row')
    ap.add_argument('--starts', default=None,
                    help='comma-separated subset; default every start found')
    ap.add_argument('--thumb-width', type=int, default=THUMB_W)
    ap.add_argument('--out', default=None,
                    help='default: <probe>/mask_frames.html, beside the '
                         'frames it points at')
    args = ap.parse_args()

    root = f'{REPO}/data/vpce/mask_probe'
    want = ({int(s) for s in args.starts.split(',')} if args.starts else None)

    found = []
    for tag in args.run:
        probe = f'{root}/{tag}'
        starts = collect(probe)
        if not starts:
            raise SystemExit(
                f'no frames under {probe}/frames/\n'
                f'  Render them first:\n'
                f'    python analysis/mask_state_figure.py --run {tag} --all')
        if want is not None:
            starts = [t for t in starts if t[0] in want]
            if not starts:
                raise SystemExit(f'no frames for starts {sorted(want)} '
                                 f'in {tag}')
        found.append((tag, probe, starts))

    multi = len(found) > 1
    # One run has an obvious home, beside its own frames. Several do not,
    # so the page goes above them and every path is relative to that.
    out = args.out or (f'{root}/mask_frames.html' if multi
                       else f'{found[0][1]}/mask_frames.html')
    base = os.path.dirname(os.path.abspath(out))

    blocks, runs, cropped, k = [], [], True, 0
    for tag, probe, starts in found:
        cards = []
        for st_, d, frames in starts:
            thumb = f'{probe}/frames/thumb_s{st_}.png'
            cropped &= make_thumb(frames[-1], thumb, args.thumb_width)
            cards.append(CARD.format(k=k, s=st_, n=len(frames),
                                     thumb=os.path.relpath(thumb, base)))
            runs.append({'start': st_, 'run': tag if multi else '',
                         'frames': [os.path.relpath(f, base)
                                    for f in frames]})
            k += 1
        # The row label is the only thing telling two runs apart now
        # that the page carries no title, so it stays when there are two
        # and goes when there is one.
        label = (f'<div class="runlabel">{html.escape(tag)}</div>'
                 if multi else '')
        blocks.append(f'<div class="block">{label}'
                      f'<div class="row">{"".join(cards)}</div></div>')

    total = sum(len(f) for _, _, ss in found for _, _, f in ss)
    title = ' + '.join(t for t, _, _ in found)
    if not cropped:
        print('  Pillow missing: thumbnails are whole frames, not just '
              'panel A')

    # title reaches the browser tab only. The page itself shows no heading
    # and no summary: embedded in a slide they are repeated furniture, and
    # the height they take is height the thumbnails do not get.
    with open(out, 'w') as fh:
        fh.write(PAGE.format(title=html.escape(title),
                             cards='\n'.join(blocks),
                             runs=json.dumps(runs)))

    for tag, _, starts in found:
        print(f'{tag}: {len(starts)} starts, '
              f'{sum(len(f) for _, _, f in starts)} states')
        for st_, _, frames in starts:
            print(f'  s{st_}: {len(frames)} frames')
    print(f'  -> {out}')
    print(f'     open it, or embed it in a slide with '
          f'<iframe src="mask_frames.html">')
    return 0


if __name__ == '__main__':
    sys.exit(main())
