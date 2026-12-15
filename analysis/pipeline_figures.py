"""Stage pictures for the pipeline slides, from real recorded data.

Three of the seven pipeline stages have no artefact anywhere in the
repository, because nothing downstream needs one: the panorama as a
thing in itself, the descriptor it turns into, and the population vector
that descriptor scores into. Those are the three this writes. The other
four stages already have figures (the fitted field sheet, the learning
curve, a state figure's importance panel, a metric plot) and the deck
points at those rather than redrawing them.

    python analysis/pipeline_figures.py --run circ_lm10_r10_o10_tex_ppo_s0_vgl

NOTHING HERE IS A SCHEMATIC. The panorama is the recorded strip for one
state, the descriptor is that strip's first view put through the
project's own cv2 extractor, and the population vector is the row of
observations.npz for the same state. A drawn-from-memory diagram of a
pipeline is the easiest figure in the world to get subtly wrong, and the
data is right here.

Writes to analysis/figures/slides/pipe_*.png.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import matplotlib                                            # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                              # noqa: E402

from realm_tools.image_lib.image_feature_lib import (        # noqa: E402
    extract_feature_dict)

BEARING = ['E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE']
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 13,
                     'axes.labelsize': 11, 'xtick.labelsize': 10,
                     'ytick.labelsize': 10})


def pano_tiles(probe, start, step):
    """The eight recorded views for one state, in heading order."""
    hits = sorted(glob.glob(f'{probe}/pano/{start}_{step:04d}*.jpg'))
    if hits:
        return hits
    # The probe names them <start>_<nnnn>.jpg, one strip per state; fall
    # back to the n-th strip of that start if the step does not line up.
    allp = sorted(glob.glob(f'{probe}/pano/{start}_*.jpg'))
    return allp[step - 1:step] if len(allp) >= step else allp[:1]


def strip_from_jpg(path):
    """Split one recorded panorama strip into its eight views."""
    import cv2
    im = cv2.imread(path)
    if im is None:
        raise SystemExit(f'could not read {path}')
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    w = im.shape[1] // 8
    return [im[:, i * w:(i + 1) * w] for i in range(8)]


def hog_picture(view, cell=8, nbins=9, scale=6):
    """The oriented-gradient cells behind the HOG vector, as an image.

    cv2's HOGDescriptor returns 3780 numbers and no way to look at them,
    and a line plot of 3780 numbers tells you nothing about the view it
    came from. This recomputes the per-cell orientation histogram with
    the SAME geometry the descriptor uses -- the 64x128 window, 8x8
    cells, 9 unsigned orientation bins -- and draws each cell's
    histogram as nine strokes, brightness by weight.

    It is the descriptor's cell layer, not the descriptor: the real thing
    goes on to normalize over 16x16 blocks, which is a rescaling and has
    no picture. Everything about which edges the view contributes is
    already here.
    """
    import cv2
    g = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (64, 128))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = np.mod(ang, 180.0)

    h, w = g.shape
    ny, nx = h // cell, w // cell
    hist = np.zeros((ny, nx, nbins), dtype=np.float32)
    binw = 180.0 / nbins
    idx = np.minimum((ang / binw).astype(int), nbins - 1)
    for by in range(ny):
        for bx in range(nx):
            m = mag[by * cell:(by + 1) * cell, bx * cell:(bx + 1) * cell]
            b = idx[by * cell:(by + 1) * cell, bx * cell:(bx + 1) * cell]
            for k in range(nbins):
                hist[by, bx, k] = m[b == k].sum()

    # Normalize on a high percentile and pull up with a square root.
    # These are synthetic views: a wall edge or two carries almost all
    # the gradient, so dividing by the max leaves every other cell at a
    # couple of percent and the picture renders black.
    nz = hist[hist > 0]
    peak = float(np.percentile(nz, 98)) if nz.size else 1.0
    peak = peak or 1.0
    canvas = np.zeros((h * scale, w * scale), dtype=np.float32)
    half = cell * scale / 2.0
    thick = max(1, scale // 4)
    for by in range(ny):
        for bx in range(nx):
            cy = by * cell * scale + half
            cx = bx * cell * scale + half
            for k in range(nbins):
                v = min(1.0, (hist[by, bx, k] / peak) ** 0.5)
                if v < 0.06:
                    continue
                # A gradient at angle t is an edge at t + 90.
                t = np.deg2rad(k * binw + binw / 2.0 + 90.0)
                dx, dy = np.cos(t) * half * 0.9, np.sin(t) * half * 0.9
                cv2.line(canvas,
                         (int(cx - dx), int(cy - dy)),
                         (int(cx + dx), int(cy + dy)),
                         float(v), thick, cv2.LINE_AA)
    return np.clip(canvas, 0, 1)


def hist_picture(view, w=320, h=200):
    """One view's color histogram, rasterized so it can join the stack.

    The other two stages show eight of something; a single line plot
    here would say the histogram is computed once. Drawing each to a
    small image costs eight throwaway figures and makes all three
    panels read the same way.
    """
    col = extract_feature_dict(view, use_hog=False,
                               use_spatial=False)['color_hist']
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0.02, 0.04, 0.96, 0.92])
    ax.plot(col, lw=0.8, color='#b02a2a')
    ax.set_xlim(0, col.size)
    ax.set_ylim(0, max(float(col.max()), 1e-6) * 1.08)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.patch.set_facecolor('white')
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf


def stagger(ax, imgs, dx=0.055, dy=0.055, cmap=None):
    """Draw images as an overlapping stack, first on top.

    One view and one descriptor makes it look like the pipeline handles
    one image. The stack says eight without needing eight full-size
    panels or a sentence under the figure.

    Cards keep the aspect of the images they hold. The first version
    gave every card a square extent on an 'auto' axes, which let the
    axes box decide the shape: the camera views are 224x224 and came
    out as tall rectangles.
    """
    n = len(imgs)
    h0, w0 = imgs[0].shape[:2]
    cw, ch = 1.0, h0 / w0
    ox, oy = dx * cw, dy * ch
    for k in range(n - 1, -1, -1):
        left, bottom = ox * k, oy * (n - 1 - k)
        ax.imshow(imgs[k], cmap=cmap, zorder=k,
                  extent=(left, left + cw, bottom, bottom + ch))
        ax.add_patch(plt.Rectangle((left, bottom), cw, ch, fill=False,
                                   lw=0.8, edgecolor='0.35', zorder=k))
    pad = 0.02
    ax.set_xlim(-pad * cw, ox * (n - 1) + cw + pad * cw)
    ax.set_ylim(-pad * ch, oy * (n - 1) + ch + pad * ch)
    ax.set_aspect('equal')
    ax.axis('off')


def fig_collect(views, out):
    """Stage 1: what one position looks like, eight ways."""
    fig, axes = plt.subplots(1, 8, figsize=(13.0, 2.92))
    for ax, v, b in zip(axes, views, BEARING):
        ax.imshow(v)
        ax.set_title(b, fontsize=11, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle('one position, eight views at fixed world bearings',
                 fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {out}')


def fig_describe(views, out):
    """Stage 2: all eight views, through the project's own extractor."""
    # W first, so it lands on top of every stack. The rest follow it
    # round the compass rather than restarting at E, which keeps the
    # stack in heading order while putting the most legible view in
    # front.
    top = BEARING.index('W')
    views = views[top:] + views[:top]
    feats = extract_feature_dict(views[0], use_spatial=False)
    hog, col = feats['hog'], feats['color_hist']
    pics = [hog_picture(v) for v in views]

    fig = plt.figure(figsize=(13.0, 2.24))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.2, 1.4], wspace=0.18)

    ax = fig.add_subplot(gs[0])
    stagger(ax, views)
    ax.set_title('eight views', fontsize=12)

    ax = fig.add_subplot(gs[1])
    stagger(ax, pics, cmap='gray_r')
    ax.set_title('oriented gradients, 8$\\times$8 cells, 9 bins',
                 fontsize=12)

    ax = fig.add_subplot(gs[2])
    stagger(ax, [hist_picture(v) for v in views])
    ax.set_title(f'color histograms, {col.size} bins per view', fontsize=12)

    fig.suptitle(f'every view becomes {hog.size} HOG + {col.size} color '
                 f'= {hog.size + col.size} numbers; '
                 f'eight concatenate in heading order to '
                 f'{8 * (hog.size + col.size):,}',
                 fontsize=13, y=1.03)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {out}')
    return hog.size + col.size


def fig_observe(obs_row, out, threshold=0.50):
    """Stage 4: the population code the policy is handed."""
    K = obs_row.size
    uniform = 1.0 / K
    active = np.where(obs_row >= threshold * obs_row.max())[0]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(13.0, 1.78),
                                   gridspec_kw={'width_ratios': [2.3, 1.0],
                                                'wspace': 0.2})
    axa.plot(obs_row, lw=0.4, color='#2171b5')
    axa.axhline(uniform, color='0.45', lw=1.0, ls='--')
    # Left, not right: the cells are ordered coarse-last in the bank, so
    # the right-hand end is where the tall spikes are.
    axa.text(K * 0.012, uniform * 2.1, 'uniform, 1/K', ha='left',
             fontsize=10, color='0.35')
    axa.set_xlim(0, K)
    axa.set_xlabel('cell index')
    axa.set_ylabel('normalized activity')
    axa.set_title(f'{K} cells, summing to one', fontsize=12)

    # Sorted by activity, labelled by cell index: the ordering carries
    # how sharply the state is coded, the labels carry which cells did
    # it. Leaving them in index order threw away the first for nothing.
    active = active[np.argsort(-obs_row[active])]
    axb.bar(np.arange(active.size), obs_row[active], color='#2171b5',
            width=0.8)
    axb.axhline(uniform, color='0.45', lw=1.0, ls='--')
    axb.set_xticks(np.arange(active.size))
    axb.set_xticklabels([str(c) for c in active], rotation=90, fontsize=9)
    axb.set_xlabel('cell index')
    axb.set_ylabel('normalized activity')
    axb.set_title(f'{active.size} active cells', fontsize=12)
    axb.tick_params(axis='y', labelsize=9)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {out}   {active.size} active')


def fig_fit(out, maps_dir, stem, per_scale=3, scales=(0, 4)):
    """Stage 3: real cells from the corrected library, fine beside coarse.

    Cropped out of the cell viewer's own sprite, so these are literally
    the panels that viewer shows, from the library the agent trains on.
    The first version of this figure used the crops from the bug slides,
    which come from the library the bug was IN -- the wrong cells to
    illustrate what fitting produces.

    Picks the most CONCENTRATED single-lobe cells of each scale, by the
    ratio of effective area to footprint. Picking by footprint alone
    gave three coarse cells that answer faintly over the whole arena,
    which is the failure mode of the previous library, not an example of
    a wide field. Spacing the picks through the sorted list keeps them
    from being three consecutive indices of the same cluster.
    """
    import json
    import re
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None

    page = f'{maps_dir}/{stem}_cell_field_maps.html'
    sprite = f'{maps_dir}/{stem}_cell_field_maps_sprite.png'
    for f in (page, sprite):
        if not os.path.exists(f):
            raise SystemExit(f'missing {f}\n  Fit the library first, or '
                             f'pass --maps-dir / --maps-stem.')
    with open(page, encoding='utf-8') as fh:
        src = fh.read()
    cols = int(re.search(r'COLS\s*=\s*(\d+)', src).group(1))
    facts = [json.loads(x) for x in
             re.findall(r'\{"cell":\d+,"scale":[^}]*\}', src)]

    sheet = Image.open(sprite)
    tile = sheet.width // cols

    chosen = []
    for sc in scales:
        band = [f for f in facts
                if f['scale'] == sc and f['lobes'] == 1 and f['a_env'] > 0]
        if not band:
            band = [f for f in facts if f['scale'] == sc]
        band.sort(key=lambda f: f['a_eff'] / max(f['a_env'], 1e-9))
        step = max(1, len(band) // (per_scale * 4))
        chosen.extend(band[::step][:per_scale])

    n = len(chosen)
    fig, axes = plt.subplots(1, n, figsize=(2.05 * n, 2.66))
    for ax, f in zip(np.atleast_1d(axes), chosen):
        c = f['cell']
        box = ((c % cols) * tile, (c // cols) * tile,
               (c % cols + 1) * tile, (c // cols + 1) * tile)
        flat = Image.new('RGB', (tile, tile), 'white')
        cut = sheet.crop(box)
        flat.paste(cut, (0, 0), cut if cut.mode == 'RGBA' else None)
        ax.imshow(flat)
        ax.set_title(f'cell {c}\n{f["a_env"]:.2f} m$^2$', fontsize=11,
                     pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle(f'{per_scale} of the finest scale, {per_scale} of the '
                 f'coarsest; the cyan outline is the fitted field',
                 fontsize=12, y=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {out}   cells ' +
          ', '.join(str(f['cell']) for f in chosen))


def ideal_population(n=72, seed=3):
    """A sketch of a population code, not a recorded one.

    The real 1793-cell vector is a forest of spikes: legible as evidence
    in the observe figure on its own slide, illegible as one step of a
    chain shown two inches wide. This draws what that vector MEANS --
    a few cells answering strongly, a shoulder around them, the rest
    near nothing -- at a width a reader can take in. It is labelled as
    idealized on the figure for the same reason.
    """
    rng = np.random.default_rng(seed)
    x = np.arange(n)
    y = np.full(n, 0.06) + rng.uniform(0, 0.05, n)
    for centre, height, width in ((0.58, 1.00, 2.1),
                                  (0.34, 0.62, 2.6),
                                  (0.78, 0.44, 1.8)):
        y += height * np.exp(-0.5 * ((x - centre * n) / width) ** 2)
    return x, y / y.sum()


def fig_active(out, threshold=0.50):
    """What "active" means, on an idealized response.

    The definition is a comparison ACROSS cells at one location: a cell
    is active when it reaches a fraction of whatever the largest response
    in that state happens to be. That is easy to state and easy to
    misread as a firing threshold, so the figure shows the cut moving
    with the peak rather than sitting at a fixed height.

    Idealized, for the same reason as ideal_population: the real vector
    is 1793 spikes and the point here is the rule, not the data.
    """
    ix, iy = ideal_population()
    cut = threshold * iy.max()
    hot = iy >= cut

    fig, (axa, axb) = plt.subplots(2, 1, figsize=(6.6, 4.6), sharex=True,
                                   gridspec_kw={'hspace': 0.28})

    axa.bar(ix, iy, width=1.0, color='#9ec4e4', linewidth=0)
    axa.bar(ix[hot], iy[hot], width=1.0, color='#2171b5', linewidth=0)
    axa.axhline(cut, color='#b02a2a', lw=1.4, ls='--')
    # Inside the axes on the right, where the third bump sits below the
    # cut and leaves room. Outside it, the label ran into the title.
    axa.text(len(ix) * 0.985, cut * 1.12, 'half the largest response',
             ha='right', va='bottom', fontsize=10, color='#b02a2a')
    axa.set_ylabel('activation')
    axa.set_yticks([])
    axa.set_title('one state: every cell answers a little', fontsize=12)

    axb.bar(ix[hot], iy[hot], width=1.0, color='#2171b5', linewidth=0)
    axb.set_xlim(-0.5, len(ix) - 0.5)
    axb.set_ylim(0, iy.max() * 1.08)
    axb.set_yticks([])
    axb.set_xticks([])
    axb.set_xlabel('place cells')
    axb.set_ylabel('activation')
    axb.set_title(f'{int(hot.sum())} of {len(ix)} are active', fontsize=12)

    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {out}   {int(hot.sum())} of {len(ix)} above the cut')


def load_library(maps_dir, stem):
    """The cell viewer's sprite, its column count and its per-cell facts."""
    import json
    import re
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    page = f'{maps_dir}/{stem}_cell_field_maps.html'
    sprite = f'{maps_dir}/{stem}_cell_field_maps_sprite.png'
    for f in (page, sprite):
        if not os.path.exists(f):
            raise SystemExit(f'missing {f}')
    with open(page, encoding='utf-8') as fh:
        src = fh.read()
    cols = int(re.search(r'COLS\s*=\s*(\d+)', src).group(1))
    facts = [json.loads(x) for x in
             re.findall(r'\{"cell":\d+,"scale":[^}]*\}', src)]
    return Image.open(sprite), cols, facts


def fig_cell_strip(out, maps_dir, stem, cells, height=2.0):
    """One row of cells from the corrected library, numbered, nothing else.

    The slide that shows what a correct cell looks like used to crop its
    rows out of the bug diagnostic, which came from the library the bug
    was in. These come from the sprite the cell viewer is built on.
    """
    from PIL import Image
    sheet, cols, _ = load_library(maps_dir, stem)
    tile = sheet.width // cols
    n = len(cells)
    fig, axes = plt.subplots(1, n, figsize=(height * n * 1.02, height))
    for ax, c in zip(np.atleast_1d(axes), cells):
        box = ((c % cols) * tile, (c // cols) * tile,
               (c % cols + 1) * tile, (c // cols + 1) * tile)
        flat = Image.new('RGB', (tile, tile), 'white')
        cut = sheet.crop(box)
        flat.paste(cut, (0, 0), cut if cut.mode == 'RGBA' else None)
        ax.imshow(flat)
        ax.set_title(str(c), fontsize=11, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {out}   cells ' + ', '.join(str(c) for c in cells))


def pick_cells(maps_dir, stem, scale, n=6, spread=4):
    """The most concentrated single-lobe cells of one scale."""
    _, _, facts = load_library(maps_dir, stem)
    band = [f for f in facts
            if f['scale'] == scale and f['lobes'] == 1 and f['a_env'] > 0]
    band.sort(key=lambda f: f['a_eff'] / max(f['a_env'], 1e-9))
    step = max(1, len(band) // (n * spread))
    return [f['cell'] for f in band[::step][:n]]


def fig_policy(views, obs_row, run, root, xy, out):
    """Stage 5, end to end: what goes in, and what the robot then does.

    The whole chain on one line: eight views, a descriptor, the
    population code, both trunks, the action distribution, and the move
    drawn on the arena at the position the observation was recorded at.

    Layer sizes come off the loaded network and the probabilities are a
    real forward pass. Only the population panel is idealized, and says
    so: see ideal_population.
    """
    import torch
    from stable_baselines3 import PPO
    from realm_tools.place_cell_lib.field_plots import draw_env
    from realm_tools.rl_lib.path_plots import env_from_xml, goal_from_xml

    model = PPO.load(f'{REPO}/data/vpce/rl_runs/{run}/model.zip',
                     device='cpu',
                     custom_objects={'lr_schedule': lambda _: 0.0,
                                     'clip_range': lambda _: 0.0})
    pol = model.policy
    x = torch.as_tensor(obs_row[None, :], dtype=torch.float32)
    with torch.no_grad():
        probs = pol.get_distribution(x).distribution.probs.numpy()[0]
        value = float(pol.predict_values(x)[0, 0])
    k = int(probs.argmax())
    hid = pol.mlp_extractor.policy_net[0].out_features
    n_act = pol.action_net.out_features

    # Two rows of three. One row of six wants a 3.5:1 canvas and the
    # slide gives it 2.04:1, so a single line left a quarter of the
    # width empty on both sides whatever the panels did.
    fig = plt.figure(figsize=(14.0, 5.6))
    gs = fig.add_gridspec(2, 5, wspace=0.10, hspace=0.42,
                          width_ratios=[1.30, 0.16, 1.25, 0.16, 1.45])

    def tick(row, col):
        a_ = fig.add_subplot(gs[row, col]); a_.axis('off')
        a_.annotate('', xy=(0.95, 0.5), xytext=(0.05, 0.5),
                    arrowprops=dict(arrowstyle='-|>', color='0.45', lw=1.7))

    # 1. the cameras
    ax = fig.add_subplot(gs[0, 0])
    stagger(ax, views)
    ax.set_title('8 camera views', fontsize=11.5)
    tick(0, 1)

    # 2. the descriptor, as a box
    ax = fig.add_subplot(gs[0, 2]); ax.axis('off')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(plt.Rectangle((0.04, 0.33), 0.92, 0.34,
                               facecolor='#eef1f4', edgecolor='0.35',
                               lw=1.1))
    ax.text(0.5, 0.5, 'feature' + chr(10) + 'extraction', ha='center',
            va='center', fontsize=11)
    tick(0, 3)

    # 3. the population code, idealized
    ax = fig.add_subplot(gs[0, 4])
    ix, iy = ideal_population()
    ax.bar(ix, iy, width=1.0, color='#2171b5', linewidth=0)
    ax.axhline(0.5 * iy.max(), color='#b02a2a', lw=1.2, ls='--')
    ax.text(0.6, 0.52 * iy.max(), 'active cut', ha='left',
            va='bottom', fontsize=9.5, color='#b02a2a')
    ax.set_xlim(-0.5, len(ix) - 0.5)
    ax.set_yticks([]); ax.set_xticks([])
    ax.set_xlabel('place cells', fontsize=10)
    ax.set_title('activation' + chr(10) + '(idealized)', fontsize=11.5)

    # 4. the network, every layer, activations on the arrows
    ax = fig.add_subplot(gs[1, 0]); ax.axis('off')
    ax.set_xlim(0.2, 10.4); ax.set_ylim(-0.4, 11.4)

    def unit(cx, cy, w, h, text, fc, fs=11):
        ax.add_patch(plt.Rectangle((cx - w / 2, cy - h / 2), w, h,
                                   facecolor=fc, edgecolor='0.35', lw=1.1,
                                   zorder=3))
        ax.text(cx, cy, text, ha='center', va='center', fontsize=fs,
                zorder=4)

    def link(x0, x1, y, label=None):
        ax.annotate('', xy=(x1, y), xytext=(x0, y), zorder=2,
                    arrowprops=dict(arrowstyle='-|>', color='0.45', lw=1.1))
        if label:
            ax.text((x0 + x1) / 2, y + 0.42, label, ha='center',
                    va='bottom', fontsize=9.5, color='0.35')

    for row, (tint, head, tail) in enumerate(
            (('#cfe3f7', 'actor', str(n_act) + ' logits'),
             ('#eadcf5', 'critic', 'value'))):
        cy = 8.0 - row * 5.6
        # Label above its own row. At the old spacing the critic's label
        # sat inside the actor's box.
        ax.text(2.4, cy + 2.0, head, ha='center', va='bottom',
                fontsize=11, color='0.3')
        unit(2.4, cy, 1.8, 3.6, str(hid), tint, fs=12)
        unit(5.4, cy, 1.8, 3.6, str(hid), tint, fs=12)
        unit(8.8, cy, 2.6, 3.6, tail, '#f2f2f2', fs=11)
        link(0.9, 1.5, cy)
        link(3.3, 4.5, cy, 'tanh')
        link(6.3, 7.5, cy, 'tanh')
    ax.annotate('', xy=(0.9, 8.0), xytext=(0.9, 2.4), zorder=2,
                arrowprops=dict(arrowstyle='-', color='0.45', lw=1.1))
    ax.set_title('MlpPolicy: two trunks, no sharing', fontsize=11.5)
    tick(1, 1)

    # 5. the action distribution
    ax = fig.add_subplot(gs[1, 2])
    ax.bar(np.arange(n_act), probs, width=0.78,
           color=['#b02a2a' if j == k else '#2171b5' for j in range(n_act)])
    ax.set_xticks(np.arange(n_act))
    ax.set_xticklabels(BEARING, fontsize=8.5, rotation=90)
    ax.set_ylim(0, max(float(probs.max()) * 1.15, 0.05))
    ax.tick_params(axis='y', labelsize=8.5)
    ax.set_title('P(action)', fontsize=11.5)
    tick(1, 3)

    # 6. the move
    ax = fig.add_subplot(gs[1, 4])
    env = env_from_xml(root, fallback_xy=np.asarray([xy]))
    draw_env(ax, env, root)
    ax.add_patch(plt.Circle(goal_from_xml(root), 0.8, facecolor='gold',
                            edgecolor='black', lw=0.8, alpha=0.7, zorder=5))
    for j, pr in enumerate(probs):
        th = np.deg2rad(45 * j)
        L = 0.8 + 3.8 * float(pr) / float(probs.max())
        ax.annotate('', xy=(xy[0] + L * np.cos(th), xy[1] + L * np.sin(th)),
                    xytext=xy, zorder=9,
                    arrowprops=dict(arrowstyle='-|>',
                                    lw=2.6 if j == k else 1.2,
                                    color='#b02a2a' if j == k else '0.45'))
    ax.plot(*xy, 'o', ms=7, mfc='none', mec='black', mew=2.0, zorder=11)
    ax.plot(*xy, 'o', ms=7, mfc='none', mec='limegreen', mew=1.0, zorder=12)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('moves ' + BEARING[k] + ', 0.5 m' + chr(10)
                 + 'value ' + format(value, '+.2f'), fontsize=11.5)

    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {out}   picks {BEARING[k]} at {probs[k]:.2f}')


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='circ_lm10_r10_o10_tex_ppo_s0_vgl')
    ap.add_argument('--state', type=int, default=0,
                    help='which recorded state to draw, by index')
    ap.add_argument('--maps-dir',
                    default=os.path.join(REPO,
                                         'analysis/figures/cell_field_maps'),
                    help='where the cell viewer and its sprite live')
    ap.add_argument('--cells-stem', default='circ_lm10_r10_o10_visual',
                    help='library for the correct-cell strips')
    ap.add_argument('--maps-stem', default='circ_lm10_r10_o10_tex_visual',
                    help='which library to take the fitted cells from')
    ap.add_argument('--out-dir',
                    default=os.path.join(REPO, 'analysis/figures/slides'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    probe = f'{REPO}/data/vpce/mask_probe/{args.run}'
    with open(f'{probe}/config.json') as fh:
        cfg = json.load(fh)
    z = np.load(f'{probe}/observations.npz')
    obs, st, sp = z['observations'], z['start'], z['step']
    i = args.state
    print(f'{args.run}: state {i} = start {int(st[i])} step {int(sp[i])}, '
          f'arena {cfg["arena"]}')

    import xml.etree.ElementTree as ET
    from realm_tools.simulation_lib.arena_paths import arena_xml
    ap_ = arena_xml(cfg['arena'], REPO)
    root = ET.parse(ap_ if os.path.isabs(ap_)
                    else os.path.join(REPO, ap_)).getroot()

    strips = pano_tiles(probe, int(st[i]), int(sp[i]))
    if not strips:
        raise SystemExit(f'no panorama for that state under {probe}/pano/')
    views = strip_from_jpg(strips[0])

    fig_collect(views, f'{args.out_dir}/pipe_collect.png')
    fig_fit(f'{args.out_dir}/pipe_fit.png', args.maps_dir,
            args.maps_stem)
    width = fig_describe(views, f'{args.out_dir}/pipe_describe.png')
    fig_observe(obs[i], f'{args.out_dir}/pipe_observe.png')
    fig_active(f'{args.out_dir}/pipe_active.png')
    for tag, sc in (('coarse', 4), ('fine', 0)):
        fig_cell_strip(f'{args.out_dir}/cells_{tag}.png',
                       args.maps_dir, args.cells_stem,
                       pick_cells(args.maps_dir, args.cells_stem,
                                  sc))
    fig_policy(views, obs[i], args.run, root,
               (float(z['robot_x'][i]), float(z['robot_y'][i])),
               f'{args.out_dir}/pipe_policy.png')
    print(f'  per view {width} numbers, {8 * width} per position; '
          f'the fit turned those into {obs.shape[1]} cells')
    return 0


if __name__ == '__main__':
    sys.exit(main())
