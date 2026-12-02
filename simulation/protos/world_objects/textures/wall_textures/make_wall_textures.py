"""Generate the nine obstacle wall textures that go with caution_tape.jpg.

WHY NINE. The r = 15 arena is built in two versions off one obstacle layout
(see worlds/environments/vpce-rl/make_rl_env_r15.py). In the first, all ten
obstacles wear caution_tape.jpg, so they are a single visual kind of thing
and the only way to tell one from another is where it sits relative to the
wall panels. In the second, each obstacle wears a different texture, so an
obstacle is itself a cue. Ten obstacles, one texture each, and caution tape
is already one of them -- hence nine more.

The pair is the manipulation: identical geometry, identical goal, identical
starts, identical collection grid, and nothing different but whether the
furniture is distinguishable. Any gap between the two runs is attributable
to that and to nothing else, which is why these are generated rather than
downloaded -- a stock photo set would vary in exposure, sharpness, scale and
JPEG history all at once, and the difference between the arenas would no
longer be one thing.

WHAT THEY HAVE TO SATISFY.

1. SEPARABLE BY HUE. The dataset's features are a colour histogram plus a
   spatial block plus HOG (collect_data.py). Two textures that differ only
   in pattern are separable by HOG alone, which is the weakest of the three
   on a 0.1 m thick obstacle seen from across a 15 m arena. So every one of
   the ten takes its own slice of the hue circle:

       caution tape  50 deg    (already in the directory)
       brick_red      5        orange_chevron  28
       lime_diamond  75        green_check    145
       teal_grid    180        blue_stripe    215
       violet_dot   270        magenta_herringbone 320
       grey_corrugated -- achromatic, separable by pattern alone

   grey_corrugated is deliberately colourless. If the varied-texture arena
   helps, it is worth knowing whether it helps through colour or through
   pattern, and one achromatic member of the set is the cheapest way to ask.

2. SEPARABLE BY PATTERN. Each takes its own edge orientation and its own
   spatial frequency, so HOG separates them even where the colour histogram
   saturates -- in shadow, at grazing incidence, or at distance:

       horizontal     grey_corrugated (smooth), brick_red (with vertical)
       vertical       blue_stripe
       diagonal +45   caution tape
       diagonal both  lime_diamond, magenta_herringbone
       axis-aligned   green_check (blocks), teal_grid (thin lines)
       isotropic      violet_dot

3. RENDER SQUARE AND READ AT DISTANCE. This is the constraint that sets the
   geometry of the file, and it is not obvious.

   wall.proto maps UVs METRICALLY against the longest edge. An obstacle is
   `size 0.1 L 0.5` (thickness, length, height), so for any L >= 0.5 the
   long edge is L and the visible long face gets u in [0, 1], v in
   [0, 0.5/L]. Two consequences:

   - Only a BAND off the bottom of the image is ever shown -- 22% of its
     height at L = 2.25 m, 17% at L = 3.0 m. A pattern that varies over the
     full image height would show as a sliver of itself. So every texture
     here tiles, and tiles often enough that any band of it looks like the
     whole.
   - The band is stretched to fill 0.5 m of wall. At 1024 x 512 and
     L = 2.25 m the face samples 1024 px over 2.25 m horizontally and about
     114 px over 0.5 m vertically -- 455 px/m against 228 px/m, a 2:1
     anisotropy. A tile that is SQUARE in pixels would render as a 2:1
     rectangle on the wall.

   So the unit cell here is 128 x 64 px: 2:1 in the file, square on the
   wall, 0.28 m on a side at L = 2.25 m. Everything is laid out in those
   units (`u = x/128`, `v = y/64`, eight cells across and eight down), and
   mortar and line widths are given in cell units so they come out equally
   thick in both directions on the wall rather than in the file.

   0.28 m is also about the smallest feature worth drawing. The camera is
   224 px over 45 deg, so 0.2 deg per pixel: a 0.28 m feature subtends
   1.6 deg at 10 m, eight pixels, and about three at the 20 m that separates
   the far starts from the goal. Finer than that and the pattern is gone by
   mid-arena and only the hue survives, which defeats point 2.

4. NO GLOSS, NO PHOTOGRAPHIC NOISE. These are flat-lit patterns at
   roughness 0.5 and metalness 0, written as PNG. A specular highlight
   would move with the camera and put a feature in the dataset that tracks
   viewing angle rather than place, and JPEG ringing on a hard edge would
   do the same more quietly.

    python simulation/protos/world_objects/textures/wall_textures/make_wall_textures.py
"""

import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

W, H = 1024, 512          # matches caution_tape.jpg, so the two map alike
CELL_X, CELL_Y = 128, 64  # the 2:1 unit cell that renders square on a wall


def grid():
    """Coordinates in CELL units: (u, v), eight cells across and down."""
    x = (np.arange(W) + 0.5) / CELL_X
    y = (np.arange(H) + 0.5) / CELL_Y
    return np.meshgrid(x, y)                      # both (H, W)


def rgb(*hexes):
    """'#rrggbb' -> float arrays in [0, 1]."""
    out = [np.array([int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5)])
           for h in hexes]
    return out[0] if len(out) == 1 else out


def paint(mask, fg, bg):
    """Two-colour image from a boolean mask: (H, W, 3) floats."""
    img = np.empty((H, W, 3))
    img[...] = bg
    img[mask] = fg
    return img


def save(img, name):
    arr = np.clip(img, 0.0, 1.0)
    path = os.path.join(HERE, name + '.png')
    Image.fromarray((arr * 255 + 0.5).astype(np.uint8)).save(path)
    return path


# --------------------------------------------------------------- patterns
#
# Each returns an (H, W, 3) float image. `u` runs 0..8 across, `v` 0..8 down,
# and one unit in either is 0.28 m of wall at L = 2.25 m.

def brick_red():
    """Running-bond brick. Horizontal and vertical edges, offset rows.

    Bricks are 1.0 x 0.5 cells -- 0.28 x 0.14 m, a touch longer than a real
    brick is tall but the proportions read correctly at distance. Mortar is
    0.07 cells, and the per-brick lightness jitter is what stops eight
    identical rows reading as a printed grid.
    """
    u, v = grid()
    brick, mortar, dark = rgb('#a8402f', '#cdc7ba', '#7d2b1f')
    row = np.floor(v / 0.5)
    shifted = u + 0.5 * (row % 2)                 # half-brick offset
    m = 0.07
    joint = ((shifted - np.floor(shifted)) < m) | ((v / 0.5 - row) < m * 2)
    img = paint(joint, mortar, brick)
    # One lightness per brick, from its own (row, column) -- deterministic,
    # so the file is reproducible, and seeded off the indices so neighbours
    # do not share a value.
    col = np.floor(shifted)
    jitter = np.sin(col * 12.9898 + row * 78.233) * 43758.5453
    jitter = (jitter - np.floor(jitter)) - 0.5    # [-0.5, 0.5)
    shade = 1.0 + 0.22 * jitter
    img[~joint] = np.clip(img[~joint] * shade[~joint][:, None], 0, 1)
    # A darker header course every fourth row, so the vertical periodicity
    # is coarser than the horizontal and the two axes are not confusable.
    head = (row % 4 == 0) & ~joint
    img[head] = dark
    return img


def orange_chevron():
    """Chevron bands. Edges at both +45 and -45, meeting in a V."""
    u, v = grid()
    tri = 2.0 * np.abs(u / 2.0 - np.floor(u / 2.0 + 0.5))   # period 2, 0..1
    band = np.floor((v - tri) / 0.45)
    return paint(band % 2 == 0, *rgb('#ef7a1a', '#2e2a26'))


def lime_diamond():
    """Diagonal cross-hatch -- a diamond lattice, lines in both diagonals."""
    u, v = grid()
    s = 1.5                                       # lattice period, cells
    u, v = u / s, v / s
    w = 0.11
    a = (u + v) - np.floor(u + v)
    b = (u - v) - np.floor(u - v)
    lines = (a < w) | (b < w)
    img = paint(lines, *rgb('#3f5410', '#b5d92b'))
    # A dot in the middle of each diamond: two frequencies rather than one,
    # which is what separates this from magenta_herringbone under HOG.
    d = np.hypot(((u + 0.5) % 1.0) - 0.5, ((v + 0.5) % 1.0) - 0.5)
    img[d < 0.14] = rgb('#3f5410')
    return img


def green_check():
    """Checkerboard. Axis-aligned blocks, the coarsest pattern in the set."""
    u, v = grid()
    sq = (np.floor(u / 0.5) + np.floor(v / 0.5)) % 2 == 0
    return paint(sq, *rgb('#1f7a3d', '#eae3cd'))


def teal_grid():
    """Thin white grid on a solid ground. Mostly flat, sparse hard edges."""
    u, v = grid()
    w = 0.075
    line = ((u - np.floor(u)) < w) | ((v - np.floor(v)) < w)
    img = paint(line, *rgb('#f2f6f5', '#17838c'))
    # Half-weight interior lines, so the cell is read as a cell and not as
    # one coarse period.
    half = ((((u + 0.5) % 1.0) < w * 0.55) | (((v + 0.5) % 1.0) < w * 0.55))
    img[half & ~line] = rgb('#5fb3b8')
    return img


def blue_stripe():
    """Vertical bands. The only purely vertical member of the set."""
    u, _v = grid()
    band = np.floor(u / 0.5) % 2 == 0
    img = paint(band, *rgb('#1b49a8', '#f0f3fa'))
    # A narrow stripe inside each pale band: the pattern then has a 0.5 and
    # a 1.0 cell period, and cannot be mistaken for the caution tape's
    # single period when the diagonal is lost to grazing incidence.
    thin = (((u + 0.25) % 1.0) < 0.1)
    img[thin & ~band] = rgb('#8fa8d8')
    return img


def violet_dot():
    """Polka dots on a half-offset lattice. No dominant edge orientation."""
    u, v = grid()
    ground, dot = rgb('#6a3bbf', '#f2e9c9')
    c = 0.7                                       # lattice pitch, cells
    row = np.floor(v / c)
    uu = (u + 0.5 * c * (row % 2))                # offset alternate rows
    du = (uu % c) - c / 2
    dv = (v % c) - c / 2
    img = paint(np.hypot(du, dv) < 0.24, dot, ground)
    return img


def magenta_herringbone():
    """Diagonal hatch that reverses every half cell -- a zigzag of lines.

    Both diagonals are present, as in lime_diamond, but here they alternate
    in bands instead of crossing, so the two differ in their joint
    orientation statistics rather than only in hue.
    """
    u, v = grid()
    band = np.floor(v / 0.8) % 2 == 0
    s = np.where(band, u + v, u - v)
    hatch = np.floor(s / 0.35) % 2 == 0
    return paint(hatch, *rgb('#c2158c', '#f7e4f0'))


def grey_corrugated():
    """Horizontal corrugation. Achromatic, and the only smooth gradient.

    Everything else here is two flat colours with hard edges. A smooth
    shading profile is a different thing again for HOG, whose gradient
    magnitudes it spreads rather than spikes, so this is separable from the
    rest on pattern alone -- which is the point of it having no hue.
    """
    _u, v = grid()
    ridge = 0.5 - 0.5 * np.cos(2 * np.pi * v / 0.5)          # 0..1
    shade = 0.30 + 0.52 * ridge ** 0.8
    img = np.repeat(shade[..., None], 3, axis=2)
    img *= np.array([1.0, 1.02, 1.05])            # the faintest cold cast
    # A hard dark seam every two cells: a plate joint, so the texture has
    # one sharp feature to anchor on and is not pure gradient.
    seam = (v % 2.0) < 0.05
    img[seam] = 0.16
    return img


# ------------------------------------------------- the second ten
#
# Added when the obstacle count went to 20. The first ten take their
# separation mostly from HUE, with every one a saturated mid-tone; ten more
# at the same lightness would have to sit 18 degrees apart on the circle,
# which the colour histogram would struggle with and the eye would struggle
# with more.
#
# So this set separates on LIGHTNESS as much as on hue: most have either a
# near-black ground with pale marks or a pale ground with dark marks, which
# puts their histogram mass at the ends of the value range where the first
# ten have almost none. Where a hue does repeat -- navy here against
# blue_stripe, slate against teal_grid -- the lightness and the pattern
# both differ, and the pairwise check in `main` measures that rather than
# trusting it.
#
# Every pattern here is also a family the first ten do not use: waves,
# scales, basketweave, pinstripe, triangles, rings, arrows, a vertical
# zigzag, speckle and bars.


def hash01(a, b):
    """Deterministic [0, 1) noise from two integer-valued arrays."""
    h = np.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return h - np.floor(h)


def navy_wave():
    """Pale sinusoidal lines on near-black navy. Horizontal, but wavy."""
    u, v = grid()
    s = (v - 0.2 * np.sin(2 * np.pi * u / 1.3)) / 0.55
    return paint((s - np.floor(s)) < 0.34, *rgb('#c6d6f5', '#101c42'))


def crimson_scale():
    """Fish scale -- overlapping pale arcs on dark crimson, nothing else.

    No centre mark, and the rows overlap by half a scale. An earlier version
    put a dot in the middle of each scale, which turned it into a field of
    rings and made it the same pattern family as rust_concentric at a hue
    only 30 degrees away. Arcs alone keep the two apart on shape as well as
    on colour.
    """
    u, v = grid()
    c = 0.8
    row = np.floor(v / (c * 0.5))                 # rows overlap by half
    uu = u + 0.5 * c * (row % 2)
    du = (uu % c) - c / 2
    dv = (v % (c * 0.5)) - c * 0.25
    d = np.hypot(du, dv + c * 0.22)
    arc = (np.abs(d - c * 0.5) < 0.085)
    return paint(arc, *rgb('#f0c3cc', '#6e1024'))


def amber_basket():
    """Basketweave: bands that run across in one cell and down in the next."""
    u, v = grid()
    c = 1.0
    i, j = np.floor(u / c), np.floor(v / c)
    across = (i + j) % 2 == 0
    sv = (v % c) / c
    su = (u % c) / c
    band = np.where(across, np.floor(sv * 4), np.floor(su * 4)) % 2 == 0
    img = paint(band, *rgb('#e0a022', '#6b4410'))
    # A dark seam on the cell boundary, so the weave reads as interlaced
    # strips rather than as a checkerboard of stripes.
    seam = (su < 0.05) | (sv < 0.05)
    img[seam] = rgb('#4a2c09')
    return img


def mint_pinstripe():
    """Fine dark pinstripes on pale mint, every fourth one doubled."""
    _u, v = grid()
    pitch = 0.30
    k = np.floor(v / pitch)
    f = v / pitch - k
    # Thicker than a pinstripe on cloth would be. At 0.19 of the pitch the
    # lines were under 2 camera pixels beyond about 6 m and the obstacle
    # read as a flat pale slab; 0.30 keeps the pattern to the far side of
    # the arena, which is the whole reason for having one.
    line = f < 0.30
    img = paint(line, *rgb('#16503a', '#cdeadd'))
    img[(k % 4 == 0) & (f < 0.55)] = rgb('#16503a')
    return img


def slate_triangle():
    """Triangle tessellation, mid blue on deep steel. Diagonal + axis edges.

    Both tones are DARK on purpose. The first version paired deep slate with
    a near-white triangle, which put most of its histogram mass in pale
    blue-white -- exactly where ice_speckle's sits -- and the two came out
    0.26 apart on colour with HOG unable to tell them apart either, the
    closest pair in the set by a wide margin. A mid-blue triangle on a
    deeper ground keeps the hue and loses the collision.
    """
    u, v = grid()
    c = 0.85
    f_u, f_v = (u % c) / c, (v % c) / c
    up = (f_u + f_v) > 1.0
    img = paint(up, *rgb('#6f9ec2', '#20364a'))
    edge = (np.abs(f_u + f_v - 1.0) < 0.07) | (f_u < 0.05) | (f_v < 0.05)
    img[edge] = rgb('#0e1b26')
    return img


def rust_concentric():
    """Cream rings about a lattice of centres, on rust. Curvature at two scales."""
    u, v = grid()
    c = 1.25
    du = (u % c) - c / 2
    dv = (v % c) - c / 2
    d = np.hypot(du, dv)
    ring = (np.floor(d / 0.17) % 2 == 0) & (d < c * 0.52)
    img = paint(ring, *rgb('#f2ddc0', '#a3501a'))
    img[d < 0.09] = rgb('#f2ddc0')
    return img


def olive_arrow():
    """Rows of solid triangles all pointing one way -- directional, unlike
    the chevron, whose two halves mirror each other."""
    u, v = grid()
    c = 0.75
    row = np.floor(v / c)
    uu = u + 0.5 * c * (row % 2)
    s = (uu % c) / c                              # 0 at the tail, 1 at the tip
    t = (v % c) / c - 0.5
    return paint(np.abs(t) < 0.46 * (1.0 - s), *rgb('#e8ecc0', '#6b7016'))


def plum_vzigzag():
    """The chevron turned on its side: bands zigzagging top to bottom."""
    u, v = grid()
    tri = 2.0 * np.abs(v / 2.0 - np.floor(v / 2.0 + 0.5))
    band = np.floor((u - tri) / 0.42)
    return paint(band % 2 == 0, *rgb('#e3c0df', '#4a1245'))


def ice_speckle():
    """Dark speckle at two scales on very pale ice blue.

    The only pattern in either set with no edge orientation and no period:
    its HOG is broad where every other one spikes, and its histogram sits
    at the pale end where almost nothing else does.
    """
    u, v = grid()
    img = np.empty((H, W, 3))
    img[...] = rgb('#dceaf2')
    coarse = hash01(np.floor(u / 0.16), np.floor(v / 0.16)) < 0.17
    fine = hash01(np.floor(u / 0.07) + 977, np.floor(v / 0.07) + 131) < 0.11
    img[fine] = rgb('#6d8290')
    img[coarse] = rgb('#223540')
    return img


def charcoal_bar():
    """Bright bars on near-black, a third on and two thirds off.

    Achromatic like grey_corrugated and nothing like it otherwise: hard
    edges against a smooth gradient, and a duty cycle well away from the
    even split that every other two-colour pattern here uses.
    """
    _u, v = grid()
    f = (v % 0.62) / 0.62
    img = paint(f < 0.34, *rgb('#b8e8f0', '#1c1f22'))
    img[(f > 0.38) & (f < 0.44)] = rgb('#44555c')   # a faint second rail
    return img


# The first nine go with caution_tape.jpg to texture the ten obstacles of
# circ_lm10_r15_o10_tex; all nineteen go with it to texture the twenty of
# circ_lm10_r15_o20_tex. ORDER IS LOAD-BEARING -- make_rl_env_r15.py walks
# this list to assign a texture per obstacle, so inserting into the middle
# repaints every obstacle after the insertion point in an arena that may
# already have a dataset behind it. Append.
TEXTURES = [
    ('brick_red',           brick_red,           'red 5 deg',    'running bond'),
    ('orange_chevron',      orange_chevron,      'orange 28',    'chevron'),
    ('lime_diamond',        lime_diamond,        'lime 75',      'diamond lattice'),
    ('green_check',         green_check,         'green 145',    'checkerboard'),
    ('teal_grid',           teal_grid,           'teal 180',     'thin grid'),
    ('blue_stripe',         blue_stripe,         'blue 215',     'vertical bands'),
    ('violet_dot',          violet_dot,          'violet 270',   'polka dots'),
    ('magenta_herringbone', magenta_herringbone, 'magenta 320',  'herringbone'),
    ('grey_corrugated',     grey_corrugated,     'achromatic',   'corrugation'),
    ('navy_wave',           navy_wave,           'navy 225 dk',  'waves'),
    ('crimson_scale',       crimson_scale,       'crimson 350 dk', 'fish scale'),
    ('amber_basket',        amber_basket,        'amber 40',     'basketweave'),
    ('mint_pinstripe',      mint_pinstripe,      'mint 160 pale', 'pinstripe'),
    ('slate_triangle',      slate_triangle,      'slate 205',    'triangles'),
    ('rust_concentric',     rust_concentric,     'rust 20',      'concentric rings'),
    ('olive_arrow',         olive_arrow,         'olive 65',     'arrows'),
    ('plum_vzigzag',        plum_vzigzag,        'plum 295 dk',  'vertical zigzag'),
    ('ice_speckle',         ice_speckle,         'ice 200 pale', 'speckle'),
    ('charcoal_bar',        charcoal_bar,        'achromatic dk', 'bars'),
]


# ----------------------------------------------------------- contact sheet
#
# The set is only usable if the ten are distinguishable, and that is a
# judgement made by eye, not by a number. The sheet is written here rather
# than kept as a one-off so it is regenerated whenever a texture changes and
# can never go stale against the files it claims to show.

PREVIEW_L = 2.25        # obstacle length the rendered band is drawn for, m


def sheet(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = [('caution_tape.jpg', 'caution_tape', 'yellow 50', 'diagonal',
             'existing')]
    rows += [(n + '.png', n, hue, pat, f'{i}/{len(TEXTURES)}')
             for i, (n, _fn, hue, pat) in enumerate(TEXTURES, start=1)]
    frac = WALL_H_PREVIEW / PREVIEW_L

    ncol = 5
    nrow = int(np.ceil((len(rows) + 2) / ncol))     # +2 leaves room for the note
    fig = plt.figure(figsize=(3.3 * ncol, 2.9 * nrow + 0.5))
    gs = fig.add_gridspec(nrow, ncol, hspace=0.55, wspace=0.16, left=0.02,
                          right=0.99, top=1 - 0.5 / (2.9 * nrow + 0.5),
                          bottom=0.03)
    for k, (fname, name, hue, pat, tag) in enumerate(rows):
        im = np.asarray(Image.open(os.path.join(HERE, fname)).convert('RGB'))
        band = im[int(im.shape[0] * (1 - frac)):, :, :]
        sub = gs[divmod(k, ncol)].subgridspec(2, 1, height_ratios=[2, 1],
                                              hspace=0.22)
        ax = fig.add_subplot(sub[0])
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'{name}\n{hue} · {pat}  ({tag})', fontsize=8.6, pad=4,
                     fontweight='normal' if k == 0 else 'bold',
                     color='0.25' if k == 0 else 'black')
        ax2 = fig.add_subplot(sub[1])
        ax2.imshow(band, aspect='auto')
        ax2.set_xticks([]); ax2.set_yticks([])
        ax2.set_xlabel(f'as rendered: {PREVIEW_L} x {WALL_H_PREVIEW} m wall '
                       f'face', fontsize=7.4, labelpad=2, color='0.35')
        for a in (ax, ax2):
            for sp in a.spines.values():
                sp.set_linewidth(0.8); sp.set_color('0.5')

    ax = fig.add_subplot(gs[-1, -2:])
    ax.axis('off')
    ax.text(0.0, 1.02, 'Obstacle wall textures\n', fontsize=13,
            fontweight='bold', va='top')
    ax.text(0.0, 0.86,
            f'Top panel of each pair is the {W} x {H} file. Bottom panel is '
            f'the band\nwall.proto actually shows on a {PREVIEW_L} m '
            f'obstacle: UVs are metric against\nthe longest edge, so the '
            f'long face samples u in [0, 1] but only\n'
            f'v in [0, {WALL_H_PREVIEW}/L] -- {100*frac:.0f}% of the image '
            f'height -- stretched over {WALL_H_PREVIEW} m.\n\n'
            f'The unit cell is {CELL_X} x {CELL_Y} px, which is 2:1 in the '
            f'file and square\non the wall: 0.28 m a side, about 8 camera '
            f'pixels at 10 m.\n\n'
            f'Hues are spaced around the circle so the colour histogram '
            f'separates\nthem; edge orientation and spatial frequency '
            f'differ too, so HOG\nseparates them when colour washes out. '
            f'grey_corrugated is\ndeliberately achromatic -- the control '
            f'for colour against pattern.\n\n'
            f'The first ten separate mostly on hue. The second ten lean on\n'
            f'LIGHTNESS instead -- dark grounds with pale marks, pale grounds\n'
            f'with dark marks -- because twenty at one lightness would have to\n'
            f'sit 18 degrees apart on the hue circle.',
            fontsize=8.6, va='top', linespacing=1.5, color='0.2')
    fig.savefig(path, dpi=125)
    plt.close(fig)
    return path


WALL_H_PREVIEW = 0.5    # obstacle height, matching OBS_H in the generator


# --------------------------------------------------- the separation check
#
# "They look different" is a judgement made at 1024 px with the images side
# by side. What has to be true is narrower and harder: that the DATASET'S
# OWN FEATURES tell them apart, computed on the band that actually reaches
# the camera, at the 224 px the camera actually has. So this measures
# exactly that, with the same extractor collect_data.py uses, and refuses
# to let a set through that has a pair too close.
#
# A pair passes on EITHER channel -- colour or HOG -- because either is
# enough for the representation to separate the two obstacles. The floor is
# well under what the current set achieves, so it catches a regression
# rather than pinning the design.
MIN_SEPARATION = 0.35


def separation(verbose=True):
    """Pairwise cosine distance between textures, in the dataset's features."""
    sys.path.insert(0, os.path.abspath(
        os.path.join(HERE, '..', '..', '..', '..', '..')))
    from realm_tools.image_lib.image_feature_lib import extract_feature_dict

    names = ['caution_tape'] + [t[0] for t in TEXTURES]
    files = ['caution_tape.jpg'] + [t[0] + '.png' for t in TEXTURES]
    frac = WALL_H_PREVIEW / PREVIEW_L

    ch, hg = [], []
    for f in files:
        im = np.asarray(Image.open(os.path.join(HERE, f)).convert('RGB'))
        band = im[int(im.shape[0] * (1 - frac)):, :, :]
        # Resampled to the camera's own resolution: a separation that only
        # exists at 1024 px is not one the dataset can use.
        band = np.asarray(Image.fromarray(band).resize((224, 224),
                                                       Image.BILINEAR))
        fd = extract_feature_dict(band, use_hog=True, use_color_hist=True,
                                  use_spatial=True)
        ch.append(fd['color_hist'])
        hg.append(fd['hog'])

    def cosine(X):
        X = np.asarray(X, dtype=float)
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        D = 1.0 - X @ X.T
        np.fill_diagonal(D, np.inf)
        return D

    d_col, d_hog = cosine(ch), cosine(hg)
    best = np.maximum(d_col, d_hog)
    iu = np.triu_indices(len(names), 1)
    v = best[iu]
    order = np.argsort(v)

    if verbose:
        print(f'\n  separation over {len(v)} pairs, better of colour and HOG:')
        for k in order[:4]:
            i, j = iu[0][k], iu[1][k]
            print(f'    {v[k]:.3f}  {names[i]:<20s} vs {names[j]:<20s}'
                  f'(colour {d_col[i, j]:.3f}, hog {d_hog[i, j]:.3f})')
        print(f'    median {np.median(v):.3f}, floor {MIN_SEPARATION}')
        # Worth saying out loud: colour is doing nearly all the work at this
        # resolution. HOG separates the set by only 0.16 at the median, so
        # the pattern channel is a backstop for shadow and grazing
        # incidence, not the primary cue it would be at close range.
        hv = d_hog[iu]
        print(f'    colour alone: min {d_col[iu].min():.3f}; '
              f'hog alone: min {hv.min():.3f}, median {np.median(hv):.3f}')

    k = int(np.argmin(v))
    if v[k] < MIN_SEPARATION:
        raise SystemExit(
            f'{names[iu[0][k]]} and {names[iu[1][k]]} are only {v[k]:.3f} '
            f'apart on the better of the two channels (floor '
            f'{MIN_SEPARATION}). Two obstacles wearing them would not be '
            f'distinguishable in the dataset, which is the whole point of '
            f'the varied-texture arena. Move one of their hues or change '
            f'one of their patterns.')
    return float(v[k])


def main():
    print(f'{W} x {H}, unit cell {CELL_X} x {CELL_Y} px '
          f'(renders square, 0.28 m at L = {PREVIEW_L} m)\n')
    for name, fn, hue, pattern in TEXTURES:
        path = save(fn(), name)
        print(f'  {name:<22s} {hue:<14s} {pattern:<18s} -> '
              f'{os.path.relpath(path, os.getcwd())}')
    print(f'\n{len(TEXTURES)} written, plus caution_tape.jpg already here '
          f'= {len(TEXTURES) + 1}: the first ten texture '
          f'circ_lm10_r15_o10_tex, all twenty the o20 pair.')
    separation()
    out = sheet(os.path.join(HERE, 'wall_textures_sheet.png'))
    print(f'  contact sheet -> {os.path.relpath(out, os.getcwd())}')


if __name__ == '__main__':
    main()
