"""Stitch the per-state figures into one video per start.

Run after `mask_state_figure.py --all`, which writes

    data/vpce/mask_probe/<run>/frames/s<start>/<step>.png

LOCAL, NOT ON THE CLUSTER. The frames are what GAIVI is for -- every one of
them needs the policy and 60-odd forward passes -- but the encode is one
ffmpeg call over files that already exist, so it belongs wherever the files
have landed.

ONE SECOND A FRAME, ENCODED AT 30 FPS. A file whose container frame rate is
literally 1 fps plays badly: browsers and QuickTime seek it in whole
frames, scrubbing lands between keyframes, and some players drop it to a
still. Holding each image for 30 identical frames gives the same one-second
cadence in a file everything will play. --fps changes the dwell.

    python analysis/mask_video.py --run circ_lm10_r10_o20_ppo_s0
    python analysis/mask_video.py --run <tag> --fps 2 --starts 1
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def encode(frame_dir, out, dwell, rate, crf):
    """One video from a directory of equally sized PNGs, in filename order."""
    frames = sorted(glob.glob(os.path.join(frame_dir, '*.png')))
    if not frames:
        return None, 'no frames'

    # Every frame must be the same size or libx264 refuses the stream. The
    # renderer writes them at a fixed figsize for exactly this reason, so a
    # mismatch here means something re-rendered with bbox_inches='tight'.
    sizes = set()
    try:
        from PIL import Image
        for f in frames:
            with Image.open(f) as im:
                sizes.add(im.size)
    except ImportError:
        pass
    if len(sizes) > 1:
        return None, (f'frames are not all the same size ({sorted(sizes)}); '
                      f're-render with --all, which fixes the canvas')

    w, h = (sizes.pop() if sizes else (None, None))
    vf = 'scale=trunc(iw/2)*2:trunc(ih/2)*2'      # libx264 needs even sides
    cmd = ['ffmpeg', '-y', '-loglevel', 'error',
           '-framerate', f'{1.0 / dwell:g}',
           '-pattern_type', 'glob', '-i', os.path.join(frame_dir, '*.png'),
           '-vf', vf, '-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf),
           '-r', str(rate), '-pix_fmt', 'yuv420p', out]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return None, proc.stderr.strip().splitlines()[-1:] or 'ffmpeg failed'
    return dict(frames=len(frames), seconds=len(frames) * dwell,
                size=(w, h), mb=os.path.getsize(out) / 1e6), None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True)
    ap.add_argument('--starts', default=None,
                    help='comma-separated subset; default every start found')
    ap.add_argument('--fps', type=float, default=1.0,
                    help='frames of the ANALYSIS per second (default 1)')
    ap.add_argument('--rate', type=int, default=30,
                    help='container frame rate (default 30)')
    ap.add_argument('--crf', type=int, default=20,
                    help='x264 quality, lower is better (default 20)')
    args = ap.parse_args()

    if shutil.which('ffmpeg') is None:
        raise SystemExit('ffmpeg is not on PATH.\n'
                         '  brew install ffmpeg')

    probe = f'{REPO}/data/vpce/mask_probe/{args.run}'
    root = f'{probe}/frames'
    if not os.path.isdir(root):
        raise SystemExit(
            f'no frames at {root}\n'
            f'  python analysis/mask_state_figure.py --run {args.run} --all')

    found = sorted(d for d in os.listdir(root) if d.startswith('s'))
    want = ([f's{s}' for s in args.starts.split(',')] if args.starts
            else found)

    os.makedirs(f'{probe}/video', exist_ok=True)
    dwell = 1.0 / args.fps
    failed = 0
    for name in want:
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            print(f'{name}: no such frame directory', file=sys.stderr)
            failed += 1
            continue
        out = f'{probe}/video/{args.run}_{name}.mp4'
        info, err = encode(d, out, dwell, args.rate, args.crf)
        if err:
            print(f'{name}: {err}', file=sys.stderr)
            failed += 1
            continue
        print(f'{name}: {info["frames"]} frames, {info["seconds"]:.0f}s, '
              f'{info["size"][0]}x{info["size"][1]}, {info["mb"]:.1f} MB')
        print(f'  -> {out}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
