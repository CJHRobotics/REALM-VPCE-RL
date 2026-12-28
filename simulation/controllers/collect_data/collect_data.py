import os
import sys

# Webots launches this from the controller's own directory, so the repo is
# neither the working directory nor on sys.path. chdir alone is not enough:
# sys.path[0] is the controller directory, and `realm_tools` lives at the
# repo root. Resolve from __file__ rather than a relative chdir so the two
# cannot disagree, and add the root explicitly -- the Mac venv gets this
# from a .pth that realm_install.py writes, which a conda environment on the
# cluster does not have.
REPO = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
os.chdir(REPO)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
print(f"repo root: {REPO}", flush=True)

import pandas as pd
import math
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from realm_tools.robot_lib.my_robot import MyRobot
from realm_tools.simulation_lib.arena_paths import arena_positions, arena_xml
from realm_tools.simulation_lib.webots_exit import quit_on_crash
from realm_tools.experiment_lib.loggers.visual_data_set import PovDataset
from realm_tools.image_lib.image_feature_lib import extract_feature_dict
from realm_tools.place_cell_lib.boundary_cells import BoundaryVectorCells


# Arenas live in more than one directory -- `vpce` for the place-field
# paper's empty enclosures, `vpce-rl` for the obstacle arenas -- and the name
# says which, so nothing here has to be told. See arena_paths.

# The arenas this experiment uses. Three discs spanning 11.1x in area
# against Harland's 8.8x, at fixed shape and fixed landmark count, a 10 x 2 m
# corridor as the Eliav comparison, a 10 x 10 m square, and a no-landmark
# (lm0) copy of two discs, the square and the corridor.
#
#   circ_lm8_r3       28.27 m^2   small
#   circ_lm8_r6      113.10 m^2   medium
#   circ_lm8_r10     314.16 m^2   mega
#   corr_lm8_l10w2    20.00 m^2   Eliav comparison, aspect 5:1
#   corr_lm8_l10w10  100.00 m^2   square, two panels on each wall
#   circ_lm0_r3       28.27 m^2   circ_lm8_r3 without landmarks
#   circ_lm0_r6      113.10 m^2   circ_lm8_r6 without landmarks
#   corr_lm0_l10w10  100.00 m^2   corr_lm8_l10w10 without landmarks
#   corr_lm0_l10w2    20.00 m^2   corr_lm8_l10w2 without landmarks
#
# Every grid carries ~30,100 positions regardless of area, so sample count is
# not a variable -- at a constant 0.1 m spacing these would have ranged from
# about 2,500 to 30,000 and field count would have scaled with area whether or
# not the model did anything.
#
# Landmarks are a fixed 0.75 m, replicating Harland's fixed room cues, so they
# occupy a smaller share of the wall as the arena grows (32% at r = 3, 10% at
# r = 10). Enclosure size is therefore confounded with cue prominence, which
# is a property of fixed-size cues rather than a defect.
maze_files = ['circ_lm8_r3', 'circ_lm8_r6', 'circ_lm8_r10',
              'corr_lm8_l10w2', 'corr_lm8_l10w10',
              'circ_lm0_r3', 'circ_lm0_r6', 'corr_lm0_l10w10',
              'corr_lm0_l10w2']

# Overridable so one arena can be collected per SLURM job and the sweep run
# in parallel, instead of serially inside a single long Webots session.
if os.environ.get('REALM_MAZES'):
    maze_files = [m.strip() for m in os.environ['REALM_MAZES'].split(',') if m.strip()]
    print(f'REALM_MAZES override: {maze_files}')

# Positions file per maze. Every arena now generates its own grid
# (make_envs.py), so the fallback should never fire; it is kept because a
# missing grid would otherwise fail deep inside the capture loop.
POSITIONS_FILE_FALLBACK = 'circ_lm8_r3_positions.csv'



# How many positions to capture before extracting features.
# Larger = more parallelism, more RAM. Tune to your machine.
# At ~200KB per image and 8 headings: 50 positions ≈ 80MB, 200 positions ≈ 320MB.
BATCH_SIZE = 500

# Feature extraction flags — set to False to exclude a descriptor.
#
# SPATIAL IS OFF from 2026-12-02. It was a downsampled copy of the image,
# 3072 floats a heading against HOG's 3780 and the colour histogram's 512 —
# 42% of every row, and the largest block after HOG. Dropping it takes the
# per-heading vector from 7,364 floats to 4,292, which is 42% off the
# dataset on disk and the same off the feature matrix the agglomeration
# holds live.
#
# It is the block with the least claim to a place in the model: HOG already
# carries image structure and the colour histogram already carries
# appearance, while a downsampled image is a lower-resolution mixture of
# both, correlated with each. Lidar stays, because it is the landmark-null
# control and nothing else measures geometry directly.
#
# A dataset collected under one flag set is not interchangeable with one
# collected under another — channels.py's CHANNEL_SETS names which blocks
# exist, and 'visual' was redefined with this change.
USE_HOG        = True
USE_COLOR_HIST = True
USE_SPATIAL    = False

thetas = [0.0, 0.7854, 1.5708, 2.3562, 3.1416, 3.9270, 4.7124, 5.4978]

# Build the extractor with the configured flags baked in. Individual
# feature blocks are saved as their own HDF5 fields so downstream code
# can freely mix and match (hog only, colour only, hog + lidar, ...).
_extractor = partial(extract_feature_dict,
                     use_hog=USE_HOG,
                     use_color_hist=USE_COLOR_HIST,
                     use_spatial=USE_SPATIAL)

robot = MyRobot()
# A crash from here on quits Webots rather than leaving it holding
# this node's GPU for the rest of the walltime.
quit_webots = quit_on_crash(robot)

# Boundary vector cells over the lidar wedges, written alongside the raw
# scan. Eight floats a location against the scan's 360, so the cost is
# nothing and the dataset says what the model saw rather than leaving every
# reader to re-derive it.
#
# THE RAW SCAN REMAINS AUTHORITATIVE. `channels.py` recomputes these from
# `lidar` rather than reading this field, so a change to the tuning does not
# need nine arenas recollected and a stored copy cannot silently disagree
# with the live one. This field is for inspection -- open the .h5 and see
# the cells -- and so that a dataset carries its own boundary-cell readout
# for anything that does not go through the channel loader.
#
# heading_index is 0 throughout, and it has to be: `capture_pov_images`
# reads the range image at thetas[0] = 0.0 rad, so the stored scan is always
# taken facing along action 0. The cells default to the action frame, which
# is what anything building a place code wants -- an egocentric code turns
# when the robot turns, and a place cell built on one would not be a place
# cell. At heading 0 that frame is still not a relabelling of the wedges:
# beam index runs clockwise and action index anticlockwise, so the map is a
# mirror about the robot's nose. See boundary_cells._to_action_frame.
_bvc = BoundaryVectorCells(action_length=robot.action_length)
print(f'boundary cells: {_bvc!r}')


PROGRESS_EVERY_S = 30.0
PROGRESS_DIR = 'data_cache/collect_progress'


class Progress:
    """Plain periodic progress, written for a log file rather than a terminal.

    tqdm redraws with carriage returns, which in a SLURM log collapses into
    one unreadable line. This prints a whole line on a time interval instead,
    so `cat` and `tail -f` both read naturally, and mirrors the latest line to
    a single-line status file so `cat` of that shows current state without
    scrolling through a run's worth of history.

    Time-gated rather than count-gated: the rate varies by two orders of
    magnitude between the GPU and software paths, so any fixed count is
    either far too chatty or far too quiet on one of them.
    """

    def __init__(self, total, label, every=PROGRESS_EVERY_S):
        self.total, self.label, self.every = total, label, every
        self.t0 = self.last = time.time()
        self.n = 0
        os.makedirs(PROGRESS_DIR, exist_ok=True)
        self.path = os.path.join(PROGRESS_DIR, f'{label}.txt')
        self._emit(force=True)

    def update(self, k=1):
        self.n += k
        if time.time() - self.last >= self.every:
            self._emit()

    def _emit(self, force=False):
        now = time.time()
        self.last = now
        el = now - self.t0
        rate = self.n / el if el > 0 and self.n else 0.0
        eta = (self.total - self.n) / rate if rate > 0 else float('nan')
        pct = 100.0 * self.n / max(self.total, 1)
        line = (f'[{self.label}] {self.n:,}/{self.total:,} ({pct:5.1f}%)  '
                f'elapsed {self._hms(el)}  rate {rate:6.2f} pos/s  '
                f'eta {self._hms(eta)}')
        print(line, flush=True)
        try:
            with open(self.path, 'w') as f:
                f.write(line + '\n')
        except OSError:
            pass                       # progress must never break collection

    def done(self):
        self._emit(force=True)

    @staticmethod
    def _hms(sec):
        if not math.isfinite(sec):
            return '--:--:--'
        sec = int(sec)
        return f'{sec // 3600:d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}'


def flush_batch(images, meta, dataset):
    """Extract features for all images in the batch in parallel and log each as an observation.

    Each descriptor block (hog / color_hist / spatial) is saved as its own
    per-heading field. Lidar is a 360-degree scan that already covers all
    directions from one reading, so we log it *once per position* (only
    when lidar_scan is not None in the meta tuple) instead of broadcasting
    the same scan to every heading row. The eight boundary-cell
    activations derived from that scan go on the same rows, for the same
    reason.
    """
    with ThreadPoolExecutor() as executor:
        feature_dicts = list(executor.map(_extractor, images))
    for (x, y, theta, landmark_mask, landmark_azimuths, lidar_scan), fd in zip(meta, feature_dicts):
        kwargs = dict(x=x, y=y, theta=theta,
                       landmark_mask=landmark_mask,
                       landmark_azimuths=landmark_azimuths,
                       **fd)
        if lidar_scan is not None:
            kwargs['lidar'] = lidar_scan
            kwargs['bvc'] = _bvc.activate(lidar_scan, heading_index=0)
        dataset.add_observation(**kwargs)


# True once an environment has been loaded into Webots. Tracked separately
# from the loop index because a maze can be skipped as already-collected,
# and reset_environment() is only valid after something has been loaded.
env_loaded = False

for maze_index, maze in enumerate(maze_files):
    print(f"\n{'='*50}")
    print(f"Collecting data: {maze}  ({maze_index + 1}/{len(maze_files)})")
    print(f"{'='*50}")

    # REALM_OUT_NAME renames the dataset without renaming the arena, so a
    # second grid over the SAME world -- the alpha study's held-out
    # positions, say -- does not overwrite the collection everything else
    # was fitted on.
    out_path = 'data/vpce/collect_data/' + (
        os.environ.get('REALM_OUT_NAME') or maze)
    # The skip is existence-only: it cannot tell a current dataset from one
    # collected before the landmarks were resized, or from a truncated file
    # left by a killed job. REALM_FORCE=1 recollects and overwrites.
    if os.path.exists(out_path + '.h5') and not os.environ.get('REALM_FORCE'):
        print(f"Already collected, skipping: {out_path}.h5")
        print("  (set REALM_FORCE=1 to recollect and overwrite)")
        continue
    if os.path.exists(out_path + '.h5'):
        print(f"REALM_FORCE set -- overwriting {out_path}.h5")

    # Load (or reload) the environment for this maze
    if env_loaded:
        robot.reset_environment()
    robot.load_environment(arena_xml(maze), floor_texture='carpet')
    env_loaded = True

    # REALM_POSITIONS points the capture at an arbitrary grid for this
    # world. The arena still supplies the geometry and the textures; only
    # where the robot stands changes.
    positions_path = os.environ.get('REALM_POSITIONS') or arena_positions(maze)
    if not os.path.exists(positions_path):
        if os.environ.get('REALM_POSITIONS'):
            raise SystemExit(f'REALM_POSITIONS={positions_path} does not exist')
        positions_path = os.path.join(os.path.dirname(positions_path),
                                      POSITIONS_FILE_FALLBACK)
    positions = pd.read_csv(positions_path)
    print(f"Positions: {positions_path}   ({len(positions)} points)")

    dataset = PovDataset()
    batch_images = []
    batch_meta   = []  # (x, y, theta, landmark_mask, landmark_azimuths) per image, parallel to batch_images

    pbar = Progress(len(positions), maze)
    for _, pos in positions.iterrows():
        robot.teleport_robot(x=pos.x, y=pos.y, theta=pos.theta)
        images, landmark_masks, landmark_azimuths, lidar_scan = robot.capture_pov_images(thetas)
        batch_images.extend(images)
        # Attach the lidar scan only to the first (north-facing) heading
        # row per position; every other row carries None so the lidar
        # field ends up with exactly one entry per location.
        batch_meta.extend(
            (pos.x, pos.y, theta, mask, azimuths,
             lidar_scan if i == 0 else None)
            for i, (theta, mask, azimuths) in enumerate(
                zip(thetas, landmark_masks, landmark_azimuths))
        )

        if len(batch_meta) >= BATCH_SIZE * len(thetas):
            flush_batch(batch_images, batch_meta, dataset)
            batch_images, batch_meta = [], []

        pbar.update(1)
    pbar.done()

    if batch_images:
        flush_batch(batch_images, batch_meta, dataset)

    dataset.save_dataset(out_path)
    print(f"Saved: {out_path}")

# Quit rather than reset. simulationReset() restarts the controllers, which
# unattended means this script runs again, skips every already-collected
# maze, and resets once more -- forever. Quitting also lets a batch job
# finish instead of sitting until its walltime expires.
quit_webots(0)
