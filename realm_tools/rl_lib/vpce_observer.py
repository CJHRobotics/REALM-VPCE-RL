"""Turn what the robot can see right now into a place-cell activation vector.

This is the join between the fitted ensemble and the live simulation, and it
is the one place where a silent mismatch would poison everything downstream:
an observation assembled even slightly differently from the dataset the
ensemble was fitted on still has the right shape, still produces plausible
numbers, and is simply wrong. Nothing in the agent, the reward or the
learning curve would reveal it. So the invariants are spelled out here and
checked at construction rather than trusted.

Three things have to match the collection exactly.

Heading order. A location's feature vector is not one image -- it is eight,
captured at THETAS and concatenated in that order. `collect_data` writes one
row per (position, heading) in heading order, and `channels.load_channel_blocks`
reshapes (n_loc * 8, d) -> (n_loc, 8 * d). Assembling the headings in any
other order permutes the feature space and silently relocates every cell.

Descriptor construction. The same `extract_feature_dict` with the same flags,
so the blocks are the same widths in the same order.

Block scaling. `channels.assemble` divides each block by an RMS measured on
the fitted dataset. Those divisors are stored in the ensemble file and are
reapplied here through `ensemble.encode`. Re-deriving them from live
observations would put the robot at a different radius from the origin than
the centroids, which is the failure mode that is hardest to see.

A consequence worth stating: this representation is PANORAMIC. Because every
observation spans all eight headings, it is a function of where the robot is
and not of which way it faces -- which is the right property for a place
cell, and matches how the place-field paper measured them. It also means
eight camera renders per environment step, which dominates step time.
"""

import time

import numpy as np

from realm_tools.place_cell_lib.channels import (LIDAR_MAX_RANGE,
                                                 LIDAR_SENTINEL)
from realm_tools.place_cell_lib.place_cells import VisualPlaceCellEnsemble

# The collection headings, radians, in the order collect_data captured them.
# Duplicated as a literal rather than imported from the controller because
# the controller is not importable outside Webots -- but it is the same list,
# and `check_against_dataset` exists to catch them drifting apart.
THETAS = (0.0, 0.7854, 1.5708, 2.3562, 3.1416, 3.9270, 4.7124, 5.4978)

# Matches collect_data's lidar handling via channels.load_channel_blocks.
# LIDAR_MAX_RANGE and LIDAR_SENTINEL are imported above rather than set
# here: the runtime encode has to agree with the fit, and a second copy of
# the number is how that drifts.
LIDAR_HEADING_INDEX = 0


class VpceObserver:
    """Reads the robot, returns the ensemble's activation over what it sees.

    Parameters
    ----------
    ensemble : str or VisualPlaceCellEnsemble
        Path to an ensemble written by `analysis/fit_place_fields.py`, or an
        already-loaded one.
    normalize : {'row', 'minmax', None}
        Passed to the ensemble. 'row' makes each observation a population
        code summing to 1, which keeps the observation bounded in [0, 1] and
        is what the Box space in WebotsEnv assumes.
    keep_images : bool
        Hold the frames the last observation was built from on
        `last_images`, one per heading in THETAS. Off by default: only the
        mask probe wants them, and only so its figure can show the camera
        strip the activations actually came from.
    alpha, clip : float, str
        The field boundary the encoder enforces: a cell is silent where its
        response is below `alpha` of its own peak. None, the default,
        leaves whatever the ensemble file recorded, which is 0 for every
        library fitted before 2026-12-15 and so is the old behaviour.
        Passing a value overrides the file.

        A RUN AND ITS ANALYSIS MUST AGREE ON THIS. The policy learned one
        input distribution; replaying it through an observer with a
        different alpha feeds it vectors it never saw, in the right shape
        and the right range, with nothing to notice. The run's config.json
        records alpha, and eval_agent and mask_probe read it from there
        rather than defaulting.
    """

    def __init__(self, ensemble, normalize='row', keep_images=False,
                 alpha=None, clip=None):
        if isinstance(ensemble, str):
            ensemble = VisualPlaceCellEnsemble.load(ensemble)
        self.ensemble = ensemble
        self.normalize = normalize
        if alpha is not None or clip is not None:
            ensemble.set_clip(ensemble.alpha if alpha is None else alpha,
                              ensemble.clip if clip is None else clip)
        # OFF for training, where 1.2 MB of frames held across a step buys
        # nothing. The mask probe turns it on because the figure it draws
        # has the camera strip at the top, and a second capture to get
        # those frames back would be a second render of the same state --
        # and so, under a stochastic renderer, not the same frames the
        # activations came from.
        self.keep_images = keep_images
        self.last_images = None
        # Observations taken, and how many of them no cell answered at.
        self.n_observations = 0
        self.n_silent = 0

        if self.ensemble.channels is None or self.ensemble.scales is None:
            raise ValueError(
                'this ensemble has no channel configuration, so a live '
                'observation cannot be placed in its feature space. Refit it '
                'with analysis/fit_place_fields.py.')

        self.channels = tuple(self.ensemble.channels)
        self.needs_lidar = 'lidar' in self.channels
        self.visual_keys = tuple(c for c in self.channels if c != 'lidar')

        # Which descriptors to compute. Asking extract_feature_dict for a
        # block the ensemble does not use would be wasted work on every step,
        # and HOG is the expensive one.
        # Filled by blocks_from_robot: seconds spent rendering and seconds
        # spent on descriptors, for the last observation taken.
        self.last_timing = dict(capture=0.0, features=0.0, encode=0.0)

        self._flags = dict(
            use_hog='hog' in self.channels,
            use_color_hist='color_hist' in self.channels,
            use_spatial='spatial' in self.channels,
        )

    @property
    def n_cells(self):
        return self.ensemble.n_cells

    @property
    def alpha(self):
        return self.ensemble.alpha

    @property
    def clip(self):
        return self.ensemble.clip

    @property
    def silent_rate(self):
        """Share of observations at which no cell was above its level."""
        return self.n_silent / self.n_observations if self.n_observations else 0.0

    def describe_clip(self):
        """One line for a log: the boundary in force, or that there is none."""
        if not self.ensemble.alpha:
            return ('no clip: every cell answers everywhere, and the '
                    'normalization shares out the tails')
        seen = ''
        if self.n_observations:
            seen = (f'; {self.n_silent} of {self.n_observations} '
                    f'observations silent ({self.silent_rate:.1%})')
        return (f'{self.ensemble.clip} clip at alpha '
                f'{self.ensemble.alpha:g} of each cell\'s own peak' + seen)

    def check_against_dataset(self, data_path):
        """Confirm a live observation would have the fitted feature width.

        Cheap insurance, and worth running once at startup: it reads only the
        dataset's block shapes, and catches a THETAS or descriptor-flag drift
        before a training run spends hours learning from a scrambled space.
        """
        from realm_tools.place_cell_lib import channels as ch
        blocks, _ = ch.load_channel_blocks(data_path, verbose=False)
        width = sum(blocks[c].shape[1] for c in self.channels if c in blocks)
        if width != self.ensemble.feature_dim:
            raise ValueError(
                f'{data_path} assembles to {width} features for channels '
                f'{self.channels}, but the ensemble expects '
                f'{self.ensemble.feature_dim}. The ensemble and the dataset '
                f'do not belong together.')
        return True

    @staticmethod
    def _read_heading(robot):
        """Exact heading, from the rotation field rather than the compass.

        `get_robot_pose` reports the IMU compass in whole degrees, rounded;
        restoring from it would walk the robot's heading by up to half a
        degree every step. The rotation field is the value that was set.
        """
        try:
            return float(robot.robot_rotation_field.getSFRotation()[3])
        except Exception:                                   # noqa: BLE001
            import math
            return math.radians(robot.get_robot_pose()[2])

    def blocks_from_robot(self, robot):
        """Capture one panoramic observation and return it as feature blocks.

        Returns a dict shaped exactly like `channels.load_channel_blocks`
        produces for a single location: {name: (1, 8 * d)}.

        The robot's heading is restored afterwards. Capturing a panorama
        means rotating through every heading, which leaves the robot facing
        THETAS[-1]; since the action set and the lidar action mask are both
        read relative to the current heading, an unrestored observation
        would silently rotate the agent's whole action frame on every step.
        """
        # Lazily imported: image_feature_lib pulls in cv2, which the fit and
        # analysis paths deliberately avoid, and which is only needed once we
        # are actually in a simulation looking at pictures.
        from realm_tools.image_lib.image_feature_lib import extract_feature_dict

        # read_pose costs no simulation step; get_robot_pose would step,
        # and a step here is a whole render thrown away to learn a position
        # the supervisor already knows. Falls back for a stand-in robot.
        if hasattr(robot, 'read_pose'):
            x, y, heading = robot.read_pose()
        else:
            x, y, _ = robot.get_robot_pose()
            heading = self._read_heading(robot)
        # Timed in two parts and left on the observer for whoever wants it.
        # "the observation was slow" is two very different findings: eight
        # renders are the simulator's cost and depend on where the robot is
        # standing and what is in view, while eight HOG extractions are this
        # process's cost and depend on nothing but the image size. A step
        # that is slow in the first is a rendering problem; in the second,
        # a CPU one.
        t0 = time.perf_counter()
        try:
            images, _masks, _azimuths, lidar_scan = robot.capture_pov_images(
                list(THETAS), lidar_heading_index=LIDAR_HEADING_INDEX)
        finally:
            # settle=False: whatever reads a sensor next -- the action mask's
            # lidar read, or the next capture -- steps before it reads, so
            # the settling step here would render for nothing.
            try:
                robot.teleport_robot(x=x, y=y, theta=heading, settle=False)
            except TypeError:                               # stand-in robot
                robot.teleport_robot(x=x, y=y, theta=heading)
        if len(images) != len(THETAS):
            raise RuntimeError(f'expected {len(THETAS)} headings, '
                               f'got {len(images)}')
        if self.keep_images:
            self.last_images = images
        t_capture = time.perf_counter()

        per_heading = [extract_feature_dict(img, **self._flags) for img in images]
        inner = dict(getattr(robot, 'capture_timing', {}) or {})
        self.last_timing = dict(capture=t_capture - t0,
                                sim=inner.get('sim', 0.0),
                                image=inner.get('image', 0.0),
                                features=time.perf_counter() - t_capture,
                                encode=self.last_timing.get('encode', 0.0))

        blocks = {}
        for key in self.visual_keys:
            # Concatenated in heading order, matching the reshape in
            # load_channel_blocks. This is the invariant the module docstring
            # is about; do not reorder.
            blocks[key] = np.concatenate(
                [h[key] for h in per_heading]).reshape(1, -1).astype(np.float32)

        if self.needs_lidar:
            from realm_tools.place_cell_lib.channels import mask_lidar
            scan = np.asarray(lidar_scan, dtype=np.float32).reshape(1, -1)
            blocks['lidar'] = mask_lidar(scan,
                                         max_range=LIDAR_MAX_RANGE,
                                         sentinel=LIDAR_SENTINEL,
                                         with_mask_channel=True)
        return blocks

    def observe(self, robot):
        """One panoramic observation as a (n_cells,) float32 activation.

        THREE costs, not two, and the third is easy to leave out of a
        measurement. blocks_from_robot renders and extracts; encode then
        puts 58,912 features through 1,228 RBF centres, which 0a8100a
        measured at 63% of a training step before it was made cheaper. An
        earlier version of this timing split the renders from the
        descriptors and stopped there, so a slow encode would have shown up
        as a fast capture, a fast extraction, and an unexplained gap that
        nobody would have thought to look for.
        """
        blocks = self.blocks_from_robot(robot)
        t0 = time.perf_counter()
        act = self.ensemble.encode(blocks, normalize=self.normalize)
        self.last_timing['encode'] = time.perf_counter() - t0
        out = np.asarray(act[0], dtype=np.float32)
        # Counted because a clip can silence a position outright, and a
        # policy cannot tell one all-zero observation from another. The
        # share of steps that happen at such a position is the number that
        # says alpha is too high for this library, and without a count the
        # only symptom is a run that will not converge.
        self.n_observations += 1
        if not out.any():
            self.n_silent += 1
        return out
