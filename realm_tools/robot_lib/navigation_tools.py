import math
import numpy as np
from scipy.special import softmax

# ---------------------------------------------------------------------------
# The 45-degree wedge geometry, defined once.
#
# Everything that carves the lidar scan into eight directions takes these:
# the action mask (`MyRobot.get_possible_actions`), and the boundary-cell
# population in `place_cell_lib/boundary_cells.py`. They have to agree beam
# for beam -- a cell that says "wall ahead" over a different span of beams
# than the mask that refuses to drive there is two opinions about one wall,
# and the disagreement is invisible to every check downstream.
#
# Beam 180 of the 360-beam Webots scan looks straight ahead and the index
# advances CLOCKWISE, so the centres below run front, front-right, right,
# ... That ordering is load-bearing: `get_possible_actions` converts wedge
# position b into an allocentric action index as (heading - b) % 8, which is
# only correct for a clockwise sweep.
# ---------------------------------------------------------------------------

N_ACTIONS = 8

# Half-width in degrees. 22 gives 45 beams a wedge on a 360-beam scan, so
# the eight wedges tile the circle exactly: no overlap, no gap.
WEDGE_HALF_WIDTH_DEG = 22

# Beam index of each wedge centre, clockwise from front.
WEDGE_CENTRE_DEG = (180, 225, 270, 315, 0, 45, 90, 135)

WEDGE_LABELS = ('Front', 'Front Right', 'Right', 'Rear Right',
                'Rear', 'Rear Left', 'Left', 'Front Left')

# ---------------------------------------------------------------------------
# The ACTION frame, which is a different thing from the wedge frame above and
# is the one anything allocentric reads.
#
# `MyRobot.action_set` turns to heading 45 * k and drives forward, and the
# compass is Webots' yaw about z: degrees anticlockwise of +x. So action k
# points along world bearing 45 * k, and +x is East. Hence the labels below,
# which run ANTICLOCKWISE -- the opposite sense to WEDGE_CENTRE_DEG, which is
# why `_to_action_frame` is a reflection as well as a rotation.
#
# They live here rather than in the figure that draws them because three
# places now label an eight-vector by direction (the study page, the boundary
# cell figure, the activation bars) and a second copy that started at North
# would mislabel every panel without failing anything.
# ---------------------------------------------------------------------------

ACTION_BEARING_DEG = tuple(45 * k for k in range(N_ACTIONS))

ACTION_LABELS = ('E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE')

ACTION_LABELS_LONG = ('east', 'north-east', 'north', 'north-west',
                      'west', 'south-west', 'south', 'south-east')

# Reading order for a compass display: north at the top, then clockwise. The
# values are ACTION indices, so `[ACTION_LABELS[i] for i in COMPASS_ORDER]`
# is N, NE, E, SE, S, SW, W, NW. Index order is the wire format and compass
# order is the human one; keeping both here means no figure has to re-derive
# the permutation.
COMPASS_ORDER = (2, 1, 0, 7, 6, 5, 4, 3)

# How that compass sits in a 3x3 montage, row-major from the top-left, with
# None for the middle. Used by anything that lays the eight directions out
# spatially instead of in a row.
COMPASS_GRID_3X3 = (3, 2, 1,
                    4, None, 0,
                    5, 6, 7)

# How much farther than one action length a direction must be clear before
# the robot will take it. The robot has to arrive with room to turn, not
# just room to stop, so the clearance is the action length plus this.
ACTION_CLEARANCE_MARGIN = 0.25


def action_clearance(action_length):
    """The range a wedge must exceed for its action to count as available.

    One number, derived from the robot's own action length. Both the hard
    action mask and the boundary cells' tuning scale come from here, which
    is what ties a cell's half-maximum to the range at which its action
    stops being allowed.
    """
    return float(action_length) + ACTION_CLEARANCE_MARGIN


class RelativeDistances:
    def __init__(self, lidar_range_image, window=WEDGE_HALF_WIDTH_DEG):
        self.window = window
        self.lidar_range_image = lidar_range_image
        self.bin_indices = {}

        def get_range(center):
            start = (center - window) % 360
            end = (center + window) % 360
            self.bin_indices[center] = (start, end)
            if start <= end:
                return lidar_range_image[start:end + 1]
            else:
                return lidar_range_image[start:] + lidar_range_image[:end + 1]

        # Clockwise ordering from front, derived from WEDGE_CENTRE_DEG so
        # the order cannot drift from the constant the boundary cells read.
        self.distance_bins = [get_range(c) for c in WEDGE_CENTRE_DEG]

        (self.front_distances,
         self.front_right_distances,
         self.right_distances,
         self.rear_right_distances,
         self.rear_distances,
         self.rear_left_distances,
         self.left_distances,
         self.front_left_distances) = self.distance_bins

    def __str__(self):
        output = ["Distance Bin Ranges (index-based):"]
        for label, center in zip(WEDGE_LABELS, WEDGE_CENTRE_DEG):
            start, end = self.bin_indices[center]
            output.append(f"{label:<13}: start = {start}, end = {end}")
        return "\n".join(output)


# Function to calculate the angle and distance between two points (x1,y1) and (x2,y2)
def calculate_motion_vector(x1, y1, x2, y2):
    theta = int(math.degrees(math.atan2((y2 - y1), (x2 - x1))))
    if theta < 0:
        theta += 360
    magnitude = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    return np.array([theta, magnitude])

def add_motion_bias(available_actions, previous_action_index):
    if previous_action_index == -1:
        return available_actions
    else:
        action_distribution = [i for i in available_actions]
        # Previous action bias
        action_distribution[previous_action_index] += 3
        # Adjacent action bias
        action_distribution[(previous_action_index - 1) % 8] += 2
        action_distribution[(previous_action_index + 1) % 8] += 2
        # Orthogonal action bias
        action_distribution[(previous_action_index - 2) % 8] += 1
        action_distribution[(previous_action_index + 2) % 8] += 1
        # Eliminate not available actions
        action_distribution = np.multiply(action_distribution, available_actions)
    return action_distribution

def apply_softmax(action_distrabution):
    return softmax(action_distrabution)