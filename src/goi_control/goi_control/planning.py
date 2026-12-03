"""Pure planning functions (no ROS, unit-tested): where to put the base. Stroke geometry is in
goi_model.stroke."""
import math

import numpy as np
from arm_driver.reachability import reachable
from goi_perception.rail import desk_to_base

PREFERRED_R = 0.21   # m; reach the planner aims for when it has a choice (middle of 13-31 cm)


def reach_from(p_desk, base_pose):
    """Grasp pitch if desk point p is reachable from a base at base_pose, else None."""
    return reachable(*desk_to_base(p_desk, base_pose))


def rail_target_for(p_desk, rail, current_s, yaw=0.0, step=0.01):
    """Rail position from which desk point p is reachable, preferring short moves and a mid-range
    reach. None if no position on the rail reaches it (needs an intermediate placement)."""
    best = None
    for s in np.arange(rail.s_min, rail.s_max + 1e-9, step):
        bx, by = rail.base_xy(s)
        if reach_from(p_desk, (bx, by, yaw)) is None:
            continue
        px, py, _ = desk_to_base(p_desk, (bx, by, yaw))
        cost = abs(s - current_s) + 0.5 * abs(math.hypot(px, py) - PREFERRED_R)
        if best is None or cost < best[0]:
            best = (cost, float(s))
    return None if best is None else best[1]


def rail_dir_in_base(rail, yaw):
    """The rail's +s direction expressed in the base frame (2-vector)."""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = rail.dir
    return np.array([c * dx + s * dy, -s * dx + c * dy])

