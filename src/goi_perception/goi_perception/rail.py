"""Rail geometry and desk <-> base frame transforms. Pure Python, no ROS.

    rail = Rail()                       # reads goi_bringup/config/rail.yaml
    s = rail.position(base_x, base_y)   # how far along the rail the base is
    p_base = desk_to_base(p_desk, base_pose)

base_pose is (x, y, yaw): the base frame's origin and heading in the desk frame.
"""
import math
import os

import numpy as np
import yaml


def config_path(name):
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory('goi_bringup'), 'config', name)


class Rail:
    def __init__(self, path=None):
        cfg = yaml.safe_load(open(path or config_path('rail.yaml')))['rail']
        self.origin = np.array(cfg['origin'], float)
        d = np.array(cfg['dir'], float)
        self.dir = d / np.linalg.norm(d)
        self.s_min, self.s_max = float(cfg['s_min']), float(cfg['s_max'])

    def position(self, x, y):
        """Desk xy of the base -> rail position s (m)."""
        return float(np.dot(np.array([x, y]) - self.origin, self.dir))

    def base_xy(self, s):
        """Rail position -> desk xy of the base (assumes the base sits on the rail line)."""
        return self.origin + s * self.dir

    def clamp(self, s):
        return min(max(s, self.s_min), self.s_max)


def desk_to_base(p, base_pose):
    """Desk-frame point (x, y, z) -> base frame, for a base at base_pose (x, y, yaw)."""
    bx, by, yaw = base_pose
    dx, dy = p[0] - bx, p[1] - by
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * dx + s * dy, -s * dx + c * dy, p[2])


def base_to_desk(p, base_pose):
    bx, by, yaw = base_pose
    c, s = math.cos(yaw), math.sin(yaw)
    return (bx + c * p[0] - s * p[1], by + s * p[0] + c * p[1], p[2])
