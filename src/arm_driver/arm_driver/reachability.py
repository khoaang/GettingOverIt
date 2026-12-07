"""Which points the arm can reach from where its base is, and a precomputed map of them.

Everything here is in the base frame (see kinematics.py). Pure functions, no ROS:

    reachable(0.20, 0.05, 0.03)          # -> best grasp pitch (rad) or None
    m = ReachMap.build(z=0.03)           # grid over the table, cached to ~/.cache by default
    m.reachable(0.20, 0.05)              # fast lookup
    strain(0.30, 0.0, 0.03, pitch)       # how close to full extension: 0 good, large bad

Measured limits (trust these over the model if they disagree): reach ~33 cm at table height,
minimum 12-14.5 cm, comfortable picks 13-31 cm, straight-down grasps only ~12-16 cm out, base
yaw +-90 deg (anything even slightly behind the side axis is unreachable).
"""
import math
import os
import pickle

import numpy as np

from arm_driver import kinematics as k

D = math.radians
FENCE_X = -0.04          # every joint stays in front of this (the driver rejects < -0.05)
COMFORT_R = (0.13, 0.31)  # radii where picks have worked reliably


def ik_fenced(x, y, z, pitch):
    j = k.ik_exact(x, y, z, pitch)
    if j and min(p[0] for p in k.chain_points(*(j[n] for n in k.IK_JOINTS)).values()) >= FENCE_X:
        return j
    return None


def manipulability(joints):
    """The elbow factor of Yoshikawa's measure sqrt(det(J J^T)), for a pose with the gripper pitch
    fixed by the task. J maps (base, shoulder, elbow, wrist) to (x, y, z, pitch) and its
    determinant is r L2 L3 sin(elbow). The reach r only matters close to the base axis, which the
    task keeps away from, so this is |sin(elbow)|: zero with the arm straight (or folded flat)."""
    return abs(math.sin(joints['elbow']))


def strain(x, y, z, pitch):
    """How awkward reaching (x, y, z) at this pitch is: 0 with the elbow square, growing without
    bound toward full extension, where the arm is slow to correct and lands short. None if out of
    reach."""
    j = ik_fenced(x, y, z, pitch)
    return None if j is None else 1 / max(manipulability(j), 0.05) - 1


def easiest(x, y, z, pitches=range(-90, 1, 5)):
    """Gripper pitch (rad) at which reaching (x, y, z) strains the arm least, else None: for when
    the pitch doesn't matter, as when dropping something into a bowl."""
    tried = [(strain(x, y, z, D(p)), D(p)) for p in pitches]
    tried = [t for t in tried if t[0] is not None]
    return min(tried)[1] if tried else None


def reachable(x, y, z, pitches=range(-90, 1, 5), comfort=True):
    """Steepest gripper pitch (rad) at which (x, y, z) is reachable, else None.

    Steep (top-down) grasps are tried first; they disturb objects least. With comfort=True the
    point must also lie in COMFORT_R, the band where real picks have worked.
    """
    r = math.hypot(x, y)
    if comfort and not COMFORT_R[0] <= r <= COMFORT_R[1]:
        return None
    if x < 0:          # behind the side axis: base yaw would exceed +-90 deg
        return None
    for p in pitches:
        if ik_fenced(x, y, z, D(p)):
            return D(p)
    return None


class ReachMap:
    """Boolean grid of reachable (x, y) at one height, for planners that query a lot."""

    def __init__(self, z, xs, ys, ok):
        self.z, self.xs, self.ys, self.ok = z, xs, ys, ok

    @classmethod
    def build(cls, z=0.03, res=0.01, extent=0.36, cache=True):
        path = os.path.expanduser(f'~/.cache/goi_reachmap_z{z:.3f}_r{res:.3f}.pkl')
        if cache and os.path.exists(path):
            with open(path, 'rb') as f:
                return pickle.load(f)
        xs = np.arange(0.0, extent + 1e-9, res)
        ys = np.arange(-extent, extent + 1e-9, res)
        ok = np.array([[reachable(x, y, z) is not None for x in xs] for y in ys])
        m = cls(z, xs, ys, ok)
        if cache:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'wb') as f:
                pickle.dump(m, f)
        return m

    def reachable(self, x, y):
        i = int(round((y - self.ys[0]) / (self.ys[1] - self.ys[0])))
        j = int(round((x - self.xs[0]) / (self.xs[1] - self.xs[0])))
        return 0 <= i < len(self.ys) and 0 <= j < len(self.xs) and bool(self.ok[i, j])

    def ascii(self):
        """Quick look in a terminal: '#' reachable, '.' not; x up the page, y left to right."""
        return '\n'.join(''.join('#' if self.ok[i, j] else '.' for i in range(len(self.ys) - 1, -1, -1))
                         for j in range(len(self.xs) - 1, -1, -1))


if __name__ == '__main__':
    print(ReachMap.build(cache=False).ascii())
