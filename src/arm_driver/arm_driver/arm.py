"""Motion helpers for any node that drives the arm.

    arm = Arm(node)              # node is your rclpy Node
    arm.open_gripper()
    arm.go((0.20, 0.0, 0.05, math.radians(-45)), 800)   # straight line to (r, yaw, z, pitch)
    arm.glide([above, down])     # through several poses without stopping
    arm.to_rest()

Poses are in the *base* frame (the arm's kinematics frame: origin on the table under the base
axis, x forward, y left, z up, meters). A pose is (r, yaw, z, pitch): reach, base yaw, fingertip
height and gripper pitch from horizontal (-pi/2 = pointing down).

Waiting: inside an action server / MultiThreadedExecutor, other threads deliver joint_states, so
`wait` just sleeps (spin=False, the default). In a plain script that is the only thing spinning
the node, pass spin=True and `wait` spins the node itself.
"""
import bisect
import math
import time

import rclpy
from builtin_interfaces.msg import Duration
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from arm_driver import kinematics as k
from arm_driver.reachability import ik_fenced as solve_exact

D = math.radians
GRIPPER_OPEN = -1.2566
GRIPPER_CLOSED = 0.4      # past an empty-gripper close; the servo just stops on an object
# The firmware's power-on pose, in servo units (500 = middle, 0.24 deg per unit).
HOME = {name: (units - 500) * math.radians(0.24) for name, units in
        dict(base=500, shoulder=408, elbow=129, wrist_pitch=177).items()}
REST = (0.14, 0.0, 0.18, D(-45))   # compact park pose, clear of the desk and the sonar's beam
CARRY_Z = 0.12            # fingertip height for sideways moves
STEP_MS = 150             # Cartesian paths are sampled this far apart; the board interpolates
# Every move is timed by how far its busiest joint turns, so it looks the same speed whether it
# is long or short: on average CRUISE, at the fastest MAX_SPEED.
CRUISE = 2.9              # rad/s
MAX_SPEED = 3.3           # rad/s (2.2 looked violent at first; then fine, and faster asked for)
# Points per board trajectory: more arrive as several packets, which can overflow the board's
# 256-byte serial buffer, and then the move never starts.
MAX_POINTS = 16


class Abort(Exception):
    """A motion could not be planned or a check failed. Nothing further was sent."""


def solve(x, y, z, pitch):
    """IK at the requested pitch, else the nearest pitch that works and keeps the arm in front.
    Past straight down (tilted back toward the base) only if that is what was asked for."""
    for dp in sorted(range(-180, 181), key=abs):
        p = pitch + D(dp)
        if not min(-math.pi / 2, pitch) <= p <= math.pi / 2:
            continue
        j = solve_exact(x, y, z, p)
        if j:
            return j
    return None


def polar(x, y, z, pitch, back=0.0):
    """Cartesian fingertip target -> (r, yaw, z, pitch), backed off `back` m along the gripper axis."""
    r, yaw = math.hypot(x, y), math.atan2(y, x)
    return (r - back * math.cos(pitch), yaw, z - back * math.sin(pitch), pitch)


def duration(ms):
    ms = int(ms)
    return Duration(sec=ms // 1000, nanosec=(ms % 1000) * 1_000_000)


class Arm:
    def __init__(self, node, spin=False):
        self.node, self.spin = node, spin
        self.joints = {}       # measured (joint_states)
        self.joints_at = 0.0   # time.monotonic() of the last joint_states
        self.commanded = {}    # last targets we sent; paths start from here
        self.pub = node.create_publisher(JointTrajectory, 'joint_command', 10)
        node.create_subscription(JointState, 'joint_states', self._on_joints, 10)

    def _on_joints(self, msg):
        self.joints.update(zip(msg.name, msg.position))
        self.joints_at = time.monotonic()

    def report(self, kind, ms, peak):
        """Called with every move: what it is, how long it takes and its peak joint speed (rad/s).
        Replace it to keep a record."""

    def wait(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            if self.spin:
                rclpy.spin_once(self.node, timeout_sec=0.05)
            else:
                time.sleep(0.02)

    def wait_for_joints(self, timeout=5.0):
        end = time.time() + timeout
        while time.monotonic() - self.joints_at > 1.0:
            if time.time() > end:
                raise Abort('no joint_states; is the driver running?')
            self.wait(0.1)

    # --- primitives -------------------------------------------------------
    def move(self, ms=None, **joints):
        """Joint-space move (rad), then wait for it. Timed at CRUISE unless ms is given, and never
        faster than MAX_SPEED. The servos move at an even speed, so average = peak."""
        # From where it was sent and where it is: after a dropped trajectory they differ. The
        # gripper doesn't count: it is light and only ever opens or closes.
        turn = max((abs(v - src[n]) for src in (self.joints, self.commanded) for n, v in joints.items()
                    if n in src and n != 'gripper'), default=0.0)
        if ms is None:
            ms = 100 + 1000 * turn / CRUISE if turn > 0 else 500
        ms = max(ms, 1000 * turn / MAX_SPEED)
        self.report('move', ms, turn / (ms / 1000))
        self.commanded.update(joints)
        msg = JointTrajectory(joint_names=list(joints))
        msg.points = [JointTrajectoryPoint(positions=[float(v) for v in joints.values()],
                                           time_from_start=duration(ms))]
        self.pub.publish(msg)
        self.wait(ms / 1000 + 0.05)

    def open_gripper(self, ms=500):
        self.move(ms, gripper=GRIPPER_OPEN)

    def close_gripper(self, ms=600, position=GRIPPER_CLOSED):
        self.move(ms, gripper=position)

    def pose(self):
        """Current fingertip pose (r, yaw, z, pitch): last commanded, else measured."""
        src = self.commanded if all(n in self.commanded for n in k.IK_JOINTS) else self.joints
        if not all(n in src for n in k.IK_JOINTS):
            raise Abort('arm pose unknown (no joint_states yet)')
        j = [src[n] for n in k.IK_JOINTS]
        x, y, z, pitch = k.fk(*j)
        return (math.hypot(x, y), j[0], z, pitch)

    def go(self, target, ms=None, exact_pitch=False, speed=None):
        """Fingertips along a straight line in (r, yaw, z, pitch) space, eased in and out, in `ms`
        or at `speed` (see glide).

        Every waypoint is solved before anything moves (raises Abort otherwise). With
        exact_pitch=False an unreachable pitch falls back to the nearest one that works.
        """
        self.glide([target], ms, exact_pitch=exact_pitch, speed=speed)

    def glide(self, poses, ms=None, blend=0.03, exact_pitch=False, speed=None):
        """Fingertips through several (r, yaw, z, pitch) poses as one motion: it eases in at the
        start and out at the end, and each corner is rounded off from `blend` m before it to
        `blend` m after (at most half of either leg), so it doesn't stop on the way.

        Timed by how far the joints turn, not how far the fingertips go: near the edge of the
        workspace a few cm can take a lot of elbow. ms=None: at `speed` (rad/s, default CRUISE);
        never faster than MAX_SPEED. Solved in full before anything moves."""
        ik = solve_exact if exact_pitch else solve
        joints = []
        for r, yaw, z, p in rounded([self.pose()] + list(poses), blend):
            j = ik(r * math.cos(yaw), r * math.sin(yaw), z, p)
            if j is None:
                raise Abort(f'path leaves the workspace at r={r*100:.1f} cm, z={z*100:.1f} cm')
            joints.append(tuple(j[n] for n in k.IK_JOINTS))
        along = [0.0]       # radians turned by the joint that turns most, up to each sample
        for a, b in zip(joints, joints[1:]):
            along.append(along[-1] + max(abs(v - u) for u, v in zip(a, b)))
        turn = along[-1]
        if turn < 1e-3:
            return
        # Smoothstep peaks at 1.5x its average speed.
        ms = max(150 + 1000 * turn / (speed or CRUISE) if ms is None else ms, 1500 * turn / MAX_SPEED)
        self.report('glide', ms, 1.5 * turn / (ms / 1000))
        n = min(MAX_POINTS, max(2, int(ms) // STEP_MS))
        path = []
        for i in range(1, n + 1):
            t = i / n
            path.append(dict(zip(k.IK_JOINTS, at_distance(joints, along, turn * t * t * (3 - 2 * t)))))
        self.send_path(path, int(ms) // n)

    def send_path(self, path, step_ms=STEP_MS):
        msg = JointTrajectory(joint_names=list(k.IK_JOINTS))
        for i, j in enumerate(path, start=1):
            msg.points.append(JointTrajectoryPoint(positions=[float(j[n]) for n in k.IK_JOINTS],
                                                   time_from_start=duration(i * step_ms)))
        self.commanded.update(path[-1])
        self.pub.publish(msg)
        self.wait(len(path) * step_ms / 1000 + 0.1)

    # --- composites -------------------------------------------------------
    def home(self, ms=None):
        """Joint-space move to where the board puts the arm at power-on (firmware Config.h,
        SERVOn_RESET_DUTY), curled forward over the desk. The gripper is left as it is (it may be
        holding something)."""
        self.move(ms, wrist_roll=0.0, **HOME)

    def to_rest(self, ms=None):
        """Joint-space move to the compact rest pose, wrist square (safe from anywhere, incl.
        straight up)."""
        r, yaw, z, p = REST
        self.move(ms, wrist_roll=0.0, **solve(r * math.cos(yaw), r * math.sin(yaw), z, p))

    def transfer(self, target, ms=None, speed=None):
        """Up to carrying height, across and down to target (r, yaw, z, pitch), in one motion.
        If there is no such path from where the arm is, it goes by the rest pose."""
        if self.pose()[2] > 0.25:
            self.to_rest()
        try:
            self.glide(self._carry_path(target), ms, speed=speed)
        except Abort:
            self.to_rest()
            self.glide(self._carry_path(target), ms, speed=speed)

    def _carry_path(self, target):
        r, yaw, z, p = self.pose()
        path = []
        if z < CARRY_Z:
            path.append((r, yaw, CARRY_Z, p))
        if target[2] < CARRY_Z:
            path.append((target[0], target[1], CARRY_Z, target[3]))
        return path + [tuple(target)]


def gap(a, b):
    """Distance between two (r, yaw, z, pitch) poses, m. A radian of pitch counts as 5 cm."""
    return math.sqrt((b[0] - a[0]) ** 2 + ((a[0] + b[0]) / 2 * (b[1] - a[1])) ** 2 + (b[2] - a[2]) ** 2
                     + (0.05 * (b[3] - a[3])) ** 2)


def rounded(poses, blend, spacing=0.005):
    """Poses every ~5 mm along a path through `poses`, with each inner corner replaced by a
    quadratic Bezier curve from `blend` m before it to `blend` m after (at most half of either leg)."""
    pts = [tuple(poses[0])]
    for p in poses[1:]:
        if gap(pts[-1], p) > 1e-4:
            pts.append(tuple(p))

    def mix(a, b, t):
        return tuple(u + (v - u) * t for u, v in zip(a, b))

    def line(a, b):
        n = max(1, int(gap(a, b) / spacing))
        return [mix(a, b, i / n) for i in range(1, n + 1)]

    out, start = [pts[0]], pts[0]
    for prev, corner, nxt in zip(pts, pts[1:], pts[2:]):
        a = mix(corner, prev, min(0.5, blend / gap(prev, corner)))
        b = mix(corner, nxt, min(0.5, blend / gap(corner, nxt)))
        out += line(start, a)
        n = max(2, int((gap(a, corner) + gap(corner, b)) / spacing))
        out += [mix(mix(a, corner, t), mix(corner, b, t), t) for t in (i / n for i in range(1, n + 1))]
        start = b
    if len(pts) > 1:
        out += line(start, pts[-1])
    return out


def at_distance(samples, along, d):
    """The point `d` along a sampled path (`along`: distance to each sample), interpolated."""
    i = min(max(bisect.bisect_left(along, d), 1), len(along) - 1)
    span = along[i] - along[i - 1]
    t = 0.0 if span <= 0 else min(1.0, max(0.0, (d - along[i - 1]) / span))
    return tuple(u + (v - u) * t for u, v in zip(samples[i - 1], samples[i]))
