"""Client-side motion helpers for any node that drives the arm (manipulation, locomotion, calibration).

    arm = Arm(node)              # node is your rclpy Node
    arm.open_gripper()
    arm.go((0.20, 0.0, 0.05, math.radians(-45)))   # straight line to (r, yaw, z, pitch)
    arm.to_rest()

Poses are in the *base* frame (the arm's kinematics frame: origin on the table under the base
axis, x forward, y left, z up, meters). A pose is (r, yaw, z, pitch): reach, base yaw, fingertip
height and gripper pitch from horizontal (-pi/2 = pointing down).

Waiting: inside an action server / MultiThreadedExecutor, other threads deliver joint_states, so
`wait` just sleeps (spin=False, the default). In a plain script that is the only thing spinning
the node, pass spin=True and `wait` spins the node itself.
"""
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
REST = (0.14, 0.0, 0.18, D(-45))   # compact park pose: keeps the base tag visible to the camera
CARRY_Z = 0.12            # fingertip height for sideways moves
STEP_MS = 150             # Cartesian paths are sampled this far apart; the board interpolates


class Abort(Exception):
    """A motion could not be planned or a check failed. Nothing further was sent."""


def solve(x, y, z, pitch):
    """IK at the requested pitch, else the nearest pitch that works and keeps the arm in front."""
    for dp in sorted(range(-180, 181), key=abs):
        p = pitch + D(dp)
        if not -math.pi / 2 <= p <= math.pi / 2:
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
    def move(self, ms, **joints):
        """Joint-space move (rad) over ms, then wait for it."""
        self.commanded.update(joints)
        msg = JointTrajectory(joint_names=list(joints))
        msg.points = [JointTrajectoryPoint(positions=[float(v) for v in joints.values()],
                                           time_from_start=duration(ms))]
        self.pub.publish(msg)
        self.wait(ms / 1000 + 0.25)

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

    def go(self, target, ms, exact_pitch=False):
        """Fingertips along a straight line in (r, yaw, z, pitch) space, eased in and out.

        Every waypoint is solved before anything moves (raises Abort otherwise). With
        exact_pitch=False an unreachable pitch falls back to the nearest one that works.
        """
        start, n = self.pose(), max(2, int(ms) // STEP_MS)
        ik = solve_exact if exact_pitch else solve
        path = []
        for i in range(1, n + 1):
            t = i / n
            s = t * t * (3 - 2 * t)
            r, yaw, z, p = (a + (b - a) * s for a, b in zip(start, target))
            j = ik(r * math.cos(yaw), r * math.sin(yaw), z, p)
            if j is None:
                raise Abort(f'path leaves the workspace at r={r*100:.1f} cm, z={z*100:.1f} cm')
            path.append(j)
        self.send_path(path)

    def go_xyz(self, points, pitch, step_ms=STEP_MS):
        """Fingertips through a list of base-frame (x, y, z) points at a fixed pitch, as one
        board trajectory. Used for strokes, where the line must be straight in x/y."""
        path = []
        for x, y, z in points:
            j = solve_exact(x, y, z, pitch)
            if j is None:
                raise Abort(f'({x*100:.1f}, {y*100:.1f}, {z*100:.1f}) cm unreachable at pitch '
                            f'{math.degrees(pitch):.0f} deg')
            path.append(j)
        self.send_path(path, step_ms)

    def send_path(self, path, step_ms=STEP_MS):
        msg = JointTrajectory(joint_names=list(k.IK_JOINTS))
        for i, j in enumerate(path, start=1):
            msg.points.append(JointTrajectoryPoint(positions=[float(j[n]) for n in k.IK_JOINTS],
                                                   time_from_start=duration(i * step_ms)))
        self.commanded.update(path[-1])
        self.pub.publish(msg)
        self.wait(len(path) * step_ms / 1000 + 0.15)

    # --- composites -------------------------------------------------------
    def to_rest(self, ms=1500):
        """Joint-space move to the compact rest pose (safe from anywhere, incl. straight up)."""
        r, yaw, z, p = REST
        self.move(ms, **solve(r * math.cos(yaw), r * math.sin(yaw), z, p))

    def transfer(self, target, ms=1500):
        """Rise to carrying height, sweep across, then descend to target (r, yaw, z, pitch)."""
        if self.pose()[2] > 0.25:
            self.to_rest()
        r, yaw, z, p = self.pose()
        if z < CARRY_Z:
            self.go((r, yaw, CARRY_Z, p), 600)
        self.go((target[0], target[1], max(target[2], CARRY_Z), target[3]), ms)
        if target[2] < CARRY_Z:
            self.go(target, 700)
