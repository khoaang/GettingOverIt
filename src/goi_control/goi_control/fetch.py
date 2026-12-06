"""Fetch: find the cube with the wrist camera, pick it up and put it at a desk point, pushing
along the rail as needed. Only the driver has to be running.

    ros2 run goi_control fetch --place 0.20 0.45    # desk x y, m

Where things come from:
  rail position  an AprilTag flat on the table level with each end of the rail (any ids). The
                 one seen to the arm's right marks the s = 0 end, the one to its left the other,
                 so one sighting of either gives s (`rail_position_from_tag`).
  the cube       wrist_cam.find_cube projected onto the table. It is always measured in the base
                 frame from where the arm stands, so a pick doesn't depend on the rail position.
  moving         bursts of the continuous push gait on stroke odometry; a tag is read only when
                 the estimate says the base is nearly there.
The gripper is the push pad, so the cube can't be carried while the base moves. For a far target
it is set down toward the goal, the base moves past it, and it's picked up again.

The cube's desk position is written to ~/.cache/goi/fetch.json every time it is seen, picked or
put down, so the next run looks there first instead of searching the whole rail.
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import rclpy
from arm_driver import kinematics as k
from arm_driver.arm import Abort, Arm, duration, polar, solve
from arm_driver.reachability import ik_fenced, reachable
from goi_model import config
from goi_model.k210 import K210Camera
from goi_model.learm import ARM_JOINTS, LeArmOnRail
from goi_model.stroke import stroke_points
from goi_perception.rail import Rail, base_to_desk, desk_to_base
from goi_perception.wrist_cam import WristCam, find_cube, find_tags
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from goi_control.locomotion_node import PAD_GRIPPER
from goi_control.manipulation_node import GENTLE_CLOSE, MISS_MARGIN, SQUEEZE
from goi_control.planning import rail_dir_in_base, rail_target_for

D = math.radians
# Camera poses as fingertip (r, z, pitch). NEAR sees the table 14-40 cm ahead, FAR from 27 cm out.
LOOK_NEAR = (0.12, 0.10, D(-60))
LOOK_FAR = (0.14, 0.18, D(-45))
YAWS = [D(a) for a in (0, -45, 45, -80, 80)]
BACKOFF, LIFT = 0.05, 0.06
MEMORY = os.path.expanduser('~/.cache/goi/fetch.json')   # where the cube was last seen or put


def burst(err, eta, stroke_max, max_strokes, stroke_min=0.05):
    """(stroke, count) for a rail error: full strokes while far, one shorter stroke to finish.
    eta = base travel per metre of stroke. Strokes under stroke_min don't move the carriage at all."""
    want = abs(err) / eta
    n = min(max_strokes, int(want // stroke_max))
    if n == 0:
        return math.copysign(max(want, stroke_min), err), 1
    return math.copysign(stroke_max, err), n


def next_step(err, blind, tolerance, look_within):
    """What move_to does next. err: estimated distance to go; blind: True if the base has been
    pushed since the last tag reading. Far away it keeps pushing on stroke odometry and only stops
    to look for a tag once the estimate says it is close."""
    if not blind and abs(err) < tolerance:
        return 'done'
    if blind and abs(err) < look_within:
        return 'look'
    return 'push'


def cube_pose(edge, eye, size):
    """(centre xy, turn) of the cube's footprint from points along its visible bottom edges (table
    xy, in order across the picture) and the camera position.

    The two ends are corners of the square, so the centre is size/sqrt(2) from each: beyond the
    line between them by half a width when they are adjacent corners (one edge in view, seen
    face-on) and on it when they are opposite corners (two edges in view, seen corner-on).
    turn is the direction of an edge, in [0, pi/2)."""
    pts, eye = np.asarray(edge, float), np.asarray(eye, float)
    a, b = pts[0], pts[-1]
    mid, half = (a + b) / 2, np.linalg.norm(b - a) / 2
    normal = np.array([-(b - a)[1], (b - a)[0]]) / (2 * half)
    if np.dot(normal, mid - eye) < 0:
        normal = -normal
    centre = mid + normal * math.sqrt(max(0.0, size ** 2 / 2 - half ** 2))
    off = (pts - a) @ normal                    # how far each point is from the line a-b
    k = int(np.argmax(np.abs(off)))
    run = b - a
    if abs(off[k]) > 0.25 * size:               # there is a corner between them: use the longer edge
        run = max(pts[k] - a, b - pts[k], key=np.linalg.norm)
    return centre, math.atan2(run[1], run[0]) % (math.pi / 2)


def skew(approach, turn):
    """Angle between the gripper's approach direction and the nearest face of a cube, rad."""
    return abs((approach - turn + math.pi / 4) % (math.pi / 2) - math.pi / 4)


def end_tags(rail_cfg):
    """Rail coordinates of the two end tags. The rail starts half a carriage before s = 0; one tag
    sits `tag_inset` inside that end and the other `tag_span` further along."""
    inset = rail_cfg.get('tag_inset', 0.0)
    first = -rail_cfg['carriage'] / 2 + inset
    return first, first + rail_cfg.get('tag_span', rail_cfg['length'] - 2 * inset)


def rail_position_from_tag(along, rail_cfg):
    """Rail position s from one end tag seen `along` m up the rail from the base (+ = toward s_max).
    The base is always between the two tags, so the sign of `along` says which one this is."""
    first, second = end_tags(rail_cfg)
    return (second if along > 0 else first) - along


def hop(s, s_goal, rail, hop_x, hop_y):
    """Carrying toward s_goal: where to set the cube down (desk xy) and where the base goes next.
    The cube ends up at most hop_y to either side of both base positions."""
    sign = 1.0 if s_goal > s else -1.0
    forward = np.array([rail.dir[1], -rail.dir[0]])
    drop = rail.base_xy(s) + sign * hop_y * rail.dir + hop_x * forward
    s_next = s_goal if abs(s_goal - s) <= 2 * hop_y else s + sign * 2 * hop_y
    return (float(drop[0]), float(drop[1])), rail.clamp(s_next)


def k210_port(port):
    """The K210's serial port. 'auto': the only USB serial port that isn't the arm's."""
    if port != 'auto':
        return port
    arm = os.path.realpath(config.load('driver.yaml')['arm_driver']['ros__parameters']['port'])
    others = sorted({os.path.realpath(p) for p in glob.glob('/dev/ttyUSB*')} - {arm})
    if len(others) != 1:
        raise Abort(f'expected one USB serial port besides the arm ({arm}), found {others or "none"}')
    return others[0]


def recall(path=MEMORY):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def remember(cube, path=MEMORY):
    """cube: desk (x, y), or None while it's in the gripper."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump({'cube': None if cube is None else [round(float(v), 3) for v in cube],
                   'in_gripper': cube is None, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}, f)


class Fetch:
    def __init__(self, node):
        self.arm = Arm(node, spin=True)
        self.arm.wait(1.0)
        self.arm.wait_for_joints()      # the driver holds the arm's port, so the other one is the K210
        self.cfg = config.load('fetch.yaml')
        self.loco = config.load('nodes.yaml')['locomotion']['ros__parameters']
        self.eta = float(config.load('model.yaml')['filter']['eta0'])
        self.rail = Rail()
        self.rail_cfg = config.load('rail.yaml')['rail']
        self.tag_x = 0.20       # how far in front of the rail the tags are; updated when one is seen
        self.model = LeArmOnRail()
        self.eye = K210Camera(self.model)
        self.cam = WristCam(k210_port(self.cfg['port']))
        self.log = node.get_logger().info
        self.s = None           # rail position, m
        self.holding = False

    # --- seeing -----------------------------------------------------------
    def look(self, pose, yaw):
        """Point the camera and take a picture. (image, q) or None if the pose is out of reach."""
        r, z, pitch = pose
        j = solve(r * math.cos(yaw), r * math.sin(yaw), z, pitch)
        if j is None:
            return None
        if not self.holding:
            self.arm.open_gripper(300)      # closed fingers cover the bottom of the picture
        self.arm.move(900, **j)
        self.arm.wait(0.4)
        return self.cam.photo(), self.model.q(**{n: self.arm.joints[n] for n in ARM_JOINTS})

    def on_table(self, uv, q):
        """Pixel -> base-frame xy on the table."""
        return self.eye.pixel_to_desk(q, uv, z=self.cfg['table_z'])[:2]

    def views(self, targets):
        """(pose, yaw) to try: aimed at the expected base-frame points first, then a sweep."""
        aimed = []
        for x, y in sorted(targets, key=lambda p: abs(math.hypot(*p) - 0.30)):
            if x > 0.03:
                aimed.append((LOOK_NEAR if math.hypot(x, y) < 0.27 else LOOK_FAR, math.atan2(y, x)))
        return aimed + [(pose, yaw) for pose in (LOOK_FAR, LOOK_NEAR) for yaw in YAWS]

    def locate(self, max_jump=None):
        """Rail position from whichever end tag can be seen. A reading more than max_jump from the
        current estimate is taken for a misdetection and skipped."""
        expected = [] if self.s is None else [(self.tag_x, tag - self.s) for tag in end_tags(self.rail_cfg)]
        for pose, yaw in self.views(expected):
            seen = self.look(pose, yaw)
            if seen is None:
                continue
            img, q = seen
            found = []
            for uv in find_tags(img).values():
                p = self.on_table(uv, q)
                s = rail_position_from_tag(float(np.dot(p, rail_dir_in_base(self.rail, 0.0))), self.rail_cfg)
                if max_jump is not None and abs(s - self.s) > max_jump:
                    self.log(f'ignoring a tag reading of {s * 100:.0f} cm')
                elif self.rail.s_min - 0.05 <= s <= self.rail.s_max + 0.05:
                    found.append(s)
                    self.tag_x = float(p[0])
            if found:
                self.s = self.rail.clamp(float(np.mean(found)))
                self.log(f'rail position {self.s * 100:.1f} cm')
                return self.s
        raise Abort('no rail tag in view (one flat on the table at each end of the rail?)')

    def find_here(self, expected=None):
        """The cube in the base frame, (x, y, turn), looking from where the arm stands. None if not seen."""
        yaws = ([math.atan2(expected[1], expected[0])] if expected else []) + YAWS
        for yaw in yaws:
            seen = self.look(LOOK_NEAR, yaw)
            if seen is None:
                continue
            img, q = seen
            edge = find_cube(img)
            if edge is None:
                continue
            centre, turn = cube_pose([self.on_table(uv, q) for uv in edge], self.eye.pose(q)[:2, 3],
                                     self.cfg['cube'])
            self.log(f'cube at {centre[0] * 100:.1f}, {centre[1] * 100:.1f} cm from the base, '
                     f'turned {math.degrees(turn):.0f} deg')
            if self.s is not None:
                remember(self.in_desk(centre))
            return float(centre[0]), float(centre[1]), turn
        return None

    def search(self):
        """Look from here, then from stations along the rail. Returns the cube in the base frame."""
        p = self.find_here()
        for s in np.arange(self.rail.s_min + 0.08, self.rail.s_max, 0.25):
            if p is not None:
                return p
            self.move_to(float(s), tolerance=0.06)     # anywhere near the station will do
            p = self.find_here()
        if p is None:
            raise Abort('cube not found anywhere along the rail')
        return p

    # --- moving -----------------------------------------------------------
    def gait(self, delta, n):
        """n push strokes back to back, each sweeping the pad `delta` m (sign = base direction)."""
        L, ms = self.loco, self.cfg['gait']
        pitch, z_dn, z_up = D(L['pad_pitch']), L['desk_z'] - L['press'], L['desk_z'] + L['lift']
        a, b = stroke_points(delta, rail_dir_in_base(self.rail, 0.0), L['pad_r'], 2)
        legs = [((*a, z_up), (*a, z_dn), ms['plant']), ((*a, z_dn), (*b, z_dn), ms['push']),
                ((*b, z_dn), (*b, z_up), ms['lift']), ((*b, z_up), (*a, z_up), ms['back'])]
        cycle = JointTrajectory(joint_names=list(k.IK_JOINTS))
        t = 0.0
        for p, q, leg_ms in legs:
            steps = max(1, round(leg_ms / 100))
            for i in range(1, steps + 1):
                j = ik_fenced(*(u + (v - u) * i / steps for u, v in zip(p, q)), pitch)
                if j is None:
                    raise Abort(f'gait leaves the workspace near y={q[1] * 100:.0f} cm (stroke too long?)')
                t += leg_ms / steps
                cycle.points.append(JointTrajectoryPoint(positions=[float(j[x]) for x in k.IK_JOINTS],
                                                         time_from_start=duration(t)))
        self.arm.close_gripper(position=PAD_GRIPPER)
        self.arm.transfer(polar(*a, z_up, pitch), 1000)
        for _ in range(n):
            self.arm.pub.publish(cycle)
            self.arm.commanded.update(zip(k.IK_JOINTS, cycle.points[-1].positions))
            self.arm.wait(t / 1000 + 0.08)
        self.arm.go(polar(*a, L['desk_z'] + 0.04, pitch), 300, exact_pitch=True)
        self.arm.to_rest(900)

    def move_to(self, s_goal, tolerance=None):
        """Push to s_goal. Between tag readings the position is stroke odometry (eta x stroke)."""
        s_goal, tolerance = self.rail.clamp(s_goal), tolerance or self.cfg['tolerance']
        fix, pushed = self.s, 0.0       # last tag reading, and metres of stroke since
        for _ in range(12):
            step = next_step(s_goal - self.s, pushed != 0.0, tolerance, self.cfg['look_within'])
            if step == 'done':
                return
            if step == 'look':
                moved = self.locate(max_jump=0.12 + 0.6 * abs(pushed)) - fix
                if abs(pushed) > 0.05:
                    # Clean runs gave 0.46-0.63. Clamped so one stuck or misread burst can't skew it.
                    self.eta = min(0.8, max(0.35, 0.5 * self.eta + 0.5 * moved / pushed))
                fix, pushed = self.s, 0.0
                continue
            delta, n = burst(s_goal - self.s, self.eta, self.loco['stroke_max'], self.cfg['max_strokes'])
            self.log(f'{n} x {delta * 100:+.0f} cm strokes toward {s_goal * 100:.0f} cm')
            self.gait(delta, n)
            self.s = self.rail.clamp(self.s + self.eta * delta * n)
            pushed += delta * n
        raise Abort(f'stuck near {self.s * 100:.0f} cm, wanted {s_goal * 100:.0f} cm')

    # --- hands ------------------------------------------------------------
    def grasp_plan(self, x, y, z, comfort=True):
        pitch = reachable(x, y, z, comfort=comfort)
        if pitch is None:
            raise Abort(f'({x * 100:.0f}, {y * 100:.0f}) cm from the base is out of reach')
        r, yaw, zz, p = polar(x, y, z, pitch, BACKOFF)
        # The approach and the lift may tilt the gripper a little (Arm.go), the grasp itself may not.
        if solve(r * math.cos(yaw), r * math.sin(yaw), zz, p) is None or solve(x, y, z + LIFT, pitch) is None:
            raise Abort(f'no approach to ({x * 100:.0f}, {y * 100:.0f}) cm')
        return pitch

    def pick_here(self, x, y):
        z, r = self.cfg['grasp_z'], math.hypot(x, y)
        # The arm lands ~5 mm short of a far target, so aim just past the centre. If that is out
        # of reach, settle for less of the cube.
        for past in (0.005, 0.0, -0.005, -0.01):
            gx, gy = x * (r + past) / r, y * (r + past) / r
            if reachable(gx, gy, z, comfort=False) is not None:
                break
        x, y = gx, gy
        pitch = self.grasp_plan(x, y, z, comfort=False)
        self.arm.to_rest(1000)
        self.arm.open_gripper()
        self.arm.transfer(polar(x, y, z, pitch, BACKOFF))
        self.arm.go(polar(x, y, z, pitch), 800, exact_pitch=True)
        self.arm.close_gripper(position=GENTLE_CLOSE)
        self.arm.wait(0.4)
        contact = self.arm.joints['gripper']
        if contact > GENTLE_CLOSE - MISS_MARGIN:
            self.arm.open_gripper()
            self.arm.go(polar(x, y, z, pitch, BACKOFF), 600)
            self.arm.to_rest()
            raise Abort('gripper closed on nothing')
        self.arm.close_gripper(ms=300, position=contact + SQUEEZE)
        self.arm.go(polar(x, y, z + LIFT, pitch), 700)
        self.arm.to_rest()
        self.holding = True
        remember(None)

    def put_here(self, x, y):
        z = self.cfg['grasp_z'] + 0.01
        pitch = self.grasp_plan(x, y, z)
        self.arm.transfer(polar(x, y, z, pitch))
        self.arm.open_gripper()
        self.holding = False
        remember(self.in_desk((x, y)))
        self.arm.go(polar(x, y, z, pitch, BACKOFF), 600)
        self.arm.to_rest()

    def in_base(self, p_desk):
        return desk_to_base((*p_desk, 0.0), (*self.rail.base_xy(self.s), 0.0))[:2]

    def in_desk(self, p_base):
        return base_to_desk((*p_base, 0.0), (*self.rail.base_xy(self.s), 0.0))[:2]

    def find(self):
        """The cube in the base frame: where it was last left if that is remembered, else a search."""
        last = recall().get('cube')
        if last:
            self.log(f'last left the cube at desk ({last[0] * 100:.0f}, {last[1] * 100:.0f}) cm')
            if reachable(*self.in_base(last), self.cfg['grasp_z']) is None:
                s = rail_target_for((*last, self.cfg['grasp_z']), self.rail, self.s)
                if s is not None:
                    self.move_to(s, tolerance=0.06)
            cube = self.find_here(self.in_base(last))
            if cube is not None:
                return cube
            self.log("it isn't there any more; searching")
        return self.search()

    # --- the task ---------------------------------------------------------
    def stance(self, desk, turn):
        """Rail position to grasp the cube from: the nearest one where it is in reach and a face
        is square to the gripper (the fingers can't close across a diagonal). If no position is
        square enough, the least skew one."""
        z, limit = self.cfg['grasp_z'], math.radians(self.cfg['max_skew_deg'])
        best = None
        for s in np.arange(self.rail.s_min, self.rail.s_max + 1e-9, 0.01):
            x, y, _ = desk_to_base((*desk, 0.0), (*self.rail.base_xy(s), 0.0))
            if reachable(x, y, z, comfort=False) is None:
                continue
            off = skew(math.atan2(y, x), turn)
            cost = abs(s - self.s) + max(0.0, math.hypot(x, y) - 0.28) + (10 * off if off > limit else 0.0)
            if best is None or cost < best[0]:
                best = (cost, float(s))
        if best is None:
            raise Abort('the cube is too far from the rail')
        return best[1]

    def pick(self, cube):
        """Stand where the cube (x, y, turn in the base frame) can be grasped squarely, then pick it."""
        for _ in range(3):
            desk = self.in_desk(cube[:2])
            s_pick = self.stance(desk, cube[2])
            if abs(s_pick - self.s) < self.cfg['tolerance']:
                break
            self.move_to(s_pick)
            cube = self.find_here(self.in_base(desk)) or self.search()
        off = math.degrees(skew(math.atan2(cube[1], cube[0]), cube[2]))
        if off > self.cfg['max_skew_deg']:
            self.log(f'grasping {off:.0f} deg off square; it may slip')
        self.pick_here(*cube[:2])

    def carry_to(self, place, z):
        while True:
            goal = self.in_base(place)
            if reachable(*goal, z + 0.01) is not None:
                self.put_here(*goal)
                self.log('placed')
                return
            drop, s_next = hop(self.s, rail_target_for((*place, z), self.rail, self.s), self.rail,
                               self.cfg['hop_x'], self.cfg['hop_y'])
            self.put_here(*self.in_base(drop))
            self.move_to(s_next)
            self.pick(self.find_here(self.in_base(drop)) or self.search())

    def run(self, place):
        z = self.cfg['grasp_z']
        if rail_target_for((*place, z), self.rail, 0.0) is None:
            raise Abort('no rail position reaches the place point')
        # A run that stopped with the cube in the gripper left a note. Believe it if the fingers
        # are still held apart by something.
        grip = self.arm.joints['gripper']
        self.holding = bool(recall().get('in_gripper')) and -0.5 < grip < GENTLE_CLOSE - MISS_MARGIN
        self.locate()
        if not self.holding:
            self.pick(self.find())
        self.carry_to(place, z)


def main():
    ap = argparse.ArgumentParser(description='Pick up the cube and put it at a desk point.')
    ap.add_argument('--place', nargs=2, type=float, metavar=('X', 'Y'), help='desk frame, m')
    ap.add_argument('--where', action='store_true', help='just report the rail position')
    a, ros_args = ap.parse_known_args()
    if not a.where and a.place is None:
        ap.error('give --place X Y or --where')
    rclpy.init(args=ros_args)
    node = rclpy.create_node('fetch')
    try:
        f = Fetch(node)
        if a.where:
            f.locate()
            f.arm.to_rest()
        else:
            f.run(tuple(a.place))
    except Abort as e:
        node.get_logger().error(str(e))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
