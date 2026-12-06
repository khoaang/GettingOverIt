"""Fetch: find something with the wrist camera, pick it up and put it somewhere, pushing along
the rail as needed. Only the driver has to be running (plus host/detector_server.py for anything
but the cube).

    ros2 run goi_control fetch --place 0.20 0.45           # the cube, to desk x y (m)
    ros2 run goi_control fetch --pick pen --into bowl      # found by name
    ros2 run goi_control fetch --where                     # just report the rail position

Where things come from:
  rail position  an AprilTag flat on the table level with each end of the rail (any ids). The
                 one seen to the arm's right marks the s = 0 end, the one to its left the other,
                 so one sighting of either gives s (`rail_position_from_tag`).
  the object     the cube by colour (wrist_cam.find_cube), anything else by name (the YOLO-World
                 detector, then wrist_cam.find_rod for its direction), projected onto the table.
                 Always measured in the base frame from where the arm stands, so a pick doesn't
                 depend on the rail position.
  moving         bursts of the continuous push gait on stroke odometry; a tag is read only when
                 the estimate says the base is nearly there.
The fingers have to close across the object, so the base stands where it is roughly lined up and
the wrist rolls the rest of the way. The gripper is also the push pad, so nothing is carried while
the base moves: for a far target the object is set down toward the goal, the base moves past it,
and it is picked up again.

Where each thing was last seen or put is kept in ~/.cache/goi/fetch.json, so the next run looks
there first instead of searching the whole rail.
"""
import argparse
import glob
import json
import math
import os
import time
import urllib.request

import cv2
import numpy as np
import rclpy
from arm_driver import kinematics as k
from arm_driver.arm import GRIPPER_OPEN, Abort, Arm, duration, polar, solve
from arm_driver.reachability import ik_fenced, reachable
from goi_model import config
from goi_model.k210 import K210Camera
from goi_model.learm import ARM_JOINTS, LeArmOnRail
from goi_model.stroke import stroke_points
from goi_perception.rail import Rail, base_to_desk, desk_to_base
from goi_perception.wrist_cam import WristCam, find_cube, find_rod, find_tags
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from goi_control.locomotion_node import PAD_GRIPPER
from goi_control.planning import rail_dir_in_base, rail_target_for

D = math.radians
# Camera poses as fingertip (r, z, pitch). NEAR sees the table 14-40 cm ahead, FAR from 27 cm out.
LOOK_NEAR = (0.12, 0.10, D(-60))
LOOK_FAR = (0.14, 0.18, D(-45))
YAWS = [D(a) for a in (0, -45, 45, -80, 80)]
BACKOFF, LIFT = 0.05, 0.06
HALF_OPEN = 0.03        # fingertip to gripper centreline with the gripper open, m
# Gap between the fingertips = 2 FINGER sin(SHUT - gripper angle). Fitted to the gripper open
# (7.1 cm at -1.26 rad) and stopped on the 4.3 cm cube (0.02 rad); it then puts an 8 mm pen at
# 0.52 rad, where the gripper did stop on one.
FINGER, SHUT = 0.0374, 0.63
MEMORY = os.path.expanduser('~/.cache/goi/fetch.json')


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
    i = int(np.argmax(np.abs(off)))
    run = pts
    if abs(off[i]) > 0.25 * size:               # there is a corner between them: use the longer edge
        run = max(pts[:i + 1], pts[i:], key=lambda e: np.linalg.norm(e[-1] - e[0]))
    along = np.linalg.svd(run - run.mean(0))[2][0]      # direction of the best line through it
    return centre, math.atan2(along[1], along[0]) % (math.pi / 2)


def skew(approach, turn, period=math.pi / 2):
    """Signed angle from the object's nearest face (or axis) to the gripper's approach direction,
    rad. period: how far the object turns before it looks the same (a quarter turn for a cube, a
    half turn for a pen)."""
    return (approach - turn + period / 2) % period - period / 2


def roll_for(off, pitch, max_tilt):
    """(wrist roll, how far to raise the grasp) to close the fingers square across an object that
    is `off` rad from the approach direction (see skew).

    Rolling the wrist by r turns the line between the fingertips by atan(tan(r) sin|pitch|) on the
    table, clockwise from above for r > 0, and tilts it, so one fingertip drops by
    HALF_OPEN sin|r| cos(pitch). The roll stops where that reaches max_tilt (a thin object can't be
    grasped from much above its middle), and the grasp is raised to keep the low finger off the desk."""
    if abs(off) < math.pi / 2 - 1e-3:
        roll = math.atan2(math.tan(off), math.sin(abs(pitch)))
    else:
        roll = math.copysign(math.pi / 2, off)
    limit = math.asin(min(1.0, max_tilt / (HALF_OPEN * max(math.cos(pitch), 1e-6))))
    roll = max(-limit, min(limit, roll))
    return roll, HALF_OPEN * abs(math.sin(roll)) * math.cos(pitch)


def grip_for(width, squeeze):
    """(gripper command, angle below which it is holding something) for an object `width` m wide.

    The fingers touch it at SHUT - asin(width / 2 FINGER); the command is `squeeze` rad past that.
    With nothing there the gripper stops 0.05 rad short of its command, so stopping well before
    that means something is between the fingers. The estimate of the width can be a few mm out."""
    touch = SHUT - math.asin(min(1.0, width / 2 / FINGER))
    command = min(0.82, touch + squeeze)        # the servo's limit is 0.84 rad
    return command, command - 0.11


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


def hop(s, s_goal, rail, hop_x, step):
    """Carrying toward s_goal: where to set the object down (desk xy) and where the base goes next.

    It is put down hop_x ahead and half a step to the side, and the base moves a whole step, to
    take it from half a step on the other side. That can overshoot s_goal; the place point is
    reachable from a wide stretch of rail. Only the last few cm are done in one short move."""
    sign = 1.0 if s_goal > s else -1.0
    forward = np.array([rail.dir[1], -rail.dir[0]])
    drop = rail.base_xy(s) + sign * step / 2 * rail.dir + hop_x * forward
    s_next = s_goal if abs(s_goal - s) <= 0.08 else s + sign * step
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


def recall(name, path=MEMORY):
    """What is remembered about a thing: {'at': desk [x, y], or None if it's in the gripper}."""
    try:
        with open(path) as f:
            note = json.load(f).get(name)
    except (OSError, ValueError):
        return {}
    return note if isinstance(note, dict) else {}


def remember(name, at, path=MEMORY):
    """at: desk (x, y), or None while it's in the gripper."""
    try:
        with open(path) as f:
            memory = {key: note for key, note in json.load(f).items() if isinstance(note, dict)}
    except (OSError, ValueError):
        memory = {}
    memory[name] = {'at': None if at is None else [round(float(v), 3) for v in at],
                    'time': time.strftime('%Y-%m-%d %H:%M:%S')}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(memory, f)


class Missed(Abort):
    """The gripper closed on nothing."""


class Cube:
    """The foam cube: found by colour. Looks the same every quarter turn."""
    name, period = 'cube', math.pi / 2

    def __init__(self, cfg):
        self.size = cfg['cube']
        self.grasp_z, self.max_tilt = cfg['grasp_z'], 0.015
        self.max_skew = D(45)                   # the wrist can always roll the rest
        self.width, self.squeeze = self.size, 0.15      # foam: not too hard
        self.step = 2 * cfg['hop_y']

    def see(self, f, img, q):
        edge = find_cube(img)
        if edge is None:
            return None
        centre, turn = cube_pose([f.on_table(uv, q) for uv in edge], f.eye.pose(q)[:2, 3], self.size)
        return float(centre[0]), float(centre[1]), turn


class Rod:
    """Something long and thin lying on the desk (a pen), found by name. Looks the same every half
    turn. It is too low for the wrist to roll far, so the base has to line up with it more closely,
    and too thin to hold the fingers far apart."""
    period = math.pi

    def __init__(self, name, cfg):
        self.name = name
        self.grasp_z, self.max_tilt = cfg['rod_z'], 0.004
        self.max_skew = D(35)
        self.width, self.squeeze = 0.008, 0.25  # width is measured in each picture; hard, so grip it hard
        self.step = cfg['hop_y']

    def see(self, f, img, q):
        boxes = f.detect(img, [self.name])
        ends = find_rod(img, boxes[0]['box']) if boxes else None
        if ends is None:
            return None
        a, b = (f.on_table(uv, q) for uv in ends[:2])
        # Thickness in metres, by the scale of its length. The mask takes in some shadow.
        self.width = min(0.02, ends[2] * np.linalg.norm(b - a) / math.hypot(*np.subtract(ends[1], ends[0])))
        return float((a + b)[0] / 2), float((a + b)[1] / 2), math.atan2(*(b - a)[::-1]) % math.pi


class Fetch:
    def __init__(self, node, item='cube'):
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
        self.item = Cube(self.cfg) if item == 'cube' else Rod(item, self.cfg)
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
        if not self.holding and self.arm.joints['gripper'] > GRIPPER_OPEN + 0.2:
            self.arm.open_gripper(300)      # closed fingers cover the bottom of the picture
        swing = max(abs(j[n] - self.arm.joints[n]) for n in j)
        self.arm.move(int(300 + 500 * swing), **j)
        self.arm.wait(0.25)                 # let it stop shaking
        # The camera sits behind the wrist roll joint, so its pose doesn't include the roll.
        q = self.model.q(**{n: self.arm.joints[n] for n in ARM_JOINTS if n != 'wrist_roll'})
        return self.cam.photo(), q

    def on_table(self, uv, q, height=0.0):
        """Pixel -> base-frame xy on the table, or on a level plane `height` above it."""
        return self.eye.pixel_to_desk(q, uv, z=self.cfg['table_z'] + height)[:2]

    def detect(self, img, labels):
        """Detections of `labels` in a picture, best first: [{'label', 'conf', 'box', 'center'}]."""
        url = '{}?classes={}&conf={}'.format(self.cfg['detector_url'], ','.join(labels).replace(' ', '%20'),
                                             self.cfg['detector_conf'])
        request = urllib.request.Request(url, data=cv2.imencode('.png', img)[1].tobytes())
        try:
            return json.load(urllib.request.urlopen(request, timeout=20))['detections']
        except OSError as e:
            raise Abort(f'no detector at {self.cfg["detector_url"]} ({e}); run host/detector_server.py')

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
        """The object in the base frame, (x, y, turn), looking from where the arm stands. None if
        not seen. Where it is expected gets two looks: the detector is hit and miss on a pen."""
        yaws = ([math.atan2(expected[1], expected[0])] * 2 if expected else []) + YAWS
        for yaw in yaws:
            seen = self.look(LOOK_NEAR, yaw)
            found = self.item.see(self, *seen) if seen else None
            if found is None:
                continue
            x, y, turn = found
            self.log(f'{self.item.name} at {x * 100:.1f}, {y * 100:.1f} cm from the base, '
                     f'turned {math.degrees(turn):.0f} deg')
            if self.s is not None:
                remember(self.item.name, self.in_desk((x, y)))
            return found
        return None

    def search(self):
        """Look from here, then from stations along the rail. Returns the object in the base frame."""
        p = self.find_here()
        for s in np.arange(self.rail.s_min + 0.08, self.rail.s_max, 0.25):
            if p is not None:
                return p
            self.move_to(float(s), tolerance=0.06)     # anywhere near the station will do
            p = self.find_here()
        if p is None:
            raise Abort(f'{self.item.name} not found anywhere along the rail')
        return p

    def find(self):
        """The object in the base frame: where it was last left if that is remembered, else a search."""
        last = recall(self.item.name).get('at')
        if last:
            self.log(f'last left the {self.item.name} at desk ({last[0] * 100:.0f}, {last[1] * 100:.0f}) cm')
            if reachable(*self.in_base(last), self.item.grasp_z) is None:
                s = rail_target_for((*last, self.item.grasp_z), self.rail, self.s)
                if s is not None:
                    self.move_to(s, tolerance=0.06)
            found = self.find_here(self.in_base(last))
            if found is not None:
                return found
            self.log("it isn't there any more; searching")
        return self.search()

    def find_container(self, label):
        """Desk xy of the middle of a container (a bowl), found by name. Its box in the picture
        covers the rim, so the middle is projected onto a plane partway up it."""
        last = recall(label).get('at')
        stations = [self.s] + [float(s) for s in np.arange(self.rail.s_min + 0.08, self.rail.s_max, 0.25)]
        for s in stations:
            self.move_to(s, tolerance=0.06)
            aim = [self.in_base(last)] if last else []
            for pose, yaw in self.views(aim)[:len(aim) + len(YAWS)]:
                seen = self.look(pose, yaw)
                boxes = self.detect(seen[0], [label]) if seen else []
                x1, y1, x2, y2 = boxes[0]['box'] if boxes else (0, 0, 0, 0)
                if not boxes or min(x1, y1) < 3 or x2 > 316 or y2 > 236:
                    continue        # not there, or cut off by the frame, so its middle is a guess
                middle = self.on_table(boxes[0]['center'], seen[1], height=self.cfg['container_h'] / 2)
                desk = self.in_desk(middle)
                self.log(f'{label} at desk ({desk[0] * 100:.0f}, {desk[1] * 100:.0f}) cm')
                remember(label, desk)
                return desk
        raise Abort(f'{label} not found anywhere along the rail')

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
        if abs(self.arm.joints['gripper'] - PAD_GRIPPER) > 0.15:
            self.arm.close_gripper(ms=300, position=PAD_GRIPPER)
        if self.arm.pose()[0] < 0.16:
            self.arm.to_rest(500)       # tucked in from a look: there is no straight path out to the pad
        self.arm.transfer(polar(*a, z_up, pitch), 800)
        for _ in range(n):
            self.arm.pub.publish(cycle)
            self.arm.commanded.update(zip(k.IK_JOINTS, cycle.points[-1].positions))
            self.arm.wait(t / 1000 + 0.08)
        self.arm.go(polar(*a, L['desk_z'] + 0.04, pitch), 300, exact_pitch=True)    # clear of the desk

    def move_to(self, s_goal, tolerance=None):
        """Push to s_goal, or as near as the end stops allow. Between tag readings the position is
        stroke odometry (eta x stroke)."""
        s_goal, tolerance = self.rail.clamp(s_goal), tolerance or self.cfg['tolerance']
        fix, pushed, stalls = self.s, 0.0, 0    # last tag reading, metres of stroke since, bursts that went nowhere
        for _ in range(12):
            step = next_step(s_goal - self.s, pushed != 0.0, tolerance, self.cfg['look_within'])
            if step == 'done':
                return
            if step == 'look':
                moved = self.locate(max_jump=0.12 + 0.6 * abs(pushed)) - fix
                if abs(pushed) > 0.05 and moved / pushed < 0.2:
                    stalls += 1
                    if stalls == 2 and self.at_end_stop(pushed):
                        return
                elif abs(pushed) > 0.05:
                    # Clean runs gave 0.46-0.63. Clamped so one stuck or misread burst can't skew it.
                    stalls, self.eta = 0, min(0.8, max(0.35, 0.5 * self.eta + 0.5 * moved / pushed))
                fix, pushed = self.s, 0.0
                continue
            delta, n = burst(s_goal - self.s, self.eta, self.loco['stroke_max'], self.cfg['max_strokes'])
            self.log(f'{n} x {delta * 100:+.0f} cm strokes toward {s_goal * 100:.0f} cm')
            self.gait(delta, n)
            self.s = self.rail.clamp(self.s + self.eta * delta * n)
            pushed += delta * n
        raise Abort(f'stuck near {self.s * 100:.0f} cm, wanted {s_goal * 100:.0f} cm')

    def at_end_stop(self, pushed):
        """Two bursts toward an end of the rail went nowhere: if the base is near that end, this
        is the stop, a little short of where rail.yaml has it. Remember it for the rest of the run."""
        if pushed < 0 and self.s < self.rail.s_min + 0.15:
            self.rail.s_min = self.s
        elif pushed > 0 and self.s > self.rail.s_max - 0.15:
            self.rail.s_max = self.s
        else:
            return False
        self.log(f'end stop at {self.s * 100:.0f} cm')
        return True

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

    def pick_here(self, x, y, turn):
        z, r = self.item.grasp_z, math.hypot(x, y)
        # The arm lands ~5 mm short of a far target, so aim just past the centre. If that is out
        # of reach, settle for less of the object.
        for past in (0.005, 0.0, -0.005, -0.01):
            gx, gy = x * (r + past) / r, y * (r + past) / r
            if reachable(gx, gy, z, comfort=False) is not None:
                break
        x, y = gx, gy
        pitch = self.grasp_plan(x, y, z, comfort=False)
        roll, rise = roll_for(skew(math.atan2(y, x), turn, self.item.period), pitch, self.item.max_tilt)
        z += rise
        self.arm.to_rest(1000)
        self.arm.open_gripper()
        self.arm.transfer(polar(x, y, z, pitch, BACKOFF))
        self.arm.move(400, wrist_roll=roll)
        self.arm.go(polar(x, y, z, pitch), 800)
        command, held_below = grip_for(self.item.width, self.item.squeeze)
        self.arm.close_gripper(position=command)
        self.arm.wait(0.4)
        contact = self.arm.joints['gripper']
        self.log(f'{self.item.width * 1000:.0f} mm wide: gripper told {command:.2f} rad, stopped at {contact:.2f}')
        if contact > held_below:
            self.arm.open_gripper()
            self.arm.go(polar(x, y, z, pitch, BACKOFF), 600)
            self.arm.move(400, wrist_roll=0.0)
            self.arm.to_rest()
            raise Missed('gripper closed on nothing')
        self.arm.go(polar(x, y, z + LIFT, pitch), 700)
        self.arm.move(400, wrist_roll=0.0)
        self.arm.to_rest()
        self.holding = True
        remember(self.item.name, None)

    def put_here(self, x, y, drop_from=None):
        """Set the object down at base-frame (x, y), or let go of it `drop_from` m above the desk."""
        z = self.item.grasp_z + 0.01 if drop_from is None else self.cfg['table_z'] + drop_from
        pitch = self.grasp_plan(x, y, z)
        self.arm.transfer(polar(x, y, z, pitch))
        self.arm.open_gripper()
        self.holding = False
        remember(self.item.name, self.in_desk((x, y)))
        if drop_from is None:
            self.arm.go(polar(x, y, z, pitch, BACKOFF), 600)
        self.arm.to_rest()

    def in_base(self, p_desk):
        return desk_to_base((*p_desk, 0.0), (*self.rail.base_xy(self.s), 0.0))[:2]

    def in_desk(self, p_base):
        return base_to_desk((*p_base, 0.0), (*self.rail.base_xy(self.s), 0.0))[:2]

    # --- the task ---------------------------------------------------------
    def stance(self, desk, turn):
        """Rail position to grasp the object from: the nearest one where it is in reach and lined
        up well enough for the wrist to do the rest. If none is, the best lined up."""
        best = None
        for s in np.arange(self.rail.s_min, self.rail.s_max + 1e-9, 0.01):
            x, y, _ = desk_to_base((*desk, 0.0), (*self.rail.base_xy(s), 0.0))
            if reachable(x, y, self.item.grasp_z, comfort=False) is None:
                continue
            off = abs(skew(math.atan2(y, x), turn, self.item.period))
            cost = abs(s - self.s) + max(0.0, math.hypot(x, y) - 0.28)
            if off > self.item.max_skew:
                cost += 10 * off
            if best is None or cost < best[0]:
                best = (cost, float(s))
        if best is None:
            raise Abort(f'the {self.item.name} is too far from the rail')
        return best[1]

    def pick(self, found, tries=3):
        """Stand where the object (x, y, turn in the base frame) can be grasped and pick it,
        looking again after a miss: it has usually only been nudged."""
        for attempt in range(tries):
            for _ in range(3):
                desk = self.in_desk(found[:2])
                s_pick = self.stance(desk, found[2])
                if abs(s_pick - self.s) < self.cfg['tolerance']:
                    break
                self.move_to(s_pick)
                found = self.find_here(self.in_base(desk)) or self.search()
            try:
                return self.pick_here(*found)
            except Missed:
                if attempt == tries - 1:
                    raise
                self.log('missed; looking again')
                found = self.find_here(found[:2]) or self.search()

    def carry_to(self, place, drop_from=None):
        """Put the held object at desk xy `place`, hopping along the rail if it is out of reach."""
        z = self.item.grasp_z + 0.01 if drop_from is None else self.cfg['table_z'] + drop_from
        while True:
            goal = self.in_base(place)
            if reachable(*goal, z) is not None:
                self.put_here(*goal, drop_from=drop_from)
                self.log('placed')
                return
            drop, s_next = hop(self.s, rail_target_for((*place, z), self.rail, self.s), self.rail,
                               self.cfg['hop_x'], self.item.step)
            self.put_here(*self.in_base(drop))
            self.move_to(s_next)
            self.pick(self.find_here(self.in_base(drop)) or self.search())

    def run(self, place=None, into=None):
        """Fetch the object to desk xy `place`, or drop it into the container called `into`."""
        drop_from = self.cfg['drop_from'] if into else None
        # A run that stopped with the object in the gripper left a note. Believe it unless the
        # gripper has been opened since.
        note = recall(self.item.name)
        self.holding = 'at' in note and note['at'] is None and self.arm.joints['gripper'] > -0.5
        self.locate()
        if into:
            place = self.find_container(into)
        elif rail_target_for((*place, self.item.grasp_z), self.rail, 0.0) is None:
            raise Abort('no rail position reaches the place point')
        if not self.holding:
            self.pick(self.find())
        self.carry_to(place, drop_from)


def main():
    ap = argparse.ArgumentParser(description='Pick something up and put it somewhere.')
    ap.add_argument('--pick', default='cube', metavar='NAME', help="'cube', or a name for the detector (pen)")
    ap.add_argument('--place', nargs=2, type=float, metavar=('X', 'Y'), help='put it at this desk point, m')
    ap.add_argument('--into', metavar='NAME', help='drop it into this container (bowl)')
    ap.add_argument('--where', action='store_true', help='just report the rail position')
    a, ros_args = ap.parse_known_args()
    if not a.where and a.place is None and a.into is None:
        ap.error('give --place X Y, --into NAME or --where')
    rclpy.init(args=ros_args)
    node = rclpy.create_node('fetch')
    try:
        f = Fetch(node, a.pick)
        if a.where:
            f.locate()
            f.arm.to_rest()
        else:
            f.run(tuple(a.place) if a.place else None, a.into)
    except Abort as e:
        node.get_logger().error(str(e))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
