"""Fetch: find something with the wrist camera, pick it up and put it somewhere, pushing along
the rail as needed. Only the driver has to be running (plus host/detector_server.py for anything
but the cube).

    ros2 run goi_control fetch --pick pen --into holder    # found by name
    ros2 run goi_control fetch --pick airpods --onto charger   # set down on it (see charge.py)
    ros2 run goi_control fetch --place 0.20 0.45           # the cube, to desk x y (m)
    ros2 run goi_control fetch --where                     # just report the rail position

Where things come from:
  rail position  the ultrasonic sensor on the left of the base, which measures the distance to
                 the far end of the rail: s = sonar_end - distance (rail.yaml).
  the object     the cube by colour, anything else by name (objects.py), projected onto the
                 table. Measured in the base frame from where the arm stands, so a pick doesn't
                 depend on the rail position.
  moving         bursts of push strokes in the rail's channel, measured with the sonar after each.

The base stands where the object can be grasped with the wrist rolled to line up with it and, if
it can, where the place point is in reach too. Otherwise the object is set down part of the way
and picked up again (next_drop), since the gripper is also the push pad. Stances and set-downs
are weighed by base travel, how strained the arm is (manipulability) and the cost to go (to_go).

Where each thing was last seen is kept between runs (memory.py).
"""
import argparse
import collections
import contextlib
import glob
import itertools
import json
import math
import os
import time
import urllib.request

import cv2
import numpy as np
import rclpy
from arm_driver import kinematics as k
from arm_driver.arm import CARRY_Z, GRIPPER_OPEN, MAX_POINTS, Abort, Arm, duration, polar, solve, solve_exact
from arm_driver.reachability import easiest, ik_fenced, reachable, strain
from std_msgs.msg import Float64
from goi_perception import config
from goi_perception.rail import Rail, base_to_desk, desk_to_base
from goi_perception.wrist_cam import Eye, WristCam, dark_outline, fit_circle, glows
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from goi_control.memory import recall, remember
from goi_control.objects import Rod, askew, grip_for, item_for, roll_for, skew
from goi_control.record import Record
from goi_control.planning import burst, channel_stroke, floor_under, pad_pitch, rail_target_for

D = math.radians
# Camera poses as fingertip (r, z, pitch). NEAR sees the table 17-38 cm ahead, FAR from 27 cm out.
# CLOSE, the last look, 8-23 cm: as close in as the arm can get the camera (any further back puts
# the elbow behind the base), for something pushed up against it.
LOOK_NEAR = (0.12, 0.10, D(-60))
LOOK_FAR = (0.14, 0.18, D(-45))
LOOK_CLOSE = (0.10, 0.06, D(-85))
# A search looks across the strip of desk the arm can reach from somewhere on the rail (REACH_X m
# out from it), sweeping one way: from LOOK_FAR these centre 16-32 cm out. Wider views look along
# the rail at things nothing can reach.
YAWS = [D(a) for a in (-60, -30, 0, 30, 60)]
REACH_X = (0.08, 0.38)
BACKOFF, LIFT = 0.05, 0.06
PAD_GRIPPER = 0.33         # rad: the fingers meet at about 19.5 deg and together form the pad
STROKE_MIN = 0.05       # m; shorter strokes hardly move the carriage
GAIT_DT = 150           # ms between the points of a stroke (a stroke must fit in MAX_POINTS)


def approach(x, y, z, pitch):
    """Where to come in from to grasp at (x, y, z): BACKOFF back along the gripper, or, when it is
    tilted back toward the base, straight above and pointing straight down: tilted back, the arm
    only reaches within 2 cm of the desk, so it tilts on the way down."""
    if pitch < -math.pi / 2:
        return polar(x, y, z + BACKOFF, -math.pi / 2)
    return polar(x, y, z, pitch, BACKOFF)


def k210_port(port):
    """The K210's serial port. 'auto': the only USB serial port that isn't the arm's."""
    if port != 'auto':
        return port
    arm = os.path.realpath(config.load('driver.yaml')['arm_driver']['ros__parameters']['port'])
    others = sorted({os.path.realpath(p) for p in glob.glob('/dev/ttyUSB*')} - {arm})
    if len(others) != 1:
        raise Abort(f'expected one USB serial port besides the arm ({arm}), found {others or "none"}')
    return others[0]


class Missed(Abort):
    """The gripper closed on nothing."""


class Fetch:
    def __init__(self, node, item='cube'):
        self.record = Record()
        ros_log = node.get_logger().info

        def log(text):
            ros_log(text)
            self.record.log(text)
        self.log = log
        self.log(f'recording to {self.record.dir}')
        self.arm = Arm(node, spin=True)
        self.arm.report = lambda kind, ms, peak: self.record.event('motion', move=kind, ms=round(ms),
                                                                   peak=round(peak, 2))
        self.arm.wait_for_joints()      # the driver holds the arm's port, so the other one is the K210
        self.arm.home()                 # every task starts from the same pose, as after power-on
        self.cfg = config.load('fetch.yaml')
        self.rail = Rail()
        self.eye = Eye(**self.cfg['camera'])
        self.cam = WristCam(k210_port(self.cfg['port']))
        self.item = item_for(item, self.cfg)
        self.eta = dict(self.cfg['eta'])        # base travel per metre of stroke, pushing and pulling
        self.s = None           # rail position, m
        self.pushed = 0.0       # metres of stroke since it was last measured
        self.holding = False
        self.goal = None        # (desk xy, z) where the object is going
        self.into = None        # name of the container it is going into, if any
        self.widths = {}        # container name -> how wide it was last seen, m
        self.echoes = collections.deque(maxlen=40)     # (time, m) from the ultrasonic sensor
        node.create_subscription(Float64, 'rail_distance', lambda m: self.echoes.append((time.time(), m.data)), 1)

    # --- where the base is ------------------------------------------------
    def look(self, pose, yaw):
        """Point the camera and take a picture. (image, joint angles) or None if the pose is out of
        reach."""
        r, z, pitch = pose
        j = solve(r * math.cos(yaw), r * math.sin(yaw), z, pitch)
        if j is None:
            return None
        # Square: everything seen is placed on the desk as if the wrist were (after a rolled grasp,
        # the landing check looked with a turned camera and lost the case, 2026-12-07).
        j['wrist_roll'] = 0.0
        if not self.holding and self.arm.joints['gripper'] > GRIPPER_OPEN + 0.2:
            j['gripper'] = GRIPPER_OPEN     # closed fingers cover the bottom of the picture
        self.arm.move(**j)
        self.arm.wait(0.1)                  # let it stop shaking
        img = self.cam.photo()
        self.last_photo = self.record.photo(img, s=self.s, yaw=round(math.degrees(yaw)), pose=pose)
        return img, dict(self.arm.joints)

    def on_table(self, uv, q, height=0.0):
        """Pixel -> base-frame xy on the table, or on a level plane `height` above it."""
        return self.eye.on_plane(uv, q, self.cfg['table_z'] + height)

    def sonar(self, listen=0.3):
        """Ultrasonic distance from the base to the rail's far end (m): the median of what comes in
        over `listen` s, which drops the odd stray echo. None if the sensor isn't publishing.
        Readings queued while the arm was moving (perhaps through the beam) arrive first, stamped
        on arrival rather than when they were taken, so the first moment's are dropped."""
        self.arm.wait(0.15)
        start = time.time()
        self.arm.wait(listen)
        recent = [d for t, d in self.echoes if t >= start]
        return float(np.median(recent)) if len(recent) >= 3 else None

    def views(self, targets):
        """(pose, yaw) to try: aimed at the expected base-frame points first, then a sweep."""
        aimed = []
        for x, y in sorted(targets, key=lambda p: abs(math.hypot(*p) - 0.30)):
            if x > 0.03:
                aimed.append((LOOK_NEAR if math.hypot(x, y) < 0.27 else LOOK_FAR, math.atan2(y, x)))
        return aimed + [(pose, yaw) for pose in (LOOK_FAR, LOOK_NEAR) for yaw in self.sweep()]

    def sweep(self):
        """YAWS in order, starting from the end nearer where the arm points now."""
        return YAWS if self.arm.joints.get('base', 0.0) <= 0 else YAWS[::-1]

    def in_reach(self, x, y, what):
        """Whether something seen at base-frame (x, y) is on the desk where the arm can reach it
        from some rail position. Logs it if not."""
        if REACH_X[0] <= x <= REACH_X[1]:
            return True
        self.log(f'ignoring a {what} at {x * 100:.0f}, {y * 100:.0f} cm: out of reach of the rail')
        return False

    def locate(self, tries=3):
        """Rail position from the sonar. A reading outside the rail, or further from the last one
        than the pushing since could explain, is something in the beam: wait and read again."""
        for _ in range(tries):
            d = self.sonar()
            again = self.sonar()
            if d is not None and again is not None and abs(again - d) > 0.01:
                again = self.sonar()        # still settling, or a stale reading
            d = again
            s = None if d is None else self.rail.sonar_end - d
            if s is None or not self.rail.s_min - 0.08 < s < self.rail.s_max + 0.08:
                self.log(f'sonar reading of {d} m is off the rail; is something in the beam?')
            elif self.s is not None and abs(s - self.s) > 0.12 + 1.5 * abs(self.pushed):     # short strokes overshoot
                self.log(f'sonar says {s * 100:.0f} cm, too far from {self.s * 100:.0f} cm; is something in the beam?')
            else:
                self.s, self.pushed = self.rail.clamp(s), 0.0
                self.log(f'rail position {self.s * 100:.1f} cm')
                self.record.event('rail', s=self.s, distance=d)
                return self.s
            self.arm.wait(0.5)
        raise Abort('no rail position from the sonar (is the driver publishing rail_distance?)')

    def in_base(self, p_desk, s=None):
        return desk_to_base((*p_desk, 0.0), (*self.rail.base_xy(self.s if s is None else s), 0.0))[:2]

    def in_desk(self, p_base):
        return base_to_desk((*p_base, 0.0), (*self.rail.base_xy(self.s), 0.0))[:2]

    # --- finding things ---------------------------------------------------
    def detect(self, img, labels):
        """Detections of `labels` in a picture, best first: [{'label', 'conf', 'box', 'center'}]."""
        url = '{}?classes={}&conf={}'.format(self.cfg['detector_url'], ','.join(labels).replace(' ', '%20'),
                                             self.cfg['detector_conf'])
        request = urllib.request.Request(url, data=cv2.imencode('.png', img)[1].tobytes())
        try:
            found = json.load(urllib.request.urlopen(request, timeout=20))['detections']
            self.record.event('detect', photo=getattr(self, 'last_photo', None), labels=labels, found=found)
            self.mark([(*d['box'], f"{d['label']} {d['conf']:.2f}") for d in found[:3]])
            return found
        except OSError as e:
            raise Abort(f'no detector at {self.cfg["detector_url"]} ({e}); run host/detector_server.py')

    def mark(self, boxes):
        """Show what was found on the K210's screen. Only for show: a failure here is ignored."""
        if not boxes:
            return
        try:
            self.cam.mark(boxes)
        except Exception as e:      # noqa: BLE001 the run matters more than the screen
            self.log(f'could not mark the K210 screen: {e}')

    def stations(self):
        """Rail positions to search from, nearest first: here, then every station along the rail.
        The sweep covers about 25 cm either way, but things near the edge of it are seen cut off or
        at a slant, so a station close by still gets its turn (skipping those within 15 cm, it
        gave up on the charger after looking from one place, 2026-12-07)."""
        far = sorted((float(s) for s in np.arange(self.rail.s_min + 0.08, self.rail.s_max, 0.25)),
                     key=lambda s: abs(s - self.s))
        return [self.s] + [s for s in far if abs(s - self.s) > 0.05]

    def find_here(self, expected=None):
        """The object in the base frame, (x, y, turn), looking from where the arm stands. None if
        not seen. Where it is expected gets two looks: the detector is hit and miss on a pen."""
        yaws = ([math.atan2(expected[1], expected[0])] * 2 if expected else []) + self.sweep()
        for pose, yaw in [(LOOK_NEAR, yaw) for yaw in yaws] + [(LOOK_CLOSE, yaw) for yaw in self.sweep()[::-1]]:
            seen = self.look(pose, yaw)
            found = self.item.see(self, *seen) if seen else None
            if found is None:
                continue
            x, y, turn = found
            if not self.in_reach(x, y, self.item.name):
                continue
            self.log(f'{self.item.name} at {x * 100:.1f}, {y * 100:.1f} cm from the base, '
                     f'turned {math.degrees(turn):.0f} deg')
            remember(self.item.name, at=self.in_desk((x, y)))
            return found
        return None

    def find(self):
        """The object in the base frame: where it was last left first, if that is remembered,
        then from stations along the rail."""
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
        # find_here has just swept from here too: the stations after this one (it swept twice).
        for s in self.stations()[1 if last else 0:]:
            self.move_to(s, tolerance=0.06)     # anywhere near the station will do
            found = self.find_here()
            if found is not None:
                return found
        raise Abort(f'{self.item.name} not found anywhere along the rail')

    def container(self, label):
        return self.cfg['containers'].get(label, {'height': 0.06, 'moves': False})

    def container_in(self, label, pose, yaw, again=False, last=None):
        """Desk xy of the middle of a container seen from one view, or None. Its box in the
        picture covers the rim, so the middle is projected onto a plane partway up it. Within
        aim_max of `last` (desk, where it was seen before) a weaker sighting will do."""
        seen = self.look(pose, yaw)
        boxes = self.detect(seen[0], self.cfg.get('names', {}).get(label, [label])) if seen else []
        # The detector's floor is low for pens; a container is big and plain, and below this it
        # has picked up things across the room as the phone that stood in for the charger.
        floor = self.container(label).get('conf', self.cfg['container_conf'])
        if last is not None and boxes and boxes[0]['conf'] >= self.cfg['known_conf'] and seen:
            at = self.on_table(boxes[0]['center'], seen[1], height=self.container(label)['height'] / 2)
            if at is not None and math.dist(self.in_desk(at), last) < self.cfg['aim_max']:
                floor = self.cfg['known_conf']     # the charger, where it was, scored 0.047 (2026-12-08)
        boxes = [b for b in boxes if b['conf'] >= floor]
        if not boxes:
            return None
        x1, y1, x2, y2 = boxes[0]['box']
        height = self.container(label)['height'] / 2
        middle = self.on_table(boxes[0]['center'], seen[1], height=height)
        width = None
        if y1 < 3 and x1 >= 3 and x2 <= 316 and y2 <= 236:
            # Only its top cut off: something tall (the pen holder, 9 cm) runs off the top of the
            # picture from every look pose, and was turned away as cut off 40-odd times in a run
            # (2026-12-09). The middle of its bottom edge is where its front meets the desk; its
            # middle is half its width further on, away from the camera. The box's sides come
            # from its top, nearer the camera and so bigger: put on the desk they made the 8 cm
            # holder 11-14 cm wide, so a known width is used where there is one.
            front = self.on_table(((x1 + x2) / 2, y2), seen[1])
            a, b = (self.on_table((u, y2), seen[1]) for u in (x1, x2))
            if front is None or a is None or b is None:
                return None
            width = self.container(label).get('width', math.dist(a, b))
            away = np.asarray(front) - self.eye.frame(seen[1])[0][:2]
            middle = front + away / np.linalg.norm(away) * width / 2
        elif min(x1, y1) < 3 or x2 > 316 or y2 > 236:
            # Cut off by the frame, so its middle is a guess: look again from nearer, aimed at the
            # guess (the phone that stood in for the charger, 18 cm out, was cut off at the corner
            # of LOOK_NEAR). Straight down from high enough to see all of it is out of reach.
            if again or middle is None:
                return None
            return self.container_in(label, LOOK_NEAR, math.atan2(middle[1], middle[0]), again=True, last=last)
        if middle is None or not self.in_reach(*middle, label):
            return None
        desk = self.in_desk(middle)
        # How wide it is: the box's left and right edges, on the plane of the rim. Across the
        # picture, as the camera's tilt stretches it up and down.
        rim = self.container(label)['height']
        cy = (y1 + y2) / 2
        ends = [self.on_table((u, cy), seen[1], height=rim) for u in (x1, x2)]
        if width is not None:
            self.widths[label] = width
        elif all(e is not None for e in ends):
            self.widths[label] = math.dist(*ends)
        # Somewhere no rail position reaches is a false sighting: twice a dark box at the back of
        # the desk scored 0.2 as the phone (2026-12-07).
        if rail_target_for((*desk, self.cfg['table_z'] + self.container(label)['height']), self.rail, self.s) is None:
            self.log(f'ignoring a {label} at desk ({desk[0] * 100:.0f}, {desk[1] * 100:.0f}) cm: out of reach of the rail')
            return None
        return desk

    def find_container(self, label):
        """Desk xy of the middle of a container (a pen holder), found by name."""
        last = recall(label).get('at')
        for s in self.stations():
            self.move_to(s, tolerance=0.06)
            aim = [self.in_base(last)] if last else []
            for pose, yaw in self.views(aim):     # the near sweep too: close in, the far one misses it
                desk = self.container_in(label, pose, yaw, last=last)
                if desk is not None:
                    width = self.widths.get(label)
                    self.log(f'{label} at desk ({desk[0] * 100:.0f}, {desk[1] * 100:.0f}) cm'
                             + ('' if width is None else f', {width * 100:.0f} cm across'))
                    remember(label, at=desk)
                    return desk
        raise Abort(f'{label} not found anywhere along the rail')

    def look_again(self, label, desk, tries=3):
        """Where a container that may have moved (a hand) is now: desk xy, looking where it was.
        Abort if it can't be seen: better to keep hold than to let go over nothing."""
        for _ in range(tries):
            for pose, yaw in self.views([self.in_base(desk)])[:2]:
                now = self.container_in(label, pose, yaw)
                if now is not None:
                    self.log(f'{label} now at desk ({now[0] * 100:.0f}, {now[1] * 100:.0f}) cm')
                    return now
            self.arm.wait(1.0)
        raise Abort(f'lost sight of the {label}; still holding the {self.item.name}')

    # --- moving along the rail --------------------------------------------
    def stroke(self, delta, s=None):
        """Planted start and end of one stroke moving the base `delta` m from rail position s (now,
        if None), and the pad's ground height under each: [(x, y, z on the ground, pitch)] x 2 in
        the base frame."""
        s = self.s if s is None else s
        c = self.cfg['channel']
        plan = channel_stroke(s, delta, c)
        if plan is None:
            raise Abort(f'nowhere in the channel to push from at {s * 100:.0f} cm')
        side, start, end, on_bar = plan
        z = c['desk_z'] + (c['crossbar_h'] if on_bar else 0.0)
        return [(c['x'], side * d, z, pad_pitch(d, c)) for d in (start, end)]

    def stroke_kind(self, delta):
        """'push' if a stroke moving the base `delta` pushes the pad away from it, else 'pull'."""
        plan = channel_stroke(self.s, delta, self.cfg['channel'])
        return 'pull' if plan and plan[1] > plan[2] else 'push'

    def gait(self, delta, n, eta=1.0):
        """Up to n strokes back to back, each moving the pad up to `delta` m against the base (less
        where the channel is short). The base moves under the pad, so the burst stops early where,
        by the expected travel (eta per metre of stroke, give or take 2 cm), the same stroke would
        land on an edge of the crossbar or past an end of the channel. Returns how far the pad
        swept in all, signed like delta."""
        c, ms, arc = self.cfg['channel'], self.cfg['gait'], self.cfg['return_arc']
        (xa, ya, ground, pa), (xb, yb, _, pb) = self.stroke(delta)
        sweep = math.copysign(math.dist((xa, ya), (xb, yb)), delta)
        side, start, end, on_bar = channel_stroke(self.s, delta, c)
        for i in range(1, n):
            if floor_under(self.s + i * eta * sweep, side, start, end, c, 0.02) != on_bar:
                n = i
                break
        press = c['press_pull'] if abs(ya) > abs(yb) else c['press']   # pulling, the tilted pad rides up

        def leg_points(p, q, rise, steps):
            for i in range(steps + 1):
                x, y, z, pitch = (u + (v - u) * i / steps for u, v in zip(p, q))
                j = ik_fenced(x, y, z + rise * math.sin(math.pi * i / steps), pitch)
                if j is None:
                    raise Abort(f'gait leaves the workspace near y={q[1] * 100:.0f} cm (stroke too long?)')
                yield j

        def plan(lift, lead):
            """The stroke as two lists of (ms since the last point, joints): down and push, then up
            and back. The pad tilts and reaches as it goes, so a leg takes as long as its busiest
            joint needs to stay under max_speed. Points are evenly spaced in time: the board's
            spline assumes so, and uneven spacing jerked."""
            z_dn, z_up = ground - press, ground + lift
            # Come down already moving the way the stroke goes: straight down, digging in shoved
            # the base the wrong way (pulls most, pressed deepest).
            lead = math.copysign(lead, yb - ya)
            a_up, a_dn, b_dn, b_up = (xa, ya - lead, z_up, pa), (xa, ya, z_dn, pa), (xb, yb, z_dn, pb), (xb, yb, z_up, pb)
            legs = [(0, a_up, a_dn, ms['plant'], 0), (0, a_dn, b_dn, ms['push'], 0),
                    (1, b_dn, b_up, ms['lift'], 0), (1, b_up, a_up, ms['back'], arc)]
            halves = [[], []]
            for half, p, q, leg_ms, rise in legs:
                fine = list(leg_points(p, q, rise, 20))
                fastest = max(max(abs(b[n] - a[n]) for n in k.IK_JOINTS) for a, b in zip(fine, fine[1:])) * 20
                steps = max(1, math.ceil(max(leg_ms, 1000 * fastest / ms['max_speed']) / GAIT_DT))
                halves[half] += [(GAIT_DT, j) for j in list(leg_points(p, q, rise, steps))[1:]]
            return halves, z_up, a_up

        # As high as it can lift: at 2 cm the tilted pad caught the crossbar on its way back, but
        # out at the far end, or planted on the crossbar, 3 cm can be out of reach.
        # The lead too, where it fits: pulling from far out, it would start out of reach.
        tries = [(lift, lead) for lead in (c['plant_lead'], c['plant_lead'] / 2, 0.0) for lift in (c['lift'], 0.025, 0.02)]
        for lift, lead in tries:
            try:
                halves, z_up, start = plan(lift, lead)
                break
            except Abort:
                if (lift, lead) == tries[-1]:
                    raise
        # Each half stroke is its own trajectory, so it fits in one packet: a trajectory sent as
        # several packets overflowed the board's 256-byte serial buffer and never started.
        if max(map(len, halves)) > MAX_POINTS:
            raise Abort(f'half a stroke needs {max(map(len, halves))} points; the board takes {MAX_POINTS} at once')

        # Swing round in joint space, high over the channel (a Cartesian path out there took
        # 4.5 s), setting the gripper as a pad on the way. Then let the base servo settle (at
        # speed it lagged and the pad came down on the rail) and go straight down. Out at the far
        # end the stroke's pitch can't be reached up there, so going down may turn the wrist a
        # long way: it is timed by that.
        self.arm.move(gripper=PAD_GRIPPER, **solve(start[0], start[1], CARRY_Z, pa))
        self.arm.wait(0.2)
        self.arm.go(polar(*start))
        cycle = halves[0] + halves[1]
        peak = max(max(abs(b[1][n] - a[1][n]) for n in k.IK_JOINTS) / (b[0] / 1000) for a, b in zip(cycle, cycle[1:]))
        for _ in range(n):
            self.arm.report('stroke', sum(dt for dt, _ in cycle), peak)
            for half in halves:
                trajectory, t = JointTrajectory(joint_names=list(k.IK_JOINTS)), 0.0
                for dt, j in half:
                    t += dt
                    trajectory.points.append(JointTrajectoryPoint(positions=[float(j[x]) for x in k.IK_JOINTS],
                                                                  time_from_start=duration(t)))
                self.arm.pub.publish(trajectory)
                self.arm.commanded.update(half[-1][1])
                self.arm.wait(t / 1000 + 0.03)
        self.arm.go(polar(xa, ya, z_up + 0.04, pa))    # clear of the desk; any pitch will do
        if ya > 0.05:
            self.arm.to_rest()          # out of the sonar's beam, which runs along the left
        return sweep * n

    def move_to(self, s_goal, tolerance=None, good=None):
        """Push to s_goal, or as near as the end stops allow, measuring after every burst. Stops
        early wherever good() says the job can be done from (an overshoot needn't be undone)."""
        s_goal, tolerance = self.rail.clamp(s_goal), tolerance or self.cfg['tolerance']
        stalls = 0      # bursts in a row that went nowhere
        for i in range(12):
            if i and good and good():
                return
            err = s_goal - self.s
            # Within tolerance, or so close that the shortest stroke would overshoot by more.
            longest = self.cfg['channel']['far'] - self.cfg['channel']['near']
            kind = self.stroke_kind(math.copysign(longest, err))
            eta = self.eta[kind]
            if abs(err) < max(tolerance, 0.5 * eta * STROKE_MIN):
                return
            delta, n = burst(err, eta, longest, self.cfg['max_strokes'], STROKE_MIN)
            if self.stroke_kind(delta) != kind:         # a shorter stroke can fit on the other side
                kind = self.stroke_kind(delta)
                eta = self.eta[kind]
                delta, n = burst(err, eta, longest, self.cfg['max_strokes'], STROKE_MIN)
            self.log(f'{n} x {delta * 100:+.0f} cm strokes toward {s_goal * 100:.0f} cm')
            before = self.s
            self.pushed = swept = self.gait(delta, n, eta)
            moved = self.locate() - before
            self.record.event('burst', goal=s_goal, strokes=n, stroke=delta, swept=swept, moved=moved)
            if moved / swept < 0.2:
                stalls += 1
                if stalls == 2 and self.at_end_stop(delta):
                    return
            else:
                # Clamped so one stuck burst can't skew it.
                stalls = 0
                self.eta[kind] = min(1.5, max(0.3, 0.5 * eta + 0.5 * moved / swept))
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

    # --- picking and placing ----------------------------------------------
    def reaches(self, x, y, z):
        """Whether the object can be put at base-frame (x, y), height z: set down within the band
        where picks have worked, or dropped from above anywhere in reach. The same check put_here
        makes, approach and lift included."""
        try:
            self.grasp_plan(x, y, z, comfort=z < self.cfg['table_z'] + 0.05, steep=z < self.cfg['table_z'] + 0.05)
            return True
        except Abort:
            return False

    def grasp_plan(self, x, y, z, comfort=True, steep=True):
        """Pitch to reach (x, y, z) at: the steepest (best for grasping and setting down), or with
        steep=False the least strained. Abort if the way in or out can't be done."""
        pitch = self.reachable(x, y, z, comfort=comfort) if steep else easiest(x, y, z)
        if pitch is None:
            raise Abort(f'({x * 100:.0f}, {y * 100:.0f}) cm from the base is out of reach')
        r, yaw, zz, p = approach(x, y, z, pitch)
        # The approach and the lift may tilt the gripper a little (Arm.go), the grasp itself may not.
        if (solve_exact if pitch < -math.pi / 2 else solve)(r * math.cos(yaw), r * math.sin(yaw), zz, p) is None \
                or (pitch >= -math.pi / 2 and solve(x, y, z + LIFT, pitch) is None):
            raise Abort(f'no approach to ({x * 100:.0f}, {y * 100:.0f}) cm')
        return pitch

    def askew(self, x, y, turn):
        """How far askew (objects.askew) the fingers would close on the object at base-frame (x, y),
        turned `turn`, grasping it the way pick_here does."""
        pitch = self.reachable(x, y, self.item.grasp_z, comfort=False)
        off = skew(math.atan2(y, x), turn, self.item.period)
        return abs(off) if pitch is None else askew(off, pitch, self.item.max_tilt)

    def strain(self, x, y, z, comfort=False, steep=True):
        """Strain (reachability.strain) of reaching base-frame (x, y, z) as grasp_plan would, None if
        out of reach."""
        pitch = self.reachable(x, y, z, comfort=comfort) if steep else easiest(x, y, z)
        if pitch is None:
            return None
        # The steepest pitch that works sits where the arm just runs out of reach, so its strain
        # jumps around from one point to the next: cost the best within 15 deg of it instead.
        near = [strain(x, y, z, pitch + D(d)) for d in range(0, 16, 5)] if steep else [strain(x, y, z, pitch)]
        return min(v for v in near if v is not None)

    def to_go(self, s):
        """Rough cost, in metres of base travel, of finishing from rail position s with the object
        in hand: the strain of putting it at the goal if that can be done from there, else the
        rail still to cover and the set-downs that will take (hop_gain apart, hop_cost each).

        "Can be done from there" means from anywhere within the rail tolerance of s, since that
        is as close as the base is brought: aiming at the edge of the stretch the goal can be
        reached from, it landed just outside and hopped again."""
        place, z = self.goal
        if getattr(self, '_done_from', (None,))[0] != self.goal:
            rails = np.round(np.arange(self.rail.s_min, self.rail.s_max + 1e-9, 0.01), 3)
            ok = {r for r in rails if self.drops_at(self.in_base(place, r), z)}
            tol = int(round(self.cfg['tolerance'] * 100))
            inside = [r for r in rails if all(round(r + i / 100, 3) in ok for i in range(-tol, tol + 1)
                                              if self.rail.s_min <= r + i / 100 <= self.rail.s_max)]
            self._done_from = (self.goal, inside or sorted(ok))
        done_from, c = self._done_from[1], self.cfg
        left = min((abs(s - r) for r in done_from), default=1.0)
        if left < 0.005:
            return c['strain_weight'] * self.strain(*self.in_base(place, s), z, steep=z < c['table_z'] + 0.05)
        return c['hop_cost'] + left * (1 + c['hop_cost'] / c['hop_gain'])

    def drops_at(self, goal, z):
        """Whether the object can be put at base-frame `goal`, at height z: not at full stretch
        (dropping there is shaky)."""
        if self.upright():
            # Held upright the arm is folded up high, not at full stretch: the holder 26.8 cm out,
            # past drop_reach, was out of reach for good, yet the pen goes 2 deg from straight up
            # there (2026-12-09).
            return math.hypot(*goal) <= self.cfg['upright_reach'] and self.upright_drop(*goal) is not None
        if math.hypot(*goal) > self.cfg['drop_reach']:
            return False
        return self.reaches(*goal, z)

    def upright(self):
        """Whether the held object is let go upright: a pen into a container. Held level, a pen
        (14 cm) lies across a pen holder's mouth (8 cm) (2026-12-09)."""
        return self.into is not None and not self.onto and isinstance(self.item, Rod)

    def upright_drop(self, x, y):
        """(x, y, z, pitch) of the fingertips to let a pen go upright into the container whose
        middle is at base-frame (x, y), or None if the arm can't hold it so there.

        A pen is gripped across its middle, lying along the arm, so with the wrist rolled square
        tilting the gripper up from pointing down stands the pen up. Level (pitch 0) is only
        reached 26 cm out and more at this height; tilted down by p, the pen leans p from upright
        and its lower end hangs toward the base by half its length times sin p. The most upright
        tilt the arm can hold is taken, and the fingertips are aimed past the middle by half
        that lean, so the lower half of the pen goes in about centred."""
        half = self.cfg['pen_length'] / 2
        rim = self.cfg['table_z'] + self.container(self.into)['height']
        r = math.hypot(x, y)
        # Straight up if it can (27-28 cm out it can, 23-26 cm out only 10-20 deg from it), else
        # as little tilt as will do, by the degree: from 10 deg in 5 deg steps, a holder 26.8 cm
        # out had no way at all, though 2 deg would do (2026-12-09).
        for deg in range(0, -31, -1):
            p = math.radians(deg)
            z = rim + self.cfg['upright_gap'] + half * math.cos(p)
            out = (r + half * math.sin(-p) / 2) / r
            if solve_exact(x * out, y * out, z, p) is not None and solve_exact(x * out, y * out, z + LIFT / 2, p) is not None:
                return x * out, y * out, z, p
        return None

    def drop_upright(self, x, y):
        """Let a pen go upright into the container whose middle is at base-frame (x, y)."""
        pose = self.upright_drop(x, y)
        if pose is None:
            raise Abort(f'no way to hold the {self.item.name} upright over the {self.into}')
        ax, ay, z, p = pose
        self.arm.move(300, wrist_roll=0.0)      # the pen along the arm: tilting the wrist stands it up
        # Down onto it from above, not across: the pen's lower end hangs below the fingertips.
        self.arm.transfer(polar(ax, ay, z + LIFT / 2, p))
        self.arm.go(polar(ax, ay, z, p), exact_pitch=True)
        self.arm.wait(0.2)
        if self.arm.joints['gripper'] > getattr(self, 'grip_limit', math.inf):
            self.arm.open_gripper()
            self.holding = False
            self.arm.to_rest()
            raise Missed(f'dropped the {self.item.name} on the way')
        self.log(f'letting the {self.item.name} go upright, {math.degrees(-p):.0f} deg from level')
        self.arm.open_gripper()
        self.arm.wait(0.3)
        self.holding = False
        remember(self.item.name, inside=self.into)
        self.arm.go(polar(ax, ay, z + LIFT / 2, p))

    def done_here(self):
        """Whether the goal can be put from where the base is."""
        place, z = self.goal
        return self.drops_at(self.in_base(place), z)

    def aim_onto(self, place):
        """Desk xy of the middle of the flat thing being put onto (the charger, a dark disc), from a
        close look at where it is thought to be (`place`, desk), or `place` if it isn't made out.
        Its outline is put on the plane of its top and a circle its size fitted there: the
        detector's box, seen from 20 cm and more, was 2-7 cm off from one run to the next. Looked
        at from where the base stands to let go, the rail position's error drops out too.
        (Straight down is out of reach: 65-74 deg down is as steep as the camera gets.)"""
        info = self.container(self.onto)
        disc = info.get('radius')
        if disc is None:
            return place
        top = self.cfg['table_z'] + info['height']
        found = False
        for _ in range(2):          # the second look is aimed at what the first one found
            seen = self.look_at_disc(self.in_base(place), top, disc)
            if seen is None:
                break
            img, q, near, rad_px = seen
            pts = dark_outline(img, near, rad_px)
            pts = pts[pts[:, 1] < self.cfg['held_below']] if len(pts) else pts
            on_desk = [self.on_table(tuple(p), q, height=top - self.cfg['table_z']) for p in pts]
            fit = fit_circle([p for p in on_desk if p is not None], disc, 0.004)
            # A quarter of its rim at least. Not a share of the outline: that takes in the cable and
            # the wood past the mat, and a good fit had a third of it (2026-12-08).
            if fit is None or fit[2] < max(25, 0.25 * 2 * math.pi * rad_px):
                break
            desk = self.in_desk(fit[0])
            if math.dist(desk, place) > self.cfg['aim_max']:
                self.log(f'a dark disc {math.dist(desk, place) * 100:.0f} cm from the {self.onto}: not it')
                break
            u, v = near
            self.mark([(u - rad_px, v - rad_px, u + rad_px, v + rad_px, self.onto)])
            self.log(f'{self.onto} close up at desk ({desk[0] * 100:.1f}, {desk[1] * 100:.1f}) cm, '
                     f'{math.dist(desk, place) * 100:.1f} cm from where it was thought to be; '
                     f'radius {fit[1] * 100:.1f} cm')
            found, moved, place = True, math.dist(desk, place), desk
            remember(self.onto, at=desk)
            if moved < 0.01:
                break
        if not found:
            self.log(f"couldn't make out the {self.onto} close up; going by the first sighting")
        return place

    def look_at_disc(self, at, top, radius, below=None, margin=0.8):
        """Look at a disc at base-frame `at` from the steepest pose that has it in view to
        `margin` of its radius round its middle (most of it: 0.8), above row `below` (where a held
        object hangs; held_below by default): (image, joints, its expected middle and radius in
        pixels), or None if no pose does."""
        below = self.cfg['held_below'] if below is None else below
        x, y = at
        r, yaw = math.hypot(x, y), math.atan2(y, x)
        best = None
        for fr, z, pitch in itertools.product(np.arange(0.06, r + 0.01, 0.01), np.arange(0.08, 0.20, 0.02),
                                              (-90, -75, -60)):
                j = solve(fr * math.cos(yaw), fr * math.sin(yaw), z, math.radians(pitch))
                if j is None:
                    continue
                j['wrist_roll'] = 0.0
                origin, right, down, ahead = self.eye.frame(j)
                to = np.array([x, y, top]) - origin
                depth = float(to @ ahead)
                if depth < 0.08:
                    continue
                u = self.eye.cx + self.eye.fx * float(to @ right) / depth
                v = self.eye.cy + self.eye.fx * float(to @ down) / depth
                rad = self.eye.fx * radius / depth
                # Most of its outline in view and clear of the held object: the fit takes part of it.
                if u - margin * rad < 0 or u + margin * rad > 320 or v - margin * rad < 0 \
                        or v + min(margin, 0.3) * rad > below:
                    continue
                if best is None or ahead[2] < best[0]:
                    best = (ahead[2], (fr, z, math.radians(pitch)))
        if best is None:
            return None
        return self.disc_seen(self.look(best[1], yaw), at, top, radius)

    def disc_seen(self, seen, at, top, radius):
        """(image, joints, where a disc at base-frame `at` should be in the picture and its radius
        in pixels) for a look (image, joints), or None."""
        if seen is None:
            return None
        img, q = seen
        origin, right, down, ahead = self.eye.frame(q)
        to = np.array([*at, top]) - origin
        depth = float(to @ ahead)
        if depth < 0.05:
            return None
        near = (self.eye.cx + self.eye.fx * float(to @ right) / depth, self.eye.cy + self.eye.fx * float(to @ down) / depth)
        return img, q, near, self.eye.fx * radius / depth

    def stance(self, desk, turn):
        """Rail position to grasp the object from, the cheapest by base travel, the strain of the
        grasp, and what is left to do from there (to_go). Lined up well enough for the wrist to do
        the rest, or failing that the best lined up. Something with a max_off is grasped from
        where it is about straight ahead, if there is anywhere like that."""
        max_off = getattr(self.item, 'max_off', None)
        if max_off is not None:
            try:
                return self._stance(desk, turn, max_off)
            except Abort:
                pass        # nowhere lined up will do: the best it can do will have to do
        try:
            return self._stance(desk, turn, None)
        except Abort:
            # Only just in pick_reach, from one place: go there and hope the base stops close.
            return self._stance(desk, turn, None, slack=False)

    def grasp_from(self, desk, s, turn, max_off, slack=True):
        """(strain, how far askew) of grasping the object at desk xy, turned `turn`, from rail
        position s; None if it can't be grasped from there. The one test of where a grasp works:
        stance picks by it, and next_drop sets down only where it will pass."""
        x, y = self.in_base(desk, s)
        pick = self.strain(x, y, self.item.grasp_z)
        if pick is None or not self.see_from() <= math.hypot(x, y) <= self.cfg['pick_reach']:
            return None
        if max_off is not None and abs(y) > max_off:
            return None
        # The base stops within about half the tolerance: the grasp has to work there too, and be
        # in pick_reach. At the edge of pick_reach, the base stopped 3 cm short and the pen was
        # 25 cm out (2026-12-09).
        m = self.cfg['tolerance'] / 2
        for d in (-m, m):
            xd, yd = self.in_base(desk, s + d)
            if slack and math.hypot(xd, yd) > self.cfg['pick_reach'] \
                    or self.reachable(xd, yd, self.item.grasp_z, comfort=False) is None:
                return None
        off = self.askew(x, y, turn)
        # Something boxy grasped too far askew is grasped the long way: the wrist can't roll
        # far enough (2026-12-07, the AirPods case from 15 cm to the side). Not at all, then.
        if off > self.item.max_skew and getattr(self.item, 'max_off', None) is not None:
            return None
        return pick, off

    def _stance(self, desk, turn, max_off, slack=True):
        best, here, w = None, None, self.cfg['strain_weight']
        for s in sorted({*self.rail_steps(), self.s}):
            grasp = self.grasp_from(desk, s, turn, max_off, slack)
            if grasp is None:
                continue
            pick, off = grasp
            cost = abs(s - self.s) + w * pick
            if off > self.item.max_skew:
                cost += 10 * off
            if self.goal:
                cost += self.to_go(s)
            if best is None or cost < best[0]:
                best = (cost, float(s))
            if abs(s - self.s) < 0.005:
                here = cost
        if best is None:
            raise Abort(f'the {self.item.name} is too far from the rail')
        # Not worth a move for a few cm of cost: every move costs time and some error.
        if here is not None and here <= best[0] + self.cfg['stay_within']:
            return float(self.s)
        return best[1]

    def reachable(self, x, y, z, comfort=True):
        """reachability.reachable, and for something that may be grasped tilted back toward the base
        (back_tilt, deg past straight down), those pitches as well when nothing else will do."""
        pitch = reachable(x, y, z, comfort=comfort)
        tilt = getattr(self.item, 'back_tilt', 0)
        if pitch is None and tilt and not comfort:
            pitch = reachable(x, y, z, pitches=range(-95, -91 - tilt, -5), comfort=False)
        return pitch

    def see_from(self):
        """How close in (m from the base axis) the object can still be found. Something boxy is
        looked at from straight above, which works closer in than the views from behind."""
        return getattr(self.item, 'see_from', self.cfg['see_from'])

    def rail_steps(self):
        return np.round(np.arange(self.rail.s_min, self.rail.s_max + 1e-9, 0.01), 3)

    def pick_here(self, x, y, turn):
        z, r = self.item.grasp_z, math.hypot(x, y)
        # The arm lands ~5 mm short of a far target, so aim just past the centre. If that is out
        # of reach, settle for less of the object.
        for past in (0.005, 0.0, -0.005, -0.01):
            gx, gy = x * (r + past) / r, y * (r + past) / r
            if self.reachable(gx, gy, z, comfort=False) is not None:
                break
        x, y = gx, gy
        pitch = self.grasp_plan(x, y, z, comfort=False)
        self.grasp_pitch = pitch
        roll, rise = roll_for(skew(math.atan2(y, x), turn, self.item.period), pitch, self.item.max_tilt)
        z += rise
        self.arm.move(400, gripper=GRIPPER_OPEN, wrist_roll=roll)
        if pitch < -math.pi / 2:
            # Beside the base a straight path down is partly out of reach; in joint space the
            # fingertips stay above the approach point all the way (checked from the look poses).
            r, yaw, zz, p = approach(x, y, z, pitch)
            self.arm.move(**solve_exact(r * math.cos(yaw), r * math.sin(yaw), zz, p))
        else:
            self.arm.transfer(approach(x, y, z, pitch))
        # A transfer with no direct path goes by the rest pose, which squares the wrist: the case
        # was then grasped the long way after the roll looked right (2026-12-07). Roll it again.
        if abs(self.arm.commanded.get('wrist_roll', 0.0) - roll) > 0.02:
            self.arm.move(300, wrist_roll=roll)
        self.arm.go(polar(x, y, z, pitch), exact_pitch=pitch < -math.pi / 2)
        command, held_below = grip_for(self.item.width, self.item.squeeze)
        self.arm.close_gripper(position=command)
        self.arm.wait(0.25)
        contact = self.arm.joints['gripper']
        self.log(f'{self.item.width * 1000:.0f} mm wide: gripper told {command:.2f} rad, stopped at {contact:.2f}')
        expect = getattr(self.item, 'grip_at', None)
        if expect is not None:          # held only if stopped where a good grip stops
            held_below = expect + self.item.grip_tol
        held = contact <= held_below and (expect is None or contact >= expect - self.item.grip_tol)
        self.record.event('grasp', at=(x, y), s=self.s, width=self.item.width, command=command, contact=contact,
                          held=held)
        if not held:
            why = 'closed on nothing' if contact > held_below + 0.1 else \
                'caught it at a corner' if contact > held_below else 'stopped wide: caught it by its ends'
            self.arm.open_gripper()
            self.arm.go(approach(x, y, z, pitch))
            self.arm.to_rest()
            raise Missed(f'gripper {why}')
        self.arm.go(approach(x, y, z, pitch) if pitch < -math.pi / 2 else polar(x, y, z + LIFT, pitch))
        # Still held once off the desk? Slipping out, it closes further.
        self.arm.wait(0.2)
        after = self.arm.joints['gripper']
        try:            # only for the record: a camera hiccup here mustn't end the run
            self.record.photo(self.cam.photo(), held=True, contact=contact, after=after)
        except RuntimeError as e:
            self.log(f'no picture of the grip ({e})')
        if after > min(contact + 0.1, held_below):
            self.log(f'slipped: gripper closed from {contact:.2f} to {after:.2f} rad on lifting')
            self.arm.open_gripper()
            self.arm.to_rest()
            raise Missed('slipped out on lifting')
        self.holding = True
        self.picked_from = self.in_desk((x, y))
        self.grip_limit = min(contact + 0.1, held_below)     # closed past this: it has been dropped
        remember(self.item.name, at=None)

    def put_here(self, x, y, drop_from=None, pitch=None):
        """Set the object down at base-frame (x, y), or let go of it `drop_from` m above the desk;
        at `pitch` if given and it works there."""
        if drop_from is not None and self.upright():
            return self.drop_upright(x, y)
        z = self.item.grasp_z + 0.01 if drop_from is None else self.cfg['table_z'] + drop_from
        if pitch is None or solve(x, y, z, pitch) is None or solve(x, y, z + LIFT, pitch) is None:
            pitch = self.grasp_plan(x, y, z, comfort=drop_from is None, steep=drop_from is None)   # as reaches()
        self.arm.transfer(polar(x, y, z, pitch))
        # Still holding it? Dropped on the way, the gripper has closed further (2026-12-07: the
        # AirPods case fell out on the way to the charger, and the run said done).
        self.arm.wait(0.2)
        if self.arm.joints['gripper'] > getattr(self, 'grip_limit', math.inf):
            self.arm.open_gripper()
            self.holding = False
            self.arm.to_rest()
            raise Missed(f'dropped the {self.item.name} on the way')
        if self.onto and drop_from is not None:
            # Slowly, and still a moment before lifting: opened at speed, a finger dragged the case
            # sideways as it let go.
            self.arm.open_gripper(ms=900)
            self.arm.wait(0.3)
        else:
            self.arm.open_gripper()
        self.holding = False
        if drop_from is None:
            remember(self.item.name, at=self.in_desk((x, y)))
        else:       # in a bowl (or a hand): not somewhere on the desk to look for it next time
            remember(self.item.name, inside=self.into)
        self.arm.go(polar(x, y, z + LIFT, pitch))

    def pick(self, found, tries=3):
        """Stand where the object (x, y, turn in the base frame) can be grasped and pick it,
        looking again after a miss: it has usually only been nudged."""
        for attempt in range(tries):
            for _ in range(3):
                desk = self.in_desk(found[:2])
                s_pick = self.stance(desk, found[2])
                if s_pick == self.s:        # stance only says so if it can be picked from here
                    break
                close = abs(s_pick - self.s) < self.cfg['tolerance']
                if close and self.strain(*found[:2], self.item.grasp_z) is not None \
                        and math.hypot(*found[:2]) <= self.cfg['pick_reach']:
                    break           # a move this short would land about as far off again
                self.move_to(s_pick, tolerance=0.02 if close else None,
                             good=lambda: self.stance(desk, found[2]) == self.s)
                found = self.find_here(self.in_base(desk)) or self.find()
            r = math.hypot(*found[:2])
            if r > self.cfg['pick_reach']:
                # A little past pick_reach and the base won't go nearer (the move is too short for a
                # stroke): grasp from here if the arm reaches it. 24.2 cm out, the base was asked
                # three times for 3 cm, never moved, and the run ended (2026-12-09).
                if r > self.cfg['pick_reach'] + self.cfg['pick_stretch'] \
                        or self.reachable(*found[:2], self.item.grasp_z, comfort=False) is None:
                    raise Abort(f'the {self.item.name} is {r * 100:.0f} cm out from here, too far to grasp well, '
                                f'and the base did not get where it could be grasped from')
                self.log(f'{r * 100:.1f} cm out, past {self.cfg["pick_reach"] * 100:.0f}: grasping from here anyway')
            try:
                return self.pick_here(*found)
            except Missed:
                if attempt == tries - 1:
                    raise
                self.log('missed; looking again')
                found = self.find_here(found[:2]) or self.find()

    def next_drop(self):
        """Where to set the held object down to get it closer to the goal, (desk xy, turn): the
        gripper is also the push pad, so nothing is carried while the base moves.

        Every spot it can be set down from here is weighed with every rail position it could be
        picked up again from, by base travel, the strain of both grasps, and what is left to do
        from there (to_go). A pen is set down lined up with the arm, so it has to be picked up
        from where it doesn't look too far askew."""
        # Every set-down gets it closer to the goal, by a fair step if it can (asked for,
        # 2026-12-08), else by any.
        for step in (self.cfg['hop_min'], 0.01):
            best = self._next_drop(step)
            if best is not None and best[0] < self.to_go(self.s):
                return best[1], best[2]
        raise Abort(f'nowhere to set the {self.item.name} down that gets it closer')

    def _next_drop(self, step):
        """(cost, desk xy, turn) of the best set-down at least `step` closer to the goal, or None."""
        place = self.goal[0]
        now = math.dist(self.picked_from, place) if getattr(self, 'picked_from', None) is not None \
            else math.dist(self.in_desk((0.2, 0.0)), place)
        # Kept clear of a bowl's rim; onto something flat, only off it: 21 cm from the charger, a
        # set-down 5 cm closer was inside the bowl's 18 cm, and the run ended (2026-12-08).
        clear = self.cfg['onto_clear'] if self.onto else self.cfg['drop_clear']
        w, rails = self.cfg['strain_weight'], np.arange(self.rail.s_min, self.rail.s_max + 1e-9, 0.01)
        set_z, best = self.item.grasp_z + 0.01, None
        # Something picked up lined up with the base (max_off) has to be set down far enough out
        # to be seen straight ahead.
        # Not too close in either: from 13 cm out it took a tilted grasp, missed and nudged the
        # case in further each time (2026-12-07).
        min_x = max(self.see_from() + 0.01, 0.15) if getattr(self.item, 'max_off', None) is not None else 0.0
        for r in np.arange(self.see_from(), 0.30, 0.02):      # where it can be seen again
            for yaw in np.radians(np.arange(-80, 81, 10)):
                x, y = r * math.cos(yaw), r * math.sin(yaw)
                desk = self.in_desk((x, y))
                if x < self.cfg['drop_min_x'] or math.dist(desk, place) < clear \
                        or math.dist(desk, place) > now - step or not self.reaches(x, y, set_z) or x < min_x:
                    continue
                put = self.strain(x, y, set_z, comfort=True)
                for s in rails:
                    # Picked up again only from where stance would: chosen with a looser test, a
                    # set-down spot had no stance to pick it up from, and the run ended (2026-12-08).
                    grasp = self.grasp_from(desk, s, yaw, self.item.max_off if min_x else None)
                    if grasp is None or grasp[1] > self.item.max_skew:
                        continue
                    pick = grasp[0]
                    cost = abs(s - self.s) + w * (put + pick) + self.to_go(s)
                    if best is None or cost < best[0]:
                        best = (cost, desk, yaw)
        return best

    def carry(self, drop_from=None):
        """Put the held object at the goal, hopping it along the rail if it is out of reach."""
        place, z = self.goal
        # What the drops onto it have been off by, aimed the other way from the first drop on: it
        # is much the same every time (the arm sags reaching out), and a re-drop costs 15 s.
        self.corrections, self.onto_bias = 0, np.zeros(2)
        if self.onto:
            bias = np.array(recall(f'{self.item.name} on {self.onto}').get('bias', [0.0, 0.0]))
            if np.hypot(*bias) < self.cfg['max_bias']:
                self.onto_bias = bias
        for _ in range(self.cfg['max_hops'] + self.cfg['corrections'] + 1):
            goal = self.in_base(place)
            if self.done_here() and self.into and self.container(self.into)['moves']:
                place = self.look_again(self.into, np.array(place) + [self.drop_in, 0.0]) - [self.drop_in, 0.0]
                self.goal = (tuple(place), z)
                goal = self.in_base(place)
            try:
                final = self.done_here()
                if not final:
                    try:
                        drop, turn = self.next_drop()
                    except Abort:
                        # No set-down gets it closer, but the goal is in reach, if only just: put it
                        # there rather than give up (26.2 cm out, 2 mm past drop_reach, 2026-12-08).
                        if not self.reaches(*goal, z):
                            raise
                        self.log(f'putting it on the {self.into or "goal"} from {math.hypot(*goal) * 100:.0f} cm out')
                        final = True
                if final:
                    if self.onto:
                        place = self.aim_onto(place)
                        self.goal = (tuple(place), z)
                        goal = self.in_base(place)
                    aim = goal - getattr(self, 'onto_bias', np.zeros(2)) if self.onto else goal
                    # Let go held as it was picked up: let go tilted the other way from how it
                    # was gripped, it landed on an edge and slid.
                    self.put_here(*aim, drop_from=drop_from,
                                  pitch=getattr(self, 'grasp_pitch', None) if self.onto else None)
                    if self.onto and not self.landed(goal):
                        continue
                    self.arm.to_rest()
                    self.log('done')
                    return
                self.put_here(*self.in_base(drop))
            except Missed as e:
                self.log(f'{e}; looking for it')
                self.pick(self.find())
                continue
            # Go straight to where it will be picked up from, and look for it only there.
            self.move_to(self.stance(drop, turn), good=lambda: self.stance(drop, turn) == self.s)
            self.pick(self.find_here(self.in_base(drop)) or self.find())
        raise Abort(f'still out of reach after {self.cfg["max_hops"]} set-downs')

    @contextlib.contextmanager
    def raised(self, height, grasp_up=0.0):
        """Within this, the object is taken to sit `height` m above the desk (on the charger):
        seen from the side, 1 cm of height is up to 1 cm across the desk, and the fingers would
        press on the charger. It is grasped `grasp_up` m higher still."""
        z = self.item.grasp_z
        self.item.raised, self.item.grasp_z = height, z + height + grasp_up
        try:
            yield
        finally:
            self.item.raised, self.item.grasp_z = 0.0, z

    def offset_on(self, goal):
        """One look at the flat thing the object was set on: (charging, seen), where charging
        says whether the charger's ring glows green and seen is (where the object is from its
        middle, as a base-frame xy vector; where it is; which way its long side lies), both seen
        in one picture, or None if either isn't made out. (False, None) if there is no look. The two from
        separate looks put a case 1.5-2 cm off at 0.9 (2026-12-08): seen together, what the
        camera and the arm get wrong is mostly the same for both."""
        info = self.container(self.onto)
        top = self.cfg['table_z'] + info['height']
        charging, found = False, None
        # The object sits up to its half diagonal out from the middle, so all of the charger and
        # more is kept in view: with most of it, the case's top was cut off by the picture's edge
        # and nothing was measured (2026-12-08). Failing that, the usual look aimed at it.
        for view in ('close', 'near'):
            if view == 'close':
                seen = self.look_at_disc(goal, top, info['radius'], below=self.cfg['fingers_below'], margin=1.5)
            else:
                seen = self.disc_seen(self.look(LOOK_NEAR, math.atan2(goal[1], goal[0])), goal, top, info['radius'])
            if seen is None:
                continue
            charging, found = self.measure_on(seen, info)
            if charging or found is not None:
                break
        return charging, found

    def measure_on(self, seen, info):
        """(charging, (offset, where, which way)) from one look at the charger; see offset_on."""
        img, q, near, rad_px = seen
        charging = glows(img, near, 1.5 * rad_px) >= self.cfg['glow_px']
        pts = dark_outline(img, near, rad_px)
        on_desk = [self.on_table(tuple(p), q, height=info['height']) for p in pts]
        fit = fit_circle([p for p in on_desk if p is not None], info['radius'], 0.004)
        if fit is None or fit[2] < max(25, 0.25 * 2 * math.pi * rad_px):
            return charging, None
        with self.raised(info['height']):
            case = self.item.white_one(self, img, q)
        if case is None:
            return charging, None
        return charging, (np.array(case[0]) - fit[0], np.array(case[0]), case[1])

    def nudge(self, offset, case, along):
        """Push the object (on the charger) toward the charger's middle by `offset` reversed:
        the closed fingertips come down beside it, on the side away from the middle, at half its
        height, and push it across. Its outline says where its edge is on that side."""
        dist = float(np.hypot(*offset))
        u = -np.asarray(offset) / dist                  # the way it is to go
        th = math.atan2(u[1], u[0]) - along
        edge = self.item.length / 2 * abs(math.cos(th)) + self.item.width / 2 * abs(math.sin(th))
        end = case - u * (edge + self.cfg['finger_half']) + u * dist
        start = end - u * (dist + self.cfg['nudge_clear'])
        z = self.cfg['table_z'] + self.container(self.onto)['height'] + self.item.height * self.cfg['nudge_at'] \
            + self.cfg['nudge_sag']
        # Not tilted back past straight down: the fingertips lead only in front of the wrist.
        pitch = reachable(*start, z, comfort=False)
        if pitch is None or solve(*end, z, pitch) is None or solve(*start, z + LIFT, pitch) is None \
                or solve(*end, z + LIFT, pitch) is None:
            raise Abort('no way to push it from there')
        self.arm.close_gripper()
        self.arm.transfer(polar(*start, z + LIFT, pitch))
        self.arm.go(polar(*start, z, pitch))
        self.arm.go(polar(*end, z, pitch), speed=self.cfg['nudge_speed'])
        self.arm.go(polar(*end, z + LIFT, pitch))

    def landed(self, goal):
        """Look at where the object was let go: True if it is on the middle of the goal (base xy),
        or close enough after the corrections allowed. If not, it is picked up again: off the
        charger to be put down again, aimed afresh, or from wherever it fell."""
        info = self.container(self.onto)
        charging, seen = self.offset_on(goal) if info.get('radius') else (False, None)
        offset = None if seen is None else seen[0]
        if offset is not None:
            # Aimed the other way next time: this also takes out what the arm gets wrong every
            # time (it sags reaching out), which aiming afresh alone doesn't.
            self.onto_bias = getattr(self, 'onto_bias', np.zeros(2)) + offset
            self.log(f'the {self.item.name} is {offset[0] * 100:+.1f}, {offset[1] * 100:+.1f} cm from the '
                     f'{self.onto}\'s middle')
        # The charger's ring glows green once it charges: that is the goal, wherever it sits. Its
        # glow also hides the dark rim the offset is measured by (2026-12-08).
        if charging:
            self.log(f'on the {self.onto}, charging')
            if offset is not None:
                remember(f'{self.item.name} on {self.onto}', bias=self.onto_bias)
            return True
        # A little off: pushed toward the middle, looking again after each push (asked for,
        # 2026-12-08). The fingertip lands only to about a centimetre, so one push alone could
        # go short or long; looking again after each, that doesn't matter.
        for _ in range(self.cfg['nudges']):
            if offset is None or not self.cfg['landed_tol'] <= np.hypot(*offset) <= self.cfg['nudge_max']:
                break
            self.log(f'nudging it {np.hypot(*offset) * 100:.1f} cm toward the middle')
            try:
                self.nudge(*seen)
            except Abort as e:
                self.log(f'no nudge: {e}')
                break
            charging, seen = self.offset_on(goal)
            offset = None if seen is None else seen[0]
            if charging:
                break
            if offset is not None:
                self.log(f'now {offset[0] * 100:+.1f}, {offset[1] * 100:+.1f} cm from the middle')
        if charging:
            self.log(f'on the {self.onto}, charging')
            remember(f'{self.item.name} on {self.onto}', bias=self.onto_bias)
            return True
        with self.raised(info['height']):
            found = self.find_here(goal)
        off = None if found is None else math.dist(found[:2], goal)
        if offset is not None:
            off = float(np.hypot(*offset))
        on_it = off is not None and off < info.get('radius', 0.05)
        # Seen from separate looks the case and the middle are only good to 1-2 cm: no re-drop
        # over less than that.
        tol = self.cfg['landed_tol'] if offset is not None else self.cfg['landed_tol_rough']
        if off is not None and (off < tol or on_it and self.corrections >= self.cfg['corrections']):
            self.log(f'on the {self.onto}, {off * 100:.1f} cm from its middle')
            if offset is not None:
                remember(f'{self.item.name} on {self.onto}', bias=self.onto_bias)
            return True
        if on_it:
            # Charging wants it within about a centimetre of the middle (asked for, 2026-12-08).
            self.corrections += 1
            self.log(f'on the {self.onto} but {off * 100:.1f} cm from its middle: setting it down again')
            # A little higher: off the charger, steeply, it sometimes went in too deep.
            with self.raised(info['height'], grasp_up=self.cfg['regrasp_up']):
                self.pick(found)
            return False
        self.log(f'not on the {self.onto}' + ('' if off is None else f': {off * 100:.0f} cm off'))
        self.pick(found or self.find())
        return False

    # --- the task ---------------------------------------------------------
    def run(self, place=None, into=None, onto=None):
        """Fetch the object to desk xy `place`, drop it into the container called `into`, or set
        it down on the middle of the flat thing called `onto`."""
        drop_from = max(self.cfg['drop_from'], self.container(into)['height']
                        + self.cfg['rim_clear']) if into else None
        # A run that stopped with the object in the gripper left a note. Believe it unless the
        # gripper has been opened since.
        self.onto = onto
        note = recall(self.item.name)
        self.holding = 'at' in note and note['at'] is None and self.arm.joints['gripper'] > 0.45
        self.locate()
        self.into = into
        if into:
            middle = self.find_container(into)
            # Aim a little to the near side of the middle: a bowl is wide, the arm's reach isn't.
            # Into something narrow (a pen holder) no more than a quarter of the way out, or the pen
            # lands on the rim.
            width = self.widths.get(into)
            self.drop_in = self.cfg['drop_in'] if width is None else min(self.cfg['drop_in'], width / 4)
            if self.upright():
                self.drop_in = 0.0      # upright_drop aims for itself
            place = np.array(middle) - [self.drop_in, 0.0]
        elif onto:
            # Let go just above it: setting down on its top could press on it.
            place = self.find_container(onto)
            drop_from = self.container(onto)['height'] + self.item.height / 2 + self.cfg['release_gap']
            self.into = onto
        z = self.item.grasp_z + 0.01 if drop_from is None else self.cfg['table_z'] + drop_from
        if rail_target_for((*place, z), self.rail, self.s) is None:
            raise Abort('no rail position reaches the place point')
        self.goal = (tuple(place), z)
        if onto and not self.holding:
            # Already on it and charging (the ring glows green): leave it be.
            charging, _ = self.offset_on(self.in_base(place))
            if charging:
                self.log(f'the {self.item.name} is already on the {onto}, charging')
                remember(self.item.name, at=tuple(place))
                self.arm.to_rest()
                return
        if not self.holding:
            self.pick(self.find())
        self.carry(drop_from)


def main():
    ap = argparse.ArgumentParser(description='Pick something up and put it somewhere.')
    ap.add_argument('--pick', default='cube', metavar='NAME', help="'cube', or a name for the detector (pen)")
    ap.add_argument('--place', nargs=2, type=float, metavar=('X', 'Y'), help='put it at this desk point, m')
    ap.add_argument('--into', metavar='NAME', help='drop it into this container (holder, bowl)')
    ap.add_argument('--onto', metavar='NAME', help='set it down on this (charger)')
    ap.add_argument('--where', action='store_true', help='just report the rail position')
    a, ros_args = ap.parse_known_args()
    if not a.where and a.place is None and a.into is None and a.onto is None:
        ap.error('give --place X Y, --into NAME, --onto NAME or --where')
    rclpy.init(args=ros_args)
    node = rclpy.create_node('fetch')
    try:
        f = Fetch(node, a.pick)
        if a.where:
            f.locate()
            f.arm.to_rest()
        else:
            f.run(tuple(a.place) if a.place else None, a.into, a.onto)
    except Abort as e:
        node.get_logger().error(str(e))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
