"""The things fetch can pick up, and the geometry of closing the gripper on them. No ROS.

    Cube(cfg).see(fetch, img, joints)    # (x, y, turn) in the base frame, or None
    Rod('pen', cfg).see(...)             # the same, found by name with the detector
    Block('airpods', cfg).see(...)       # the same, for something boxy listed in fetch.yaml
    item_for(name, cfg)                  # whichever of those the name means
    roll_for(skew(approach, turn, period), pitch, max_tilt)   # wrist roll to square the fingers
    grip_for(width, squeeze)             # gripper command, and the angle that means "holding"
"""
import math

import numpy as np
import cv2
from goi_perception.wrist_cam import find_block, find_cube, find_rod, find_white

HALF_OPEN = 0.03        # fingertip to gripper centreline with the gripper open, m
# Gap between the fingertips = 2 FINGER sin(SHUT - gripper angle). Fitted to the gripper open
# (7.1 cm at -1.26 rad) and stopped on the 4.3 cm cube (0.02 rad); it then puts an 8 mm pen at
# 0.52 rad, where the gripper did stop on one.
FINGER, SHUT = 0.0374, 0.63


class Cube:
    """The foam cube: found by colour. Looks the same every quarter turn."""
    name, period = 'cube', math.pi / 2

    def __init__(self, cfg):
        self.size = cfg['cube']
        self.grasp_z, self.max_tilt = cfg['grasp_z'], 0.015
        self.max_skew = math.radians(45)        # left askew after the wrist rolls (see askew)
        self.width, self.squeeze = self.size, 0.15      # foam: not too hard

    def see(self, fetch, img, q):
        edge = find_cube(img)
        if edge is None:
            return None
        centre, turn = cube_pose([fetch.on_table(uv, q) for uv in edge], fetch.eye.frame(q)[0][:2], self.size)
        return float(centre[0]), float(centre[1]), turn


class Rod:
    """Something long and thin lying on the desk (a pen), found by name. Looks the same every half
    turn. It is too low for the wrist to roll far, so the base has to line up with it more closely,
    and too thin to hold the fingers far apart."""
    period = math.pi

    def __init__(self, name, cfg):
        self.name = name
        self.grasp_z, self.max_tilt = cfg['rod_z'], 0.004
        self.max_skew = math.radians(30)        # closing fingers pull a pen this far square
        self.width, self.squeeze = 0.008, 0.25  # width is measured in each picture; hard, so grip it hard

    def see(self, fetch, img, q):
        boxes = fetch.detect(img, [self.name])
        ends = find_rod(img, boxes[0]['box']) if boxes else None
        if ends is None:
            return None
        a, b = (fetch.on_table(uv, q) for uv in ends[:2])
        if a is None or b is None:
            return None
        # Thickness in metres, by the scale of its length. The mask takes in some shadow, so one
        # pen read 3-20 mm; at 20 mm the gripper stopped where a miss would, so keep it to a pen's.
        width = ends[2] * np.linalg.norm(b - a) / math.hypot(*np.subtract(ends[1], ends[0]))
        self.width = min(0.012, max(0.006, width))
        return float((a + b)[0] / 2), float((a + b)[1] / 2), math.atan2(*(b - a)[::-1]) % math.pi


class Block:
    """Something small and boxy lying flat (an earbuds case), found by name and sized in fetch.yaml
    (things). Looks the same every half turn, and is grasped across its width, along its length.

    The detector says roughly where it is, or failing that (it doesn't know an AirPods case) a
    white thing with the right footprint does. From the side its height hides which way it lies,
    so the arm then looks straight down on it: the outline from there is its footprint."""
    period = math.pi
    over = 0.10             # fingertip height for the look from above, m: the camera is 10 cm higher

    def __init__(self, name, cfg):
        thing = cfg['things'][name]
        self.name, self.labels = name, thing['labels']
        self.width, self.length, self.height = thing['width'], thing['length'], thing['height']
        self.turn = math.radians(thing.get('turn', 0))
        self.grasp_z, self.max_tilt = cfg['table_z'] + self.height / 2, 0.01
        self.raised = 0.0       # m it sits above the desk (on the charger); see Fetch.raised
        self.white_v, self.white_s = 224, 60    # its top: V over, S under (the case: V 236-245, S 15-24)
        self.max_skew = math.radians(25)        # further round, it is wider than the open gripper
        self.squeeze = 0.2                      # hard and smooth
        # Grasped with the base lined up so it is within this of straight ahead, m: there the arm
        # reaches it 65-80 deg down, steep enough for the wrist to roll the fingers square across
        # its narrow side. 16 cm off to the side it came in at 45 deg and missed three times.
        self.max_off = 0.04
        # Up against the base it is seen by fetch's LOOK_CLOSE (from 8 cm out) and grasped with the
        # gripper tilted back past straight down, up to back_tilt deg: from 8 to 12 cm only
        # -100 to -115 deg reach, the wrist then out over the case, not over the base.
        self.see_from, self.back_tilt = 0.08, 25
        # Where the gripper stops on it, rad: good grips across the narrow side, watched, all
        # stopped at -0.42 to -0.44 (the case is hard; grip_for's fit is to the foam cube). Ones at
        # 0.0-0.07 had caught a corner and let go on lifting.
        self.grip_at, self.grip_tol = -0.43, 0.12

    def see(self, fetch, img, q):
        # The detector also calls the black charger an earbuds case: a box with a dark middle isn't
        # the (white) case. With the case on the charger it boxes both, cut off at the picture's
        # edge, 4 cm off; so the white outline, when there is one, says where it is.
        boxes = [b for b in fetch.detect(img, self.labels) if bright_middle(img, b['center'])]
        white = self.white_one(fetch, img, q)
        if white is not None:
            rough = white[0]
        else:
            rough = fetch.on_table(boxes[0]['center'], q, self.raised + self.height / 2) if boxes else None
        if rough is None:
            return None
        r, yaw = math.hypot(*rough), math.atan2(rough[1], rough[0])
        for over in (self.over, 0.07, 0.05):        # close to the base, only from lower down
            seen = fetch.look((r - fetch.eye.up, over, -math.pi / 2), yaw)
            if seen is not None:
                return self.from_above(fetch, *seen, rough)
        # Can't get above it. Its outline in this picture, put on the desk, still says which way
        # it lies; failing that, guess it lies lined up with the arm (close to the base, that
        # guess had it grasped the long way, 2026-12-07).
        turn = (white[1] + self.turn) % math.pi if white is not None else yaw % math.pi
        return float(rough[0]), float(rough[1]), turn

    def white_one(self, fetch, img, q):
        """(base-frame xy, direction of its long side) of a white thing in the picture whose top,
        projected onto a plane at its height, is about this size (paper is bigger, the shine on
        the desk isn't white), or None."""
        # A little dimmer and bluer than find_white's own cut, and its size taken loosely: in the
        # evening only the brightest of its top passed, 3 cm across, and it went unseen in plain
        # view (2026-12-08).
        for hull in find_white(img, v_min=self.white_v, s_max=self.white_s):
            pts = [fetch.on_table(uv, q, self.raised + self.height) for uv in hull]
            if any(p is None for p in pts):
                continue
            rect = cv2.minAreaRect(np.array(pts, np.float32))
            (cx, cy), (w, l) = rect[0], sorted(rect[1])
            if abs(w - self.width) < 0.018 and abs(l - self.length) < 0.022:
                c = cv2.boxPoints(rect)
                long = max((c[1] - c[0], c[2] - c[1]), key=np.linalg.norm)
                return np.array([cx, cy]), math.atan2(long[1], long[0]) % math.pi
        return None

    def from_above(self, fetch, img, q, rough):
        """(x, y, turn) from a picture taken above where it roughly is, or None if nothing its
        size is there (the detector does see things)."""
        eye = fetch.eye
        origin, right, down, ahead = eye.frame(q)
        to = np.array([*rough, fetch.cfg['table_z'] + self.raised + self.height]) - origin
        depth = float(to @ ahead)
        if depth <= 0.05:
            return None
        near = (eye.cx + eye.fx * float(to @ right) / depth, eye.cy + eye.fx * float(to @ down) / depth)
        block = find_block(img, near, self.width * self.length * (eye.fx / depth) ** 2)
        if block is None:
            return None
        (u, v), (du, dv) = block
        half = 0.5 * math.sqrt(self.width * self.length) * eye.fx / depth
        fetch.mark([(u - half, v - half, u + half, v + half, self.name)])
        centre, a, b = (fetch.on_table((u + t * du, v + t * dv), q, self.raised + self.height) for t in (0, -15, 15))
        if centre is None or a is None or b is None:
            return None
        return float(centre[0]), float(centre[1]), (math.atan2(*(b - a)[::-1]) + self.turn) % math.pi


def bright_middle(img, uv, half=8, v_min=160):
    """Whether the middle of a detector's box is bright: the white case's box is (V 184-255), the
    black charger's isn't (93-129)."""
    u, v = int(uv[0]), int(uv[1])
    patch = img[max(v - half, 0):v + half, max(u - half, 0):u + half]
    return patch.size > 0 and float(np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[..., 2])) >= v_min


class Ball:
    """A ping-pong ball: found by name, or as a white thing about its size. It looks the same from
    every side, so it is grasped from wherever the arm comes in, without rolling the wrist."""
    name, period = 'ball', math.pi
    labels = ['ping pong ball', 'ball']

    def __init__(self, cfg):
        self.width = self.length = self.height = 0.040
        self.grasp_z, self.max_tilt = cfg['table_z'] + self.height / 2, 0.01
        self.max_skew = math.pi         # any way round will do
        # Gently: told 0.0 rad it stops on the ball well short of that. A good grip stops between
        # grip_at +- grip_tol; an empty gripper at about -0.05.
        self.squeeze = -0.07
        self.grip_at, self.grip_tol = -0.4, 0.3
        # As for the AirPods case: grasped lined up with the base, steeply, and placed by a look
        # from straight above. From the side, 28 cm out, the fingers nudged it 2 cm, three times.
        self.max_off, self.see_from, self.over = 0.04, 0.12, 0.10

    def see(self, fetch, img, q):
        boxes = fetch.detect(img, self.labels)
        rough = fetch.on_table(boxes[0]['center'], q, self.height / 2) if boxes else None
        if rough is None:
            white = Block.white_one(self, fetch, img, q)
            rough = white[0] if white is not None else None
        if rough is None:
            return None
        r, yaw = math.hypot(*rough), math.atan2(rough[1], rough[0])
        seen = fetch.look((r - fetch.eye.up, self.over, -math.pi / 2), yaw)
        at = self.from_above(fetch, *seen, rough) if seen else None
        at = rough if at is None else at
        return float(at[0]), float(at[1]), math.atan2(at[1], at[0]) % math.pi

    def from_above(self, fetch, img, q, rough):
        """Its centre, base-frame xy, from a picture taken above where it roughly is: the middle
        of the white outline nearest where it was expected, which from above is right over the
        ball's centre. None if nothing like it is there."""
        eye = fetch.eye
        origin, right, down, ahead = eye.frame(q)
        to = np.array([*rough, fetch.cfg['table_z'] + self.height / 2]) - origin
        depth = float(to @ ahead)
        if depth <= 0.05:
            return None
        near = np.array([eye.cx + eye.fx * float(to @ right) / depth, eye.cy + eye.fx * float(to @ down) / depth])
        size = eye.fx * self.width / depth            # its diameter in pixels
        # Dimmer than find_white's cut: that takes only the lit top of a ball, off centre.
        hsv = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2HSV)
        mask = ((hsv[..., 2] > 170) & (hsv[..., 1] < 75)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
        balls = [i for i in range(1, n) if 0.5 * size < stats[i][2] < 1.8 * size]
        if not balls:
            return None
        i = min(balls, key=lambda i: np.linalg.norm(centres[i] - near))
        ys, xs = np.where(labels == i)
        (u, v), _ = cv2.minEnclosingCircle(np.stack([xs, ys], 1).astype(np.float32))
        fetch.mark([(u - size / 2, v - size / 2, u + size / 2, v + size / 2, 'ball')])
        return fetch.on_table((u, v), q, self.height / 2)


def item_for(name, cfg):
    """The cube, the ball, something listed under things in fetch.yaml, or else something pen-like."""
    if name == 'cube':
        return Cube(cfg)
    if name in ('ball', 'ping pong ball'):
        return Ball(cfg)
    return Block(name, cfg) if name in cfg.get('things', {}) else Rod(name, cfg)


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


def askew(off, pitch, max_tilt):
    """How far (rad) the fingers still close askew across an object `off` rad from the approach
    direction, once the wrist has rolled what it can (roll_for). Pointing straight down the wrist
    can roll any amount; lower down, less."""
    roll, _ = roll_for(off, pitch, max_tilt)
    return abs(off - math.atan(math.tan(roll) * math.sin(abs(pitch))))


def grip_for(width, squeeze):
    """(gripper command, angle below which it is holding something) for an object `width` m wide.

    The fingers touch it at SHUT - asin(width / 2 FINGER); the command is `squeeze` rad past that.
    With nothing there the gripper stops 0.05 rad short of its command, so stopping well before
    that means something is between the fingers. The estimate of the width can be a few mm out."""
    touch = SHUT - math.asin(min(1.0, width / 2 / FINGER))
    command = min(0.82, touch + squeeze)        # the servo's limit is 0.84 rad
    return command, command - 0.11
