"""Throw: find a ping-pong ball on the desk and pick it up (as fetch does), find a person with the
wrist camera and throw the ball at them. The driver and host/detector_server.py have to be running.

    ros2 run goi_control throw             # find the ball, pick it up, throw it
    ros2 run goi_control throw --pick cube # throw the foam cube instead
    ros2 run goi_control throw --under     # underhand (default: overhand)
    ros2 run goi_control throw --hand      # hand it the ball when the gripper opens instead
    ros2 run goi_control throw --release 20   # let go 20 ms later than planned (-20: earlier)
    ros2 run goi_control throw --plan      # just print the throws: speeds, release angle, reach

The person has to stand out of the arm's reach (a metre off is plenty): the throw is a fast swing.
A throw is one trajectory played on the board, the base pointing at the person, the arm swinging
in its plane flat out (faster than the servos turn), the gripper opening where the ball would carry
furthest. Overhand (the default): from leaning forward with the elbow up and the wrist cocked back,
the elbow and wrist whip forward; it lets go early, while the fingertips still head up: about
2.4 m/s, 17 deg up, 36 cm over the desk. Underhand (--under): from upright with the wrist hanging,
it scoops up and forward and lets go halfway, about 1.8 m/s, 57 deg up: a lob.
"""
import argparse
import json
import math
import time
import urllib.request

import cv2
import rclpy
from arm_driver import kinematics as k
from arm_driver.arm import GRIPPER_OPEN, Abort, Arm, duration, solve
from goi_perception import config
from goi_perception.wrist_cam import WristCam
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from goi_control.fetch import Fetch, k210_port
from goi_control.record import Record

D = math.radians
# name: (wind-up, follow-through, release in this fraction of the swing at the earliest, lowest
# and highest angle up to let go at). Searched over start and end poses that keep the arm 6 cm off
# the desk and clear of the fence, for the furthest throw. The base points at the person.
SWINGS = {
    # leaning well forward, the elbow and the wrist wound right back (the fence moved to -10 cm for
    # this); they whip forward. The fingertips head up only early on, so it lets go early, heading
    # 20+ deg up (at 10 deg it threw a bit downwards, 2026-12-07). Swinging the shoulder as well, either
    # way, threw shorter: forward it tips the fingertips down, and back it runs into the fence.
    'overhand': (dict(shoulder=1.2, elbow=1.5, wrist_pitch=1.5), dict(shoulder=1.2, elbow=-0.3, wrist_pitch=-0.3),
                 0.0, D(20), D(45)),
    # upright, forearm out, wrist hanging; scoops up and forward, letting go 15-20 cm up, ~57 deg up
    'underhand': (dict(shoulder=0.0, elbow=-1.5, wrist_pitch=-1.5), dict(shoulder=0.6, elbow=-0.3, wrist_pitch=-0.3),
                  0.5, D(35), D(70)),
}
# rad/s for the busiest joint. Faster than the servos turn (about 6-6.5 rad/s), so they run flat
# out the whole swing: 5, which they keep up with, threw too softly (2026-12-07). The speeds this
# plans with are commanded ones; the ball leaves at what the servos manage, about 2.4 m/s sidearm.
RATE = 8.0
STEP_MS = 20
# The gripper is told to open this long after the command passes the release point: ~30 ms to
# send the swing, and the servos trail a command they can keep up with by a tick or two. Told
# to go faster than they can (8.6 rad/s), they had trailed by over 100 ms; at 5 rad/s, +80 was
# still early and +160 a little late, +120 about right (2026-12-07). Flat out they reach the
# release point sooner but trail the command by more; +120 overhand let go a bit late.
LAG_MS = 100
HOLD_MS = 300           # the follow-through is held this long (the gripper may open in it)
BASE_LIMIT = D(88)
LOOK = (0.10, 0.32, 0.0)    # fingertip (r, z, pitch): the camera level, 36 cm up, sees people across the desk
YAWS = [D(a) for a in (0, 30, -30, 60, -60)]
MIN_X = -0.10           # the driver's fence


def tip(j):
    """Fingertip (r, z) in the arm's plane for joints {shoulder, elbow, wrist_pitch}."""
    x, _, z, _ = k.fk(0.0, j['shoulder'], j['elbow'], j['wrist_pitch'])
    return x, z


def _tip3(base, j):
    x, y, z, _ = k.fk(base, j['shoulder'], j['elbow'], j['wrist_pitch'])
    return x, y, z


class Throw:
    """A swing aimed at `aim`: points [(ms, base, joints)], the index at which the gripper opens,
    and the ball's speed (m/s), angle up and height above the desk there."""

    def __init__(self, name, points, release, speed, elev, height):
        self.name, self.points, self.release = name, points, release
        self.speed, self.elev, self.height = speed, elev, height
        self.roll = 0.0

    @property
    def reach(self):
        return reach(self.speed, self.elev, self.height)


def _roll(base, j, v):
    """Wrist roll that puts the fingers' closing line square to the ball's velocity `v`, so it
    leaves between them or past their tips rather than into one. At roll 0 they close across the
    arm's plane: thrown sidearm, the ball went into a finger (2026-12-07)."""
    p = k.fk(base, j['shoulder'], j['elbow'], j['wrist_pitch'])[3]
    g = (math.cos(p) * math.cos(base), math.cos(p) * math.sin(base), math.sin(p))     # the way the fingers point
    t = (-math.sin(base), math.cos(base), 0.0)                                         # the closing line at roll 0
    n = (g[1] * t[2] - g[2] * t[1], g[2] * t[0] - g[0] * t[2], g[0] * t[1] - g[1] * t[0])
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    roll = math.atan2(-dot(v, t), dot(v, n))
    return (roll + math.pi / 2) % math.pi - math.pi / 2       # the fingers are symmetric


def _swing(name, aim, table_z):
    """The swing `name` with the base at `aim`, or None if the arm would go behind the fence."""
    wind_up, follow, first, lo, hi = SWINGS[name]
    span = max(abs(follow[j] - wind_up[j]) for j in wind_up)
    n = max(4, round(span / RATE / (STEP_MS / 1000)))
    pts = [{j: wind_up[j] + (follow[j] - wind_up[j]) * i / n for j in wind_up} for i in range(n + 1)]
    for j in pts:
        if min(p[0] for p in k.chain_points(aim, j['shoulder'], j['elbow'], j['wrist_pitch']).values()) < MIN_X + 0.005:
            return None
    best = None
    for i in range(max(2, math.ceil(first * n)), n):
        p0, p1 = _tip3(aim, pts[i - 1]), _tip3(aim, pts[i + 1])
        v = [(p1[c] - p0[c]) / (2 * STEP_MS / 1000) for c in range(3)]
        vh = math.hypot(v[0], v[1])
        elev = math.atan2(v[2], vh)
        if not lo < elev < hi:
            continue
        t = Throw(name, None, i, math.hypot(vh, v[2]), elev, _tip3(aim, pts[i])[2] - table_z)
        t.roll = _roll(aim, pts[i], v)
        if best is None or t.reach > best.reach:
            best = t
    if best is not None:
        best.points = [(STEP_MS * m, aim, j) for m, j in enumerate(pts)]
    return best


def plan(aim, table_z, name='overhand', shift_ms=0):
    """The throw `name` at a person at base yaw `aim`, the gripper opening LAG_MS (+ shift_ms)
    after the command passes the release point, the follow-through held after. Abort if it won't do."""
    t = _swing(name, aim, table_z)
    if t is None:
        raise Abort(f'no {name} throw fits a person at {math.degrees(aim):.0f} deg')
    t.points += [(t.points[-1][0] + STEP_MS * (m + 1), *t.points[-1][1:]) for m in range(HOLD_MS // STEP_MS)]
    t.release = min(len(t.points) - 1, max(1, t.release + round((LAG_MS + shift_ms) / STEP_MS)))
    return t


def reach(speed, heading, height):
    """How far a ball let go `height` m above the desk at `speed` m/s, `heading` up from level,
    lands (m), without drag (a ping-pong ball has a lot)."""
    vx, vz, g = speed * math.cos(heading), speed * math.sin(heading), 9.81
    t = (vz + math.sqrt(vz * vz + 2 * g * height)) / g
    return vx * t


class Thrower:
    def __init__(self, node, fetch=None):
        """With a Fetch, its arm, camera and record are used (it has the port open)."""
        self.cfg = config.load('fetch.yaml')
        if fetch is not None:
            self.record, self.log, self.arm, self.cam = fetch.record, fetch.log, fetch.arm, fetch.cam
            return
        self.record = Record()
        self.log = lambda text: (node.get_logger().info(text), self.record.log(text))
        self.arm = Arm(node, spin=True)
        self.arm.wait_for_joints()
        self.cam = WristCam(k210_port(self.cfg['port']))

    def pick(self, fetch):
        """Find the thing and pick it up, then hold it less tightly: it has to come away cleanly."""
        fetch.locate()
        fetch.pick(fetch.find())
        self.hold = self.arm.joints['gripper'] + 0.06
        self.arm.close_gripper(position=self.hold)
        self.log(f'holding the {fetch.item.name}: gripper at {self.arm.joints["gripper"]:.2f} rad')

    def detect(self, img, labels):
        url = '{}?classes={}&conf=0.2'.format(self.cfg['detector_url'], ','.join(labels).replace(' ', '%20'))
        request = urllib.request.Request(url, data=cv2.imencode('.png', img)[1].tobytes())
        try:
            found = json.load(urllib.request.urlopen(request, timeout=20))['detections']
        except OSError as e:
            raise Abort(f'no detector at {self.cfg["detector_url"]} ({e}); run host/detector_server.py')
        if found:
            try:
                self.cam.mark([(*d['box'], f"{d['label']} {d['conf']:.2f}") for d in found[:3]])
            except Exception:       # noqa: BLE001 the screen is only for show
                pass
        return found

    def find_person(self):
        """Base yaw pointing at the middle of the most confident person in view, or Abort."""
        r, z, pitch = LOOK
        for yaw in YAWS:
            j = solve(r * math.cos(yaw), r * math.sin(yaw), z, pitch)
            if j is None:
                continue
            self.arm.move(**j)
            self.arm.wait(0.2)
            img = self.cam.photo()
            self.record.photo(img, yaw=round(math.degrees(yaw)))
            people = self.detect(img, ['person'])
            if people:
                u = people[0]['center'][0]
                cam = self.cfg['camera']
                aim = self.arm.joints['base'] - math.atan((u - cam['cx']) / cam['fx'])
                self.log(f"person at {math.degrees(aim):.0f} deg ({people[0]['conf']:.2f})")
                return aim
        raise Abort('nobody in sight')

    def load(self, wait=8.0):
        """Open the gripper out in front and close it on the ball put in it. Lightly: a
        ping-pong ball crushes, and it has to come away cleanly."""
        j = solve(0.20, 0.0, 0.12, D(-20))
        self.arm.move(gripper=GRIPPER_OPEN, **j)
        self.log(f'put the ball between the fingers: closing in {wait:.0f} s')
        self.arm.wait(wait)
        self.arm.close_gripper(position=0.0)      # a 40 mm ball stops it well short of this
        self.arm.wait(0.5)
        stop = self.arm.joints['gripper']
        if stop > -0.1:
            self.arm.open_gripper()
            raise Abort(f'no ball in the gripper (it closed to {stop:.2f} rad)')
        self.hold = stop + 0.06
        self.arm.close_gripper(position=self.hold)
        self.log(f'holding the ball: gripper stopped at {stop:.2f} rad')

    def throw(self, aim, name='overhand', shift_ms=0):
        t = plan(aim, self.cfg['table_z'], name, shift_ms)
        self.log(f'throwing {t.name}, letting go {t.points[t.release][0]} ms in: {t.speed:.1f} m/s, '
                 f'{math.degrees(t.elev):.0f} deg up, about {t.reach:.1f} m without drag, wrist rolled '
                 f'{math.degrees(t.roll):.0f} deg')
        _, base, j = t.points[0]
        self.arm.move(base=base, wrist_roll=t.roll, gripper=self.hold, **j)
        msg = JointTrajectory(joint_names=['base', 'shoulder', 'elbow', 'wrist_pitch', 'wrist_roll', 'gripper'])
        for i, (ms, base, j) in enumerate(t.points[1:], start=1):
            grip = self.hold if i < t.release else GRIPPER_OPEN
            msg.points.append(JointTrajectoryPoint(
                positions=[base, j['shoulder'], j['elbow'], j['wrist_pitch'], t.roll, grip], time_from_start=duration(ms)))
        self.arm.pub.publish(msg)
        self.arm.commanded.update(dict(base=base, wrist_roll=t.roll, gripper=GRIPPER_OPEN, **j))
        self.arm.wait(t.points[-1][0] / 1000 + 0.1)
        self.arm.to_rest()


def main():
    ap = argparse.ArgumentParser(description='Throw a ping-pong ball at a person.')
    ap.add_argument('--plan', action='store_true', help='only print the throw')
    ap.add_argument('--pick', default='ball', help='what to find and throw: ball (default), cube, ...')
    ap.add_argument('--under', action='store_true', help='throw underhand (default: overhand)')
    ap.add_argument('--hand', action='store_true', help='take the ball from a hand instead of finding it')
    ap.add_argument('--release', type=int, default=0, metavar='MS',
                    help='let go this many ms later (earlier if negative) than planned')
    a, ros_args = ap.parse_known_args()
    if a.plan:
        table_z = config.load('fetch.yaml')['table_z']
        for name, aim in [(n, aim) for n in SWINGS for aim in (0, 45, -45)]:
            t = plan(D(aim), table_z, name, a.release)
            print(f'{name}, person at {aim:3d} deg: base {math.degrees(t.points[0][1]):.0f} -> '
                  f'{math.degrees(t.points[-1][1]):.0f} deg, open at {t.points[t.release][0]} ms, {t.speed:.1f} m/s, '
                  f'{math.degrees(t.elev):.0f} deg up, {t.height * 100:.0f} cm up, about {t.reach:.2f} m without drag, '
                  f'roll {math.degrees(t.roll):.0f} deg')
        return
    rclpy.init(args=ros_args)
    node = rclpy.create_node('throw')
    try:
        if a.hand:
            t = Thrower(node)
            t.load()
        else:
            f = Fetch(node, a.pick)
            t = Thrower(node, f)
            t.pick(f)
        t.throw(t.find_person(), 'underhand' if a.under else 'overhand', a.release)
    except Abort as e:
        node.get_logger().error(str(e))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
