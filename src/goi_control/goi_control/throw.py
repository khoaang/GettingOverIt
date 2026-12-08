"""Throw: find a ping-pong ball on the desk and pick it up (as fetch does), find a person with the
wrist camera and throw the ball at them. The driver and host/detector_server.py have to be running.

    ros2 run goi_control throw             # find the ball, pick it up, throw it
    ros2 run goi_control throw --hand      # hand it the ball when the gripper opens instead
    ros2 run goi_control throw --release 20   # let go 20 ms later than planned (-20: earlier)
    ros2 run goi_control throw --plan      # just print the throws: speeds, release angle, reach

The person has to stand out of the arm's reach (a metre off is plenty): the throw is a fast swing.
A throw is one trajectory played on the board, every joint turning together near the servos' top
speed, the gripper opening where the ball would carry furthest, but only in the second half of the
swing: the servos lag at the start, and the fingers let go before the arm was moving.

Underhand: from upright with the forearm out and the wrist hanging, fingertips 6 cm over the desk,
it scoops up and forward and lets go at about 1.6 m/s, 57 deg up: about 0.3 m before drag. That is
as far as it goes: an underhand swing has to finish low and forward, and the desk below and the
fence behind keep it slow. An overhand flick (from leaning over, elbow and wrist cocked back) is
faster, but past its first half the fingertips head down at the desk.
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
# (wind-up, follow-through, ms): searched over start and end poses that stay clear of the fence
# behind the base and the desk, the busiest joint turning 6 rad/s, about as fast as the servos go.
SWINGS = {
    'under': (dict(shoulder=0.0, elbow=-1.5, wrist_pitch=-1.5),     # upright, forearm out, wrist hanging
              dict(shoulder=0.6, elbow=-0.3, wrist_pitch=-0.3), 140),
}
STEP_MS = 20
# Told to swing faster than they can turn (8.6 rad/s; about 6.5 is their top), the servos run flat
# out the whole way, and they trail the command: the gripper is told to open this much after the
# commanded swing passes the release point. Too early at +0 with a 200 ms swing and at +80 with
# this one (2026-12-07). Loaded, they turn about 5 rad/s: the elbow's 1.2 rad takes ~250 ms, plus
# ~30 ms to send the swing, so the arm gets to the release point (5/7 of the way) at about 230 ms.
# The driver doesn't read the servos during a trajectory, so this is reckoned, not measured.
LAG_MS = 150
HOLD_MS = 300           # the follow-through is held this long (the gripper may open in it)
LOOK = (0.10, 0.32, 0.0)    # fingertip (r, z, pitch): the camera level, 36 cm up, sees people across the desk
YAWS = [D(a) for a in (0, 30, -30, 60, -60)]
MIN_X = -0.05           # the driver's fence


def tip(j):
    """Fingertip (r, z) in the arm's plane for joints {shoulder, elbow, wrist_pitch}."""
    x, _, z, _ = k.fk(0.0, j['shoulder'], j['elbow'], j['wrist_pitch'])
    return x, z


def plan(yaw, style='under', shift_ms=0):
    """The swing as [(ms, joints)], the index at which to open the gripper (moved by shift_ms), and
    the fingertips' speed (m/s) and direction of travel when it opens. Abort if any point is behind
    the fence."""
    wind_up, follow, swing_ms = SWINGS[style]
    n = swing_ms // STEP_MS
    pts = [{name: wind_up[name] + (follow[name] - wind_up[name]) * i / n for name in wind_up} for i in range(n + 1)]
    for j in pts:
        chain = k.chain_points(yaw, j['shoulder'], j['elbow'], j['wrist_pitch'])
        if min(p[0] for p in chain.values()) < MIN_X + 0.005:
            raise Abort('the swing would go behind the fence: turn further to the side, or change SWINGS')
    best = None
    for i in range(math.ceil(n / 2), n):
        (r0, z0), (r1, z1) = tip(pts[i - 1]), tip(pts[i + 1])
        heading = math.atan2(z1 - z0, r1 - r0)
        speed = math.hypot(r1 - r0, z1 - z0) / (2 * STEP_MS / 1000)
        if r1 <= r0:
            continue
        far = reach(speed, heading, tip(pts[i])[1] + 0.017)
        if best is None or far > best[0]:
            best = (far, i, heading, speed)
    _, i, heading, speed = best
    pts += [pts[-1]] * (HOLD_MS // STEP_MS)
    i = min(len(pts) - 1, max(1, i + round((LAG_MS + shift_ms) / STEP_MS)))
    return [(STEP_MS * m, p) for m, p in enumerate(pts)], i, speed, heading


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
        """Find the ball and pick it up, then hold it less tightly: it has to come away cleanly."""
        fetch.locate()
        fetch.pick(fetch.find())
        self.hold = self.arm.joints['gripper'] + 0.06
        self.arm.close_gripper(position=self.hold)
        self.log(f'holding the ball: gripper at {self.arm.joints["gripper"]:.2f} rad')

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

    def throw(self, yaw, style='under', shift_ms=0):
        wind_up, follow, _ = SWINGS[style]
        points, release, speed, heading = plan(yaw, style, shift_ms)
        height = tip(points[release][1])[1] - self.cfg['table_z']
        self.log(f'throwing {style}hand, letting go {points[release][0]} ms in: {speed:.1f} m/s, {math.degrees(heading):.0f} deg up, about '
                 f'{reach(speed, heading, height):.1f} m without drag')
        self.arm.move(base=yaw, wrist_roll=0.0, gripper=self.hold, **wind_up)
        for n in (3, 2, 1):
            self.log(f'{n}...')
            self.arm.wait(0.7)
        msg = JointTrajectory(joint_names=['base', 'shoulder', 'elbow', 'wrist_pitch', 'wrist_roll', 'gripper'])
        for i, (ms, j) in enumerate(points[1:], start=1):
            grip = self.hold if i < release else GRIPPER_OPEN
            msg.points.append(JointTrajectoryPoint(
                positions=[yaw, j['shoulder'], j['elbow'], j['wrist_pitch'], 0.0, grip], time_from_start=duration(ms)))
        self.arm.pub.publish(msg)
        self.arm.commanded.update(dict(base=yaw, wrist_roll=0.0, gripper=GRIPPER_OPEN, **follow))
        self.arm.wait(points[-1][0] / 1000 + 0.5)
        self.arm.to_rest()


def main():
    ap = argparse.ArgumentParser(description='Throw a ping-pong ball at a person.')
    ap.add_argument('--plan', action='store_true', help='only print the throw')
    ap.add_argument('--hand', action='store_true', help='take the ball from a hand instead of finding it')
    ap.add_argument('--release', type=int, default=0, metavar='MS',
                    help='let go this many ms later (earlier if negative) than planned')
    a, ros_args = ap.parse_known_args()
    style = 'under'
    if a.plan:
        for style in SWINGS:
            points, release, speed, heading = plan(0.0, style, a.release)
            r, z = tip(points[release][1])
            print(f'{style}hand: of {SWINGS[style][2]} ms, open at {points[release][0]} ms, fingertips at r {r * 100:.0f} cm '
                  f'z {z * 100:.0f} cm, {speed:.1f} m/s, {math.degrees(heading):.0f} deg up, '
                  f'about {reach(speed, heading, z + 0.017):.1f} m without drag')
        return
    rclpy.init(args=ros_args)
    node = rclpy.create_node('throw')
    try:
        if a.hand:
            t = Thrower(node)
            t.load()
        else:
            f = Fetch(node, 'ball')
            t = Thrower(node, f)
            t.pick(f)
        t.throw(t.find_person(), style, a.release)
    except Abort as e:
        node.get_logger().error(str(e))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
