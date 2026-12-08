"""Throw: find a ping-pong ball on the desk and pick it up (as fetch does), find a person with the
wrist camera and throw the ball at them. The driver and host/detector_server.py have to be running.

    ros2 run goi_control throw             # find the ball, pick it up, throw it
    ros2 run goi_control throw --hand      # hand it the ball when the gripper opens instead
    ros2 run goi_control throw --plan      # just print the throw: speeds, release angle, reach

The person has to stand out of the arm's reach (a metre off is plenty): the throw is a fast swing.
The throw is a flick, one trajectory played on the board: from leaning forward with the elbow and
wrist cocked back, every joint swings forward together, and the gripper opens where the ball would
carry furthest. The servos are near their top speed (the wrist turns 7 rad/s), so it lets go at
about 2 m/s, 40 cm up: about 60 cm before drag. Searched over start and end poses that keep clear
of the fence behind the base and the desk; an underhand lob did 0.4 m at best.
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
WIND_UP = dict(shoulder=0.8, elbow=0.6, wrist_pitch=0.9)      # leaning forward, elbow and wrist cocked back
FOLLOW = dict(shoulder=0.4, elbow=-1.2, wrist_pitch=-0.9)      # fingertips forward and down, 10 cm over the desk
SWING_MS = 260          # the elbow and the wrist turn 1.8 rad: about as fast as the servos go
STEP_MS = 20
OPEN_LEAD_MS = 40       # the gripper starts letting go this long after it is told
LOOK = (0.10, 0.32, 0.0)    # fingertip (r, z, pitch): the camera level, 36 cm up, sees people across the desk
YAWS = [D(a) for a in (0, 30, -30, 60, -60)]
MIN_X = -0.05           # the driver's fence


def tip(j):
    """Fingertip (r, z) in the arm's plane for joints {shoulder, elbow, wrist_pitch}."""
    x, _, z, _ = k.fk(0.0, j['shoulder'], j['elbow'], j['wrist_pitch'])
    return x, z


def plan(yaw):
    """The swing as [(ms, joints)], the index at which to open the gripper, and the fingertips'
    speed (m/s) and direction of travel when it opens. Abort if any point is behind the fence."""
    n = SWING_MS // STEP_MS
    pts = [{name: WIND_UP[name] + (FOLLOW[name] - WIND_UP[name]) * i / n for name in WIND_UP} for i in range(n + 1)]
    for j in pts:
        chain = k.chain_points(yaw, j['shoulder'], j['elbow'], j['wrist_pitch'])
        if min(p[0] for p in chain.values()) < MIN_X + 0.005:
            raise Abort('the swing would go behind the fence: turn further to the side, or change WIND_UP')
    best = None
    for i in range(1, n):
        (r0, z0), (r1, z1) = tip(pts[i - 1]), tip(pts[i + 1])
        heading = math.atan2(z1 - z0, r1 - r0)
        speed = math.hypot(r1 - r0, z1 - z0) / (2 * STEP_MS / 1000)
        if r1 <= r0:
            continue
        far = reach(speed, heading, tip(pts[i])[1] + 0.017)
        if best is None or far > best[0]:
            best = (far, i, heading, speed)
    _, i, heading, speed = best
    lead = round(OPEN_LEAD_MS / STEP_MS)
    return [(STEP_MS * m, p) for m, p in enumerate(pts)], max(1, i - lead), speed, heading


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

    def throw(self, yaw):
        points, release, speed, heading = plan(yaw)
        height = tip(points[release][1])[1] - self.cfg['table_z']
        self.log(f'throwing: {speed:.1f} m/s, {math.degrees(heading):.0f} deg up, about '
                 f'{reach(speed, heading, height):.1f} m without drag')
        self.arm.move(base=yaw, wrist_roll=0.0, gripper=self.hold, **WIND_UP)
        for n in (3, 2, 1):
            self.log(f'{n}...')
            self.arm.wait(0.7)
        msg = JointTrajectory(joint_names=['base', 'shoulder', 'elbow', 'wrist_pitch', 'wrist_roll', 'gripper'])
        for i, (ms, j) in enumerate(points[1:], start=1):
            grip = self.hold if i < release else GRIPPER_OPEN
            msg.points.append(JointTrajectoryPoint(
                positions=[yaw, j['shoulder'], j['elbow'], j['wrist_pitch'], 0.0, grip], time_from_start=duration(ms)))
        self.arm.pub.publish(msg)
        self.arm.commanded.update(dict(base=yaw, wrist_roll=0.0, gripper=GRIPPER_OPEN, **FOLLOW))
        self.arm.wait(points[-1][0] / 1000 + 0.5)
        self.arm.to_rest()


def main():
    ap = argparse.ArgumentParser(description='Throw a ping-pong ball at a person.')
    ap.add_argument('--plan', action='store_true', help='only print the throw')
    ap.add_argument('--hand', action='store_true', help='take the ball from a hand instead of finding it')
    a, ros_args = ap.parse_known_args()
    if a.plan:
        for yaw in (0.0, D(30), D(60)):
            points, release, speed, heading = plan(yaw)
            r, z = tip(points[release][1])
            print(f'yaw {math.degrees(yaw):.0f}: open at {points[release][0]} ms, fingertips at r {r * 100:.0f} cm '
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
        t.throw(t.find_person())
    except Abort as e:
        node.get_logger().error(str(e))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
