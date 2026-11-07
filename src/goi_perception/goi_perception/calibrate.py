"""Calibrate the overhead camera against the arm. Run after mounting/moving the camera.

    ros2 run goi_perception calibrate [--dry-run]       # from the repo root, driver + camera_node running

Put the carriage at rail position 0 first: the arm's frame right now becomes the desk frame.

The arm visits POSES with the gripper level. At each, click the midpoint between the fingertips in
the browser view (http://localhost:8080). The camera pose is fitted with solvePnP (intrinsics as
in camera.yaml) from the fingertip positions given by forward kinematics, and camera.yaml is
rewritten (old copy kept as camera.yaml.bak). The base-plate tag's pose is then recorded from
the same photos, which is what localization tracks. Photos and clicks go to calibration/<date>/.
"""
import argparse
import datetime
import json
import math
import os
import re
import shutil
import urllib.request

import cv2
import numpy as np
import rclpy
from arm_driver import kinematics as k
from arm_driver.arm import GRIPPER_OPEN, REST, Arm, solve
from geometry_msgs.msg import Point
from rclpy.node import Node

from goi_perception.camera_model import CameraModel
from goi_perception.localization_node import fetch_frame, post_overlay
from goi_perception.rail import config_path

FRAME_URL = 'http://localhost:8080/frame.jpg'
D = math.radians
BASE_TAG_ID, BASE_TAG_Z = 0, 0.01   # tag on the base plate, 1 cm above the table. MEASURE
BASE_TAG_SIZE = 0.022               # its black square, by ruler. MEASURE
# (reach r m, yaw deg, fingertip z m), gripper level. Trim any that reach past the desk edge.
POSES = [
    (0.16, 0, 0.04), (0.16, 0, 0.14), (0.24, 30, 0.04), (0.24, 0, 0.14), (0.27, 0, 0.09),
    (0.20, 35, 0.06), (0.20, 35, 0.15), (0.26, -35, 0.05), (0.26, -35, 0.15),
    (0.16, -45, 0.10), (0.22, 50, 0.10),
]


class Calibrate(Node):
    def __init__(self):
        super().__init__('calibrate')
        self.arm = Arm(self, spin=True)
        self.cam = CameraModel(config_path('camera.yaml'))
        self.click = None
        self.create_subscription(Point, 'camera/click', lambda m: setattr(self, 'click', (m.x, m.y)), 10)

    def status(self, text):
        self.get_logger().info(text)
        post_overlay(FRAME_URL, 'calibrate', [{'type': 'text', 'xy': [30, 60], 'label': text}], ttl=600)

    def click_tip(self, n, total):
        self.click = None
        self.status(f'pose {n}/{total}: click the midpoint between the two fingertips')
        while self.click is None:
            rclpy.spin_once(self, timeout_sec=0.1)
        return np.array(self.click, float)

    def collect(self, out_dir):
        self.arm.wait_for_joints()
        self.arm.move(400, wrist_roll=0.0, gripper=GRIPPER_OPEN)
        obj, img, records, frames = [], [], [], []
        for n, (r, yaw_deg, z) in enumerate(POSES, start=1):
            yaw = D(yaw_deg)
            if solve(r * math.cos(yaw), r * math.sin(yaw), z, 0.0) is None:
                self.get_logger().warn(f'pose {n} unreachable, skipped')
                continue
            self.arm.transfer((r, yaw, z, 0.0), 1800)
            self.arm.wait(1.0)  # settle, and let the servos report where they actually ended up
            j = [self.arm.joints[name] for name in k.IK_JOINTS]
            x, y, zz, _ = k.fk(*j)
            frame = fetch_frame(FRAME_URL)
            px = self.click_tip(n, len(POSES))
            cv2.imwrite(os.path.join(out_dir, f'pose{n:02d}.jpg'), frame)
            frames.append(frame)
            obj.append([x, y, zz])
            img.append(px)
            records.append({'pose': n, 'joints': j, 'tip': [x, y, zz], 'px': px.tolist()})
        self.arm.transfer(REST, 1500)
        json.dump(records, open(os.path.join(out_dir, 'points.json'), 'w'), indent=1)
        return np.array(obj), np.array(img), frames

    def fit(self, obj, img):
        R_old = self.cam.R @ self.cam.base_R   # fold any old base offset into the starting guess
        t_old = self.cam.R @ self.cam.base_t + self.cam.tvec
        guess_r, _ = cv2.Rodrigues(R_old)
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.cam.K, None, guess_r, t_old.reshape(3, 1),
                                      useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise RuntimeError('solvePnP failed')
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.cam.K, np.zeros(5))
        err_px = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
        R, _ = cv2.Rodrigues(rvec)
        pos = (-R.T @ tvec).ravel()
        err_mm = err_px / self.cam.K[0, 0] * (pos[2] - obj[:, 2]) * 1000
        return rvec.ravel(), tvec.ravel(), pos, err_mm


def write_yaml(path, rvec, tvec, rms_mm, n):
    text = open(path).read()
    shutil.copy(path, path + '.bak')
    text = re.sub(r'rvec: \[.*?\]', 'rvec: [%.6f, %.6f, %.6f]' % tuple(rvec), text)
    text = re.sub(r'tvec: \[.*?\]', 'tvec: [%.6f, %.6f, %.6f]' % tuple(tvec), text)
    text = re.sub(r'(base_offset:.*?\n)(.*)$', r'\1', text, flags=re.S)
    text += '  x: 0.0   # desk frame = arm frame at calibration (%s)\n  y: 0.0\n  yaw: 0.0  # rad\n' % datetime.date.today()
    header = ('# Overhead camera, calibrated %s: pinhole, no distortion; extrinsics fitted (solvePnP)\n'
              '# from %d clicked fingertip poses, %.1f mm rms. Photos: calibration/<date>/.\n'
              '# World frame = desk frame (the arm frame at calibration, carriage at s = 0).\n'
              % (datetime.date.today(), n, rms_mm))
    open(path, 'w').write(header + text[text.index('camera:'):])


def record_base_tag(path, frames):
    """Append the base tag's pose (in the just-calibrated frame) to camera.yaml."""
    cam = CameraModel(path)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    seen = []  # the arm hides the tag in some poses; use every frame it decodes in
    for frame in frames:
        corners, ids, _ = cv2.aruco.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), dictionary)
        if ids is None or BASE_TAG_ID not in ids.ravel():
            continue
        c = corners[list(ids.ravel()).index(BASE_TAG_ID)].reshape(4, 2)
        pts = np.array([cam.pixel_to_plane(u, v, BASE_TAG_Z)[:2] for u, v in c])
        edge = pts[1] - pts[0]
        seen.append((pts.mean(0), math.atan2(edge[1], edge[0]),
                     float(np.mean([np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]))))
    if len(seen) < 3:
        return None
    centre = np.median([q[0] for q in seen], axis=0)
    yaw = math.atan2(np.median([math.sin(q[1]) for q in seen]), np.median([math.cos(q[1]) for q in seen]))
    side = float(np.median([q[2] for q in seen]))
    text = re.sub(r'\n# Pose of the base-plate.*$', '', open(path).read().rstrip('\n'), flags=re.S)
    text = re.sub(r'\nbase_tag:.*$', '', text, flags=re.S)
    text += ('\n# Pose of the base-plate AprilTag in the base frame (recorded by calibrate).\n'
             'base_tag:\n  id: %d\n  z: %.3f\n  size: %.4f   # black square, measured with a ruler\n'
             '  x: %.4f\n  y: %.4f\n  yaw: %.4f   # rad, direction of the tag\'s top edge\n'
             '  seen_side: %.4f   # size back-projected with this calibration (should match size)\n'
             % (BASE_TAG_ID, BASE_TAG_Z, BASE_TAG_SIZE, centre[0], centre[1], yaw, side))
    open(path, 'w').write(text + '\n')
    return centre, yaw, side


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true', help='fit and report, but do not write camera.yaml')
    args = ap.parse_args()
    rclpy.init()
    node = Calibrate()
    try:
        out_dir = os.path.join('calibration', datetime.datetime.now().strftime('%Y-%m-%d_%H%M'))
        os.makedirs(out_dir)
        obj, img, frames = node.collect(out_dir)
        rvec, tvec, pos, err_mm = node.fit(obj, img)
        rms = float(np.sqrt((err_mm ** 2).mean()))
        node.get_logger().info('per-pose error (mm): ' + ' '.join(f'{e:.1f}' for e in err_mm))
        node.get_logger().info(f'camera at x={pos[0]*100:.1f} y={pos[1]*100:.1f} z={pos[2]*100:.1f} cm; rms {rms:.1f} mm')
        # --symlink-install: the share copy links back to src/, so this edits the repo's file.
        path = os.path.realpath(config_path('camera.yaml'))
        if args.dry_run or rms > 10 or len(obj) < 8:
            node.status(f'NOT written (rms {rms:.1f} mm, {len(obj)} poses); see log')
            return
        write_yaml(path, rvec, tvec, rms, len(obj))
        tag = record_base_tag(path, frames)
        if tag is None:
            node.get_logger().warn('base tag not seen in >= 3 photos; base_tag not recorded')
        else:
            node.get_logger().info('base tag at (%.1f, %.1f) cm, yaw %.1f deg, side %.1f mm (ruler %.1f)'
                                   % (tag[0][0] * 100, tag[0][1] * 100, math.degrees(tag[1]),
                                      tag[2] * 1000, BASE_TAG_SIZE * 1000))
        node.status(f'camera.yaml updated: rms {rms:.1f} mm over {len(obj)} poses')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
