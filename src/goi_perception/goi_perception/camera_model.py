"""Pinhole model of the overhead camera: points (meters) <-> pixels.

The camera is calibrated in the desk frame (= the base frame at calibration time). base_offset is
where the base is now in that frame; methods named *arm* / taking "arm-frame" points work in the
base frame. Call set_base_offset(0, 0, 0) to work directly in the desk frame."""
import math

import cv2
import numpy as np
import yaml


class CameraModel:
    def __init__(self, path):
        cfg = yaml.safe_load(open(path))
        c = cfg['camera']
        off = cfg.get('base_offset') or {}
        self.set_base_offset(off.get('x', 0.0), off.get('y', 0.0), off.get('yaw', 0.0))
        self.base_tag = cfg.get('base_tag')  # AprilTag on the base plate, as recorded by calibrate
        self.K = np.array([[c['fx'], 0, c['cx']], [0, c['fy'], c['cy']], [0, 0, 1]])
        self.rvec = np.array(c['rvec'], float)
        self.tvec = np.array(c['tvec'], float)
        self.R, _ = cv2.Rodrigues(self.rvec)
        self.position = (-self.R.T @ self.tvec).ravel()

    def set_base_offset(self, x, y, yaw):
        """Arm base pose in the calibrated world frame (it moved since calibration)."""
        c, s = np.cos(yaw), np.sin(yaw)
        self.base_R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        self.base_t = np.array([x, y, 0.0])

    def to_world(self, points):
        return np.asarray(points, float).reshape(-1, 3) @ self.base_R.T + self.base_t

    def to_arm(self, points):
        return (np.asarray(points, float).reshape(-1, 3) - self.base_t) @ self.base_R

    def project(self, points):
        """(N, 3) arm-frame points -> (N, 2) pixels."""
        pts = self.to_world(points)
        px, _ = cv2.projectPoints(pts, self.rvec, self.tvec, self.K, np.zeros(5))
        return px.reshape(-1, 2)

    def pixel_to_plane(self, u, v, z=0.0):
        """Pixel -> arm-frame point where its ray meets the horizontal plane at height z."""
        ray = self.R.T @ np.linalg.solve(self.K, [u, v, 1.0])
        return self.to_arm(self.position + (z - self.position[2]) / ray[2] * ray)[0]

    def track_base(self, img, max_move=0.30):
        """Find where the base has moved to from the AprilTag stuck on its plate.

        The tag's pose in the arm frame was recorded when the camera was calibrated
        (base_tag in camera.yaml). Seen now, the tag's corners are back-projected with
        the *unmoved* camera model (this assumes the camera has not moved), giving the
        tag's pose in the calibrated frame; the difference is the base's motion. Updates
        base_offset and returns (x, y, yaw), or None if the tag is not seen or the result
        is implausible.
        """
        bt = self.base_tag
        if not bt:
            return None
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary)
        if ids is None or bt['id'] not in ids.ravel():
            return None
        px = corners[list(ids.ravel()).index(bt['id'])].reshape(4, 2)
        saved = (self.base_t.copy(), self.base_R.copy())
        self.set_base_offset(0.0, 0.0, 0.0)  # corners in the calibrated frame
        try:
            pts = np.array([self.pixel_to_plane(u, v, bt['z'])[:2] for u, v in px])
        finally:
            self.base_t, self.base_R = saved
        seen_yaw = math.atan2(*(pts[1] - pts[0])[::-1])
        seen_xy = pts.mean(0)
        yaw = (seen_yaw - bt['yaw'] + math.pi) % (2 * math.pi) - math.pi
        c, s_ = math.cos(yaw), math.sin(yaw)
        t = seen_xy - np.array([c * bt['x'] - s_ * bt['y'], s_ * bt['x'] + c * bt['y']])
        if np.linalg.norm(t) > max_move or abs(yaw) > math.radians(30):
            return None
        self.set_base_offset(float(t[0]), float(t[1]), float(yaw))
        return float(t[0]), float(t[1]), float(yaw)
