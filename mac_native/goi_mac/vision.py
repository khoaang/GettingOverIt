"""Stationary eye-in-hand samples, with image quality and joint stability checks."""
from dataclasses import dataclass, field
import time

import cv2
import numpy as np

from .geometry import base_in_tag, checked_transform, mean_pose, rotation_error, transform


def tag_points(size):
    h = size/2
    # OpenCV IPPE_SQUARE order: TL, TR, BR, BL, +Y up on the printed tag.
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


class TagEstimator:
    def __init__(self, camera_cal, cfg):
        self.K = np.asarray(camera_cal["K"], float)
        self.dist = np.asarray(camera_cal["dist"], float)
        self.size = tuple(camera_cal["image_size"])
        self.cfg = cfg
        if (self.K.shape != (3, 3) or not np.isfinite(self.K).all()
                or not np.isfinite(self.dist).all() or min(self.K[0, 0], self.K[1, 1]) <= 0):
            raise ValueError("Invalid camera intrinsics")
        if cfg["size_m"] <= 0:
            raise ValueError("Measure the tag's outer BLACK-square side length")
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"]))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.object_points = tag_points(cfg["size_m"])

    def estimate(self, image):
        if (image.shape[1], image.shape[0]) != self.size:
            raise ValueError(f"Camera resolution changed: expected {self.size}")
        corners, ids, _ = self.detector.detectMarkers(image)
        if ids is None or self.cfg["id"] not in ids.flatten():
            raise ValueError("Fixed reference tag not visible")
        matches = np.flatnonzero(ids.flatten() == self.cfg["id"])
        if len(matches) != 1:
            raise ValueError("Duplicate reference-tag ID in view")
        px = corners[int(matches[0])].reshape(4, 2).astype(np.float64)
        if min(np.linalg.norm(px-np.roll(px, 1, axis=0), axis=1)) < self.cfg["min_side_px"]:
            raise ValueError("Tag too small in image")
        result = cv2.solvePnPGeneric(self.object_points, px, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        candidates = []
        for r, t in zip(result[1], result[2]):
            R = cv2.Rodrigues(r)[0]
            T = transform(R, t.ravel())
            if np.min((R @ self.object_points.T + t.reshape(3, 1))[2]) <= 0:
                continue
            projected = cv2.projectPoints(self.object_points, r, t, self.K, self.dist)[0].reshape(-1, 2)
            err = float(np.sqrt(np.mean(np.sum((projected-px)**2, axis=1))))
            candidates.append((err, T))
        candidates.sort(key=lambda v: v[0])
        if not candidates or candidates[0][0] > self.cfg["max_reprojection_px"]:
            raise ValueError("Tag pose reprojection error too large")
        if len(candidates) > 1:
            e0, T0 = candidates[0]
            e1, T1 = candidates[1]
            different = (rotation_error(T0[:3, :3], T1[:3, :3]) > np.deg2rad(5)
                         or np.linalg.norm(T0[:3, 3]-T1[:3, 3]) > .005)
            if e1-e0 < self.cfg["ambiguity_margin_px"] and different:
                raise ValueError("Planar tag pose ambiguous; change viewing angle or use a larger tag")
        return candidates[0][1], candidates[0][0], px


@dataclass
class Measurement:
    T_W_B: np.ndarray
    q: list
    frame: np.ndarray
    metadata: dict = field(default_factory=dict)


def synchronized_sample(arm, camera, estimator, cfg):
    q0 = np.asarray(arm.joints())
    t0 = time.monotonic()
    ts, seq, img = camera.frame(after=t0)
    q1 = np.asarray(arm.joints())
    t1 = time.monotonic()
    if t1-t0 > cfg["max_sample_bracket_s"]:
        raise ValueError("Camera/joint sample bracket too long")
    if np.max(np.abs(q1[:5]-q0[:5])) > cfg["joint_stability_rad"]:
        raise ValueError("Joints moved during image capture")
    T_C_W, err, px = estimator.estimate(img)
    return {"q": ((q0+q1)/2).tolist(), "T_C_W": T_C_W.tolist(),
            "tag_id": estimator.cfg["id"], "frame_seq": seq,
            "image_monotonic_s": ts, "joint_before_monotonic_s": t0,
            "joint_after_monotonic_s": t1, "reprojection_px": err, "corners_px": px.tolist()}, img


class Observer:
    def __init__(self, arm, camera, estimator, handeye, cfg):
        self.arm, self.camera, self.estimator, self.cfg = arm, camera, estimator, cfg
        self.T_E_C = checked_transform(handeye["T_E_C"])
        self.mount, self.roll_sign = handeye["mount"], handeye["roll_sign"]

    def measure(self):
        poses, samples, images = [], [], []
        self.arm.wait(self.cfg["settle_s"])
        # Do not silently discard failures until a favorable reading is found.
        for _ in range(self.cfg["samples"]):
            s, img = synchronized_sample(self.arm, self.camera, self.estimator, self.cfg)
            poses.append(base_in_tag(s["q"], self.T_E_C, np.asarray(s["T_C_W"]), self.mount, self.roll_sign))
            samples.append(s)
            images.append(img)
        T = mean_pose(poses)
        spread = max(float(np.linalg.norm(p[:3, 3]-T[:3, 3])) for p in poses)
        rotations = max(rotation_error(p[:3, :3], T[:3, :3]) for p in poses)
        joint_spread = float(np.max(np.ptp(np.asarray([s["q"][:5] for s in samples]), axis=0)))
        if (spread > self.cfg["max_position_spread_m"] or rotations > np.deg2rad(self.cfg["max_rotation_spread_deg"])
                or joint_spread > self.cfg["joint_stability_rad"]):
            raise ValueError("Pose burst not stationary/consistent")
        return Measurement(T, samples[-1]["q"], images[-1],
                           {"samples": samples, "position_spread_m": spread, "wall_time_s": time.time()})
