"""T_A_B maps B-frame coordinates into A. Distances: m; angles: rad."""
import math

import cv2
import numpy as np

from .upstream import kin

NAMES = ("base", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper")


def transform(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def checked_transform(value):
    T = np.asarray(value, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("Transform must be a finite 4x4 matrix")
    R = T[:3, :3]
    if not (np.allclose(T[3], [0, 0, 0, 1], atol=1e-7)
            and np.allclose(R.T @ R, np.eye(3), atol=1e-5)
            and abs(np.linalg.det(R) - 1) < 1e-5):
        raise ValueError("Transform must contain a proper rotation")
    return T


def inverse(T):
    R = T[:3, :3]
    return transform(R.T, -R.T @ T[:3, 3])


def rx(q):
    c, s = math.cos(q), math.sin(q)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(q):
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(q):
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def end_pose(q, mount="after_roll", roll_sign=1):
    """Virtual rigid E frame: origin at wrist-pitch pivot, +x along distal link.

    before_roll: Rz(base) Ry(-pitch); after_roll adds Rx(roll_sign*wrist_roll).
    The fixed wrist/camera offsets are absorbed by T_E_C. A camera mounted on
    an opening finger is NOT supported by this rigid-body model.
    """
    q = np.asarray(q, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("Expected six finite measured joint angles")
    if mount not in ("before_roll", "after_roll") or roll_sign not in (-1, 1):
        raise ValueError("Specify before_roll/after_roll and a roll sign of +/-1")
    tip = np.asarray(kin.fk(*q[:4]))
    pitch = tip[3]
    R = rz(q[0]) @ ry(-pitch)
    wrist = tip[:3] - kin.LINK_4 * R[:, 0]
    if mount == "after_roll":
        R = R @ rx(roll_sign * q[4])
    return transform(R, wrist)


def base_in_tag(q, T_E_C, T_C_W, mount="after_roll", roll_sign=1):
    return inverse(end_pose(q, mount, roll_sign) @ T_E_C @ T_C_W)


def rotation_error(R1, R2):
    return float(np.linalg.norm(cv2.Rodrigues(R1.T @ R2)[0]))


def mean_pose(poses):
    poses = np.asarray(poses)
    U, _, Vt = np.linalg.svd(poses[:, :3, :3].sum(axis=0))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    return transform(R, np.median(poses[:, :3, 3], axis=0))


def fit_handeye(samples, mount, roll_sign):
    if len(samples) < 12:
        raise ValueError("Collect at least 12 diverse, stationary hand-eye samples")
    B_E = [end_pose(s["q"], mount, roll_sign) for s in samples]
    C_W = [checked_transform(s["T_C_W"]) for s in samples]
    rotations = [cv2.Rodrigues(B_E[0][:3, :3].T @ T[:3, :3])[0].ravel() for T in B_E[1:]]
    singular = np.linalg.svd(rotations, compute_uv=False)
    if singular[1] < .12:
        raise ValueError("Hand-eye poses need rotations about at least two different axes")
    R, t = cv2.calibrateHandEye(
        [T[:3, :3] for T in B_E], [T[:3, 3] for T in B_E],
        [T[:3, :3] for T in C_W], [T[:3, 3] for T in C_W],
        method=cv2.CALIB_HAND_EYE_PARK)
    E_C = checked_transform(transform(R, t.ravel()))
    B_W = [B @ E_C @ C for B, C in zip(B_E, C_W)]
    mean = mean_pose(B_W)
    return E_C, {
        "samples": len(samples),
        "translation_max_m": max(float(np.linalg.norm(T[:3, 3] - mean[:3, 3])) for T in B_W),
        "rotation_max_deg": max(math.degrees(rotation_error(T[:3, :3], mean[:3, :3])) for T in B_W),
    }


def rail_position(T_W_B, rail):
    origin = np.asarray(rail["origin_W_m"], float)
    direction = np.asarray(rail["direction_W"], float)
    if origin.shape != (3,) or direction.shape != (3,) or not np.isfinite([origin, direction]).all():
        raise ValueError("Invalid rail geometry")
    if abs(np.linalg.norm(direction) - 1) > 1e-4:
        raise ValueError("Rail direction must be a unit vector")
    s = float((T_W_B[:3, 3] - origin) @ direction)
    cross = float(np.linalg.norm(T_W_B[:3, 3] - origin - s * direction))
    if cross > rail["max_cross_track_m"]:
        raise ValueError(f"Base off calibrated rail line: {cross*1000:.1f} mm")
    if rotation_error(np.asarray(rail["R_W_B"]), T_W_B[:3, :3]) > math.radians(rail["max_rotation_deg"]):
        raise ValueError("Base orientation inconsistent with taught rail")
    return s
