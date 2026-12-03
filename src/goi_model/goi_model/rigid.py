"""Rigid-body math in the 106A (Murray, Li & Sastry) conventions. Pure NumPy.

Twists are 6-vectors xi = (v, w): linear part first. Transforms are 4x4 homogeneous matrices g.
"""
import numpy as np


def hat(w):
    """3-vector -> 3x3 skew-symmetric matrix, hat(w) @ p == cross(w, p)."""
    return np.array([[0.0, -w[2], w[1]],
                     [w[2], 0.0, -w[0]],
                     [-w[1], w[0], 0.0]])


def vee(W):
    return np.array([W[2, 1], W[0, 2], W[1, 0]])


def transform(R=None, p=None):
    g = np.eye(4)
    if R is not None:
        g[:3, :3] = R
    if p is not None:
        g[:3, 3] = p
    return g


def inv(g):
    R, p = g[:3, :3], g[:3, 3]
    return transform(R.T, -R.T @ p)


def rot_exp(w, theta):
    """Rodrigues: exp(hat(w) theta) for a unit axis w."""
    W = hat(w)
    return np.eye(3) + np.sin(theta) * W + (1 - np.cos(theta)) * W @ W


def rot_log(R):
    """Rotation matrix -> axis-angle vector (w * theta), theta in [0, pi]."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    theta = np.arccos(c)
    if theta < 1e-9:
        return np.zeros(3)
    if np.pi - theta < 1e-6:
        # Near pi: axis from the diagonal of R = 2 w w^T - I.
        B = (R + np.eye(3)) / 2
        w = np.sqrt(np.maximum(np.diag(B), 0.0))
        k = int(np.argmax(w))
        w = B[:, k] / w[k]
        return w / np.linalg.norm(w) * theta
    return vee(R - R.T) / (2 * np.sin(theta)) * theta


def rpy(roll, pitch, yaw):
    """Fixed-axis roll/pitch/yaw (rad) -> R = Rz(yaw) Ry(pitch) Rx(roll)."""
    return rot_exp([0, 0, 1], yaw) @ rot_exp([0, 1, 0], pitch) @ rot_exp([1, 0, 0], roll)


def revolute(w, q):
    """Twist of a revolute joint with unit axis w through point q."""
    w = np.asarray(w, float)
    return np.concatenate([-np.cross(w, np.asarray(q, float)), w])


def prismatic(v):
    """Twist of a prismatic joint moving along unit direction v."""
    v = np.asarray(v, float)
    return np.concatenate([v / np.linalg.norm(v), np.zeros(3)])


def twist_exp(xi, theta):
    """exp(hat(xi) theta) for a unit twist (|w| = 1, or w = 0 and |v| = 1)."""
    v, w = np.asarray(xi[:3], float), np.asarray(xi[3:], float)
    if np.linalg.norm(w) < 1e-12:
        return transform(p=v * theta)
    R = rot_exp(w, theta)
    p = (np.eye(3) - R) @ np.cross(w, v) + np.outer(w, w) @ v * theta
    return transform(R, p)


def adjoint(g):
    """6x6 adjoint: maps a twist in g's body coordinates to the parent's coordinates."""
    R, p = g[:3, :3], g[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[:3, 3:] = hat(p) @ R
    Ad[3:, 3:] = R
    return Ad
