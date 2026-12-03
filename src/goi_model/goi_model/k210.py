"""K210 (WonderMV) on the wrist: g_desk_cam(q) = g_desk_tool(q) X, X = g_tool_cam.

hand_eye: Park & Martin for AX = XB from views of a fixed tag. With tool poses T_i (FK) and tag
poses C_i (camera frame), A = T_j^-1 T_i and B = C_j C_i^-1.
"""
import numpy as np

from goi_model import config
from goi_model.rigid import inv, rot_log, rpy, transform


class K210Camera:
    def __init__(self, model, cfg=None):
        c = (cfg or config.load('model.yaml'))['k210']
        self.model = model
        self.size = (int(c['width']), int(c['height']))
        self.K = np.array([[c['fx'], 0, c['cx']], [0, c['fy'], c['cy']], [0, 0, 1.0]])
        self.X = transform(rpy(*np.radians(c['mount_rpy_deg'])), c['mount_xyz'])

    def pose(self, q):
        """Camera pose in the desk frame."""
        return self.model.fk(q) @ self.X

    def project(self, q, p_desk):
        """Desk point -> pixel (u, v), or None if it's behind the camera or off the image."""
        p = (inv(self.pose(q)) @ np.append(p_desk, 1.0))[:3]
        if p[2] <= 1e-6:
            return None
        uv = (self.K @ (p / p[2]))[:2]
        if not (0 <= uv[0] < self.size[0] and 0 <= uv[1] < self.size[1]):
            return None
        return uv

    def pixel_to_desk(self, q, uv, z=0.0):
        """Pixel -> desk point on the horizontal plane at height z (None if the ray misses it)."""
        g = self.pose(q)
        ray = g[:3, :3] @ np.linalg.solve(self.K, [uv[0], uv[1], 1.0])
        o = g[:3, 3]
        if abs(ray[2]) < 1e-9:
            return None
        t = (z - o[2]) / ray[2]
        return o + t * ray if t > 0 else None


def hand_eye(tool_poses, target_in_cam):
    """Park & Martin AX = XB. tool_poses: desk->tool 4x4s (FK); target_in_cam: cam->target 4x4s.
    Needs >= 3 poses with rotations about non-parallel axes. Returns X = g_tool_cam."""
    A, B = [], []
    n = len(tool_poses)
    for i in range(n):
        for j in range(i + 1, n):
            A.append(inv(tool_poses[j]) @ tool_poses[i])
            B.append(target_in_cam[j] @ inv(target_in_cam[i]))
    M = sum(np.outer(rot_log(b[:3, :3]), rot_log(a[:3, :3])) for a, b in zip(A, B))
    w, V = np.linalg.eigh(M.T @ M)
    R = V @ np.diag(1 / np.sqrt(w)) @ V.T @ M.T
    C = np.vstack([a[:3, :3] - np.eye(3) for a in A])
    d = np.concatenate([R @ b[:3, 3] - a[:3, 3] for a, b in zip(A, B)])
    t = np.linalg.lstsq(C, d, rcond=None)[0]
    return transform(R, t)
