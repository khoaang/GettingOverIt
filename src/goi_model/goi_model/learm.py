"""PoE model of the LeArm on the rail (P-R-R-R-R-R), in the desk frame.

    q = (s, base, shoulder, elbow, wrist_pitch, wrist_roll)
    g(q) = exp(xi_rail s) exp(xi_1 base) ... exp(xi_5 wrist_roll) g0

Angles match the driver / arm_driver.kinematics. q = 0: s = 0, arm straight up. Tool frame at the
fingertips, z out of the fingers, aligned with desk at q = 0. See docs/ARCHITECTURE.md.
"""
import numpy as np

from arm_driver import kinematics as k
from goi_model.rigid import adjoint, hat, inv, prismatic, revolute, transform, twist_exp

JOINTS = ('rail', 'base', 'shoulder', 'elbow', 'wrist_pitch', 'wrist_roll')
ARM_JOINTS = JOINTS[1:]


class LeArmOnRail:
    def __init__(self, rail_dir=(0.0, 1.0)):
        z1 = k.LINK_1
        z2 = z1 + k.LINK_2
        z3 = z2 + k.LINK_3
        z4 = z3 + k.LINK_4
        Y = (0, 1, 0)
        mY = (0, -1, 0)
        # Shoulder +: arm tips forward (+x), i.e. rotation about +y. Elbow / wrist pitch +: the
        # link swings up, i.e. rotation about -y (kinematics.fk: a1 = pi/2 - shoulder, a2 = a1 + elbow).
        self.twists = np.array([
            prismatic((rail_dir[0], rail_dir[1], 0.0)),
            revolute((0, 0, 1), (0, 0, 0)),     # base yaw
            revolute(Y, (0, 0, z1)),            # shoulder
            revolute(mY, (0, 0, z2)),           # elbow
            revolute(mY, (0, 0, z3)),           # wrist pitch
            revolute((0, 0, 1), (0, 0, 0)),     # wrist roll: along the last link (sign unverified)
        ])
        self.g0 = transform(p=(0, 0, z4))
        # Joint origins along the zero-configuration arm (used for link centres of mass).
        self.heights = (0.0, z1, z2, z3, z4)

    @staticmethod
    def q(s=0.0, base=0.0, shoulder=0.0, elbow=0.0, wrist_pitch=0.0, wrist_roll=0.0):
        return np.array([s, base, shoulder, elbow, wrist_pitch, wrist_roll], float)

    def _prefix(self, q):
        """[I, e^{xi_0 q_0}, e^{xi_0 q_0} e^{xi_1 q_1}, ...] (len n + 1)."""
        out = [np.eye(4)]
        for xi, th in zip(self.twists, q):
            out.append(out[-1] @ twist_exp(xi, th))
        return out

    def fk(self, q, g0=None):
        """Desk pose of the tool frame (or of another frame on the last link, given at q = 0)."""
        return self._prefix(q)[-1] @ (self.g0 if g0 is None else g0)

    def fk_point(self, q, p0, upto=None):
        """Desk position of the point at p0 when q = 0, moved by the first `upto` joints (default all)."""
        pre = self._prefix(q)
        g = pre[len(q) if upto is None else upto]
        return (g @ np.append(p0, 1.0))[:3]

    def joint_points(self, q):
        """Desk positions of the base, shoulder, elbow, wrist and fingertips."""
        return [self.fk_point(q, (0.0, 0.0, h), upto)
                for h, upto in zip(self.heights, (1, 2, 3, 4, len(q)))]

    def spatial_jacobian(self, q):
        """6xn: column i is joint i's twist in the current configuration, desk coordinates."""
        pre = self._prefix(q)
        return np.column_stack([adjoint(pre[i]) @ xi for i, xi in enumerate(self.twists)])

    def body_jacobian(self, q):
        return adjoint(inv(self.fk(q))) @ self.spatial_jacobian(q)

    def point_jacobian(self, q, p, upto=None):
        """3xn Jacobian of desk point p, moved by the first `upto` joints (default all)."""
        J = self.spatial_jacobian(q)
        Jp = J[:3] - hat(p) @ J[3:]
        if upto is not None:
            Jp[:, upto:] = 0.0
        return Jp

    def tip_jacobian(self, q):
        return self.point_jacobian(q, self.fk(q)[:3, 3])

    def manipulability(self, q, joints=slice(1, 5)):
        """sqrt(det(J J^T)) of the tip over base..wrist pitch. ~0 = singular."""
        J = self.tip_jacobian(q)[:, joints]
        return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))

