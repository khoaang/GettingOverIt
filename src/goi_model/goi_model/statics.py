"""Push-stroke statics: range of pad normal force N that moves the carriage without the pad
slipping or a servo going over its derated torque. See docs/ARCHITECTURE.md.

    ros2 run goi_model stroke_check
"""
import argparse
import math

import numpy as np

from arm_driver import kinematics as k
from goi_model import config
from goi_model.learm import ARM_JOINTS, LeArmOnRail
from goi_model.stroke import stroke_points

G = 9.81
KGCM = 0.0980665  # N.m per kg.cm


class ArmStatics:
    def __init__(self, model=None, cfg=None):
        cfg = cfg or config.load('model.yaml')
        self.model = model or LeArmOnRail()
        s = cfg['servos']
        self.tau_max = np.array([s['stall_kgcm'][n] * KGCM * s['derate'] for n in ARM_JOINTS])
        self.masses = [(m['kg'], int(m['link']) + 1, np.array(m['p'], float)) for m in cfg['masses']]
        self.mu = float(cfg['contact']['mu_pad'])
        self.rail_force = float(cfg['contact']['rail_force'])

    def gravity_torque(self, q):
        """Arm-joint torques to hold the arm against gravity."""
        tau = np.zeros(len(q))
        for m, upto, p0 in self.masses:
            p = self.model.fk_point(q, p0, upto)
            tau -= self.model.point_jacobian(q, p, upto).T @ np.array([0, 0, -m * G])
        return tau[1:]

    def contact_torque(self, q, f):
        """Arm-joint torques to resist force f (desk frame) applied to the pad by the desk."""
        return -(self.model.tip_jacobian(q).T @ f)[1:]

    def normal_window(self, q, travel_dir, rail_force=None):
        """(N_lo, N_hi) that moves the carriage along travel_dir (desk unit vector), or None."""
        F = self.rail_force if rail_force is None else rail_force
        t = np.asarray(travel_dir, float)
        a = self.gravity_torque(q) + self.contact_torque(q, F * t)
        b = self.contact_torque(q, np.array([0, 0, 1.0]))
        lo, hi = F / self.mu, math.inf
        for aj, bj, tm in zip(a, b, self.tau_max):
            if abs(bj) < 1e-12:
                if abs(aj) > tm:
                    return None
                continue
            n1, n2 = sorted(((tm - aj) / bj, (-tm - aj) / bj))
            lo, hi = max(lo, n1), min(hi, n2)
        return (lo, hi) if lo <= hi else None

    def max_rail_force(self, q, travel_dir, upper=50.0):
        """Largest rail force (N) this pose can push against (bisection)."""
        if self.normal_window(q, travel_dir, 0.0) is None:
            return 0.0
        lo, hi = 0.0, upper
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.normal_window(q, travel_dir, mid) else (lo, mid)
        return lo

    def limiting_joint(self, q, travel_dir, N, rail_force=None):
        F = self.rail_force if rail_force is None else rail_force
        f = N * np.array([0, 0, 1.0]) + F * np.asarray(travel_dir, float)
        use = np.abs(self.gravity_torque(q) + self.contact_torque(q, f)) / self.tau_max
        j = int(np.argmax(use))
        return ARM_JOINTS[j], float(use[j])


def stroke_poses(pad_r, pad_pitch, z, stroke, rail_dir, n=5):
    """[((x, y, z), joints or None)] along the base-frame pad path of a stroke that moves the
    carriage +stroke along the rail (base yaw 0, so the rail direction is the same in base)."""
    return [((x, y, z), k.ik_exact(x, y, z, pad_pitch))
            for x, y in stroke_points(stroke, rail_dir, pad_r, n)]


def main(argv=None):
    nodes = config.load('nodes.yaml')['locomotion']['ros__parameters']
    ap = argparse.ArgumentParser(description='Push-stroke statics for the locomotion parameters.')
    ap.add_argument('--pad-r', type=float, default=nodes['pad_r'])
    ap.add_argument('--pitch', type=float, default=nodes['pad_pitch'], help='deg')
    ap.add_argument('--stroke', type=float, default=nodes['stroke_max'])
    ap.add_argument('--rail-force', type=float, default=None, help='N (default: model.yaml)')
    a = ap.parse_args(argv)

    rail_dir = np.asarray(config.load('rail.yaml')['rail']['dir'], float)
    rail_dir /= np.linalg.norm(rail_dir)
    t = np.append(rail_dir, 0.0)  # travel direction, desk frame
    st = ArmStatics(LeArmOnRail(rail_dir))
    F = st.rail_force if a.rail_force is None else a.rail_force
    z = nodes['desk_z'] - nodes['press']
    print(f'pad_r {a.pad_r*100:.0f} cm, pitch {a.pitch:.0f} deg, stroke {a.stroke*100:.0f} cm, '
          f'rail force {F:.2f} N, mu {st.mu}, torque limits {np.round(st.tau_max, 2)} N.m')
    print(f'{"pad y (cm)":>10} {"N window (N)":>16} {"max rail F":>11} {"limit @N_lo":>18} {"manip":>7}')
    ok = True
    for (x, y, zz), j in stroke_poses(a.pad_r, math.radians(a.pitch), z, a.stroke, rail_dir):
        if j is None:
            print(f'{y*100:10.1f}   unreachable')
            ok = False
            continue
        q = LeArmOnRail.q(0.0, *(j[n] for n in k.IK_JOINTS))
        w = st.normal_window(q, t, F)
        mf = st.max_rail_force(q, t)
        lim = st.limiting_joint(q, t, w[0] if w else F / st.mu, F)
        win = f'{w[0]:6.2f} .. {w[1]:6.2f}' if w else '      none      '
        print(f'{y*100:10.1f} {win:>16} {mf:9.2f} N {lim[0]:>12} {lim[1]*100:3.0f}% '
              f'{st.model.manipulability(q):7.4f}')
        ok &= w is not None
    print('feasible' if ok else 'NOT feasible: shorten pad_r, change pitch, or reduce rail friction')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
