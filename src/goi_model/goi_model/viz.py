"""Rerun playback of a simulated move_base (host, no ROS):

    host/viz.sh [--target 0.3] [--eta 0.6] [--save out.rrd]
"""
import argparse
import math

import numpy as np
import rerun as rr

from arm_driver import kinematics as k
from goi_model import config
from goi_model.k210 import K210Camera
from goi_model.learm import ARM_JOINTS, LeArmOnRail
from goi_model.sim import RailSim, move_base
from goi_model.statics import ArmStatics
from goi_model.stroke import stroke_points

OBJECTS = {'lime': (0.20, 0.30, 0.02), 'mug': (0.25, 0.55, 0.05), 'tape': (0.16, 0.12, 0.015)}
FRAMES = {'approach': 6, 'press': 4, 'sweep': 12, 'lift': 4}  # animation frames per stroke phase


def _ramp(phase):
    n = FRAMES[phase]
    return [i / n for i in range(1, n + 1)]


def _lerp(a, b, t):
    return a + (b - a) * t


def stroke_frames(s0, s1, start, end, pad_r, z_up, z_down):
    """One push stroke as (rail position, base-frame pad xyz, pad planted) samples: swing over
    the start point, press, sweep while the carriage rolls s0 -> s1, lift."""
    home = np.array([pad_r, 0.0])
    for t in _ramp('approach'):
        yield s0, (*_lerp(home, start, t), z_up), False
    for t in _ramp('press'):
        yield s0, (*start, _lerp(z_up, z_down, t)), t == 1
    for t in _ramp('sweep'):
        yield _lerp(s0, s1, t), (*_lerp(start, end, t), z_down), True
    for t in _ramp('lift'):
        yield s1, (*end, _lerp(z_down, z_up, t)), False


class Scene:
    """Logs the model to Rerun, one animation frame at a time."""

    def __init__(self, rail):
        self.rail_dir = np.asarray(rail['dir'], float) / np.linalg.norm(rail['dir'])
        self.model = LeArmOnRail(self.rail_dir)
        self.statics = ArmStatics(self.model)
        self.cam = K210Camera(self.model)
        self.frame = 0
        self._log_static(rail)

    def _log_static(self, rail):
        rr.log('world', rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.log('world/desk', rr.Boxes3D(centers=[(0.30, 0.40, -0.01)], half_sizes=[(0.36, 0.62, 0.01)],
                                         colors=[(120, 100, 80, 60)], fill_mode='solid'), static=True)
        o, d = np.append(rail['origin'], 0.0), np.append(self.rail_dir, 0.0)
        behind = np.array([-0.04, 0.0, 0.0])  # draw the rail just behind the base axis
        rr.log('world/rail', rr.LineStrips3D([[o + rail['s_min'] * d + behind, o + rail['s_max'] * d + behind]],
                                             colors=[(160, 160, 160)], radii=0.006), static=True)
        for name, p in OBJECTS.items():
            rr.log(f'world/objects/{name}', rr.Points3D([p], radii=0.015, labels=[name],
                                                         colors=[(90, 200, 90)]), static=True)
        rr.log('world/k210', rr.Pinhole(image_from_camera=self.cam.K, width=self.cam.size[0],
                                        height=self.cam.size[1], camera_xyz=rr.ViewCoordinates.RDF,
                                        image_plane_distance=0.05), static=True)

    def text(self, msg, level='INFO'):
        rr.set_time_sequence('frame', self.frame)
        rr.log('log', rr.TextLog(msg, level=level))

    def scalars(self, values):
        rr.set_time_sequence('frame', self.frame)
        for path, v in values.items():
            rr.log(path, rr.Scalar(v))

    def show(self, s, pad, pitch, travel=None):
        """Next frame: carriage at s, pad (fingertips) at base-frame pad with the given pitch.
        travel: desk-frame direction of carriage motion while the pad is planted, else None."""
        rr.set_time_sequence('frame', self.frame)
        self.frame += 1
        j, _ = k.ik(*pad, pitch)
        if j is None:
            rr.log('log', rr.TextLog(f'unreachable pad pose {np.round(pad, 3)}', level='WARN'))
            return
        q = self.model.q(s, *(j[n] for n in k.IK_JOINTS))
        self._arm(q)
        self._k210(q)
        self._statics(q, travel)

    def _arm(self, q):
        base = np.append(self.rail_dir * q[0], 0.0)
        rr.log('world/carriage', rr.Boxes3D(centers=[base + (0, 0, 0.02)], half_sizes=[(0.06, 0.06, 0.02)],
                                            colors=[(70, 110, 200)]))
        pts = self.model.joint_points(q)
        rr.log('world/arm/links', rr.LineStrips3D([pts], radii=0.008, colors=[(230, 140, 40)]))
        rr.log('world/arm/joints', rr.Points3D(pts[:-1], radii=0.014, colors=[(60, 60, 60)]))
        g = self.model.fk(q)
        rr.log('world/arm/tool', rr.Transform3D(translation=g[:3, 3], mat3x3=g[:3, :3], axis_length=0.04))

    def _k210(self, q):
        g = self.cam.pose(q)
        rr.log('world/k210', rr.Transform3D(translation=g[:3, 3], mat3x3=g[:3, :3]))
        seen = {n: self.cam.project(q, p) for n, p in OBJECTS.items()}
        seen = {n: uv for n, uv in seen.items() if uv is not None}
        if seen:
            rr.log('world/k210/view', rr.Points2D(list(seen.values()), labels=list(seen), radii=4))
        else:
            rr.log('world/k210/view', rr.Clear(recursive=False))

    def _statics(self, q, travel):
        st = self.statics
        tau = st.gravity_torque(q)
        if travel is None:
            rr.log('world/arm/pad_force', rr.Clear(recursive=False))
        else:
            w = st.normal_window(q, travel)
            N = 0.5 * (w[0] + w[1]) if w else st.rail_force / st.mu
            f = N * np.array([0.0, 0.0, 1.0]) + st.rail_force * travel
            tau = tau + st.contact_torque(q, f)
            label = f'N {N:.1f} N' if w else f'N {N:.1f} N: INFEASIBLE'
            rr.log('world/arm/pad_force', rr.Arrows3D(origins=[self.model.fk(q)[:3, 3]], vectors=[0.02 * f],
                                                      colors=[(60, 200, 60) if w else (230, 40, 40)],
                                                      labels=[label]))
            if w:
                rr.log('statics/N_window/lo', rr.Scalar(w[0]))
                rr.log('statics/N_window/hi', rr.Scalar(w[1]))
        for name, t, t_max in zip(ARM_JOINTS, tau, st.tau_max):
            rr.log(f'statics/torque_use/{name}', rr.Scalar(abs(t) / t_max))


def run(target, eta, seed):
    loc = config.load('nodes.yaml')['locomotion']['ros__parameters']
    rail = config.load('rail.yaml')['rail']
    scene = Scene(rail)
    pitch = math.radians(loc['pad_pitch'])
    z_up, z_down = loc['desk_z'] + loc['lift'], loc['desk_z'] - loc['press']

    def on_stroke(n, u, s0, s1, z, accepted, filt):
        scene.text(f'stroke {n}: command {u * 100:+.1f} cm, carriage moved {(s1 - s0) * 100:+.1f} cm')
        start, end = (np.array(p) for p in stroke_points(u, scene.rail_dir, loc['pad_r'], 2))
        travel = np.append(scene.rail_dir * math.copysign(1.0, u), 0.0)
        for s, pad, planted in stroke_frames(s0, s1, start, end, loc['pad_r'], z_up, z_down):
            scene.show(s, pad, pitch, travel if planted else None)
        scene.scalars({'rail/true': s1, 'rail/ekf': filt.s, 'rail/target': target,
                       'eta/ekf': filt.eta, 'eta/true': eta})
        if z is None:
            scene.text('tag not seen', 'WARN')
        elif not accepted:
            scene.text(f'rejected tag reading {z:.3f} m', 'WARN')
        else:
            scene.scalars({'rail/measured': z})

    sim = RailSim(eta=eta, seed=seed, s_min=rail['s_min'], s_max=rail['s_max'])
    ok, strokes, err, _ = move_base(sim, target, tol=loc['tolerance'], stroke_max=loc['stroke_max'],
                                    max_strokes=loc['max_strokes'], on_stroke=on_stroke)
    scene.text(f'{"arrived" if ok else "gave up"} after {strokes} strokes, true error {err * 1000:.1f} mm')
    return scene.frame


def main(argv=None):
    ap = argparse.ArgumentParser(description='3D playback of a simulated move_base in Rerun.')
    ap.add_argument('--target', type=float, default=0.30, help='rail position, m')
    ap.add_argument('--eta', type=float, default=0.6, help='true stroke efficiency (slip)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save', help='write an .rrd file (open with `rerun file.rrd`) instead of spawning the viewer')
    a = ap.parse_args(argv)
    rr.init('getting_over_it', spawn=not a.save)
    if a.save:
        rr.save(a.save)
    print(f'{run(a.target, a.eta, a.seed)} frames logged')


if __name__ == '__main__':
    main()
