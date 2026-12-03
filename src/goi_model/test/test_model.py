import math

import numpy as np
import pytest

from arm_driver import kinematics as k
from goi_model.k210 import K210Camera, hand_eye
from goi_model.learm import LeArmOnRail
from goi_model.rail_filter import RailFilter
from goi_model.rigid import adjoint, inv, rot_exp, rot_log, rpy, transform, twist_exp
from goi_model.sim import RailSim, move_base
from goi_model.statics import ArmStatics

RNG = np.random.RandomState(1)
M = LeArmOnRail()


def random_q(s=0.0):
    return np.concatenate([[s], RNG.uniform(-1.2, 1.2, 5)])


def test_twist_exp_matches_rotation_about_offset_axis():
    q = np.array([0.1, 0.2, 0.3])
    xi = np.concatenate([-np.cross([0, 0, 1], q), [0, 0, 1]])
    g = twist_exp(xi, 0.7)
    # A point on the axis doesn't move; the rotation part is Rz(0.7).
    assert np.allclose(g @ np.append(q, 1), np.append(q, 1))
    assert np.allclose(g[:3, :3], rot_exp([0, 0, 1], 0.7))


def test_rot_log_inverts_exp():
    for th in (0.0, 0.3, 2.0, math.pi - 1e-8):
        w = RNG.randn(3)
        w /= np.linalg.norm(w)
        v = rot_log(rot_exp(w, th))
        assert np.allclose(rot_exp(v / (np.linalg.norm(v) or 1), np.linalg.norm(v)), rot_exp(w, th), atol=1e-6)


@pytest.mark.parametrize('trial', range(20))
def test_poe_matches_closed_form_fk(trial):
    q = random_q(s=RNG.uniform(0, 0.8))
    g = M.fk(q)
    x, y, z, pitch = k.fk(*q[1:5])
    assert np.allclose(g[:3, 3], [x, y + q[0], z], atol=1e-9)  # rail dir +y
    approach = g[:3, 2]
    assert approach[2] == pytest.approx(math.sin(pitch), abs=1e-9)


def test_spatial_jacobian_matches_finite_difference():
    q = random_q(0.3)
    J = M.spatial_jacobian(q)
    g = M.fk(q)
    eps = 1e-6
    for i in range(len(q)):
        dq = np.zeros(len(q))
        dq[i] = eps
        dg = (M.fk(q + dq) - g) / eps
        V = dg @ inv(g)  # spatial twist hat
        twist = np.array([V[0, 3], V[1, 3], V[2, 3], V[2, 1], V[0, 2], V[1, 0]])
        assert np.allclose(twist, J[:, i], atol=1e-4)


def test_body_jacobian_relation():
    q = random_q()
    assert np.allclose(M.body_jacobian(q), adjoint(inv(M.fk(q))) @ M.spatial_jacobian(q))


def test_stretched_arm_is_singular():
    assert M.manipulability(M.q()) < 1e-9
    assert M.manipulability(M.q(shoulder=0.5, elbow=-1.0, wrist_pitch=-0.8)) > 1e-4


def test_statics_upright_arm_has_no_gravity_torque():
    st = ArmStatics()
    # Masses on the vertical axis (except the offset K210) -> only a small wrist/shoulder torque.
    tau = st.gravity_torque(M.q())
    assert np.all(np.abs(tau) < 0.05)


def test_statics_pushing_down_needs_more_torque_when_reaching_far():
    st = ArmStatics()
    near = k.ik(0.16, 0.0, 0.0, math.radians(-60))[0]
    far = k.ik(0.30, 0.0, 0.0, math.radians(-30))[0]
    t = [0, 1, 0]
    qn = M.q(0, *(near[n] for n in k.IK_JOINTS))
    qf = M.q(0, *(far[n] for n in k.IK_JOINTS))
    assert st.max_rail_force(qn, t) > st.max_rail_force(qf, t) > 0


def test_statics_window_respects_friction():
    st = ArmStatics()
    j = k.ik_exact(0.22, 0.0, -0.005, math.radians(-60))
    q = M.q(0, *(j[n] for n in k.IK_JOINTS))
    w = st.normal_window(q, [0, 1, 0], rail_force=1.0)
    assert w is not None and w[0] >= 1.0 / st.mu - 1e-9


def test_filter_learns_eta_and_beats_naive_loop():
    sim = RailSim(eta=0.6, seed=3)
    ok, n, err, log = move_base(sim, 0.4)
    assert ok and err < 0.015
    assert log[-1][4] == pytest.approx(0.6, abs=0.12)
    naive = [move_base(RailSim(eta=0.6, seed=i), 0.4, use_filter=False)[1] for i in range(30)]
    ekf = [move_base(RailSim(eta=0.6, seed=i), 0.4)[1] for i in range(30)]
    assert np.mean(ekf) < np.mean(naive)


def test_filter_rejects_outlier():
    f = RailFilter(0.2)
    assert not f.update(0.35)
    assert f.update(0.201)


def test_k210_pixel_roundtrip():
    cam = K210Camera(M)
    j = k.ik(0.20, 0.0, 0.12, math.radians(-80))[0]
    q = M.q(0.1, *(j[n] for n in k.IK_JOINTS))
    # Something directly ahead of the camera on the desk should be visible.
    p = cam.pixel_to_desk(q, (160, 120), z=0.0)
    assert p is not None
    assert np.allclose(cam.project(q, p), [160, 120], atol=1e-6)


def test_hand_eye_recovers_mount():
    X = transform(rpy(0.1, -0.2, -1.5), [0.03, 0.01, -0.08])
    target = transform(rpy(0.0, 0.0, 0.4), [0.25, 0.3, 0.0])
    tools, seen = [], []
    for _ in range(6):
        T = M.fk(random_q(RNG.uniform(0, 0.5)))
        tools.append(T)
        seen.append(inv(T @ X) @ target)  # target in camera
    Xh = hand_eye(tools, seen)
    assert np.allclose(Xh, X, atol=1e-6)


def test_joint_points_match_closed_form_chain():
    q = random_q(s=0.2)
    pts = M.joint_points(q)
    chain = k.chain_points(*q[1:5])
    for p, name in zip(pts[2:], ('elbow', 'wrist', 'tip')):
        assert np.allclose(p, np.add(chain[name], (0, q[0], 0)))
