import math

import pytest

from arm_driver import kinematics as k
from arm_driver import protocol


def servo_to_rad(pos):
    return (pos - protocol.POS_CENTER) * protocol.RAD_PER_UNIT


def test_measured_pose():
    # Real arm, 2026-10-10: fingertips measured 13 cm above the table.
    z = k.fk(0.0251, 0.0168, -0.9592, -1.5457)[2]
    assert z == pytest.approx(0.13, abs=0.01)


def test_upright_height():
    # Upright: fingertips measured 44 cm above the table.
    assert k.fk(0, 0, 0, 0)[2] == pytest.approx(0.44, abs=0.005)


@pytest.mark.parametrize('joints_deg', [
    (0, -20, -60, -60),
    (30, 10, -80, -10),
    (-45, -30, -45, -80),
    (80, 40, -20, 20),
])
def test_ik_fk_roundtrip(joints_deg):
    target = k.fk(*map(math.radians, joints_deg))
    joints = k.ik_exact(*target)
    assert joints is not None
    assert [math.degrees(joints[n]) for n in k.IK_JOINTS] == pytest.approx(joints_deg, abs=1e-6)


def test_top_down_reach():
    # Wrist limit (+-90 deg) + long gripper link: straight down only works in a small band.
    assert k.ik_exact(0.14, 0.0, 0.01, -math.pi / 2) is not None
    assert k.ik_exact(0.20, 0.0, 0.02, -math.pi / 2) is None


def test_out_of_reach():
    assert k.ik_exact(1.0, 0.0, 0.0, 0.0) is None
    assert k.ik(1.0, 0.0, 0.0, 0.0) == (None, None)


def test_ik_falls_back_to_nearest_pitch():
    # Too far to reach pointing straight down, but reachable with a flatter gripper.
    assert k.ik_exact(0.20, 0.0, 0.05, -math.pi / 2) is None
    joints, pitch = k.ik(0.20, 0.0, 0.05, -math.pi / 2)
    assert joints is not None and pitch > -math.pi / 2
    assert k.fk(*(joints[n] for n in k.IK_JOINTS))[:3] == pytest.approx((0.20, 0.0, 0.05), abs=1e-6)
