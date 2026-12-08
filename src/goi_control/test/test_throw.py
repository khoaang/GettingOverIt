import math

import pytest
from arm_driver import kinematics as k

from goi_control.throw import MIN_X, SWINGS, plan

TABLE_Z = -0.017


@pytest.mark.parametrize('name', sorted(SWINGS))
@pytest.mark.parametrize('aim', [-60, -30, 0, 30, 60])
def test_throw_fits_and_lets_go_on_the_way_up(name, aim):
    t = plan(math.radians(aim), TABLE_Z, name)
    _, _, _, lo, hi = SWINGS[name]
    assert lo < t.elev < hi
    assert 0 < t.release < len(t.points)
    for _, base, j in t.points:
        assert base == pytest.approx(math.radians(aim))
        chain = k.chain_points(base, j['shoulder'], j['elbow'], j['wrist_pitch'])
        assert min(p[0] for p in chain.values()) >= MIN_X
        assert all(abs(v) <= k.JOINT_LIMIT for v in j.values())


def test_overhand_throws_further_than_underhand():
    assert plan(0.0, TABLE_Z, 'overhand').reach > plan(0.0, TABLE_Z, 'underhand').reach


def test_release_shift_moves_the_gripper_opening():
    early, late = plan(0.0, TABLE_Z, shift_ms=-20), plan(0.0, TABLE_Z, shift_ms=20)
    assert late.release - early.release == 2
