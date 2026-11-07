import math
import os

import pytest

from goi_perception.rail import Rail, base_to_desk, desk_to_base

RAIL_YAML = os.path.join(os.path.dirname(__file__), '..', '..', 'goi_bringup', 'config', 'rail.yaml')


def test_rail_position_roundtrip():
    rail = Rail(RAIL_YAML)
    for s in (0.0, 0.25, 0.6):
        assert rail.position(*rail.base_xy(s)) == pytest.approx(s)


@pytest.mark.parametrize('pose', [(0, 0, 0), (0.1, 0.3, 0.2), (-0.05, 0.6, -0.4)])
def test_frames_roundtrip(pose):
    p = (0.21, -0.07, 0.03)
    assert base_to_desk(desk_to_base(p, pose), pose) == pytest.approx(p)


def test_base_moved_left():
    # Base slid 30 cm along +y: a desk point 30 cm to the left is straight ahead of it now.
    assert desk_to_base((0.2, 0.3, 0.0), (0.0, 0.3, 0.0)) == pytest.approx((0.2, 0.0, 0.0))
    # Base turned 90 deg left: a point on desk +y is ahead of it.
    assert desk_to_base((0.0, 0.2, 0.0), (0.0, 0.0, math.pi / 2)) == pytest.approx((0.2, 0.0, 0.0), abs=1e-9)
