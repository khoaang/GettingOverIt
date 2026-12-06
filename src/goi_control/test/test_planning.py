import os

import numpy as np
import pytest
from goi_perception.rail import Rail

from goi_control.planning import rail_dir_in_base, rail_target_for, reach_from
from goi_model.stroke import stroke_points

RAIL_YAML = os.path.join(os.path.dirname(__file__), '..', '..', 'goi_bringup', 'config', 'rail.yaml')


@pytest.fixture
def rail():
    return Rail(RAIL_YAML)   # rail along desk +y, s in [s_min, s_max] from rail.yaml


def test_reachable_from_home(rail):
    assert reach_from((0.20, 0.0, 0.02), (0.0, 0.0, 0.0)) is not None
    assert reach_from((0.20, 0.60, 0.02), (0.0, 0.0, 0.0)) is None


def test_rail_target_reaches_far_object(rail):
    p = (0.20, 0.60, 0.02)
    s = rail_target_for(p, rail, current_s=0.0)
    assert s is not None
    assert reach_from(p, (*rail.base_xy(s), 0.0)) is not None


def test_unreachable_everywhere(rail):
    assert rail_target_for((0.60, 0.3, 0.02), rail, current_s=0.0) is None


def test_stroke_moves_pad_opposite_to_travel(rail):
    d = rail_dir_in_base(rail, 0.0)
    pts = stroke_points(0.04, d, 0.18, 5)
    start, end = np.array(pts[0]), np.array(pts[-1])
    assert np.dot(end - start, d) == pytest.approx(-0.04)   # pad sweeps backwards...
    assert start[0] == pytest.approx(0.18)                    # ...centred pad_r ahead
