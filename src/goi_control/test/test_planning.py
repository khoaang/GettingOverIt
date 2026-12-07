import math
import os

import numpy as np
import pytest
from goi_perception.rail import Rail

from goi_control.planning import burst, rail_target_for, reach_from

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


def test_burst_full_strokes_then_a_short_one():
    assert burst(0.30, 0.6, 0.12, 4) == (0.12, 4)          # 50 cm of stroke wanted: capped
    stroke, n = burst(-0.15, 0.6, 0.12, 4)                  # 25 cm: three equal strokes, not 12+12+1
    assert n == 3 and stroke == pytest.approx(-0.25 / 3)
    stroke, n = burst(0.045, 0.6, 0.12, 4)
    assert n == 1 and stroke == pytest.approx(0.075)
    assert burst(-0.01, 0.6, 0.12, 4) == (-0.05, 1)        # shorter strokes don't move the carriage


CHANNEL = dict(near=0.14, far=0.24, lo=0.13, hi=0.80, crossbar=0.441, crossbar_w=0.08, pitch_near=-88,
               pitch_far=-62)


@pytest.mark.parametrize('s', [0.15, 0.25, 0.35, 0.44, 0.55, 0.65])
@pytest.mark.parametrize('delta', [0.10, -0.10, 0.05])
def test_channel_stroke_moves_the_pad_against_the_base_and_off_the_bars_edge(s, delta):
    from goi_control.planning import channel_stroke
    side, start, end, on_bar = channel_stroke(s, delta, CHANNEL)
    assert side * (end - start) == pytest.approx(-delta) or abs(end - start) < abs(delta)
    assert np.sign(side * (end - start)) == -np.sign(delta)
    y0, y1 = sorted((s + side * start, s + side * end))
    edge = (0.441 - 0.04, 0.441 + 0.04)
    for e in edge:
        assert not y0 - 0.015 < e < y1 + 0.015       # never across an edge of the bar
    assert on_bar == (edge[0] < y0 < edge[1])


def test_channel_stroke_pushes_rather_than_pulls():
    from goi_control.planning import channel_stroke
    assert channel_stroke(0.35, 0.10, CHANNEL)[0] == -1          # going left: push off the right
    assert channel_stroke(0.35, -0.10, CHANNEL)[0] == 1          # going right: push off the left
    assert channel_stroke(0.15, 0.10, CHANNEL)[0] == 1           # no room on the right: pull


def test_pad_tilts_with_distance():
    from goi_control.planning import pad_pitch
    assert pad_pitch(0.14, CHANNEL) == pytest.approx(math.radians(-88))
    assert pad_pitch(0.24, CHANNEL) == pytest.approx(math.radians(-62))


def test_strain_grows_toward_full_extension():
    import math
    from arm_driver.reachability import reachable, strain
    near, far = (strain(r, 0.0, 0.03, reachable(r, 0.0, 0.03, comfort=False)) for r in (0.18, 0.32))
    assert 0 <= near < far
    assert strain(0.60, 0.0, 0.03, -math.pi / 2) is None


def test_easiest_pitch_strains_no_more_than_the_steepest():
    from arm_driver.reachability import easiest, reachable, strain
    for x, y, z in ((0.20, 0.23, 0.12), (0.25, 0.0, 0.03), (0.15, -0.1, 0.08)):
        assert strain(x, y, z, easiest(x, y, z)) <= strain(x, y, z, reachable(x, y, z, comfort=False))


def test_channel_stroke_fits_short_strokes_for_uneven_lengths():
    from goi_control.planning import channel_stroke
    for s in (0.205, 0.21, 0.22, 0.29):
        for delta in (-0.059, 0.059, -0.047):
            assert channel_stroke(s, delta, CHANNEL) is not None, (s, delta)
