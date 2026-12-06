import math
import os

import numpy as np
import pytest
from goi_perception.rail import Rail

from goi_control.fetch import burst, cube_pose, hop, next_step, rail_position_from_tag, recall, remember, skew
from goi_control.planning import reach_from

RAIL_YAML = os.path.join(os.path.dirname(__file__), '..', '..', 'goi_bringup', 'config', 'rail.yaml')


def test_burst_full_strokes_then_a_short_one():
    assert burst(0.30, 0.6, 0.12, 4) == (0.12, 4)          # 50 cm of stroke wanted: capped
    assert burst(-0.15, 0.6, 0.12, 4) == (-0.12, 2)
    stroke, n = burst(0.045, 0.6, 0.12, 4)
    assert n == 1 and stroke == pytest.approx(0.075)
    assert burst(-0.01, 0.6, 0.12, 4) == (-0.05, 1)        # shorter strokes don't move the carriage


@pytest.mark.parametrize('s, s_goal', [(0.05, 0.60), (0.60, 0.05), (0.20, 0.45)])
def test_hop_keeps_the_cube_in_reach_at_both_ends(s, s_goal):
    rail = Rail(RAIL_YAML)
    drop, s_next = hop(s, s_goal, rail, 0.245, 0.175)
    for at in (s, s_next):
        assert reach_from((*drop, 0.005), (*rail.base_xy(at), 0.0)) is not None
    assert abs(s_goal - s_next) < abs(s_goal - s)


def test_rail_position_from_either_end_tag():
    cfg = dict(length=0.79, carriage=0.12, tag_inset=0.0)
    # Base 20 cm along: the right-end tag is 26 cm to the right, the left-end tag 53 cm to the left.
    assert rail_position_from_tag(-0.26, cfg) == pytest.approx(0.20)
    assert rail_position_from_tag(0.53, cfg) == pytest.approx(0.20)
    assert rail_position_from_tag(-0.06, cfg) == pytest.approx(0.0)      # against the s = 0 stop


def test_memory_roundtrip(tmp_path):
    path = str(tmp_path / 'goi' / 'fetch.json')
    assert recall(path) == {}
    remember((0.2004, 0.4502), path)
    assert recall(path)['cube'] == [0.2, 0.45] and not recall(path)['in_gripper']
    remember(None, path)
    assert recall(path)['cube'] is None and recall(path)['in_gripper']


def test_tags_are_only_read_near_the_goal():
    assert next_step(0.40, False, 0.02, 0.12) == 'push'
    assert next_step(0.25, True, 0.02, 0.12) == 'push'      # still far: keep going on odometry
    assert next_step(0.08, True, 0.02, 0.12) == 'look'
    assert next_step(0.01, True, 0.02, 0.12) == 'look'      # "arrived" is never taken on odometry alone
    assert next_step(0.01, False, 0.02, 0.12) == 'done'
    assert next_step(0.06, False, 0.02, 0.12) == 'push'     # just measured, still off: correct it


def test_tag_span_overrides_the_rail_length():
    cfg = dict(length=0.79, carriage=0.12, tag_inset=0.045, tag_span=0.70)
    # Both tags seen from one spot, as measured on the desk: they must agree.
    assert rail_position_from_tag(-0.358, cfg) == pytest.approx(rail_position_from_tag(0.341, cfg), abs=0.002)


@pytest.mark.parametrize('turn', [0, 12, 30, 45, 70])
def test_cube_pose_at_any_rotation(turn):
    size, centre, eye = 0.043, np.array([0.25, 0.06]), np.zeros(2)
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    corners = [centre + size / 2 * np.array([c * i - s * j, s * i + c * j])
               for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    edge = []
    for p, q in zip(corners, corners[1:] + corners[:1]):
        outward, to_eye = (p + q) / 2 - centre, eye - (p + q) / 2
        # A side seen at a grazing angle doesn't show up in the picture.
        if np.dot(outward, to_eye) > 0.2 * np.linalg.norm(outward) * np.linalg.norm(to_eye):
            edge += [p + (q - p) * t for t in np.linspace(0, 1, 12)]
    edge.sort(key=lambda p: -math.atan2(p[1], p[0]))     # left to right as the camera sees them
    found, found_turn = cube_pose(edge, eye, size)
    assert found == pytest.approx(centre, abs=0.002)
    assert skew(found_turn, math.radians(turn)) < math.radians(2)


def test_skew_is_measured_to_the_nearest_face():
    assert skew(math.radians(50), math.radians(40)) == pytest.approx(math.radians(10))
    assert skew(math.radians(-40), math.radians(40)) == pytest.approx(math.radians(10))     # 80 apart = 10 off
    assert skew(math.radians(0), math.radians(45)) == pytest.approx(math.radians(45))        # corner-on


def test_hop_leaves_the_cube_nearly_square_for_the_second_grasp():
    rail = Rail(RAIL_YAML)
    drop, s_next = hop(0.10, 0.60, rail, 0.245, 0.175)
    put = math.atan2(drop[1] - 0.10, drop[0])
    take = math.atan2(drop[1] - s_next, drop[0])
    assert skew(take, put % (math.pi / 2)) < math.radians(20)
