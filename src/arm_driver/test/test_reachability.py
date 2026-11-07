import math

from arm_driver.reachability import ReachMap, reachable


def test_comfortable_band():
    assert reachable(0.20, 0.0, 0.03) is not None
    assert reachable(0.10, 0.0, 0.03) is None      # too close
    assert reachable(0.40, 0.0, 0.03) is None      # too far
    assert reachable(-0.02, 0.20, 0.03) is None    # behind the side axis


def test_prefers_steep_grasp_close_in():
    assert reachable(0.14, 0.0, 0.01) == math.radians(-90)


def test_map_matches_function():
    m = ReachMap.build(z=0.03, res=0.02, cache=False)
    assert m.reachable(0.20, 0.0) and not m.reachable(0.40, 0.0)
