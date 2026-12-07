import math

import pytest

from arm_driver.arm import gap, at_distance, rounded

D = math.radians
UP = (0.20, 0.0, 0.02, D(-60))
OVER = (0.20, 0.0, 0.12, D(-60))
ACROSS = (0.25, D(40), 0.12, D(-60))
DOWN = (0.25, D(40), 0.02, D(-60))


def test_path_goes_through_both_ends():
    path = rounded([UP, OVER, ACROSS, DOWN], 0.03)
    assert path[0] == pytest.approx(UP) and path[-1] == pytest.approx(DOWN)


def test_corners_are_cut_by_at_most_the_blend():
    path = rounded([UP, OVER, ACROSS, DOWN], 0.03)
    # It never rises above the carrying height, and it starts and ends with a straight drop.
    assert max(p[2] for p in path) <= 0.12 + 1e-9
    near_end = [p for p in path if p[2] < 0.12 - 0.03]
    assert all(p[0] == pytest.approx(0.20) or p[0] == pytest.approx(0.25) for p in near_end)
    # Corner cut: the path passes within a couple of cm of the corner, not through it.
    closest = min(gap(p, OVER) for p in path)
    assert 0.003 < closest < 0.02


def test_samples_are_close_together():
    path = rounded([UP, OVER, ACROSS, DOWN], 0.03)
    assert max(gap(a, b) for a, b in zip(path, path[1:])) < 0.008


def test_at_distance_interpolates_along_the_path():
    path = rounded([UP, OVER], 0.03)
    along = [0.0]
    for a, b in zip(path, path[1:]):
        along.append(along[-1] + gap(a, b))
    assert along[-1] == pytest.approx(0.10)
    assert at_distance(path, along, 0.05)[2] == pytest.approx(0.07)
    assert at_distance(path, along, 0.0) == pytest.approx(UP)
    assert at_distance(path, along, 0.10) == pytest.approx(OVER)


def test_repeated_poses_are_skipped():
    assert len(rounded([UP, UP, OVER], 0.03)) == len(rounded([UP, OVER], 0.03))
