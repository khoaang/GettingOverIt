import math

import numpy as np
import pytest

from goi_control.objects import HALF_OPEN, cube_pose, grip_for, roll_for, skew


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
    assert abs(skew(found_turn, math.radians(turn))) < math.radians(2)


def test_skew_is_measured_to_the_nearest_face():
    assert skew(math.radians(50), math.radians(40)) == pytest.approx(math.radians(10))
    assert skew(math.radians(-40), math.radians(40)) == pytest.approx(math.radians(10))     # 80 apart = 10 off
    assert abs(skew(math.radians(0), math.radians(45))) == pytest.approx(math.radians(45))  # corner-on
    # A pen only looks the same after half a turn.
    assert skew(math.radians(-40), math.radians(40), math.pi) == pytest.approx(math.radians(-80))


def test_roll_squares_the_fingers_and_stops_at_the_tilt_limit():
    roll, rise = roll_for(math.radians(30), math.radians(-90), 0.015)       # straight down: roll = turn
    assert roll == pytest.approx(math.radians(30)) and rise == pytest.approx(0.0, abs=1e-9)
    roll, rise = roll_for(math.radians(-30), math.radians(-50), 0.015)      # pitched: more roll, and a tilt
    assert math.atan(math.tan(roll) * math.sin(math.radians(50))) == pytest.approx(math.radians(-30))
    assert rise == pytest.approx(HALF_OPEN * math.sin(-roll) * math.cos(math.radians(50)))
    roll, rise = roll_for(math.radians(40), math.radians(-60), 0.004)       # a pen: barely any tilt allowed
    assert rise == pytest.approx(0.004) and 0 < roll < math.radians(20)


def test_grip_follows_the_width_of_the_object():
    # Where the gripper actually stopped: 0.02 rad on the 4.3 cm cube, 0.50-0.51 on an 8 mm pen,
    # and 0.05 short of its command with nothing in it.
    command, held_below = grip_for(0.043, 0.15)
    assert 0.02 < held_below < command - 0.05
    command, held_below = grip_for(0.008, 0.25)
    assert 0.51 < held_below < command - 0.05
    assert grip_for(0.001, 0.5)[0] <= 0.82              # never past the servo's limit
