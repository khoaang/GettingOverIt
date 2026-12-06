import os

import cv2
import numpy as np
import pytest
from arm_driver import kinematics

from goi_perception.wrist_cam import Eye, find_cube, find_rod, find_tags

DATA = os.path.join(os.path.dirname(__file__), 'data')


def photo(name):
    return cv2.imread(os.path.join(DATA, name + '.jpg'))


# Wrist-camera photos of tag 1 on the desk, from 30 cm and from 15 cm.
@pytest.mark.parametrize('name, tag', [('look_down', (68.5, 48.5)), ('hover', (65, 91))])
def test_finds_tag(name, tag):
    assert find_tags(photo(name))[1] == pytest.approx(tag, abs=2)


# The cube under the fill light, seen corner-on from two directions.
@pytest.mark.parametrize('name, lowest', [('cube_lit_a', (148, 65)), ('cube_lit_b', (69, 79))])
def test_traces_the_cubes_bottom_edges(name, lowest):
    edge = np.array(find_cube(photo(name)))
    assert len(edge) > 15
    assert edge[np.argmax(edge[:, 1])] == pytest.approx(lowest, abs=5)     # the corner nearest the camera
    assert np.ptp(edge[:, 0]) == pytest.approx(53, abs=8)                  # about 50 px wide at 30 cm


def test_cube_cut_off_by_the_frame_is_not_reported():
    assert find_cube(photo('cut_off')) is None


def test_finds_both_ends_of_a_pen():
    # A clear ballpoint from 25 cm; the box is the detector's.
    first, last, thickness = find_rod(photo('pen_close'), [110.5, 58.8, 240.2, 150.2])
    assert first == pytest.approx((121, 68), abs=6) and last == pytest.approx((233, 145), abs=6)
    assert 3 < thickness < 12       # px; the pen is 136 px long


def test_a_box_of_bare_desk_has_no_rod_in_it():
    assert find_rod(photo('pen_close'), [20, 150, 120, 220]) is None


def test_eye_sits_behind_and_above_the_fingertips():
    eye = Eye(fx=280.0, cx=160.0, cy=120.0, up=0.045, back=0.10)
    joints = dict(base=0.3, shoulder=0.2, elbow=-1.2, wrist_pitch=-1.0)
    origin, right, down, ahead = eye.frame(joints)
    assert ahead[2] < 0 and abs(np.dot(right, ahead)) < 1e-9 and abs(np.dot(down, ahead)) < 1e-9
    # The middle of the picture is the line of sight.
    hit = origin - origin[2] / ahead[2] * ahead
    assert eye.on_plane((160, 120), joints, 0.0) == pytest.approx(hit[:2])
    # The fingertips are 10 cm ahead and 4.5 cm below it: just off the bottom of a 240 px picture.
    tip = np.array(kinematics.fk(*(joints[n] for n in kinematics.IK_JOINTS))[:3]) - origin
    assert 120 + 280 * np.dot(tip, down) / np.dot(tip, ahead) == pytest.approx(246)
    assert np.dot(tip, right) == pytest.approx(0, abs=1e-9)
