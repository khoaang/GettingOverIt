import os

import cv2
import numpy as np
import pytest

from goi_perception.wrist_cam import find_cube, find_tags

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
