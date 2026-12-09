import math

import numpy as np

from goi_perception.wrist_cam import fit_circle


def arc(cx, cy, r, a0, a1, n=120):
    t = np.linspace(a0, a1, n)
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]


def test_partial_outline_beside_an_edge():
    # Two thirds of the charger's outline (the rest hidden by the held case), merged with the
    # straight edge of something dark beside it.
    pts = np.r_[arc(0.20, -0.10, 0.04, math.radians(-150), math.radians(90)),
                np.c_[np.linspace(0.10, 0.30, 150), np.full(150, -0.05)]]
    pts += np.random.default_rng(1).normal(0, 0.0007, pts.shape)
    centre, r, n = fit_circle(pts, 0.04, 0.004)
    assert math.dist(centre, (0.20, -0.10)) < 0.002
    assert abs(r - 0.04) < 0.002


def test_wrong_size_is_not_it():
    assert fit_circle(arc(0.2, 0.0, 0.08, 0, 2 * math.pi), 0.04, 0.004) is None


def test_outline_with_a_white_case_in_the_picture():
    # The held case fills the bottom of the picture: the threshold must still part the charger
    # from the desk, not white from everything else (2026-12-08).
    import cv2
    from goi_perception.wrist_cam import dark_outline
    img = np.full((240, 320, 3), (70, 95, 170), np.uint8)               # the mat
    cv2.circle(img, (180, 80), 55, (45, 25, 20), -1)                     # the charger
    cv2.rectangle(img, (120, 135), (240, 240), (245, 245, 245), -1)      # the held case
    pts = dark_outline(img, (165, 100), 54)
    fit = fit_circle(pts, 55, 3)
    assert fit is not None and math.dist(fit[0], (180, 80)) < 2
