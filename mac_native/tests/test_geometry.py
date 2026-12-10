import numpy as np
import pytest

from goi_mac.geometry import (base_in_tag, end_pose, fit_handeye, inverse, rx, ry, rz, transform)
from goi_mac.upstream import kin


def samples():
    rng = np.random.default_rng(41)
    E_C = transform(rz(.12) @ ry(-.25) @ rx(.31), [.028, -.017, .042])
    B_W = transform(rz(.15) @ rx(np.pi), [.2, .08, -.01])
    out = []
    for _ in range(30):
        q = [rng.uniform(-.6,.6), rng.uniform(-.2,.7), rng.uniform(-1.3,-.5),
             rng.uniform(-1.2,-.2), rng.uniform(-.6,.6), -.03]
        C_W = inverse(end_pose(q) @ E_C) @ B_W
        out.append({"q": q, "T_C_W": C_W.tolist()})
    return E_C, B_W, out


def test_fk_pose_matches_existing_tip_position_and_is_proper_rotation():
    for q in [s["q"] for s in samples()[2]]:
        E = end_pose(q)
        # Roll changes orientation but leaves the distal-axis tip invariant.
        tip = E[:3, 3]+kin.LINK_4*E[:3, 0]
        np.testing.assert_allclose(tip, kin.fk(*q[:4])[:3], atol=1e-12)
        np.testing.assert_allclose(E[:3,:3].T @ E[:3,:3], np.eye(3), atol=1e-12)


def test_base_position_is_invariant_when_only_arm_moves():
    E_C, B_W, ss = samples()
    for s in ss:
        actual = base_in_tag(s["q"], E_C, np.array(s["T_C_W"]))
        np.testing.assert_allclose(actual, inverse(B_W), atol=1e-10)


def test_arbitrary_arm_pose_and_base_translation_are_separated():
    E_C, _, ss = samples()
    for i, s in enumerate(ss):
        W_B = transform(rz(.3), [.1, i*.005, .01])
        C_W = inverse(W_B @ end_pose(s["q"]) @ E_C)
        actual = base_in_tag(s["q"], E_C, C_W)
        np.testing.assert_allclose(actual, W_B, atol=1e-10)


def test_handeye_recovers_known_camera_mount():
    E_C, _, ss = samples()
    actual, report = fit_handeye(ss, "after_roll", 1)
    np.testing.assert_allclose(actual, E_C, atol=1e-8)
    assert report["translation_max_m"] < 1e-8


def test_degenerate_handeye_rotation_is_rejected():
    _, _, ss = samples()
    for s in ss:
        s["q"] = ss[0]["q"]
    with pytest.raises(ValueError, match="axes"):
        fit_handeye(ss, "after_roll", 1)


def test_before_roll_mount_does_not_follow_roll():
    q = samples()[2][0]["q"].copy()
    before = end_pose(q, "before_roll")
    q[4] += .3
    np.testing.assert_allclose(end_pose(q, "before_roll"), before)


def test_finger_mount_is_rejected():
    with pytest.raises(ValueError):
        end_pose(samples()[2][0]["q"], "finger")
