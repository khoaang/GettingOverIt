import cv2
import numpy as np
import pytest

from goi_mac.geometry import rx, ry, transform
from goi_mac.vision import TagEstimator, tag_points, synchronized_sample


def setup():
    cal = {"K": [[800,0,640],[0,800,360],[0,0,1]], "dist": [0,0,0,0,0], "image_size": [1280,720]}
    tag = {"dictionary": "DICT_APRILTAG_36h11", "id": 0, "size_m": .08,
           "min_side_px": 45, "max_reprojection_px": 1.5, "ambiguity_margin_px": .1}
    return cal, tag


def test_detect_rendered_tag_and_recover_metric_pose():
    cal, tag = setup()
    R = ry(.35) @ rx(np.pi)
    t = np.array([.015,-.01,.45])
    K = np.array(cal["K"], float)
    pts = cv2.projectPoints(tag_points(tag["size_m"]), cv2.Rodrigues(R)[0], t, K, np.zeros(5))[0].reshape(4,2)
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),0,600)
    H = cv2.getPerspectiveTransform(np.float32([[0,0],[599,0],[599,599],[0,599]]), pts.astype(np.float32))
    image = cv2.warpPerspective(marker,H,(1280,720),borderValue=255)
    actual, error, _ = TagEstimator(cal,tag).estimate(image)
    assert error < 1
    np.testing.assert_allclose(actual[:3,3],t,atol=.003)
    assert np.linalg.norm(actual[:3,:3]-R) < .04


def test_missing_tag_and_resolution_mismatch_are_errors():
    estimator = TagEstimator(*setup())
    with pytest.raises(ValueError, match="not visible"):
        estimator.estimate(np.zeros((720,1280),np.uint8))
    with pytest.raises(ValueError, match="resolution"):
        estimator.estimate(np.zeros((480,640),np.uint8))


def test_moving_joints_reject_camera_sample():
    class Arm:
        count=0
        def joints(self):
            self.count+=1
            return [self.count*.1,0,0,0,0,0]
    class Cam:
        def frame(self,after): return after+.001,1,np.zeros((1,1))
    with pytest.raises(ValueError,match="moved"):
        synchronized_sample(Arm(),Cam(),None,{"max_sample_bracket_s":1,"joint_stability_rad":.01})
