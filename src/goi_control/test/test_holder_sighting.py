"""Where the pen holder is, from a picture with its top cut off, without the robot."""
import math

from arm_driver.arm import solve
from goi_control.fetch import LOOK_NEAR, Fetch
from goi_perception import config
from goi_perception.rail import Rail
from goi_perception.wrist_cam import Eye


def seeing(box, s, yaw_deg, conf=0.55):
    """A Fetch at rail position s that, looking LOOK_NEAR yaw_deg round, gets `box` back."""
    f = Fetch.__new__(Fetch)
    f.cfg = config.load('fetch.yaml')
    f.rail, f.s, f.widths = Rail(), s, {}
    f.eye = Eye(**f.cfg['camera'])
    f.log = lambda text: None
    r, z, pitch = LOOK_NEAR
    yaw = math.radians(yaw_deg)
    q = solve(r * math.cos(yaw), r * math.sin(yaw), z, pitch)
    q['wrist_roll'] = 0.0
    f.look = lambda pose, y: (None, q)
    f.detect = lambda img, labels: [{'conf': conf, 'box': list(box),
                                     'center': [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]}]
    return f, yaw


def test_the_holder_is_found_with_its_top_cut_off():
    # 2026-12-09 17:44, the first look: the holder at 0.55, its top past the picture's edge. It was
    # turned away as cut off, and the run took 48 looks. Seen whole from further off, its middle
    # was at desk (24.7, 29.7) cm.
    f, yaw = seeing((149.2, 0.0, 276.4, 136.8), 0.366, -6)
    desk = f.container_in('holder', LOOK_NEAR, yaw)
    assert desk is not None
    assert math.dist(desk, (0.247, 0.297)) < 0.04
    assert f.widths['holder'] == f.container('holder')['width']


def test_a_box_cut_off_at_the_side_is_still_turned_away():
    f, yaw = seeing((0.0, 0.0, 134.0, 154.0), 0.366, -6)
    assert f.container_in('holder', LOOK_NEAR, yaw, again=True) is None
