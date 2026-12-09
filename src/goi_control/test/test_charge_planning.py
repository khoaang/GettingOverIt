"""Planning the carry to the charger, without the robot: the planner's parts of Fetch only."""
import math

import numpy as np

import pytest

from goi_control.fetch import Fetch
from goi_control.objects import item_for
from goi_perception import config
from goi_perception.rail import Rail

CHARGER = (0.203, 0.222)        # desk xy, m, as found 2026-12-08


def planner(s, held_at):
    f = Fetch.__new__(Fetch)
    f.cfg = config.load('fetch.yaml')
    f.rail, f.s = Rail(), s
    f.item = item_for('airpods', f.cfg)
    f.onto = f.into = 'charger'
    height = f.container('charger')['height']
    f.goal = (CHARGER, f.cfg['table_z'] + height + f.item.height / 2 + 0.01)
    f.picked_from = held_at
    f.holding = True
    return f


def test_a_set_down_near_the_charger_is_found():
    # The run that ended: picked up 21 cm along the rail from the charger, standing where the
    # charger was 26.2 cm out; set-downs had to be 5 cm closer but 18 cm (the bowl's) clear.
    f = planner(0.413, (0.20, 0.448))
    desk, turn = f.next_drop()
    assert math.dist(desk, CHARGER) <= math.dist(f.picked_from, CHARGER) - 0.01
    assert math.dist(desk, CHARGER) >= f.cfg['onto_clear']


@pytest.mark.parametrize('s, held_at', [(0.413, (0.20, 0.448)), (0.60, (0.19, 0.65)), (0.30, (0.18, 0.40))])
def test_every_set_down_gets_closer(s, held_at):
    f = planner(s, held_at)
    try:
        desk, _ = f.next_drop()
    except Exception:       # nowhere closer from here: then it may be put on the charger directly
        assert f.reaches(*f.in_base(CHARGER), f.goal[1])
        return
    assert math.dist(desk, CHARGER) < math.dist(held_at, CHARGER)


class Recorder:
    def __init__(self):
        self.poses = []

    def close_gripper(self, *a, **k):
        pass

    def transfer(self, target, **k):
        self.poses.append(target)

    def go(self, target, **k):
        self.poses.append(target)


def tip(pose):
    r, yaw, z, _ = pose
    return np.array([r * math.cos(yaw), r * math.sin(yaw)]), z


def test_nudge_pushes_toward_the_middle_from_the_far_side():
    f = planner(0.30, None)
    f.arm = Recorder()
    middle = np.array([0.19, -0.05])                    # the charger, base frame
    offset = np.array([0.0, -0.01])                     # the case is 1 cm off, to the right
    case = middle + offset
    f.nudge(offset, case, 0.0)                          # long side along x: pushed across its width
    (above, za), (down, zd), (end, ze), (up, zu) = (tip(p) for p in f.arm.poses)
    half = f.item.width / 2 + f.cfg['finger_half']
    # Comes down beside it on the side away from the middle, clear of it, below its top...
    assert down[1] < case[1] - half and abs(down[0] - case[0]) < 1e-6
    # (sent that much higher where the arm sags)
    assert f.cfg['table_z'] + 0.01 < zd - f.cfg['nudge_sag'] < f.cfg['table_z'] + 0.01 + f.item.height
    # ...and ends where its edge has moved the offset toward the middle.
    assert end[1] == pytest.approx(middle[1] - half, abs=1e-6)
    assert za > zd and zu > ze
