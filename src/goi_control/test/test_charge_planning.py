"""Planning the carry to the charger, without the robot: the planner's parts of Fetch only."""
import math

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
