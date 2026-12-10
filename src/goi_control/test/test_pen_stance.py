"""Where the base stands to pick up the pen, without the robot."""
import math

from goi_control.fetch import Fetch
from goi_control.objects import item_for
from goi_perception import config
from goi_perception.rail import Rail

HOLDER = (0.25, 0.39)      # desk xy, m, as found 2026-12-09


def planner(s):
    f = Fetch.__new__(Fetch)
    f.cfg = config.load('fetch.yaml')
    f.rail, f.s = Rail(), s
    f.item = item_for('pen', f.cfg)
    f.onto, f.into = None, 'holder'
    f.goal = (HOLDER, f.cfg['table_z'] + f.cfg['drop_from'])
    f.picked_from = None
    f.holding = False
    return f


def test_the_pen_is_in_reach_wherever_the_base_stops_near_its_stance():
    # 2026-12-09: the stance put the pen 23.8 cm out, the base stopped 3 cm off and it was 25.
    f = planner(0.41)
    pen = (0.23, 0.51)
    s = f.stance(pen, math.radians(7))
    m = f.cfg['tolerance'] / 2
    for d in (-m, 0.0, m):
        assert math.hypot(*f.in_base(pen, s + d)) <= f.cfg['pick_reach']


def test_a_pen_only_just_in_reach_still_gets_a_stance():
    f = planner(0.41)
    pen = (0.237, 0.51)
    s = f.stance(pen, 0.0)
    assert math.hypot(*f.in_base(pen, s)) <= f.cfg['pick_reach']


def test_a_pen_goes_into_the_holder_upright_from_where_it_was_found():
    # The pen holder as found 2026-12-09: 23 cm out, 6 cm to the side, from rail position 35.5 cm.
    f = planner(0.355)
    x, y, z, p = f.upright_drop(0.233, -0.063)
    assert math.radians(-30) <= p <= 0.0
    half = f.cfg['pen_length'] / 2
    rim = f.cfg['table_z'] + f.container('holder')['height']
    assert z - half * math.cos(p) >= rim + 0.01                     # the lower end clears the rim
    lower = math.hypot(x, y) - half * math.sin(-p)                  # where it hangs, from the base
    assert abs(lower - math.hypot(0.233, -0.063)) < 0.02           # within the 8 cm mouth
    assert f.drops_at((0.233, -0.063), z)


def test_a_pen_goes_in_nearly_straight_up_past_drop_reach():
    # 2026-12-09: the holder at desk (26.8, 32.5) cm, so at least 26.8 cm out from anywhere on the
    # rail: past drop_reach, and no tilt from 10 deg down would do. 2 deg does.
    f = planner(0.325)
    holder = f.in_base((0.268, 0.325))
    assert f.drops_at(holder, f.goal[1])
    assert f.upright_drop(*holder)[3] >= math.radians(-5)
