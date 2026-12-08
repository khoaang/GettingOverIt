"""Pure planning functions (no ROS, unit-tested): where to put the base, the push stroke, and how
fetch moves along the rail."""
import math

import numpy as np
from arm_driver.reachability import reachable
from goi_perception.rail import desk_to_base

PREFERRED_R = 0.21   # m; reach the planner aims for when it has a choice (middle of 13-31 cm)


def reach_from(p_desk, base_pose):
    """Grasp pitch if desk point p is reachable from a base at base_pose, else None."""
    return reachable(*desk_to_base(p_desk, base_pose))


def rail_target_for(p_desk, rail, current_s, yaw=0.0, step=0.01):
    """Rail position from which desk point p is reachable, preferring short moves and a mid-range
    reach. None if no position on the rail reaches it (needs an intermediate placement)."""
    best = None
    for s in np.arange(rail.s_min, rail.s_max + 1e-9, step):
        bx, by = rail.base_xy(s)
        if reach_from(p_desk, (bx, by, yaw)) is None:
            continue
        px, py, _ = desk_to_base(p_desk, (bx, by, yaw))
        cost = abs(s - current_s) + 0.5 * abs(math.hypot(px, py) - PREFERRED_R)
        if best is None or cost < best[0]:
            best = (cost, float(s))
    return None if best is None else best[1]


def burst(err, eta, stroke_max, max_strokes, stroke_min=0.05):
    """(stroke, count) for a rail error: as few equal strokes as cover it, so it is one burst and
    one measurement. eta = base travel per metre of stroke. Strokes under stroke_min don't move the
    carriage at all."""
    want = abs(err) / eta
    n = min(max_strokes, max(1, math.ceil(want / stroke_max - 1e-9)))
    return math.copysign(min(stroke_max, max(stroke_min, want / n)), err), n


def channel_stroke(s, delta, c):
    """Where to push in the rail's channel to move the base `delta` m along +y from rail position
    s: (side, start, end, on_bar), with start and end the pad's distance along the rail from the
    base axis, side +1 (left) or -1 (right). None if there is nowhere to push from.

    The pad works `near` to `far` from the base, where the floor is open (`lo` to `hi`). A stroke
    lies clear of the crossbar or on top of it; with cross_edges it may also cross an edge. Longest
    stroke first, a push away from the base counting 3 cm longer than a pull toward it (pulls
    slipped), then the right side (the sonar looks along the left), then off the bar. The pad moves the opposite way
    to the base, so on the left it pulls toward the base to go left."""
    best = None
    length = math.floor(min(abs(delta), c['far'] - c['near']) * 100 + 1e-6) / 100     # whole cm, down to 3
    while length >= 0.03 - 1e-9:
        for side in (-1, 1):
            d = c['near']
            while d + length <= c['far'] + 1e-9:
                on_bar = floor_under(s, side, d, d + length, c)
                if on_bar is not None:
                    outward = -delta * side > 0
                    start, end = (d, d + length) if outward else (d + length, d)
                    score = (round(length + (0.03 if outward else 0.0), 3), side == -1, not on_bar)
                    if best is None or score > best[0]:
                        best = (score, (side, start, end, on_bar))
                d += 0.005
        length -= 0.01
    return best and best[1]


def floor_under(s, side, d0, d1, c, margin=0.0):
    """For a stroke from d0 to d1 m from the base axis on `side`, with the base at s: True if it
    lies wholly on the crossbar, False if wholly on the open floor, None if it is on an edge or
    past the ends. `margin` (m) more is kept clear of every edge."""
    bar_lo, bar_hi = c['crossbar'] - c['crossbar_w'] / 2, c['crossbar'] + c['crossbar_w'] / 2
    m = 0.015 + margin
    y0, y1 = sorted((s + side * d0, s + side * d1))
    if not c['lo'] + margin <= y0 or not y1 <= c['hi'] - margin:
        return None
    if y1 < bar_lo - m or y0 > bar_hi + m:
        return False
    if y0 >= bar_lo + m and y1 <= bar_hi - m:
        return True
    # Across an edge the pad is planted at the bar's height; pressed in deep, it still reaches the
    # desk off the bar. Long strokes over an edge worked, and the short ones that kept off the
    # edges stalled the base around the bar (2026-12-07).
    return True if c.get('cross_edges') else None


def pad_pitch(d, c):
    """Gripper pitch for the pad `d` m along the rail from the base axis: straight down close in,
    where nothing else reaches the desk, shallower further out (rad)."""
    t = (d - c['near']) / (c['far'] - c['near'])
    return math.radians(c['pitch_near'] + (c['pitch_far'] - c['pitch_near']) * t)
