"""Bounded, preplanned strokes. No serial or camera access in this module."""
from dataclasses import dataclass
import math

import numpy as np

from .geometry import NAMES
from .upstream import kin, protocol


@dataclass
class Segment:
    name: str
    points: list
    step_ms: int


@dataclass
class Plan:
    delta_m: float
    initial: list
    segments: list


def validate_q(q, cfg):
    q = np.asarray(q, float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("Six finite joint angles required")
    for name, sid, angle, sign in zip(NAMES, (6, 5, 4, 3, 2, 1), q, cfg["directions"]):
        raw = protocol.POS_CENTER + sign * angle / protocol.RAD_PER_UNIT
        lo, hi = protocol.POS_LIMITS.get(sid, protocol.DEFAULT_POS_LIMITS)
        if not lo <= raw <= hi:
            raise ValueError(f"{name} exceeds servo range: {math.degrees(angle):.1f} deg")
    chain = kin.chain_points(*q[:4])
    if min(p[0] for p in chain.values()) < cfg["min_x_m"]:
        raise ValueError("Path crosses rear x fence")
    desk = cfg["desk_z_m"]
    if min(chain[n][2] for n in ("elbow", "wrist")) < desk + .005:
        raise ValueError("Elbow/wrist path intersects desk")
    if chain["tip"][2] < desk - cfg["press_m"] - .001:
        raise ValueError("Tip path below allowed contact depth")


def spline_samples(initial, points):
    """Match firmware Catmull-Rom, including initial point and repeated ends."""
    pts = np.asarray([initial, *points], float)
    yield pts[0]
    for k in range(len(pts)-1):
        p0, p1, p2, p3 = pts[max(0, k-1)], pts[k], pts[k+1], pts[min(k+2, len(pts)-1)]
        for u in np.linspace(.1, 1, 10):
            yield .5*(2*p1+(-p0+p2)*u+(2*p0-5*p1+4*p2-p3)*u*u+(-p0+3*p1-3*p2+p3)*u*u*u)


def checked_segment(name, initial, points, step_ms, cfg):
    if not points or len(points) > protocol.TRAJ_MAX_POINTS or not 20 <= step_ms <= 500:
        raise ValueError("Invalid trajectory size/timing")
    for q in spline_samples(initial, points):
        validate_q(q, cfg)
    return Segment(name, [list(map(float, q)) for q in points], int(step_ms))


def joint_segment(name, start, target, ms, cfg):
    n = max(2, round(ms/50))
    points = [(1-u)*np.asarray(start)+u*np.asarray(target) for u in np.linspace(0, 1, n+1)[1:]]
    return checked_segment(name, start, points, 50, cfg)


def solve_xyz(xyz, pitch, template):
    j = kin.ik_exact(*xyz, pitch)
    if j is None:
        raise ValueError(f"Unreachable pose: {xyz}, pitch={math.degrees(pitch):.1f} deg")
    return [j[n] for n in kin.IK_JOINTS] + list(template[4:])


def cart_segment(name, start, xyz_end, pitch, ms, cfg):
    xyz_start = np.array(kin.fk(*start[:4])[:3])
    n = max(2, round(ms/50))
    points = [solve_xyz((1-u)*xyz_start+u*np.asarray(xyz_end), pitch, start)
              for u in np.linspace(0, 1, n+1)[1:]]
    return checked_segment(name, start, points, 50, cfg)


def plan_stroke(initial, observation, delta, direction_base, cfg):
    if not math.isfinite(delta) or not 0 < abs(delta) <= cfg["max_stroke_m"]:
        raise ValueError("Stroke must be nonzero and within configured max_stroke_m")
    d = np.asarray(direction_base, float)
    if d.shape != (3,) or abs(np.linalg.norm(d)-1) > 1e-4 or abs(d[2]) > .05:
        raise ValueError("Rail must be approximately horizontal in base frame")
    d = d[:2]/np.linalg.norm(d[:2])
    if np.max(np.abs(np.asarray(initial)[:5]-np.asarray(observation)[:5])) > cfg["observation_tolerance_rad"]:
        raise ValueError("Arm is not at the saved observation pose; use capture 'pose' first")
    pitch = math.radians(cfg["pad_pitch_deg"])
    centre = np.array([cfg["pad_r_m"], 0.])
    a, b = centre + delta/2*d, centre-delta/2*d
    z_up, z_down = cfg["desk_z_m"]+cfg["lift_m"], cfg["desk_z_m"]-cfg["press_m"]
    segments = []
    q = list(initial)

    def add(segment):
        nonlocal q
        segments.append(segment)
        q = list(segment.points[-1])

    closed = list(q)
    closed[5] = cfg["pad_gripper_rad"]
    add(joint_segment("close", q, closed, 600, cfg))
    up = solve_xyz([*a, z_up], pitch, q)
    add(joint_segment("approach", q, up, 1500, cfg))
    add(cart_segment("plant", q, [*a, z_down], pitch, 600, cfg))
    add(cart_segment("push", q, [*b, z_down], pitch, cfg["stroke_ms"], cfg))
    add(cart_segment("lift", q, [*b, z_up], pitch, 600, cfg))
    target = list(observation)
    target[5] = cfg["pad_gripper_rad"]
    add(joint_segment("observe", q, target, 1500, cfg))
    return Plan(float(delta), list(initial), segments)


def trajectory_packets(points, step_ms, directions):
    """Small <=61-byte frames fit both the parser and firmware receive buffer.

    The upstream helper groups 17 waypoints. Here we explicitly use <=4 per
    APP_TRAJ_APPEND packet; never emit a large unchecked upload frame.
    """
    raw = []
    for q in points:
        by_name = dict(zip(NAMES, q))
        signs = dict(zip(NAMES, directions))
        servo = [protocol.POS_CENTER + signs[n]*by_name[n]/protocol.RAD_PER_UNIT for n in reversed(NAMES)]
        raw.append((step_ms, servo))
    packets = [protocol.build_packet(protocol.CMD_TRAJ_CLEAR)]
    for i in range(0, len(raw), 4):
        packets.extend(protocol.traj_packets(raw[i:i+4])[1:-1])
    packets.append(protocol.build_packet(protocol.CMD_TRAJ_START))
    return packets
