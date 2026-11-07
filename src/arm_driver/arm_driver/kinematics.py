"""Closed-form kinematics for the Hiwonder LeArm AI.

Base yaw, then shoulder / elbow / wrist pitch in one vertical plane (wrist roll
and gripper don't affect the tool-tip position). Angle conventions come from
Hiwonder's Robot_arm.cpp (theta2servo); link lengths were measured on the arm.

Frame: origin on the table, under the base yaw axis; the tool tip is the
fingertips. x forward,
y left, z up. Pitch is the angle of the last link from horizontal
(-pi/2 = gripper pointing straight down). Lengths in meters.
"""
import math

# Measured on the real arm (2026-10-10, upright pose, axis centers). Hiwonder's
# LeArm_Kinematics.hpp values (2.89/10.43/8.9/17.7 cm) put the tip ~6 cm too low.
LINK_1 = 0.100  # table (origin, under the base axis) -> shoulder axis
LINK_2 = 0.100  # shoulder -> elbow
LINK_3 = 0.090  # elbow -> wrist pitch
LINK_4 = 0.150  # wrist pitch -> fingertips

# Driver joint limits (servo positions 125..875 around center 500).
JOINT_LIMIT = math.radians(90.0)

IK_JOINTS = ('base', 'shoulder', 'elbow', 'wrist_pitch')


def fk(base, shoulder, elbow, wrist_pitch):
    """Driver joint angles (rad) -> (x, y, z, pitch)."""
    a1 = math.pi / 2 - shoulder  # upper arm angle from horizontal
    a2 = a1 + elbow
    pitch = a2 + wrist_pitch
    r = LINK_2 * math.cos(a1) + LINK_3 * math.cos(a2) + LINK_4 * math.cos(pitch)
    z = LINK_1 + LINK_2 * math.sin(a1) + LINK_3 * math.sin(a2) + LINK_4 * math.sin(pitch)
    return r * math.cos(base), r * math.sin(base), z, pitch


def chain_points(base, shoulder, elbow, wrist_pitch):
    """Driver joint angles (rad) -> {'elbow'|'wrist'|'tip': (x, y, z)} joint positions."""
    a1 = math.pi / 2 - shoulder
    a2 = a1 + elbow
    a3 = a2 + wrist_pitch
    points, r, z = {}, 0.0, LINK_1
    for name, length, angle in (('elbow', LINK_2, a1), ('wrist', LINK_3, a2), ('tip', LINK_4, a3)):
        r += length * math.cos(angle)
        z += length * math.sin(angle)
        points[name] = (r * math.cos(base), r * math.sin(base), z)
    return points


def ik_exact(x, y, z, pitch):
    """(x, y, z, pitch) -> {joint: rad}, or None if unreachable / out of limits."""
    r = math.hypot(x, y)
    base = math.atan2(y, x) if r > 1e-9 else 0.0

    # Wrist pitch axis position in the arm plane, relative to the shoulder.
    a = r - LINK_4 * math.cos(pitch)
    b = z - LINK_1 - LINK_4 * math.sin(pitch)
    cos_elbow = (a * a + b * b - LINK_2 ** 2 - LINK_3 ** 2) / (2 * LINK_2 * LINK_3)
    if abs(cos_elbow) > 1.0:
        return None
    elbow = math.atan2(-math.sqrt(1.0 - cos_elbow ** 2), cos_elbow)  # elbow-up branch
    a1 = math.atan2(b, a) - math.atan2(LINK_3 * math.sin(elbow), LINK_2 + LINK_3 * math.cos(elbow))
    wrist_pitch = pitch - a1 - elbow

    joints = {
        'base': base,
        'shoulder': math.pi / 2 - a1,
        'elbow': elbow,
        'wrist_pitch': (wrist_pitch + math.pi) % (2 * math.pi) - math.pi,
    }
    if any(abs(v) > JOINT_LIMIT for v in joints.values()):
        return None
    return joints


def ik(x, y, z, pitch, pitch_min=-math.pi / 2, pitch_max=0.0, step=math.radians(1.0)):
    """Like ik_exact, but if `pitch` is infeasible, try the nearest pitch in
    [pitch_min, pitch_max] that works (Hiwonder's coordinate_set does the same).

    Returns (joints, pitch_used) or (None, None).
    """
    joints = ik_exact(x, y, z, pitch)
    if joints:
        return joints, pitch
    n = int(math.ceil((pitch_max - pitch_min) / step))
    for k in range(1, n + 1):
        for p in (pitch - k * step, pitch + k * step):
            if pitch_min <= p <= pitch_max:
                joints = ik_exact(x, y, z, p)
                if joints:
                    return joints, p
    return None, None
