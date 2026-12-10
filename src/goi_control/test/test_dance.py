import math

from arm_driver import kinematics as k

from goi_control.charge import dance_moves


def test_celebration_keeps_the_hand_high_and_in_range_wherever_it_starts():
    for base in range(-90, 91, 15):
        for ms, j in dance_moves(math.radians(base)):
            arm = [j[n] for n in ('base', 'shoulder', 'elbow', 'wrist_pitch', 'wrist_roll')]
            assert max(abs(a) for a in arm) <= math.radians(86)
            x, y, z, _ = k.fk(j['base'], j['shoulder'], j['elbow'], j['wrist_pitch'])
            ahead = x * math.cos(j['base']) + y * math.sin(j['base'])    # out in front of the base
            assert z > 0.3 and ahead > 0.02


def test_celebration_pumps_the_fist_up_and_down():
    zs = [k.fk(j['base'], j['shoulder'], j['elbow'], j['wrist_pitch'])[2] for _, j in dance_moves(0.0)]
    assert max(zs) - min(zs) > 0.03
