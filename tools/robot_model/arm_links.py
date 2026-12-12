# Split the turning part of the arm (copy B, model coordinates, mm) into links.
import numpy as np
SH = np.array([45.3, 93.4]); EL = np.array([118.4, 167.4]); WR = np.array([56.3, 229.8])
ROLL = np.array([-5.0, 229.7]); ROLL_X = 253.1          # wrist roll axis: along y, through x=253.1, z=229.7
JOINTS = [('shoulder', SH, 1, 2), ('elbow', EL, 2, 3), ('wrist', WR, 3, 4)]
SEGS = {1: (SH + [8, -12], SH), 2: (SH, EL), 3: (EL, WR), 4: (WR, ROLL)}
SCREWS = ('螺丝', '黑色螺丝')
def segdist(p, a, b):
    ab = b - a; t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1); return np.linalg.norm(p - (a + t * ab))
def link_of(o, lo, hi):
    """1 base bracket, 2 upper arm, 3 forearm, 4 wrist (camera, roll servo), 5 gripper."""
    c = (lo + hi) / 2; p = c[1:]
    if hi[1] < ROLL[0] + 1 or (c[1] < ROLL[0] - 2): return 5
    if lo[2] > 238 and c[1] < 40: return 4                      # K210 and its bracket
    for name, J, parent, child in JOINTS:
        d = np.linalg.norm(p - J)
        # The shoulder servo sits in the base and turns the upper arm. The elbow and wrist servos
        # are the other way round: each sits in a bracket on the link beyond the joint (the wrist
        # one with the roll servo, so it stays square to the gripper) and its horn is bolted to the
        # link before.
        body, horn = (parent, child) if name == 'shoulder' else (child, parent)
        if d < 2: return horn                                    # horn and the bearing cap opposite
        if name != 'shoulder' and d < 40 and lo[0] > 229 and hi[0] < 279: return body  # servo, bracket, their screws
        if o['layer'] in SCREWS and d < 14: return horn          # horn screws
        size = (hi - lo)[1:].max()
        if o['layer'] not in SCREWS and d < 24 and lo[0] > 229 and hi[0] < 279 and size < 60: return body  # servo, its bracket
    return min(SEGS, key=lambda k: segdist(p, *SEGS[k]))

# Gripper: a geared parallel linkage in the model's x-y plane (z up). Left side given; the right
# side mirrors about x = XC.
XC = 252.7
GEAR = np.array([237.7, -37.5]); IDLER = np.array([248.0, -56.0]); FINGER = np.array([222.0, -60.0])
def grip_part(o, lo, hi):
    """For a gripper (link 5) part: 'body' or ('gear'|'idler'|'finger', 'L'|'R')."""
    c = (lo + hi) / 2
    side = 'L' if c[0] < XC else 'R'
    m = lambda v: v.copy() if side == 'L' else np.array([2 * XC - v[0], v[1]])
    p = m(c[:2])
    lo2, hi2 = (lo[:2], hi[:2]) if side == 'L' else (np.array([2*XC-hi[0], lo[1]]), np.array([2*XC-lo[0], hi[1]]))
    if hi2[0] < 238 and lo2[1] > -120 and hi2[1] < -50: return ('finger', side)     # finger plates, pads, their screws
    if o['layer'] == '黑色钣金' and lo2[0] > 225 and hi2[0] < 253 and lo2[1] > -85 and hi2[1] < -50: return ('idler', side)
    if o['layer'] == '黑色钣金' and lo2[0] > 214 and hi2[0] < 256 and lo2[1] > -68 and hi2[1] < -20 and lo[2] > 233: return ('gear', side)
    if o['layer'] in SCREWS and np.linalg.norm(p - GEAR) < 12 and np.linalg.norm(p - GEAR) > 2 and lo[2] > 225: return ('gear', side)
    return 'body'
