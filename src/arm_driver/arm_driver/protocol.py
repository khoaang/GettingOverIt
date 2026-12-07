"""Hiwonder LeArm AI (ESP32) PC serial protocol, plus our extensions.

Source: "LeArm PC & APP Communication Protocol" and PC_BLE_CTL.cpp from
https://docs.hiwonder.com/projects/LeArm_AI/en/latest/

Frame: 0x55 0x55 | len | cmd | params...   (len = len(params) + 2)
Multi-byte values are little-endian. No checksum. 115200 8N1 over USB (our
firmware; Hiwonder stock uses 9600).
"""
import math

HEADER = 0x55
MAX_PACKET_LENGTH = 64  # firmware rx buffer size

CMD_VERSION_QUERY = 1
CMD_MULT_SERVO_MOVE = 3
CMD_ACTION_GROUP_RUN = 6
CMD_ACTION_STOP = 7
CMD_SERVOS_RESET = 12
CMD_SERVOS_READ = 13
CMD_SERVOS_TORQUE = 14  # our firmware only (see firmware/), as are the ones below
CMD_TRAJ_CLEAR = 15     # new trajectory starting from the current positions
CMD_TRAJ_APPEND = 16    # count, [dt_ms u16, pos u16 x 6 (servo id 1..6)] ...
CMD_TRAJ_START = 17     # run it; the board interpolates at 50 Hz
CMD_JOINT_VEL = 18      # vel i16 x 6 (units/s); stops 300 ms after the last one
CMD_MOTION_STOP = 19
CMD_DISTANCE_READ = 20  # ultrasonic distance, mm u16 (0xFFFF: no sensor)
TRAJ_POINTS_PER_PACKET = 17
TRAJ_MAX_POINTS = 127   # board buffer holds 128 including the start point

# Bus servo position units: 0..1000 spans 240 degrees, 500 is center.
POS_CENTER = 500
RAD_PER_UNIT = math.radians(240.0) / 1000.0

# Limits enforced by the stock firmware (LeArm_t::knot_run).
GRIPPER_ID = 1
BASE_ID = 6
POS_LIMITS = {GRIPPER_ID: (200, 700), BASE_ID: (117, 883)}   # base: a little past +-90 deg (our firmware)
DEFAULT_POS_LIMITS = (125, 875)


def build_packet(cmd, params=()):
    params = bytes(params)
    return bytes([HEADER, HEADER, len(params) + 2, cmd]) + params


def clamp_position(servo_id, pos):
    lo, hi = POS_LIMITS.get(servo_id, DEFAULT_POS_LIMITS)
    return max(lo, min(hi, int(round(pos))))


def servo_move(targets, duration_ms):
    """targets: iterable of (servo_id, position) pairs."""
    targets = list(targets)
    duration_ms = max(0, min(0xFFFF, int(duration_ms)))
    params = [len(targets), duration_ms & 0xFF, duration_ms >> 8]
    for servo_id, pos in targets:
        pos = clamp_position(servo_id, pos)
        params += [servo_id, pos & 0xFF, pos >> 8]
    return build_packet(CMD_MULT_SERVO_MOVE, params)


def servos_read():
    return build_packet(CMD_SERVOS_READ)


def servos_torque(servo_ids, on):
    """Enable/disable holding torque. Any later move re-enables it."""
    servo_ids = list(servo_ids)
    params = [len(servo_ids)]
    for servo_id in servo_ids:
        params += [servo_id, 1 if on else 0]
    return build_packet(CMD_SERVOS_TORQUE, params)


def traj_packets(points):
    """points: [(dt_ms, [pos for servo ids 1..6]), ...] -> packets to load and start them."""
    packets = [build_packet(CMD_TRAJ_CLEAR)]
    for i in range(0, len(points), TRAJ_POINTS_PER_PACKET):
        chunk = points[i:i + TRAJ_POINTS_PER_PACKET]
        params = [len(chunk)]
        for dt, positions in chunk:
            dt = max(1, min(0xFFFF, int(dt)))
            params += [dt & 0xFF, dt >> 8]
            for servo_id, pos in enumerate(positions, start=1):
                pos = clamp_position(servo_id, pos)
                params += [pos & 0xFF, pos >> 8]
        packets.append(build_packet(CMD_TRAJ_APPEND, params))
    packets.append(build_packet(CMD_TRAJ_START))
    return packets


def joint_vel(velocities):
    """velocities: units/s for servo ids 1..6."""
    params = []
    for v in velocities:
        v = max(-32768, min(32767, int(round(v)))) & 0xFFFF
        params += [v & 0xFF, v >> 8]
    return build_packet(CMD_JOINT_VEL, params)


def motion_stop():
    return build_packet(CMD_MOTION_STOP)


def version_query():
    return build_packet(CMD_VERSION_QUERY)


def distance_read():
    return build_packet(CMD_DISTANCE_READ)


def parse_distance(params):
    """Distance in metres, or None if the sensor didn't answer."""
    if len(params) < 2:
        return None
    mm = params[0] | (params[1] << 8)
    return None if mm == 0xFFFF else mm / 1000.0


def servos_reset():
    return build_packet(CMD_SERVOS_RESET)


def parse_servos_read(params):
    """Return {servo_id: position}; servos that failed to respond are omitted."""
    positions = {}
    for i in range(0, len(params) - 2, 3):
        servo_id = params[i]
        pos = params[i + 1] | (params[i + 2] << 8)
        if pos <= 1000:  # firmware reports -2048 (0xF800) on read failure
            positions[servo_id] = pos
    return positions


class FrameParser:
    """Incrementally splits a byte stream into (cmd, params) frames."""

    def __init__(self):
        self._buf = bytearray()

    def feed(self, data):
        self._buf += data
        frames = []
        while True:
            start = self._buf.find(bytes([HEADER, HEADER]))
            if start < 0:
                # Keep a trailing 0x55 in case it's the first header byte.
                del self._buf[:-1 if self._buf[-1:] == bytes([HEADER]) else len(self._buf)]
                return frames
            del self._buf[:start]
            if len(self._buf) < 4:
                return frames
            length = self._buf[2]
            if length < 2 or length + 2 > MAX_PACKET_LENGTH:
                del self._buf[:1]  # misaligned (e.g. stray 0x55 before header); resync
                continue
            total = length + 2
            if len(self._buf) < total:
                return frames
            frames.append((self._buf[3], bytes(self._buf[4:total])))
            del self._buf[:total]
