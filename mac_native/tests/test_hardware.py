import pytest

from goi_mac.hardware import ArmSerial
from goi_mac.upstream import protocol


class FakePort:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.writes = []
    def reset_input_buffer(self): pass
    @property
    def in_waiting(self): return 1
    def read(self, _): return self.chunks.pop(0) if self.chunks else b""
    def write(self, packet):
        self.writes.append(packet)
        return len(packet)


def fake_arm(chunks):
    arm = object.__new__(ArmSerial)
    arm.stopped = False
    arm.cfg = {"directions": [1, -1, 1, 1, 1, 1]}
    arm.ser = FakePort(chunks)
    return arm


def test_fragmented_serial_response_and_measured_joint_mapping():
    params = []
    for sid in range(1, 7):
        pos = 500+sid
        params += [sid, pos & 255, pos >> 8]
    packet = protocol.build_packet(protocol.CMD_SERVOS_READ, params)
    arm = fake_arm([b"garbage", *[bytes([b]) for b in packet]])
    assert arm.joints() == pytest.approx([n*protocol.RAD_PER_UNIT for n in [6, -5, 4, 3, 2, 1]])
    assert arm.ser.writes == [protocol.servos_read()]


def test_missing_servo_readback_is_never_replaced_by_commanded_angle():
    params = []
    for sid in range(1, 7):
        pos = 0xF800 if sid == 3 else 500  # Firmware's read-failure sentinel.
        params += [sid, pos & 255, pos >> 8]
    arm = fake_arm([protocol.build_packet(protocol.CMD_SERVOS_READ, params)])
    with pytest.raises(RuntimeError, match="Incomplete servo readback"):
        arm.joints()
