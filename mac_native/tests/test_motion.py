from pathlib import Path
import numpy as np
import pytest

from goi_mac.cli import example_pose
from goi_mac.config import load_config
from goi_mac.hardware import ArmSerial
from goi_mac.motion import plan_stroke, spline_samples, trajectory_packets
from goi_mac.upstream import kin, protocol


@pytest.fixture
def cfg():
    return load_config(Path(__file__).parents[1]/"config.example.json")


@pytest.mark.parametrize("mm", [10, -10, 20, -20, 30, -30])
def test_stroke_trajectory_and_packet_limits(cfg, mm):
    q = example_pose()
    plan = plan_stroke(q, q, mm/1000, [0,1,0], cfg["motion"])
    push = next(s for s in plan.segments if s.name == "push")
    last_tip = kin.fk(*push.points[-1][:4])
    assert last_tip[1] == pytest.approx(-mm/2000)
    assert last_tip[2] == pytest.approx(-cfg["motion"]["press_m"])
    for segment in plan.segments:
        packets = trajectory_packets(segment.points, segment.step_ms, cfg["serial"]["directions"])
        assert max(map(len, packets)) <= 64
        parsed = protocol.FrameParser().feed(b"".join(packets))
        assert len(parsed) == len(packets)
        assert parsed[0][0] == protocol.CMD_TRAJ_CLEAR
        assert parsed[-1][0] == protocol.CMD_TRAJ_START
        assert sum(data[0] for cmd,data in parsed if cmd == protocol.CMD_TRAJ_APPEND) == len(segment.points)


@pytest.mark.parametrize("delta", [0, .06, float("nan"), float("inf")])
def test_invalid_stroke_fails_before_motion(cfg, delta):
    with pytest.raises(ValueError):
        plan_stroke(example_pose(), example_pose(), delta, [0,1,0], cfg["motion"])


def test_stop_latch_prevents_future_writes():
    class FakeSerial:
        def __init__(self): self.sent=[]
        def write(self,p): self.sent.append(p); return len(p)
    arm = ArmSerial.__new__(ArmSerial)
    arm.ser = FakeSerial()
    arm.stopped = False
    arm.stop()
    with pytest.raises(RuntimeError, match="stopped"):
        arm.send(protocol.version_query())
    assert arm.ser.sent == [protocol.motion_stop()]


def test_servo_id_order_and_signs():
    q = [.1,.2,-.3,-.4,.5,-.6]
    packets = trajectory_packets([q], 50, [1,-1,1,1,1,1])
    _, data = protocol.FrameParser().feed(packets[1])[0]
    raw = [data[3+2*i] | (data[4+2*i]<<8) for i in range(6)]
    expected = [round(500+v/protocol.RAD_PER_UNIT) for v in [-.6,.5,-.4,-.3,-.2,.1]]
    assert raw == expected
