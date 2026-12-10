"""Explicit hardware access only; stop is latched for the lifetime of a session."""
import sys
import threading
import time

import cv2
import numpy as np
import serial

from .motion import trajectory_packets, validate_q
from .upstream import protocol


class ArmSerial:
    def __init__(self, cfg):
        self.cfg = cfg
        self.stopped = False
        self.parser = protocol.FrameParser()
        self.ser = serial.Serial(port=None, baudrate=cfg["baudrate"], timeout=.05, write_timeout=1, exclusive=True)
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.port = cfg["port"]
        try:
            self.ser.open()
            # Some USB drivers reset the ESP32 even with DTR/RTS false; firmware
            # may home on boot. This is documented for ALL serial commands.
            self.wait(cfg["boot_wait_s"])
            version = self.request(protocol.version_query(), protocol.CMD_VERSION_QUERY)
            if len(version) < 2 or version[0] != 2:
                raise RuntimeError("This tool requires serial-bus servos with actual position readback")
        except BaseException:
            if self.ser.is_open:
                self.stop()
                self.ser.close()
            raise

    def check(self):
        if self.stopped:
            raise RuntimeError("Motion session stopped; no further commands allowed")

    def wait(self, seconds):
        end = time.monotonic()+seconds
        while time.monotonic() < end:
            self.check()
            time.sleep(min(.02, max(0, end-time.monotonic())))

    def send(self, packet):
        self.check()
        if self.ser.write(packet) != len(packet):
            raise RuntimeError("Short serial write")

    def request(self, packet, response):
        self.check()
        self.ser.reset_input_buffer()
        self.parser = protocol.FrameParser()
        self.send(packet)
        deadline = time.monotonic()+2.0
        while time.monotonic() < deadline:
            self.check()
            for cmd, params in self.parser.feed(self.ser.read(self.ser.in_waiting or 1)):
                if cmd == response:
                    return params
        raise TimeoutError("No valid controller response within 2 seconds")

    def joints(self):
        values = protocol.parse_servos_read(self.request(protocol.servos_read(), protocol.CMD_SERVOS_READ))
        if set(values) != set(range(1, 7)):
            raise RuntimeError("Incomplete servo readback; refusing estimated joint angles")
        return [(values[sid]-protocol.POS_CENTER)*protocol.RAD_PER_UNIT*sign
                for sid, sign in zip((6, 5, 4, 3, 2, 1), self.cfg["directions"])]

    def execute_segment(self, segment, motion_cfg):
        if not self.cfg["firmware_extensions_confirmed"]:
            raise RuntimeError("Confirm the repository's custom trajectory/stop firmware before motion")
        initial = self.joints()
        from .motion import checked_segment
        checked_segment(segment.name, initial, segment.points, segment.step_ms, motion_cfg)
        validate_q(initial, motion_cfg)
        # Sync the firmware's cached trajectory starting point to measured joints.
        targets = [(sid, protocol.POS_CENTER+sign*q/protocol.RAD_PER_UNIT)
                   for sid, sign, q in zip((6, 5, 4, 3, 2, 1), self.cfg["directions"], initial)]
        self.send(protocol.servo_move(targets, 100))
        self.wait(.2)
        for packet in trajectory_packets(segment.points, segment.step_ms, self.cfg["directions"]):
            self.send(packet)
            self.wait(.015)
        # No reads during motion: controller reads stall the trajectory loop.
        self.wait(len(segment.points)*segment.step_ms/1000+.3)
        actual = np.array(self.joints())
        if np.max(np.abs(actual[:5]-np.array(segment.points[-1])[:5])) > motion_cfg["tracking_tolerance_rad"]:
            raise RuntimeError(f"Joint tracking error after {segment.name}")

    def execute_plan(self, plan, motion_cfg):
        now = np.array(self.joints())
        if np.max(np.abs(now[:5]-np.array(plan.initial)[:5])) > motion_cfg["observation_tolerance_rad"]:
            raise RuntimeError("Joints changed after planning")
        try:
            for segment in plan.segments:
                print(f"  {segment.name}", flush=True)
                self.execute_segment(segment, motion_cfg)
        except BaseException:
            self.stop()
            raise

    def stop(self):
        self.stopped = True
        try:
            self.ser.write(protocol.motion_stop())
        except Exception:
            pass  # A disconnected USB cable cannot deliver a stop command.

    def close(self):
        self.stop()
        self.ser.close()


class Camera:
    def __init__(self, cfg):
        self.cfg = cfg
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(cfg["device"], backend)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("Cannot open camera; check index and macOS camera permission")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
        self.condition = threading.Condition()
        self.running, self.latest, self.seq, self.error = True, None, 0, None
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            with self.condition:
                if not ok:
                    self.error = "Camera frame read failed"
                    self.condition.notify_all()
                    return
                self.seq += 1
                self.latest = (time.monotonic(), self.seq, frame)
                self.condition.notify_all()

    def frame(self, after=None, timeout=3):
        after = time.monotonic() if after is None else after
        deadline = time.monotonic()+timeout
        with self.condition:
            while self.latest is None or self.latest[0] <= after:
                if self.error:
                    raise RuntimeError(self.error)
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("No fresh camera frame")
                self.condition.wait(min(.1, remaining))
            ts, seq, img = self.latest
            return ts, seq, img.copy()

    def close(self):
        self.running = False
        self.thread.join(timeout=2)
        self.cap.release()
