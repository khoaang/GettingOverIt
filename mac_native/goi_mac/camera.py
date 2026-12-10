"""Camera selection. K210 captures on demand over its own USB serial port.

No ROS or hardware is loaded/opened merely by importing this module. The legacy
webcam backend remains the default. K210 timestamps mark host receipt, not exposure.
"""
import math
import threading
import time

import numpy as np

from .config import validate_camera_config
from .hardware import Camera as WebcamCamera
from .upstream import wrist_camera_class


class K210Camera:
    def __init__(self, cfg):
        validate_camera_config(dict(cfg, backend="k210"))
        self.seq, self.closed = 0, False
        self.quality = cfg.get("quality", 80)
        self.lock = threading.Lock()
        cls = wrist_camera_class()
        # Retain a partially initialized object so a failed handshake closes its port.
        self.camera = cls.__new__(cls)
        try:
            cls.__init__(self.camera, cfg["port"], boot_wait=cfg.get("boot_wait_s", 6.0), live=False)
        except BaseException:
            if hasattr(self.camera, "ser"):
                try:
                    self.camera.close()
                except Exception:
                    pass  # Preserve the original connection error.
            self.closed = True
            raise

    def frame(self, after=None, timeout=3):
        """Request a fresh image after the boundary; reject late or malformed results.

        Upstream photo() may retry/reconnect. Timeout checks elapsed time after it
        returns; it is not a hard interrupt of that blocking recovery sequence.
        """
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Camera timeout must be finite and positive")
        start = time.monotonic()
        after = start if after is None else after
        if not math.isfinite(after):
            raise ValueError("Camera after must be a finite monotonic timestamp")
        deadline = start + timeout
        if not self.lock.acquire(timeout=timeout):
            raise TimeoutError("K210 camera busy")
        try:
            if self.closed:
                raise RuntimeError("K210 camera is closed")
            while time.monotonic() <= after:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("No fresh K210 frame before deadline")
                time.sleep(min(.01, remaining))
            if time.monotonic() >= deadline:
                raise TimeoutError("No fresh K210 frame before deadline")
            img = self.camera.photo(quality=self.quality)
            ts = time.monotonic()
            if ts > deadline:
                raise TimeoutError("K210 photo/recovery exceeded frame timeout")
            if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.shape != (240, 320, 3):
                raise ValueError("K210 must return a 320x240 BGR image; no resizing is applied")
            self.seq += 1
            return ts, self.seq, img.copy()
        finally:
            self.lock.release()

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self.camera.close()


def open_camera(cfg, arm_port=None):
    backend = validate_camera_config(cfg, arm_port)
    if backend == "webcam":
        return WebcamCamera(cfg)
    print("Opening K210 camera serial only; temporary RAM camera setup may reset the camera. No firmware flash.", flush=True)
    return K210Camera(cfg)
