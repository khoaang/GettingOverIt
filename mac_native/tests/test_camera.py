"""Backend contract and failure tests using fake cameras; no devices are opened."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from goi_mac import camera as module, cli, vision
from goi_mac.config import load_config


@pytest.fixture
def fake(monkeypatch):
    class Clock:
        now = 10.0
        def monotonic(self): return self.now
        def sleep(self, seconds): self.now += seconds
    clock = Clock()
    class Wrist:
        instances = []
        fail_init = False
        fail_photo = False
        delay = .2
        def __init__(self, port, boot_wait, live):
            self.port, self.boot_wait, self.live = port, boot_wait, live
            self.ser = object()
            self.closed = 0
            self.qualities = []
            self.image = np.zeros((240, 320, 3), np.uint8)
            self.instances.append(self)
            if self.fail_init:
                raise OSError("handshake failed")
        def photo(self, quality):
            self.qualities.append(quality)
            clock.now += self.delay
            if self.fail_photo:
                raise OSError("JPEG failed")
            return self.image
        def close(self): self.closed += 1
    monkeypatch.setattr(module, "wrist_camera_class", lambda: Wrist)
    monkeypatch.setattr(module, "time", clock)
    return Wrist, clock


def kcfg(**kw):
    return dict(backend="k210", port="/dev/cu.fake-camera", **kw)


def test_legacy_config_still_selects_webcam(monkeypatch):
    cfg = dict(device=0, width=1280, height=720)
    webcam = object()
    monkeypatch.setattr(module, "WebcamCamera", lambda c: webcam if c == cfg else None)
    monkeypatch.setattr(module, "K210Camera", lambda c: pytest.fail("K210 must stay closed"))
    assert module.open_camera(cfg) is webcam


def test_k210_fresh_frames_sequence_copy_and_idempotent_close(fake):
    Wrist, clock = fake
    camera = module.open_camera(kcfg(quality=75, boot_wait_s=2), arm_port="/dev/cu.fake-arm")
    wrist = Wrist.instances[-1]
    assert (wrist.port, wrist.boot_wait, wrist.live) == ("/dev/cu.fake-camera", 2, False)
    after = clock.monotonic()
    ts, seq, img = camera.frame(after=after)
    assert after < ts == clock.monotonic() and seq == 1
    img[:] = 255
    assert not wrist.image.any()
    assert camera.frame()[1] == 2
    assert wrist.qualities == [75, 75]
    camera.close(); camera.close()
    assert wrist.closed == 1
    with pytest.raises(RuntimeError, match="closed"):
        camera.frame()


@pytest.mark.parametrize("arm_port", ["/dev/cu.fake-camera", "/dev/tty.fake-camera"])
def test_same_arm_port_rejected_before_camera_open(fake, arm_port):
    Wrist, _ = fake
    with pytest.raises(ValueError, match="must differ"):
        module.open_camera(kcfg(), arm_port=arm_port)
    assert not Wrist.instances


@pytest.mark.parametrize("cfg", [
    {"backend": "unknown"}, {"backend": "k210"},
    kcfg(width=1280, height=720), kcfg(quality=101), kcfg(boot_wait_s=float("nan")),
])
def test_invalid_settings_rejected_without_hardware(fake, cfg):
    Wrist, _ = fake
    with pytest.raises(ValueError):
        module.open_camera(cfg)
    assert not Wrist.instances


def test_failed_constructor_closes_partial_serial_handle(fake):
    Wrist, _ = fake
    Wrist.fail_init = True
    with pytest.raises(OSError, match="handshake"):
        module.open_camera(kcfg())
    assert Wrist.instances[-1].closed == 1


def test_photo_failure_propagates_and_can_close(fake):
    Wrist, _ = fake
    camera = module.open_camera(kcfg())
    Wrist.fail_photo = True
    try:
        with pytest.raises(OSError, match="JPEG"):
            camera.frame()
        assert camera.seq == 0
    finally:
        camera.close()
    assert Wrist.instances[-1].closed == 1


def test_late_and_wrong_resolution_photos_are_not_measurements(fake):
    Wrist, _ = fake
    camera = module.open_camera(kcfg())
    try:
        Wrist.delay = 4
        with pytest.raises(TimeoutError, match="exceeded"):
            camera.frame(timeout=3)
        Wrist.delay = .2
        Wrist.instances[-1].image = np.zeros((480, 640, 3), np.uint8)
        with pytest.raises(ValueError, match="320x240"):
            camera.frame()
        assert camera.seq == 0
    finally:
        camera.close()


def test_future_boundary_timeout_does_not_request_photo(fake):
    Wrist, clock = fake
    camera = module.open_camera(kcfg())
    try:
        with pytest.raises(TimeoutError):
            camera.frame(after=clock.now+10, timeout=.1)
        assert not Wrist.instances[-1].qualities
    finally:
        camera.close()


def test_k210_retains_existing_joint_sample_time_limit(fake, monkeypatch):
    Wrist, clock = fake
    camera = module.open_camera(kcfg())
    monkeypatch.setattr(vision, "time", clock)
    arm = SimpleNamespace(joints=lambda: [0]*6)
    estimator = SimpleNamespace(cfg={"id": 0}, estimate=lambda _: (np.eye(4), 0., np.zeros((4, 2))))
    cfg = dict(max_sample_bracket_s=1., joint_stability_rad=.012)
    try:
        sample, img = vision.synchronized_sample(arm, camera, estimator, cfg)
        assert sample["joint_before_monotonic_s"] < sample["image_monotonic_s"] <= sample["joint_after_monotonic_s"]
        assert img.shape == (240, 320, 3)
        Wrist.delay = 1.2
        with pytest.raises(ValueError, match="bracket too long"):
            vision.synchronized_sample(arm, camera, estimator, cfg)
    finally:
        camera.close()


def test_k210_preview_opens_only_camera_and_closes_on_failure(fake, monkeypatch, tmp_path):
    Wrist, _ = fake
    cfg = load_config(Path(__file__).parents[1]/"config.example.json")
    cfg["camera"] = kcfg()
    monkeypatch.setattr(cli, "ArmSerial", lambda *a, **k: pytest.fail("Arm must stay closed"))
    Wrist.fail_photo = True
    with pytest.raises(OSError, match="JPEG"):
        cli.preview(SimpleNamespace(out=str(tmp_path/"preview")), cfg)
    assert Wrist.instances[-1].closed == 1


def test_config_checks_port_collision_even_before_live(tmp_path):
    cfg = json.loads((Path(__file__).parents[1]/"config.example.json").read_text())
    cfg["camera"] = kcfg()
    cfg["serial"]["port"] = "/dev/tty.fake-camera"
    path = tmp_path/"bad.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="must differ"):
        load_config(path)


def test_preview_setup_failure_closes_camera(fake, tmp_path):
    Wrist, _ = fake
    cfg = load_config(Path(__file__).parents[1]/"config.example.json")
    cfg["camera"] = kcfg()
    cfg["tag"]["dictionary"] = "NO_SUCH_DICTIONARY"
    with pytest.raises(AttributeError):
        cli.preview(SimpleNamespace(out=str(tmp_path/"preview")), cfg)
    assert Wrist.instances[-1].closed == 1


def test_k210_config_offline_commands_never_open_either_device(monkeypatch, tmp_path):
    cfg = json.loads((Path(__file__).parents[1]/"config.example.json").read_text())
    cfg["camera"] = kcfg()
    path = tmp_path/"config.json"
    path.write_text(json.dumps(cfg))
    def forbidden(*args, **kw): pytest.fail("Offline command opened hardware")
    monkeypatch.setattr(cli, "Camera", forbidden)
    monkeypatch.setattr(cli, "ArmSerial", forbidden)
    assert cli.main(["--config", str(path), "plan", "--mm", "10"]) == 0
    assert cli.main(["--config", str(path), "demo", "--out", str(tmp_path/"demo")]) == 0


def test_actual_upstream_camera_import_needs_no_ros_or_serial_open(monkeypatch):
    import serial
    from goi_mac.upstream import wrist_camera_class
    monkeypatch.setattr(serial, "Serial", lambda *a, **k: pytest.fail("No port on import"))
    cls = wrist_camera_class()
    assert cls.__name__ == "WristCam" and callable(cls.photo)
