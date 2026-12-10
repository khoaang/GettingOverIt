import json
import math
from pathlib import Path

from .geometry import checked_transform
from .upstream import kin


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def validate_camera_config(camera, arm_port=None):
    backend = camera.get("backend", "webcam")
    if backend not in ("webcam", "k210"):
        raise ValueError("camera.backend must be webcam or k210")
    if backend == "k210":
        port = camera.get("port")
        if not isinstance(port, str) or not port.strip() or not Path(port).is_absolute():
            raise ValueError("Set camera.port to the identified K210 USB serial device")
        def device(p):
            # macOS tty/cu names can address the same physical serial device.
            return str(Path(p).resolve()).replace("/dev/tty.", "/dev/cu.")
        if arm_port and device(port) == device(arm_port):
            raise ValueError("K210 camera.port must differ from the arm serial.port")
        if (camera.get("width", 320), camera.get("height", 240)) != (320, 240):
            raise ValueError("K210 uses native 320x240; use matching camera intrinsics")
        quality = camera.get("quality", 80)
        if isinstance(quality, bool) or not isinstance(quality, int) or not 1 <= quality <= 100:
            raise ValueError("K210 quality must be an integer from 1 to 100")
        wait = camera.get("boot_wait_s", 6.0)
        if isinstance(wait, bool) or not isinstance(wait, (int, float)) or not math.isfinite(wait) or not 0 <= wait <= 30:
            raise ValueError("K210 boot_wait_s must be finite and between 0 and 30")
    return backend


def load_config(path):
    path = Path(path).resolve()
    c = read_json(path)
    validate_camera_config(c["camera"], c["serial"].get("port"))
    for key in ("intrinsics_file", "handeye_file", "rail_file", "observation_file"):
        if c.get(key):
            c[key] = str((path.parent / c[key]).resolve())
    directions = c["serial"]["directions"]
    if len(directions) != 6 or any(s not in (-1, 1) for s in directions):
        raise ValueError("Six joint directions of +/-1 required")
    c["motion"]["directions"] = directions
    for section in ("motion", "measurement"):
        for key, value in c[section].items():
            if key != "directions" and (not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise ValueError(f"Nonfinite/nonnumeric setting: {section}.{key}")
    positive = ("pad_r_m", "lift_m", "stroke_ms", "max_stroke_m", "tracking_tolerance_rad", "observation_tolerance_rad")
    for k in positive:
        if not math.isfinite(c["motion"][k]) or c["motion"][k] <= 0:
            raise ValueError(f"Invalid motion setting {k}")
    if not 0 <= c["motion"]["press_m"] <= .01 or c["motion"]["max_stroke_m"] > .05:
        raise ValueError("This first version limits press to 0..10 mm and stroke to <=50 mm")
    if not 2 <= c["measurement"]["samples"] <= 30:
        raise ValueError("Measurement requires 2..30 samples")
    if not isinstance(c["measurement"]["samples"], int):
        raise ValueError("samples must be an integer")
    if not 100 <= c["motion"]["stroke_ms"] <= 6000 or c["motion"]["travel_margin_m"] < .01:
        raise ValueError("stroke_ms must be 100..6000 and travel margin >=10 mm")
    if any(c["measurement"][k] <= 0 for k in c["measurement"]):
        raise ValueError("Measurement settings must be positive")
    return c


def required_file(c, name):
    if not c.get(name):
        raise ValueError(f"Set {name} in config; no placeholder calibration is used")
    return read_json(c[name])


def handeye_for(c):
    h = required_file(c, "handeye_file")
    checked_transform(h["T_E_C"])
    if h["mount"] != c["camera_mount"] or h["roll_sign"] != c["roll_sign"]:
        raise ValueError("Camera mount/roll sign differs from hand-eye calibration")
    if h.get("tag") != c["tag"] or h.get("intrinsics") != required_file(c, "intrinsics_file"):
        raise ValueError("Tag or intrinsics changed; redo hand-eye calibration")
    if (h.get("directions") != c["serial"]["directions"]
            or h.get("links_m") != [kin.LINK_1, kin.LINK_2, kin.LINK_3, kin.LINK_4]):
        raise ValueError("Joint directions/link geometry changed; redo hand-eye calibration")
    return h
